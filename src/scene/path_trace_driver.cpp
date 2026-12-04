#include "pathtracer/scene/path_trace_driver.h"

#include "pathtracer/debug/aov_filters.h"
#include "pathtracer/debug/aov_routing.h"

#include <boost/math/distributions/chi_squared.hpp>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <limits>
#include <numeric>
#include <thread>
#include <utility>
#include <vector>

#include "shading_math.h"

namespace pathtracer::scene {

namespace {

// Only the buffer-starvation retry still polls: nothing signals a shared_ptr release, so there is no event for a wait to key on.
constexpr std::chrono::milliseconds kBufferRetryInterval{5};

// Incremental running mean computed in the fresh pass buffer, so the published set is only read and publish is a pointer swap.
void accumulateMean(PathTraceResult& sample, const PathTraceResult& previousMean, int n, std::span<const std::uint32_t> texels,
                     bool pixelCost, ThreadPool& threadPool) {
    const float invN = 1.0F / static_cast<float>(n);
    // Pixel Cost's lane is last and holds the trace's zeros unless asked for, so a render without it folds nothing more than before.
    const std::span<const pathtracer::debug::PathTracedLane> all = pathtracer::debug::pathTracedLanes();
    const std::span<const pathtracer::debug::PathTracedLane> lanes = pixelCost ? all : all.first(all.size() - 1);
    const auto width = static_cast<std::uint32_t>(sample.beauty.width);
    const auto beautyChannels = static_cast<std::size_t>(sample.beauty.channels);
    const int replicates = sample.replicates;
    // Pass n-1 (0-based) is replicate (n-1) mod K's ((n-1) div K + 1)th, the mapping renderPathTraced draws its sequence by.
    const int replicate = (n - 1) % replicates;
    const int count = ((n - 1) / replicates) + 1;
    const float invCount = 1.0F / static_cast<float>(count);
    const auto stride = replicateStride(replicates);
    const auto fold = [&](std::uint32_t begin, std::uint32_t end) {
        const std::size_t run = end - begin;
        // Before the lane folds overwrite it: `beauty` still holds this pass's own radiance.
        foldReplicateColour(previousMean.replicateColour.data() + (begin * stride),
                               sample.beauty.texels.data() + (begin * beautyChannels), beautyChannels,
                               sample.replicateColour.data() + (begin * stride), run, replicates, replicate, invCount);
        for (const pathtracer::debug::PathTracedLane lane : lanes) {
            const auto channels = static_cast<std::size_t>((sample.*lane).channels);
            float* destination = (sample.*lane).texels.data() + (begin * channels);
            foldRunningMean((previousMean.*lane).texels.data() + (begin * channels), destination, destination, run * channels, invN);
        }
        std::fill(sample.texelSamples.data() + begin, sample.texelSamples.data() + end, n);
    };
    // An untraced texel keeps its estimate: the fresh buffer holds a stale pass there, so every lane, mean and count is carried over.
    const auto carry = [&](std::uint32_t begin, std::uint32_t end) {
        const float* means = previousMean.replicateColour.data();
        std::copy(means + (begin * stride), means + (end * stride), sample.replicateColour.data() + (begin * stride));
        for (const pathtracer::debug::PathTracedLane lane : lanes) {
            const auto channels = static_cast<std::size_t>((sample.*lane).channels);
            const float* previous = (previousMean.*lane).texels.data();
            std::copy(previous + (begin * channels), previous + (end * channels), (sample.*lane).texels.data() + (begin * channels));
        }
        const int* counts = previousMean.texelSamples.data();
        std::copy(counts + begin, counts + end, sample.texelSamples.data() + begin);
    };
    threadPool.parallelFor(sample.beauty.height, [&](int y) {
        const std::uint32_t rowBegin = static_cast<std::uint32_t>(y) * width;
        forEachTracedRun(texels, rowBegin, rowBegin + width, fold, carry);
    });
}

// Reduces the published mean's beauty on the thread that just wrote those texels, still in cache; one chunk per worker.
void reduceOverRange(PathTraceResult& pass, std::vector<OverRangeHistogram>& histograms,
                      std::vector<float>& peaks, ThreadPool& threadPool) {
    const pathtracer::gfx::HdrImage& beauty = pass.beauty;
    const int chunkCount =
        std::max(1, std::min(beauty.height, static_cast<int>(threadPool.threadCount())));
    const int chunkRows = (beauty.height + chunkCount - 1) / chunkCount;
    const auto channels = static_cast<std::size_t>(beauty.channels);
    const auto rowFloats = static_cast<std::size_t>(beauty.width) * channels;
    histograms.assign(static_cast<std::size_t>(chunkCount), OverRangeHistogram{});
    peaks.assign(static_cast<std::size_t>(chunkCount), 0.0F);

    threadPool.parallelFor(chunkCount, [&](int chunk) {
        OverRangeHistogram& bins = histograms[static_cast<std::size_t>(chunk)];
        const std::size_t begin = static_cast<std::size_t>(chunk * chunkRows) * rowFloats;
        const std::size_t end =
            static_cast<std::size_t>(std::min((chunk + 1) * chunkRows, beauty.height)) * rowFloats;
        const float* rgb = beauty.texels.data();
        // Peak kept in a register and stored once: `peaks` is the only array adjacent chunks could false-share.
        float peak = 0.0F;
        for (std::size_t i = begin; i < end; i += channels) {
            const float maxChannel = std::max({rgb[i], rgb[i + 1], rgb[i + 2]});
            ++bins[static_cast<std::size_t>(overRangeBin(maxChannel))];
            peak = std::max(peak, maxChannel);
        }
        peaks[static_cast<std::size_t>(chunk)] = peak;
    });

    OverRangeStats& out = pass.overRange;
    out.rawPeak = *std::max_element(peaks.begin(), peaks.end());
    // Summed chunk-major then suffix-summed in place: both walks are sequential, where folding direct would stride across chunks.
    std::fill(out.aboveBin.begin(), out.aboveBin.end(), 0U);
    for (const OverRangeHistogram& bins : histograms) {
        for (std::size_t bin = 0; bin < bins.size(); ++bin) {
            out.aboveBin[bin] += bins[bin];
        }
    }
    for (std::size_t bin = kOverRangeBinCount; bin-- > 0;) {
        out.aboveBin[bin] += out.aboveBin[bin + 1];
    }
}

double millisecondsSince(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

}  // namespace

void foldRunningMean(const float* previousMean, const float* drawn, float* mean, std::size_t count, float invN) {
    for (std::size_t i = 0; i < count; ++i) {
        mean[i] = previousMean[i] + ((drawn[i] - previousMean[i]) * invN);
    }
}

void foldReplicateColour(const float* previousMeans, const float* drawn, std::size_t channels, float* means, std::size_t pixels,
                            int replicates, int replicate, float invCount) {
    const auto stride = replicateStride(replicates);
    const auto slot = static_cast<std::size_t>(replicate);
    for (std::size_t pixel = 0; pixel < pixels; ++pixel) {
        const float* previous = previousMeans + (pixel * stride);
        float* folded = means + (pixel * stride);
        // In place (headless) the other replicates are already there; into a fresh pool buffer (driver) they are carried.
        if (folded != previous) {
            std::copy(previous, previous + stride, folded);
        }
        for (int c = 0; c < kReplicateChannels; ++c) {
            const std::size_t at = (static_cast<std::size_t>(c) * static_cast<std::size_t>(replicates)) + slot;
            folded[at] = previous[at] + ((drawn[(pixel * channels) + static_cast<std::size_t>(c)] - previous[at]) * invCount);
        }
    }
}

ReplicateEstimate replicateEstimate(const float* texelMeans, int populated, int replicates) {
    ReplicateEstimate estimate{};
    const double inverseDegrees = 1.0 / (static_cast<double>(populated) * static_cast<double>(populated - 1));
    for (int c = 0; c < kReplicateChannels; ++c) {
        const float* means = texelMeans + (static_cast<std::size_t>(c) * static_cast<std::size_t>(replicates));
        const double mean = std::accumulate(means, means + populated, 0.0) / static_cast<double>(populated);
        double squares = 0.0;
        for (int r = 0; r < populated; ++r) {
            squares += (means[r] - mean) * (means[r] - mean);
        }
        estimate.mean[static_cast<std::size_t>(c)] = mean;
        estimate.variance[static_cast<std::size_t>(c)] = squares * inverseDegrees;
    }
    return estimate;
}

// relMSE's (l^2 + f^2) below the floor (Rousselle et al. 2011); per channel past the clip, as sensor and display saturate per channel.
std::array<double, kReplicateChannels> dampedRelativeVariance(const ReplicateEstimate& estimate, double exposureGain, double floor) {
    const double level = exposureGain * estimate.level();
    const double gainSquared = exposureGain * exposureGain;
    const double dark = (level * level) + (floor * floor);
    std::array<double, kReplicateChannels> relative{};
    for (std::size_t c = 0; c < relative.size(); ++c) {
        const double channel = exposureGain * estimate.mean[c];
        relative[c] = gainSquared * estimate.variance[c] / (dark * (1.0 + (channel * channel)));
    }
    return relative;
}

// Normal replicate means make (K-1) s^2 / sigma^2 chi-squared on K-1 dof (Cochran 1934); the worst channel's is the IUT (Berger 1982).
double convergenceStatistic(const std::array<double, kReplicateChannels>& relativeVariance, int replicates, float threshold) {
    double worst = 0.0;
    for (const double r : relativeVariance) {
        // NaN fails every comparison, so it is caught here rather than lost inside a max.
        if (!(r >= 0.0)) {
            return std::numeric_limits<double>::infinity();
        }
        worst = std::max(worst, r);
    }
    // Zero spread is no evidence: replicates of a few samples agree exactly when every sample missed a rare path, as at a silhouette.
    if (!(worst > 0.0)) {
        return std::numeric_limits<double>::infinity();
    }
    const auto tolerance = static_cast<double>(threshold);
    return (static_cast<double>(replicates) - 1.0) * worst / (tolerance * tolerance);
}

std::size_t stepUpRejections(std::span<const double> ascendingP, std::size_t tests, double alpha) {
    for (std::size_t k = ascendingP.size(); k > 0; --k) {
        if (ascendingP[k - 1] <= static_cast<double>(k) * alpha / static_cast<double>(tests)) {
            return k;
        }
    }
    return 0;
}

bool adaptiveCheckpoint(int n, const PathTraceSettings& settings) {
    const AdaptiveSampling& adaptive = settings.adaptive;
    return adaptive.threshold > 0.0F && n >= adaptive.minSamples && n % settings.replicates == 0 &&
           std::has_single_bit(static_cast<unsigned int>(n / settings.replicates));
}

FoveatedThreshold::FoveatedThreshold(const Camera& camera, int width, int height, float marSlope)
    : camera_(camera),
      lattice_(camera.pixelLattice()),
      frame_(pathtracer::gfx::frameExtent(lattice_, width, height)),
      basis_(camera.viewBasis(frame_.x / frame_.y)),
      // renderPathTraced's footprint, so lattices compare by solid angle.
      ndcPerPixel_(pathtracer::gfx::ndcPerPixel(lattice_, frame_)),
      width_(static_cast<std::uint32_t>(width)),
      marSlope_(marSlope) {
    if (marSlope_ > 0.0F) {
        // The frame centre lies inside every projection's image, a fisheye's circle included, so the gaze ray exists.
        const std::optional<Camera::RayDifferential> gaze = camera.primaryRayDifferential(basis_, 0.0F, 0.0F);
        gaze_ = gaze->ray.dir;  // NOLINT(bugprone-unchecked-optional-access)
        gazeSpan_ = pooledSpan(gaze);
    }
}

float FoveatedThreshold::pooledSpan(const std::optional<Camera::RayDifferential>& ray) const {
    if (!ray) {
        return 1.0F;
    }
    const float solidAngle = pixelSolidAngle(ray->dirPerNdc, ndcPerPixel_);
    const float eccentricity = angleBetween(ray->ray.dir, gaze_);
    // The slope is degrees per degree, so only the intercept converts to radians.
    const float mar = glm::radians(kFovealMarDegrees) + (marSlope_ * eccentricity);
    return std::max(1.0F, mar / std::sqrt(solidAngle));
}

float FoveatedThreshold::scale(std::uint32_t texel) const {
    if (marSlope_ == 0.0F) {
        return 1.0F;
    }
    const glm::vec2 centre =
        pathtracer::gfx::pixelCentre(lattice_, static_cast<int>(texel % width_), static_cast<int>(texel / width_));
    const glm::vec2 ndc = pathtracer::gfx::filmToNdc(centre, frame_);
    return pooledSpan(camera_.primaryRayDifferential(basis_, ndc.x, ndc.y)) / gazeSpan_;
}

std::array<std::vector<RowSpan>, 2> supportSpans(pathtracer::gfx::PixelLattice lattice, double radius, bool box) {
    const auto pitch = static_cast<double>(pathtracer::gfx::rowPitch(lattice));
    const int rows = static_cast<int>(std::floor(radius / pitch));
    const int columns = static_cast<int>(std::ceil(radius)) + 1;
    std::array<std::vector<RowSpan>, 2> spans;
    for (int parity = 0; parity < 2; ++parity) {
        const auto centre = static_cast<double>(pathtracer::gfx::pixelCentre(lattice, 0, parity).x);
        for (int dy = -rows; dy <= rows; ++dy) {
            const auto across = static_cast<double>(pathtracer::gfx::pixelCentre(lattice, 0, parity + dy).x) - centre;
            const double dyFilm = dy * pitch;
            RowSpan span{dy, columns + 1, -columns - 1};
            for (int dx = -columns; dx <= columns; ++dx) {
                const double dxFilm = dx + across;
                const bool inside = box ? std::max(std::fabs(dxFilm), std::fabs(dyFilm)) <= radius
                                        : (dxFilm * dxFilm) + (dyFilm * dyFilm) <= radius * radius;
                if (inside) {
                    span.lo = std::min(span.lo, dx);
                    span.hi = std::max(span.hi, dx);
                }
            }
            if (span.lo <= span.hi) {
                spans[static_cast<std::size_t>(parity)].push_back(span);
            }
        }
    }
    return spans;
}

namespace {

// (K-1) n r_c per channel and 1 for a texel with evidence, else zeros: its per-sample damped relative variance, pooled over discs.
using PoolTerms = std::array<double, kReplicateChannels + 1>;

// A texel's damped relative variance from all its replicates, as every checkpoint reads it.
std::array<double, kReplicateChannels> texelRelativeVariance(const PathTraceResult& result, std::uint32_t texel, double exposureGain,
                                                             double floor) {
    const int replicates = result.replicates;
    const ReplicateEstimate estimate =
        replicateEstimate(result.replicateColour.data() + (texel * replicateStride(replicates)), replicates, replicates);
    return dampedRelativeVariance(estimate, exposureGain, floor);
}

PoolTerms poolTerms(const PathTraceResult& result, std::uint32_t texel, double exposureGain, double floor) {
    const int replicates = result.replicates;
    const std::array<double, kReplicateChannels> relative = texelRelativeVariance(result, texel, exposureGain, floor);
    PoolTerms terms{};
    // No spread or a NaN carries no evidence, and an infinite variance would poison the prefix differences: all read +inf here.
    if (!std::isfinite(convergenceStatistic(relative, replicates, 1.0F))) {
        return terms;
    }
    // Var(mbar) n is the per-sample variance: exact under MC; RQMC's faster decay only overstates neighbours that stopped earlier.
    const double perSample = (static_cast<double>(replicates) - 1.0) * static_cast<double>(result.texelSamples[texel]);
    for (std::size_t c = 0; c < relative.size(); ++c) {
        terms[c] = perSample * relative[c];
    }
    terms[kReplicateChannels] = 1.0;
    return terms;
}

// Per-row inclusive prefix sums of every texel's pool terms, width + 1 entries a row, so any row run's sum is two lookups.
std::vector<PoolTerms> poolPrefix(const PathTraceResult& result, double exposureGain, double floor, ThreadPool& threadPool) {
    const int width = result.beauty.width;
    const auto stride = static_cast<std::size_t>(width) + 1;
    std::vector<PoolTerms> prefix(stride * static_cast<std::size_t>(result.beauty.height));
    threadPool.parallelFor(result.beauty.height, [&](int y) {
        PoolTerms* row = prefix.data() + (static_cast<std::size_t>(y) * stride);
        row[0] = PoolTerms{};
        for (int x = 0; x < width; ++x) {
            const PoolTerms terms = poolTerms(result, static_cast<std::uint32_t>((y * width) + x), exposureGain, floor);
            for (std::size_t k = 0; k < terms.size(); ++k) {
                row[x + 1][k] = row[x][k] + terms[k];
            }
        }
    });
    return prefix;
}

// Runs body(i) for every i < count in balanced chunks, as the trace splits its work list.
template <typename Body>
void forEachChunked(std::size_t count, ThreadPool& threadPool, const Body& body) {
    const std::vector<int> bounds = pathTraceChunkBounds(static_cast<int>(count), threadPool.threadCount());
    threadPool.parallelFor(static_cast<int>(bounds.size()) - 1, [&](int chunk) {
        const auto end = static_cast<std::size_t>(bounds[static_cast<std::size_t>(chunk) + 1]);
        for (auto i = static_cast<std::size_t>(bounds[static_cast<std::size_t>(chunk)]); i < end; ++i) {
            body(i);
        }
    });
}

// The alpha quantile of chi-squared on n (K-1) dof for every texel count n a pooled disc can hold, edge-truncated ones included.
std::vector<double> poolScreens(std::span<const std::array<std::vector<RowSpan>, 2>> discs, std::size_t frameTexels, int replicates,
                                double alpha, ThreadPool& threadPool) {
    std::size_t largest = 0;
    for (const std::array<std::vector<RowSpan>, 2>& disc : discs) {
        for (const std::vector<RowSpan>& parity : disc) {
            std::size_t texels = 0;
            for (const RowSpan& span : parity) {
                texels += static_cast<std::size_t>(span.hi - span.lo + 1);
            }
            largest = std::max(largest, texels);
        }
    }
    std::vector<double> screens(std::min(largest, frameTexels) + 1);
    threadPool.parallelFor(static_cast<int>(screens.size()) - 1, [&](int index) {
        const auto count = static_cast<std::size_t>(index) + 1;
        const double dof = static_cast<double>(count) * (static_cast<double>(replicates) - 1.0);
        screens[count] = boost::math::quantile(boost::math::chi_squared_distribution<double>(dof), alpha);
    });
    return screens;
}

// Pooled veto, an IUT over discs and channels at alpha: p' = p or 1 is a valid p-value, so BH holds under independence or PRDS.
void vetoByPooledDiscs(std::span<const std::uint32_t> active, std::span<double> statistics, std::span<const double> targets, double screen,
                       const PathTraceResult& result, double exposureGain, double floor, double alpha, ThreadPool& threadPool) {
    const int width = result.beauty.width;
    const int height = result.beauty.height;
    std::array<std::array<std::vector<RowSpan>, 2>, kPoolRadii.size()> discs;
    std::transform(kPoolRadii.begin(), kPoolRadii.end(), discs.begin(),
                   [&](int radius) { return supportSpans(result.pixelLattice, radius, /*box=*/false); });
    const std::vector<double> screens =
        poolScreens(discs, static_cast<std::size_t>(width) * static_cast<std::size_t>(height), result.replicates, alpha, threadPool);
    const std::vector<PoolTerms> prefix = poolPrefix(result, exposureGain, floor, threadPool);
    const auto stride = static_cast<std::size_t>(width) + 1;
    forEachChunked(active.size(), threadPool, [&](std::size_t i) {
        if (!(statistics[i] <= screen)) {
            return;
        }
        const auto x = static_cast<int>(active[i] % static_cast<std::uint32_t>(width));
        const auto y = static_cast<int>(active[i] / static_cast<std::uint32_t>(width));
        for (const std::array<std::vector<RowSpan>, 2>& disc : discs) {
            PoolTerms sum{};
            for (const RowSpan& span : disc[static_cast<std::size_t>(y & 1)]) {
                forEachSpanRun(span, x, y, width, height, result.wrapsHorizontally, [&](int row, int begin, int end) {
                    const PoolTerms* rowPrefix = prefix.data() + (static_cast<std::size_t>(row) * stride);
                    for (std::size_t k = 0; k < sum.size(); ++k) {
                        sum[k] += rowPrefix[end][k] - rowPrefix[begin][k];
                    }
                });
            }
            // The candidate itself has evidence, so the count is at least 1; the sums are integer-valued, so lround is exact.
            const double bound = screens[static_cast<std::size_t>(std::lround(sum[kReplicateChannels]))] * targets[i];
            if (!std::all_of(sum.begin(), sum.begin() + kReplicateChannels, [bound](double channel) { return channel <= bound; })) {
                statistics[i] = std::numeric_limits<double>::infinity();
                return;
            }
        }
    });
}

// Keeps texels above the cutoff, and those below it inside a kept texel's filter support: box for the separable square filter, else disc.
void keepUnconvergedAndCovered(std::vector<std::uint32_t>& active, std::span<const double> statistics, double cutoff,
                               const PathTraceResult& result) {
    const int width = result.beauty.width;
    const int height = result.beauty.height;
    // Live are the texels the test kept; restored ones do not extend liveness, or it would chain across every converged region.
    std::vector<char> live(static_cast<std::size_t>(width) * static_cast<std::size_t>(height), 0);
    for (std::size_t i = 0; i < active.size(); ++i) {
        live[active[i]] = statistics[i] > cutoff ? 1 : 0;
    }
    const std::array<std::vector<RowSpan>, 2> support =
        supportSpans(result.pixelLattice, result.filterRadius, /*box=*/result.pixelLattice == pathtracer::gfx::PixelLattice::Square);
    const auto covered = [&](std::uint32_t texel) {
        const auto x = static_cast<int>(texel % static_cast<std::uint32_t>(width));
        const auto y = static_cast<int>(texel / static_cast<std::uint32_t>(width));
        bool any = false;
        for (const RowSpan& span : support[static_cast<std::size_t>(y & 1)]) {
            forEachSpanRun(span, x, y, width, height, result.wrapsHorizontally, [&](int row, int begin, int end) {
                const char* run = live.data() + (static_cast<std::size_t>(row) * static_cast<std::size_t>(width));
                any = any || std::any_of(run + begin, run + end, [](char l) { return l != 0; });
            });
        }
        return any;
    };
    std::size_t kept = 0;
    for (std::size_t i = 0; i < active.size(); ++i) {
        if (statistics[i] > cutoff || covered(active[i])) {
            active[kept++] = active[i];
        }
    }
    active.resize(kept);
}

}  // namespace

// Filter importance sampling keeps own tests independent; the step-up bounds its stops' false share at 1 - confidence.
void retireConvergedTexels(std::vector<std::uint32_t>& active, const PathTraceResult& result, const PathTraceSettings& settings,
                           float exposureGain, const FoveatedThreshold& fovea, ThreadPool& threadPool) {
    const int replicates = settings.replicates;
    const double floor = std::exp2(-static_cast<double>(settings.adaptive.dynamicRange));
    const double alpha = 1.0 - static_cast<double>(settings.adaptive.confidence);
    const boost::math::chi_squared_distribution<double> chiSquared(static_cast<double>(replicates) - 1.0);
    // p_(k) <= k alpha / m <= alpha, so only statistics at or below the alpha quantile can be rejected; they rank first among all m.
    const double screen = boost::math::quantile(chiSquared, alpha);
    std::vector<double> statistics(active.size());
    // n (threshold * fovea)^2 per active texel: a pooled sum over it is chi-squared on the disc's dof at the texel's own target.
    std::vector<double> targets(active.size());
    forEachChunked(active.size(), threadPool, [&](std::size_t i) {
        const std::uint32_t texel = active[i];
        const float threshold = settings.adaptive.threshold * fovea.scale(texel);
        statistics[i] = convergenceStatistic(texelRelativeVariance(result, texel, exposureGain, floor), replicates, threshold);
        targets[i] = static_cast<double>(result.texelSamples[texel]) * static_cast<double>(threshold) * static_cast<double>(threshold);
    });
    if (std::none_of(statistics.begin(), statistics.end(), [screen](double x) { return x <= screen; })) {
        return;
    }
    vetoByPooledDiscs(active, statistics, targets, screen, result, exposureGain, floor, alpha, threadPool);
    std::vector<double> candidates;
    std::copy_if(statistics.begin(), statistics.end(), std::back_inserter(candidates), [screen](double x) { return x <= screen; });
    // The CDF is monotone, so sorting statistics sorts p-values; it is evaluated only for the screened few.
    std::sort(candidates.begin(), candidates.end());
    std::vector<double> ascendingP(candidates.size());
    std::transform(candidates.begin(), candidates.end(), ascendingP.begin(), [&](double x) { return boost::math::cdf(chiSquared, x); });
    const std::size_t rejected = stepUpRejections(ascendingP, active.size(), alpha);
    if (rejected == 0) {
        return;
    }
    // Every texel at or below the k-th smallest statistic is rejected, ties included, as the procedure defines.
    keepUnconvergedAndCovered(active, statistics, candidates[rejected - 1], result);
}

PathTraceDriver::PathTraceDriver(const EmbreeAccel& accel,
                                  const std::vector<ShadingTriangle>& shadingTriangles,
                                  const std::vector<MeshInstance>& instances,
                                  const std::vector<int>& instanceLightIndex,
                                  const EnvironmentMap& environmentMap,
                                  const std::vector<AreaLight>& lights,
                                  const VolumeSet& volumes)
    : accel_(accel),
      shadingTriangles_(shadingTriangles),
      instances_(instances),
      instanceLightIndex_(instanceLightIndex),
      environmentMap_(environmentMap),
      lights_(lights),
      volumes_(volumes),
      thread_([this](const std::stop_token& stopToken) { driverLoop(stopToken); }) {}

PathTraceDriver::~PathTraceDriver() = default;  // jthread requests stop + joins automatically

std::uint64_t PathTraceDriver::requestTrace(const Request& request) {
    std::uint64_t generation = 0;
    {
        const std::lock_guard<std::mutex> lock(requestMutex_);
        pendingRequest_.emplace(request);
        generation = generation_.fetch_add(1, std::memory_order_relaxed) + 1;
        ++wakeEpoch_;
    }
    wakeCv_.notify_all();
    return generation;
}

void PathTraceDriver::setSuspended(bool suspended) {
    {
        // Under the same lock as the epoch bump, so a driver about to idle on the old value sees the change instead of sleeping through it.
        const std::lock_guard<std::mutex> lock(requestMutex_);
        suspended_.store(suspended, std::memory_order_relaxed);
        ++wakeEpoch_;
    }
    wakeCv_.notify_all();
}

void PathTraceDriver::setProfileRate(double samplesPerSecond) {
    profiler_.setSamplesPerSecond(samplesPerSecond);
}

void PathTraceDriver::setPublishesFinalOnly(bool finalOnly) {
    publishesFinalOnly_.store(finalOnly, std::memory_order_relaxed);
}

void PathTraceDriver::idleUntilWake(const std::stop_token& stopToken, std::uint64_t seen) {
    std::unique_lock<std::mutex> lock(requestMutex_);
    wakeCv_.wait(lock, stopToken, [this, seen] { return wakeEpoch_ != seen; });
}

std::shared_ptr<const PathTraceResult> PathTraceDriver::latestResult() const {
    const std::lock_guard<std::mutex> lock(resultMutex_);
    return result_;
}

// Driver-thread-only. Hands back the first pool slot nothing else holds, reallocating only on a size change.
std::shared_ptr<PathTraceResult> PathTraceDriver::acquireFreeBuffer(int width, int height, int replicates) {
    for (std::shared_ptr<PathTraceResult>& slot : bufferPool_) {
        if (slot != nullptr && slot.use_count() > 1) {
            continue;
        }
        if (slot == nullptr || slot->beauty.width != width || slot->beauty.height != height || slot->replicates != replicates) {
            slot = std::make_shared<PathTraceResult>(makePathTraceResult(width, height, replicates));
        }
        return slot;
    }
    return nullptr;
}

pathtracer::debug::PassRecord PathTraceDriver::lastPassRecord() const {
    const std::lock_guard<std::mutex> lock(statsMutex_);
    return lastPass_;
}

std::vector<pathtracer::debug::PassRecord> PathTraceDriver::takePassRecords() {
    std::vector<pathtracer::debug::PassRecord> taken;
    const std::lock_guard<std::mutex> lock(statsMutex_);
    taken.swap(untakenPasses_);
    return taken;
}

// Driver-thread-only. passStats_ and activeTexels_ are read here so the completed and cancelled call sites share one PassRecord.
void PathTraceDriver::publishPassRecord(std::uint64_t generation, int passIndex, int width,
                                         int height, double traceMs, double accumulateMs, double retireMs,
                                         double overRangeMs, double publishMs, double passMs,
                                         bool cancelled) {
    const pathtracer::debug::PassRecord record{.generation = generation,
                                               .passIndex = passIndex,
                                               .width = width,
                                               .height = height,
                                               .traceMs = traceMs,
                                               .dispatchMs = passStats_.dispatchMs(),
                                               .trainMs = passStats_.trainMs(),
                                               .accumulateMs = accumulateMs,
                                               .retireMs = retireMs,
                                               .overRangeMs = overRangeMs,
                                               .publishMs = publishMs,
                                               .passMs = passMs,
                                               .rays = passStats_.rays(),
                                               .chunksCompleted = passStats_.chunksCompleted(),
                                               .chunksCancelled = passStats_.chunksCancelled(),
                                               .coreUse = passStats_.coreUse(),
                                               .activeTexels = activeTexels_.size(),
                                               .cancelled = cancelled,
                                               .finished = std::chrono::steady_clock::now(),
                                               .tally = passStats_.tally()};
    const std::lock_guard<std::mutex> lock(statsMutex_);
    lastPass_ = record;
    untakenPasses_.push_back(record);
}

// Driver-thread-only. Resets the pass counters, builds this pass's LightSet and traces one pass into `pass`; returns the trace time.
double PathTraceDriver::tracePass(const Request& request, int sampleBase, std::uint64_t generation, PathTraceResult& pass) {
    passStats_.reset();
    // Built fresh each pass from this request's env state, holding references not copies, so the HUD toggle needs no invalidation path.
    const LightSet lights(request.envLightEnabled ? &environmentMap_ : nullptr, request.envRotationDegrees, request.envExposure,
                          lights_);
    const auto traceStart = std::chrono::steady_clock::now();
    renderPathTraced(request.camera, accel_, shadingTriangles_, instances_,
                     instanceLightIndex_, lights, volumes_, guide_, request.width, request.height, activeTexels_,
                     request.showSky, request.settings,
                     // The generation is the scramble seed: fixed per accumulation, changing exactly when the image restarts.
                     static_cast<std::uint32_t>(generation), sampleBase, request.samplesPerPixel,
                     generation_, generation,
                     threadPool_, passStats_, pass);
    return millisecondsSince(traceStart);
}

// Driver-thread-only. Folds a completed pass into the running mean, then reduces and publishes it unless only a finished one is shown.
void PathTraceDriver::finishPass(const std::shared_ptr<PathTraceResult>& pass, std::shared_ptr<PathTraceResult>& currentMean,
                                 const Request& request, int passIndex, std::uint64_t generation, double traceMs,
                                 std::chrono::steady_clock::time_point passStart) {
    const PathTraceSettings& settings = request.settings;
    // passIndex == 1 leaves the pass as rendered: the running mean of one sample is that sample, and no previous mean exists.
    const auto accumulateStart = std::chrono::steady_clock::now();
    if (passIndex > 1) {
        accumulateMean(*pass, *currentMean, passIndex, activeTexels_, settings.pixelCost, threadPool_);
    } else {
        // Replicate 0's first pass is its mean; the rest start at exactly zero, not at whatever the reused slot held, and are not read yet.
        std::fill(pass->replicateColour.begin(), pass->replicateColour.end(), 0.0F);
        foldReplicateColour(pass->replicateColour.data(), pass->beauty.texels.data(),
                               static_cast<std::size_t>(pass->beauty.channels), pass->replicateColour.data(),
                               pass->beauty.texels.size() / static_cast<std::size_t>(pass->beauty.channels), pass->replicates,
                               /*replicate=*/0, /*invCount=*/1.0F);
        std::fill(pass->texelSamples.begin(), pass->texelSamples.end(), 1);
    }
    const double accumulateMs = millisecondsSince(accumulateStart);
    const auto retireStart = std::chrono::steady_clock::now();
    if (adaptiveCheckpoint(passIndex, settings)) {
        const FoveatedThreshold fovea(request.camera, pass->beauty.width, pass->beauty.height, settings.adaptive.marSlope);
        retireConvergedTexels(activeTexels_, *pass, settings, request.camera.exposureGain(), fovea, threadPool_);
    }
    pass->activeTexels = activeTexels_.size();
    const double retireMs = millisecondsSince(retireStart);
    pass->generation = generation;
    pass->samples = passIndex;
    currentMean = pass;

    double overRangeMs = 0.0;
    double publishMs = 0.0;
    // Held back, result_ keeps the last finished image on screen; a reader a frame behind it costs at most one buffer retry.
    if (!publishesFinalOnly_.load(std::memory_order_relaxed) ||
        accumulationComplete(passIndex, activeTexels_.size(), request.samplesPerPixel)) {
        // After the mean, before the publish: the statistics must describe the image about to go on screen.
        const auto overRangeStart = std::chrono::steady_clock::now();
        reduceOverRange(*pass, overRangeHistograms_, overRangePeaks_, threadPool_);
        overRangeMs = millisecondsSince(overRangeStart);

        const auto publishStart = std::chrono::steady_clock::now();
        {
            const std::lock_guard<std::mutex> lock(resultMutex_);
            result_ = currentMean;
        }
        publishMs = millisecondsSince(publishStart);
    }

    publishPassRecord(generation, passIndex, pass->beauty.width, pass->beauty.height, traceMs,
                      accumulateMs, retireMs, overRangeMs, publishMs, millisecondsSince(passStart),
                      /*cancelled=*/false);
}

// Runs until destruction on jthread's stop token, picking up the latest request whenever its generation changes.
void PathTraceDriver::driverLoop(const std::stop_token& stopToken) {
    // The pool slot holding the last published mean of the active generation: read as the previous mean, never written again.
    std::shared_ptr<PathTraceResult> currentMean;
    std::optional<Request> activeRequest;
    std::uint64_t activeGeneration = 0;  // 0 == no request handled yet; requestTrace's first bump makes generation_ 1
    int accumulated = 0;  // passes in currentMean; driver-thread-only, readers see it only as the published result's samples

    while (!stopToken.stop_requested()) {
        // Read before any idle decision below: whatever makes those decisions stale also bumps this, so no wake can be missed.
        std::uint64_t wakeSeen = 0;
        {
            const std::lock_guard<std::mutex> lock(requestMutex_);
            wakeSeen = wakeEpoch_;
        }
        const std::uint64_t requestedGeneration = generation_.load(std::memory_order_relaxed);
        if (requestedGeneration == 0 || suspended_.load(std::memory_order_relaxed)) {
            idleUntilWake(stopToken, wakeSeen);
            continue;
        }

        if (requestedGeneration != activeGeneration) {
            {
                const std::lock_guard<std::mutex> lock(requestMutex_);
                // Guaranteed engaged: requestedGeneration != 0 implies a requestTrace() call has completed.
                activeRequest = pendingRequest_;
            }
            activeGeneration = requestedGeneration;
            accumulated = 0;
            activeTexels_ = allTexels(activeRequest->width, activeRequest->height);  // NOLINT(bugprone-unchecked-optional-access)
            guide_.reset();
        }

        // Engaged: requestedGeneration goes non-zero only inside requestTrace(), under one lock.
        const Request& request = *activeRequest;  // NOLINT(bugprone-unchecked-optional-access)
        // A zero-size view, capped or every texel stopped: nothing changes until a new request or a suspend, both bumping the epoch.
        if (request.width <= 0 || request.height <= 0 || accumulationComplete(accumulated, activeTexels_.size(), request.samplesPerPixel)) {
            idleUntilWake(stopToken, wakeSeen);
            continue;
        }

        const std::shared_ptr<PathTraceResult> pass = acquireFreeBuffer(request.width, request.height, request.settings.replicates);
        if (pass == nullptr) {
            std::this_thread::sleep_for(kBufferRetryInterval);
            continue;  // every buffer still referenced by the render thread -- retry rather than allocate
        }

        // One sample per pass: this pass draws sample `accumulated` of the sequence and weighs 1/passIndex.
        const int passIndex = accumulated + 1;
        const auto passStart = std::chrono::steady_clock::now();
        const double traceMs = tracePass(request, accumulated, activeGeneration, *pass);

        if (generation_.load(std::memory_order_relaxed) != activeGeneration) {
            // Published before the discard, not skipped: a camera drag cancels passes continuously, and their rays were still paid for.
            publishPassRecord(activeGeneration, passIndex, pass->beauty.width, pass->beauty.height,
                               traceMs, 0.0, 0.0, 0.0, 0.0, millisecondsSince(passStart),
                               /*cancelled=*/true);
            continue;  // superseded mid-pass -- discard, next iteration picks up the new request
        }
        finishPass(pass, currentMean, request, passIndex, activeGeneration, traceMs, passStart);
        accumulated = passIndex;
    }
}

}  // namespace pathtracer::scene
