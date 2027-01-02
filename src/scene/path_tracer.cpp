#include "pathtracer/scene/path_tracer.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <numbers>
#include <numeric>
#include <optional>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

#include "pathtracer/debug/aov_routing.h"
#include "pathtracer/debug/profiler.h"
#include "pathtracer/scene/bsdf.h"
#include "pathtracer/scene/gbuffer_shading.h"
#include "pathtracer/scene/sampler.h"
#include "pathtracer/scene/shading_scene.h"
#include "guide_field.h"
#include "manifold.h"
#include "medium.h"
#include "path_graph.h"
#include "shading_math.h"
#include "transport.h"

namespace pathtracer::scene {

namespace {

using pathtracer::debug::profiled;
using pathtracer::debug::ProfileScope;
using pathtracer::debug::ProfileTag;
using pathtracer::debug::Zone;

// Offsets the AO sampler's seed from the path sampler's so the two streams are independent. 2^32/phi, Knuth's decorrelating constant.
constexpr std::uint32_t kAoSeedOffset = 0x9E3779B9U;
// The same for the Fresnel AOV's stream: frac(sqrt 2)*2^32, kAoSeedOffset's sibling. Distinct and non-zero is the whole requirement.
constexpr std::uint32_t kFresnelSeedOffset = 0x6A09E667U;
// And for volume tracking, whose draw count varies per path: frac(sqrt 3)*2^32, so no BSDF dimension shifts with it.
constexpr std::uint32_t kVolumeSeedOffset = 0xBB67AE85U;
// And for the microsurface walk, whose length varies per vertex: frac(sqrt 11)*2^32, the next odd one of the series.
constexpr std::uint32_t kWalkSeedOffset = 0x510E527FU;
// And for the path's hero wavelength, so spectral sampling shifts no dimension: frac(sqrt 5)*2^32, the series' unused member.
constexpr std::uint32_t kWavelengthSeedOffset = 0x3C6EF372U;
// And for the guide's lookups and draws, which only guided vertices take: frac(sqrt 7)*2^32, the series' last unused member below 11.
constexpr std::uint32_t kGuideSeedOffset = 0xA54FF53AU;
// And for manifold NEE, whose firing draws and trial counts vary per vertex: frac(sqrt 13)*2^32, the series' next unused member.
constexpr std::uint32_t kManifoldSeedOffset = 0x9B05688CU;

// The window's cosine-series coefficients: w(t) = a0 - a1 cos(2 pi t) + a2 cos(4 pi t) - a3 cos(6 pi t) over t in [0, 1].
constexpr double kBlackmanHarrisA0 = 0.35875;
constexpr double kBlackmanHarrisA1 = 0.48829;
constexpr double kBlackmanHarrisA2 = 0.14128;
constexpr double kBlackmanHarrisA3 = 0.01168;
// Knots of the half-filter CDF over |x| in [0, kFilterRadius]: exact at each knot, linear between, so 63 bins of 0.024 px each.
constexpr int kFilterCdfKnots = 64;

// CDF of |x| / kFilterRadius from the window's closed-form integral: the window spans t in [0, 1] centred at 0.5, so |x| = 0 maps there.
std::array<float, kFilterCdfKnots> buildFilterCdf() noexcept {
    constexpr double kTwoPi = 2.0 * std::numbers::pi;
    const auto integral = [](double t) {
        return (kBlackmanHarrisA0 * t) - (kBlackmanHarrisA1 * std::sin(kTwoPi * t) / kTwoPi) +
               (kBlackmanHarrisA2 * std::sin(2.0 * kTwoPi * t) / (2.0 * kTwoPi)) -
               (kBlackmanHarrisA3 * std::sin(3.0 * kTwoPi * t) / (3.0 * kTwoPi));
    };
    // Differenced against the same centre and normalised by the same span, so the end knots are exactly 0 and 1.
    const double centre = integral(0.5);
    const double half = integral(1.0) - centre;
    std::array<float, kFilterCdfKnots> cdf{};
    for (int i = 0; i < kFilterCdfKnots; ++i) {
        const double t = 0.5 + (0.5 * static_cast<double>(i) / static_cast<double>(kFilterCdfKnots - 1));
        cdf[static_cast<std::size_t>(i)] = static_cast<float>((integral(t) - centre) / half);
    }
    return cdf;
}

// CDF of r / kFilterRadius for the radially symmetric window on the disc, int_0^u f(s) s ds: the area element weights f by s.
std::array<float, kFilterCdfKnots> buildRadialFilterCdf() noexcept {
    // f(u) = w(1/2 + u/2) = a0 + sum a_k cos(k pi u), each odd term's sign flipped by the half-period shift.
    const std::array<double, 3> coefficients{kBlackmanHarrisA1, kBlackmanHarrisA2, kBlackmanHarrisA3};
    // int_0^u s cos(w s) ds = u sin(w u) / w + (cos(w u) - 1) / w^2, by parts.
    const auto integral = [&coefficients](double u) {
        double sum = 0.5 * kBlackmanHarrisA0 * u * u;
        for (std::size_t k = 0; k < coefficients.size(); ++k) {
            const double w = static_cast<double>(k + 1) * std::numbers::pi;
            sum += coefficients[k] * ((u * std::sin(w * u) / w) + ((std::cos(w * u) - 1.0) / (w * w)));
        }
        return sum;
    };
    // Normalised by the same closed form, so the end knots are exactly 0 and 1.
    const double total = integral(1.0);
    std::array<float, kFilterCdfKnots> cdf{};
    for (int i = 0; i < kFilterCdfKnots; ++i) {
        const double u = static_cast<double>(i) / static_cast<double>(kFilterCdfKnots - 1);
        cdf[static_cast<std::size_t>(i)] = static_cast<float>(integral(u) / total);
    }
    return cdf;
}

const std::array<float, kFilterCdfKnots> kFilterCdf = buildFilterCdf();
const std::array<float, kFilterCdfKnots> kRadialFilterCdf = buildRadialFilterCdf();

// Film offset from the pixel centre, filter-distributed: the half-CDF inverted at |2u-1|, signed by 2u-1, is monotone so u's strata hold.
float sampleFilterOffset(float u) {
    const float signedU = (2.0F * u) - 1.0F;
    const CdfSample bin = invertCdf(kFilterCdf.data(), kFilterCdfKnots - 1, std::abs(signedU));
    const float radiusFraction = (static_cast<float>(bin.index) + bin.fraction) / static_cast<float>(kFilterCdfKnots - 1);
    return std::copysign(kFilterRadius * radiusFraction, signedU);
}

// Shirley-Chiu's concentric map (1997) as a signed radius and an angle: u's strata hold and rho^2 is uniform on [0, 1].
struct ConcentricPolar {
    float rho;
    float phi;
};

// Nullopt at the map's centre, where its angle is undefined and every radial sample is the axis itself.
std::optional<ConcentricPolar> concentricPolar(glm::vec2 u) {
    const glm::vec2 s = (2.0F * u) - 1.0F;
    if (s.x == 0.0F && s.y == 0.0F) {
        return std::nullopt;
    }
    const bool xMajor = std::abs(s.x) > std::abs(s.y);
    const float rho = xMajor ? s.x : s.y;
    const float phi = xMajor ? 0.25F * std::numbers::pi_v<float> * (s.y / s.x)
                             : (0.5F * std::numbers::pi_v<float>) - (0.25F * std::numbers::pi_v<float> * (s.x / s.y));
    return ConcentricPolar{rho, phi};
}

// Radial offset: the concentric map's uniform rho^2 inverts the radial CDF.
glm::vec2 sampleRadialFilterOffset(glm::vec2 u) {
    const std::optional<ConcentricPolar> polar = concentricPolar(u);
    if (!polar) {
        return glm::vec2(0.0F);
    }
    const CdfSample bin = invertCdf(kRadialFilterCdf.data(), kFilterCdfKnots - 1, polar->rho * polar->rho);
    const float radius = kFilterRadius * (static_cast<float>(bin.index) + bin.fraction) / static_cast<float>(kFilterCdfKnots - 1);
    return std::copysign(radius, polar->rho) * glm::vec2(std::cos(polar->phi), std::sin(polar->phi));
}

// The square lattice's separable filter keeps its per-axis strata; the hexagonal lattice's six equidistant neighbours need it radial.
glm::vec2 sampleFilmOffset(pathtracer::gfx::PixelLattice lattice, glm::vec2 u) {
    if (lattice == pathtracer::gfx::PixelLattice::Hexagonal) {
        return sampleRadialFilterOffset(u);
    }
    return {sampleFilterOffset(u.x), sampleFilterOffset(u.y)};
}

}  // namespace

AcceptanceSample sampleAcceptance(const glm::vec3& axis, float kappa, glm::vec2 u) {
    // 1 - e^-2k, the lobe's mass over the sphere, without cancellation at small kappa; peak is the density on the axis.
    const float mass = -std::expm1(-2.0F * kappa);
    const float peak = kappa / (2.0F * std::numbers::pi_v<float> * mass);
    const std::optional<ConcentricPolar> polar = concentricPolar(u);
    if (!polar) {
        return {axis, peak};
    }
    // CDF (1 - e^-kv) / mass of v = 1 - cos(theta) set to rho^2; capped at the antipode v = 2, where rounding of log1p(-1) overshoots.
    const float v = std::min(2.0F, -std::log1p(-(polar->rho * polar->rho) * mass) / kappa);
    const float sinTheta = std::copysign(std::sqrt(v * (2.0F - v)), polar->rho);
    const glm::vec3 local(sinTheta * std::cos(polar->phi), sinTheta * std::sin(polar->phi), 1.0F - v);
    return {glm::transpose(toFrameAbout(axis)) * local, peak * std::exp(-kappa * v)};
}

float acceptanceSolidAngle(float kappa) {
    return 2.0F * std::numbers::pi_v<float> * -std::expm1(-2.0F * kappa) / kappa;
}

float lobeSpread(float spread, float share) {
    // Variances add under the lobe's convolution (Belcour et al. 2013); no density, an infinite share, spans the sphere.
    return std::sqrt(std::min(4.0F * std::numbers::pi_v<float>, (spread * spread) + share));
}

float scatteredSpread(float spread, float width, const glm::vec3& d, const glm::vec3& wi, const glm::vec3& n, float h, float eta,
                      float share) {
    const float cosI = -glm::dot(d, n);
    const float wiDotN = glm::dot(wi, n);
    const float cosO = std::abs(wiDotN);
    const float sphere = std::sqrt(4.0F * std::numbers::pi_v<float>);
    // Grazing in or out, etendue and the curvature term diverge: the limit is the whole sphere.
    if (!(cosI * cosO > 0.0F)) {
        return sphere;
    }
    // Igehy 1999: wi = eta d + mu n, so a normal turned by h width turns wi by mu h width; mu = 2 cos on reflection.
    const float mu = (eta * cosI) + wiDotN;
    // Etendue n^2 cos dOmega is invariant; in- and out-of-plane terms differ by cosI/cosO, the isotropic cone takes their geometric mean.
    const float transferred = (eta * std::sqrt(cosI / cosO) * spread) + (mu * h * width / std::sqrt(cosI * cosO));
    return share > 0.0F ? lobeSpread(transferred, share) : std::clamp(transferred, -sphere, sphere);
}

// Factoring, x = 2 (Hummel, Schonberg and Flynn 1992): batches of P chunks of ceil(R / 2P), so each batch hands out half of what remains.
std::vector<int> pathTraceChunkBounds(int texels, unsigned int threadCount) {
    const int threads = static_cast<int>(threadCount);
    std::vector<int> bounds{0};
    while (bounds.back() < texels) {
        const int chunk = (texels - bounds.back() + (2 * threads) - 1) / (2 * threads);
        for (int i = 0; i < threads && bounds.back() < texels; ++i) {
            bounds.push_back(std::min(bounds.back() + chunk, texels));
        }
    }
    return bounds;
}

std::vector<std::uint32_t> allTexels(int width, int height) {
    std::vector<std::uint32_t> texels(static_cast<std::size_t>(width) * static_cast<std::size_t>(height));
    std::iota(texels.begin(), texels.end(), 0U);
    return texels;
}

namespace {

// Two offsets of length |spread| across unit dir, a direction footprint whose solid angle is spread^2.
glm::mat2x3 spreadAcross(const glm::vec3& dir, float spread) {
    const glm::mat3 across = glm::transpose(toFrameAbout(dir));
    return {across[0] * std::abs(spread), across[1] * std::abs(spread)};
}

// The index ratio etaI/etaT a crossing bends by, from wo's side: the base dielectric's, 1 through a thin wall.
float bendRatio(const NormalMappedBsdf& bsdf) {
    const BsdfClosure& base = bsdf.viaWall && !(bsdf.lambdaP > 0.0F) ? *bsdf.viaWall : bsdf.facet;
    return base.thinWalled ? 1.0F : base.dielectric.etaI / base.dielectric.etaT;
}

struct TraceResult {
    Rgb radiance{0.0F};
    int terminationBounce = 0;  // bounce index the path stopped at (== maxBounces + 1 if depth-capped)
    int walkLength = 0;  // scatterings inside subsurface interiors, over the whole path
    float shadowLost = 0.0F;        // bounce-0 direct luminance the occluders remove, light-sampled without MIS; 0 with no shadow ray
    float shadowUnoccluded = 0.0F;  // the same estimate with visibility 1: Shadow is the ratio of their means
    float ao = 0.0F;  // 1.0 = unoccluded, 0.0 = occluded within aoMaxDistance; 0 with no ray at all
    // One VNDF draw's Fresnel at the primary hit; 0 where there is no BSDF vertex at bounce 0 (a miss, or an emitter hit).
    Rgb fresnel{0.0F};
    float alpha = 0.0F;  // PathTraceResult::alpha's per-sample estimate; 0 with no ray at all

    // Transport-component breakdown -- see PathTraceResult's doc comment for the bucketing rule.
    Rgb directDiffuse{0.0F};
    Rgb indirectDiffuse{0.0F};
    Rgb directSpecular{0.0F};
    Rgb indirectSpecular{0.0F};
    Rgb refraction{0.0F};
    Rgb directVolume{0.0F};
    Rgb indirectVolume{0.0F};
    Rgb directSubsurface{0.0F};
    Rgb indirectSubsurface{0.0F};

    // OIDN's auxiliary features at the path's first rough vertex: its one-sample directional albedo and its shading normal.
    Rgb denoiseAlbedo{0.0F};
    glm::vec3 denoiseNormal{0.0F};
};

// Each TraceResult member beside the PathTraceResult image its pixel mean writes: one table sums the samples and writes the means.
constexpr std::tuple kTraceLanes{
    std::pair{&TraceResult::radiance, &PathTraceResult::beauty},
    std::pair{&TraceResult::terminationBounce, &PathTraceResult::bounceHeatmap},
    std::pair{&TraceResult::walkLength, &PathTraceResult::walkLength},
    std::pair{&TraceResult::shadowLost, &PathTraceResult::shadowLost},
    std::pair{&TraceResult::shadowUnoccluded, &PathTraceResult::shadowUnoccluded},
    std::pair{&TraceResult::ao, &PathTraceResult::ao},
    std::pair{&TraceResult::fresnel, &PathTraceResult::fresnel},
    std::pair{&TraceResult::alpha, &PathTraceResult::alpha},
    std::pair{&TraceResult::directDiffuse, &PathTraceResult::directDiffuse},
    std::pair{&TraceResult::indirectDiffuse, &PathTraceResult::indirectDiffuse},
    std::pair{&TraceResult::directSpecular, &PathTraceResult::directSpecular},
    std::pair{&TraceResult::indirectSpecular, &PathTraceResult::indirectSpecular},
    std::pair{&TraceResult::refraction, &PathTraceResult::refraction},
    std::pair{&TraceResult::directVolume, &PathTraceResult::directVolume},
    std::pair{&TraceResult::indirectVolume, &PathTraceResult::indirectVolume},
    std::pair{&TraceResult::directSubsurface, &PathTraceResult::directSubsurface},
    std::pair{&TraceResult::indirectSubsurface, &PathTraceResult::indirectSubsurface},
    std::pair{&TraceResult::denoiseAlbedo, &PathTraceResult::denoiseAlbedo},
    std::pair{&TraceResult::denoiseNormal, &PathTraceResult::denoiseNormal},
};

// A lane's mean over n samples: divided, not scaled by fl(1/n), so all-0 or all-1 samples read exactly.
void writeMean(pathtracer::gfx::HdrImage& image, int x, int y, const Rgb& sum, float n) { writeTexel(image, x, y, (sum / n).vec3()); }
void writeMean(pathtracer::gfx::HdrImage& image, int x, int y, const glm::vec3& sum, float n) { writeTexel(image, x, y, sum / n); }
void writeMean(pathtracer::gfx::HdrImage& image, int x, int y, float sum, float n) { writeTexel(image, x, y, sum / n); }
void writeMean(pathtracer::gfx::HdrImage& image, int x, int y, int sum, float n) { writeTexel(image, x, y, static_cast<float>(sum) / n); }

// Routes a contribution into bucket's direct or indirect lane; unset is background radiance, deliberately unbucketed.
void addToBucket(TraceResult& result, std::optional<PathBucket> bucket, const Rgb& contribution, bool isDirect) {
    if (!bucket.has_value()) {
        return;
    }
    switch (*bucket) {
        case PathBucket::Refraction:
            result.refraction += contribution;
            break;
        case PathBucket::Diffuse:
            (isDirect ? result.directDiffuse : result.indirectDiffuse) += contribution;
            break;
        case PathBucket::SpecularReflection:
            (isDirect ? result.directSpecular : result.indirectSpecular) += contribution;
            break;
        case PathBucket::Volume:
            (isDirect ? result.directVolume : result.indirectVolume) += contribution;
            break;
        case PathBucket::Subsurface:
            (isDirect ? result.directSubsurface : result.indirectSubsurface) += contribution;
            break;
    }
}

pgl_vec3f toPgl(const glm::vec3& v) { return {v.x, v.y, v.z}; }
pgl_point2f toPgl(glm::vec2 u) { return {u.x, u.y}; }
glm::vec3 fromPgl(const pgl_vec3f& v) { return {v.x, v.y, v.z}; }

// A chunk's guide: the field's distributions, initialised afresh at each guided vertex, and the training records its paths append.
struct ChunkGuide {
    ChunkGuide(const openpgl::cpp::Field& field, float probability, bool training, GuideRecords& records)
        : field(field), surface(&field), volume(&field), probability(probability), training(training), records(records) {}
    const openpgl::cpp::Field& field;
    openpgl::cpp::SurfaceSamplingDistribution surface;
    openpgl::cpp::VolumeSamplingDistribution volume;
    float probability;  // the learned light's weight: RIS's target share, one-sample MIS's draw odds
    bool training;      // this pass's paths are recorded for the field; past the budget's first half it is frozen
    GuideRecords& records;
    openpgl::cpp::PathSegmentStorage segments;  // one path's at a time, Open PGL's own rule turning them into training samples
    std::size_t capacity = 0;                   // segments reserved: its arrays are fixed until reserved again
};

// Open PGL's segment weights are non-negative RGB; one lane's scene RGB can dip below 0 off the spectral locus, read as none.
pgl_vec3f toPgl(const Rgb& c) {
    const glm::vec3 v = glm::max(c.vec3(), glm::vec3(0.0F));
    return {v.x, v.y, v.z};
}

// a / b per lane, 0 where b is: a lane the path no longer carries, as after a hero-lane commit.
SampledSpectrum laneRatio(const SampledSpectrum& a, const SampledSpectrum& b) {
    return select(positive(b), a / b, SampledSpectrum(0.0F));
}

// A light hit's MIS weight against NEE from its parent: per walk order where the guide drew the continuation, else its one density.
SampledSpectrum hitWeight(const PathGraph& graph, const PathVertex& parent, float lightPdf) {
    if (parent.guidedEnd == parent.guidedBegin) {
        return SampledSpectrum(parent.delta ? 1.0F : powerHeuristic(parent.pdf, lightPdf));
    }
    const std::span<const WalkOrder> orders{graph.orders.data() + parent.guidedBegin, parent.guidedEnd - parent.guidedBegin};
    const BsdfEval weighed = weighGuidedOrders(orders, parent.mix, lightPdf);
    const BsdfEval drawn = weighGuidedOrders(orders, parent.mix, 0.0F);
    return parent.crosses ? laneRatio(weighed.transmission, drawn.transmission)
                          : laneRatio(weighed.diffuse + weighed.specular, drawn.diffuse + drawn.specular);
}

// Open PGL's own PathSegmentStorage rule: a segment per vertex, contributions over the throughput of the one before.
void recordGuideSamples(const PathGraph& graph, const SampledWavelengths& lambda, ChunkGuide& guide) {
    const std::size_t last = graph.vertices.size() - 1;
    // A traced last continuation ends at a light or a surface, or at Open PGL's far distance for a miss: one more segment to reach.
    const bool traced = !isBlack(graph.vertices[last].throughput);
    const std::size_t count = last + (traced ? 1 : 0);
    if (count + 1 > guide.capacity) {
        guide.capacity = 2 * (count + 1);  // one spare: the arrays admit a write at their own size
        guide.segments.Reserve(guide.capacity);
    }
    guide.segments.Clear();
    for (std::size_t k = 1; k <= count; ++k) {
        const SampledSpectrum& before = graph.vertices[k - 1].throughput;
        openpgl::cpp::PathSegment segment;
        segment.directContribution = toPgl(toScene(laneRatio(graph.direct[k], before), lambda));
        segment.scatteredContribution = toPgl(toScene(laneRatio(graph.scattered[k], before), lambda));
        if (k <= last) {
            const PathVertex& vertex = graph.vertices[k];
            segment.position = toPgl(vertex.receiver.position);
            segment.directionIn = toPgl(vertex.wi);
            segment.directionOut = toPgl(vertex.wo);
            segment.normal = toPgl(vertex.normal);
            segment.volumeScatter = vertex.inVolume;
            segment.pdfDirectionIn = vertex.drawPdf;
            segment.isDelta = vertex.delta;
            segment.roughness = vertex.roughness;
            segment.eta = vertex.eta;
            // Media and roulette are folded in: Open PGL multiplies them alike, so the product along the path is the same.
            segment.scatteringWeight = toPgl(reflectanceToScene(laneRatio(vertex.throughput, before), lambda));
        } else {
            const PathVertex& from = graph.vertices[last];
            segment.position = toPgl(graph.end.value_or(from.receiver.position + (guide.segments.GetMaxDistance() * from.wi)));
            segment.directionOut = toPgl(-from.wi);
        }
        guide.segments.AddSegment(segment);
    }
    // guideDirectLight: hits arrive MIS-weighted (miWeight 1), so each vertex also learns the direct light NEE misses (Ruppert 2020).
    static_cast<void>(guide.segments.PrepareSamples(false, true));
    std::size_t samples = 0;
    const openpgl::cpp::SampleData* drawn = guide.segments.GetSamples(samples);
    guide.records.samples.insert(guide.records.samples.end(), drawn, drawn + samples);
    std::size_t zeros = 0;
    const openpgl::cpp::ZeroValueSampleData* empty = guide.segments.GetZeroValueSamples(zeros);
    guide.records.zeros.insert(guide.records.zeros.end(), empty, empty + zeros);
}

// A node's MIS-weighted lanes; split holds them per lobe group where a surface evaluation carries the light.
struct WeighedNode {
    SampledSpectrum contribution{0.0F};
    BsdfEval split{};
};

WeighedNode weighNode(const PathGraph& graph, const LightNode& node) {
    WeighedNode result;
    SampledSpectrum& contribution = result.contribution;
    BsdfEval& weighted = result.split;
    switch (node.technique) {
        case LightTechnique::BsdfHit:
            // Power heuristic (Veach 1997): full weight after the camera or a delta draw; a covered chain against the walk's density.
            contribution = node.covered ? node.radiance * (node.lightPdf > 0.0F ? powerHeuristic(node.bsdfPdf, node.lightPdf) : 1.0F)
                                        : node.radiance * hitWeight(graph, graph.vertices[static_cast<std::size_t>(node.parent)], node.lightPdf);
            break;
        case LightTechnique::SurfaceNee: {
            const std::span<const WalkOrder> orders{graph.orders.data() + node.ordersBegin, node.ordersEnd - node.ordersBegin};
            weighted = weighOrders(orders, node.lightPdf, node.mix);
            contribution = (node.farSide ? weighted.transmission : weighted.diffuse + weighted.specular) * node.radiance;
            break;
        }
        case LightTechnique::VolumeNee:
            contribution = node.radiance * (node.phase * powerHeuristic(node.lightPdf, node.mix.density(node.phase)) / node.lightPdf);
            break;
        case LightTechnique::Manifold: {
            // Hanika et al. 2015's MIS with the continuation: a fold's density vanishes, so the drawn chain carries it there.
            const float weight = powerHeuristic(node.lightPdf, node.bsdfPdf);
            if (node.ordersBegin == node.ordersEnd) {
                contribution = node.radiance * weight;
            } else {
                weighted = graph.orders[node.ordersBegin].exits;
                weighted.diffuse *= weight;
                weighted.specular *= weight;
                weighted.transmission *= weight;
                contribution = (node.farSide ? weighted.transmission : weighted.diffuse + weighted.specular) * node.radiance;
            }
            break;
        }
    }
    return result;
}

// Adds a node's light to its transport-component lane.
void routeNode(const LightNode& node, const BsdfEval& weighted, const Rgb& rgb, const SampledWavelengths& lambda, TraceResult& result) {
    switch (node.route) {
        case Route::Bucket:
            addToBucket(result, node.bucket, rgb, node.direct);
            break;
        case Route::DirectVolume:
            result.directVolume += rgb;
            break;
        case Route::DirectRefraction:
            result.refraction += rgb;
            break;
        case Route::DirectLobes:
            // Bounce 0 splits NEE by the lobe that carried it, not the continuation's lobe.
            result.directDiffuse += toScene(weighted.diffuse * node.radiance, lambda);
            result.directSpecular += toScene(weighted.specular * node.radiance, lambda);
            break;
        case Route::IndirectLobes:
            // A chain's light at bounce 0 is indirect, split by the lobe that carried it as a drawn continuation would be.
            result.indirectDiffuse += toScene(weighted.diffuse * node.radiance, lambda);
            result.indirectSpecular += toScene(weighted.specular * node.radiance, lambda);
            break;
    }
}

// The path's MIS after construction, each node weighed and routed in order; a training pass's guide gets the path's segments.
void evaluatePathGraph(PathGraph& graph, const SampledWavelengths& lambda, ChunkGuide* guide, TraceResult& result, ProfileTag* tag) {
    if (guide != nullptr) {
        graph.direct.assign(graph.vertices.size() + 1, SampledSpectrum(0.0F));
        graph.scattered.assign(graph.vertices.size() + 1, SampledSpectrum(0.0F));
    }
    for (const LightNode& node : graph.lights) {
        const WeighedNode weighed = weighNode(graph, node);
        // A hit arrives at the segment after its parent, MIS-weighted already (Open PGL's miWeight 1); NEE leaves from its own vertex.
        if (guide != nullptr) {
            const auto parent = static_cast<std::size_t>(node.parent);
            const bool hit = node.technique == LightTechnique::BsdfHit;
            (hit ? graph.direct[parent + 1] : graph.scattered[parent]) += weighed.contribution;
        }
        const Rgb rgb = toScene(weighed.contribution, lambda);
        result.radiance += rgb;
        routeNode(node, weighed.split, rgb, lambda, result);
    }
    if (guide != nullptr) {
        const ProfileScope scope(tag, Zone::PathGuiding);
        recordGuideSamples(graph, lambda, *guide);
    }
}

// Obscurance through cutouts, Sum T_i alpha_i rho(t_i) + T_end; closest-hit, as rho needs the distance (under 1.3% of frame time).
float obscuranceAlong(Ray ray, const PassThroughScene& scene, float maxDistance) {
    // rho(x) = 1 - (1-x)^2 is the lowest-degree polynomial with rho(0)=0, rho(1)=1 and rho'(1)=0, so nothing steps at D.
    const auto rho = [&](float t) {
        const float k = 1.0F - (t / maxDistance);
        return 1.0F - (k * k);
    };
    float ao = 0.0F;
    float transmittance = 1.0F;
    while (const std::optional<Hit> hit = scene.accel.intersect(ray)) {
        // A disk or sphere is a light's own surface, as opaque as any emitter.
        float opacity = 1.0F;
        if (hit->shape < 0) {
            const auto instance = static_cast<std::size_t>(scene.triangles.instanceOf(hit->triangle()));
            if (scene.mayPassThrough[instance]) {
                opacity = opacityAt(scene.instances[instance].material, interpolateShading(scene.triangles.at(hit->triangle()), hit->u, hit->v).uv, {});
            }
        }
        ao += transmittance * opacity * rho(hit->t);
        transmittance *= 1.0F - opacity;
        if (transmittance == 0.0F) {
            return ao;
        }
        ray.tMin = std::nextafter(hit->t, std::numeric_limits<float>::infinity());
    }
    return ao + transmittance;
}

// What every path of a pass reads and none writes.
struct PassContext {
    const PassThroughScene& scene;
    const std::vector<int>& instanceLightIndex;
    const LightSet& lights;
    const CasterSet& casters;
    const PathTraceSettings& settings;
    bool showSky;
    float invSamples;  // 1/N: a ray cone carries one sample's footprint on over the N of a pixel's estimate
};

// A light drawn at a vertex, weighed before any shadow ray is traced toward it.
struct LightCandidate {
    LightSample light;
    float weight;         // lane mean of its unshadowed contribution, MIS weight included: RIS's target over its density, > 0
    ContinuationMix mix;  // the continuation its MIS weight was taken against
    bool farSide = false;  // the light is across the surface, so only transmission carries it
};

// The candidate resampling kept: scale times its own estimate is the pick's.
struct ResampledLight {
    const LightCandidate& candidate;
    float scale;
};

// One worker's buffers, reused by every path of its chunk so that none allocates once warm.
struct ChunkScratch {
    std::vector<MediumEntry> mediumStack;  // the interiors the path is inside, innermost last
    PathGraph graph;
    std::vector<LightCandidate> candidates;  // the current vertex's
    ManifoldScratch manifold;
    std::optional<ChunkGuide> guide;
    pathtracer::debug::RayCounts rays;
};

// A sample's streams, one per estimator whose draw count varies, so that none shifts another's dimensions.
struct SampleStreams {
    Sampler path;
    Sampler volume;
    Sampler walk;
    Sampler guide;
    Sampler manifold;
    glm::vec2 ao;
    glm::vec2 fresnel;
    SampledWavelengths lambda;
};

struct PrimarySample {
    Ray ray;
    glm::mat2x3 dirFootprint;  // the ray's direction offsets across its stratum, filtering bounce 0
    float pixelSolidAngle;     // a lobe denser than its inverse stays open in the feature chain; read only with denoiser features
};

// What ended a ray segment: a scattering in a VDB medium or in the interior it ran through, else its hit or a miss.
enum class SegmentEnd { Surface, Volume, Walk };

struct Segment {
    std::optional<Hit> hit;
    const HomogeneousMedium* medium;  // the interior it ran through, nullptr outside every one
    bool inWalk;                      // that interior scatters
    SegmentEnd end = SegmentEnd::Surface;
    float t = std::numeric_limits<float>::infinity();  // the end's ray parameter, unbounded at a miss
    float g = 0.0F;                                    // a VDB scattering's asymmetry
};

// A scattering in a VDB medium; guideOdds is the guide's share of the continuation's draw.
struct VolumeVertex {
    glm::vec3 position;
    glm::vec3 dir;
    float g;
    int vertex;
    float guideOdds;
};

// Where manifold NEE may start at a vertex, and the odds it fires at there.
struct ManifoldFiring {
    std::optional<ManifoldStart> start;  // unset where no walk may run
    float odds = 0.0F;
};

// A surface hit's geometry, before its material is resolved.
struct SurfaceHit {
    const Hit& hit;
    const SurfaceTriangle& triangle;
    std::size_t instance;
    const Material& material;
    float width;  // the ray cone's, at the hit
    pathtracer::gfx::TextureFootprint footprint;
    ShadingVertex shading;
    glm::vec3 geoNormal{0.0F};  // the flat plane's, for light-leak rejection and ray-origin offsets: both need geometry
};

// A scattering surface vertex. closure is built once: the continuation draw and NEE share every wo-side lookup it holds.
struct SurfaceVertex {
    const SurfaceHit& at;
    const OpenPbrInputs<Spectral>& inputs;
    const MediumEntry* ambient;  // the medium beyond this boundary as seen from its inside
    float ambientIor;
    const ShadingFrame& frame;
    const NormalMappedBsdf& closure;
    glm::vec3 wo;
    bool woAbove;  // one side rule for NEE and continuation: reflection lobes count on wo's geometric side, transmission across it
    bool bulk;
    std::optional<HomogeneousMedium> interior;  // the one a crossing enters, unset where the path is inside it or there is none
};

// The guide at a surface. It joins the closed-form techniques alone: deltas have no density to share, Smith walks only a proxy.
struct SurfaceGuide {
    float share = 0.0F;  // the closed-form techniques' selection mass
    bool guiding = false;
    bool resampled = false;  // RIS, where the closed forms' density is closed-form; a microsurface walk keeps one-sample MIS
    float odds = 0.0F;       // one-sample MIS's odds of the guide
    bool guided = false;     // one-sample MIS picked the guide
};

// A surface vertex's drawn continuation.
struct SurfaceDraw {
    std::optional<WalkVertex> revisit;  // where the draw's walk first returned to the facet: NEE resumes its later orders there
    std::optional<BsdfSample> sample;
    std::optional<BsdfSample> unguided;  // BSDF sampling's own weights for the drawn direction, where the guide changed them
    std::optional<float> resampledPdf;   // RIS's effective density, which its estimate divides by and the guide trains on
    ContinuationMix mix;                 // a one-sample guided draw's, over its walk orders in PathGraph::orders
    std::size_t guidedBegin = 0;
    std::size_t guidedEnd = 0;
    glm::vec3 wi{0.0F};
    bool crosses = false;
    float bend = 1.0F;          // the index ratio etaI/etaT wi bends by: 1 unless it crosses, as through a thin wall
    bool entersWalk = false;    // into a scattering interior
    bool walkReflects = false;  // back into the scattering interior the path walks: part of the same one bounce
    bool continues = false;     // a drawn direction with a density or delta of its own, not a window's undeviated pass
    float pdf = 0.0F;           // the continuation's, 0 where none continues
    bool delta = true;          // no density for a hit to weigh against
    int vertex = 0;
};

// An RIS candidate for the closed-form group's draw (Herholz et al. 2025 eq. 9-14).
struct GuideCandidate {
    glm::vec3 wiLocal;
    SampledSpectrum value;         // the closed forms' f cos at wiLocal
    SampledSpectrum transmission;  // its transmission lobes' part
    float closedPdf;               // the closed forms' density, their selection mass in it
    float exitsPdf;                // the whole mixture's density
    float guidePdf;
    float target;
    float weight;  // target over the candidates' balance density (eq. 9, 11)
    LobeType type = LobeType::Diffuse;  // the drawn lobe and its density, which the guide's pick takes once picked
    float lobePdf = 0.0F;
};

// One path from the camera: its state between vertices, and the stages each ray segment passes through.
template <bool kProfiling>  // false compiles every zone out, so a closed monitor costs the path loop nothing
class PathTrace {
public:
    PathTrace(const PassContext& pass, const PrimarySample& primary, SampleStreams& streams, ChunkScratch& chunk, ProfileTag* tag)
        : pass_(pass), primary_(primary), streams_(streams), lambda_(streams.lambda), mediumStack_(chunk.mediumStack), graph_(chunk.graph),
          candidates_(chunk.candidates), scratch_(chunk.manifold), guide_(chunk.guide ? &*chunk.guide : nullptr), rays_(chunk.rays), tag_(kProfiling ? tag : nullptr),
          manifold_{pass.scene, pass.casters, pass.lights, streams.lambda, tag_}, training_(guide_ != nullptr && guide_->training),
          ray_(primary.ray), coneSpread_(std::sqrt(glm::length(glm::cross(primary.dirFootprint[0], primary.dirFootprint[1])))),
          featurePending_(pass.settings.denoiseFeatures) {}

    TraceResult trace() {
        pathtracer::debug::setOwner(tag_, pathtracer::debug::kCameraOwner);
        result_.ao = 1.0F;  // background is fully unoccluded, matching the polarity in PathTraceResult
        mediumStack_.clear();
        // Techniques append to the graph and weigh nothing; the camera is vertex 0, a delta with no density for a hit to balance.
        graph_.clear();
        // The camera's throughput is 1: the ratio the first segment's scattering weight is taken against.
        vertexAt(addVertex({}, 0.0F, true)).throughput = SampledSpectrum(1.0F);
        // bounce 0 always traces: maxBounces counts secondary bounces, so maxBounces==0 is direct lighting with no continuation rays.
        for (; bounce_ <= pass_.settings.maxBounces + 1; ++bounce_) {
            if (!advance()) {
                break;
            }
        }
        result_.terminationBounce = bounce_;
        const ProfileScope graphScope(tag_, Zone::PathGraph);
        evaluatePathGraph(graph_, lambda_, training_ ? guide_ : nullptr, result_, tag_);
        return result_;
    }

private:
    // One segment and the event at its end; false ends the path, as each stage below does.
    bool advance() {
        const Segment segment = traceSegment();
        if (segment.end == SegmentEnd::Volume) {
            return scatterInVolume(segment);
        }
        if (segment.end == SegmentEnd::Walk) {
            return collideInWalk(segment);
        }
        if (!segment.hit.has_value()) {
            addSky();
            return false;
        }
        return !addEmitterHit(*segment.hit) && meetSurface(segment, *segment.hit);
    }

    PathVertex& vertexAt(int vertex) { return graph_.vertices[static_cast<std::size_t>(vertex)]; }

    // Value-initialised, so every guide and training field starts unguided and untraced.
    int addVertex(const LightReceiver& receiver, float pdf, bool delta) {
        PathVertex& vertex = graph_.vertices.emplace_back();
        vertex.receiver = receiver;
        vertex.pdf = pdf;
        vertex.drawPdf = pdf;
        vertex.delta = delta;
        return static_cast<int>(graph_.vertices.size()) - 1;
    }

    // Past an absent surface or through a window's undeviated share: the same ray strictly past the hit, with no change to MIS state.
    void continuePast(float t) {
        segmentStart_ = t;
        ray_.tMin = std::nextafter(t, std::numeric_limits<float>::infinity());
    }

    void spawn(const glm::vec3& origin, const glm::vec3& dir) {
        ray_ = Ray{origin, dir, 0.0F, std::numeric_limits<float>::max()};
        segmentStart_ = 0.0F;
    }

    // The path is no longer inside this instance's interior; out of the one bounce 0 entered, its light is direct subsurface.
    void leaveInterior(int instance) {
        std::erase_if(mediumStack_, [&](const MediumEntry& entry) { return entry.instance == instance; });
        if (primaryWalk_ == instance) {
            primaryWalk_ = -1;
            leftPrimaryWalk_ = true;
        }
    }

    [[nodiscard]] bool isInside(int instance) const {
        return std::any_of(mediumStack_.begin(), mediumStack_.end(), [&](const MediumEntry& entry) { return entry.instance == instance; });
    }

    // An open mesh lets a path out through its holes: a ray that meets nothing, or an interior's front face, had already left it.
    void leaveThroughHoles(const std::optional<Hit>& hit) {
        if (!hit) {
            while (!mediumStack_.empty()) {
                leaveInterior(mediumStack_.back().instance);
            }
            return;
        }
        if (hit->front) {
            leaveInterior(pass_.scene.triangles.instanceOf(hit->triangle()));
        }
    }

    // A hit ending a segment is direct when its segment leaves bounce 0's vertex, or for Subsurface the primary walk.
    [[nodiscard]] bool directHit() const { return pathBucket_ == PathBucket::Subsurface ? leftPrimaryWalk_ : bounce_ == 1; }

    [[nodiscard]] bool parentDelta() const { return graph_.vertices[static_cast<std::size_t>(misParent_)].delta; }

    [[nodiscard]] ShadowMedium mediumHere(const HomogeneousMedium* medium) const {
        return {medium, indexOf(mediumStack_.empty() ? nullptr : &mediumStack_.back(), heroNm_)};
    }

    // Shadow's lanes take a bounce-0 light estimator without its MIS weight: alone it estimates all direct light, occluded or not.
    void recordShadow(const SampledSpectrum& direct, const SampledSpectrum& visibility) {
        result_.shadowUnoccluded = luminance(toScene(direct, lambda_));
        result_.shadowLost = luminance(toScene(direct * (1.0F - visibility), lambda_));
    }

    // Closes the feature chain at a surface: no ray, no draw and no Beauty float changes, so the lanes cost the image nothing.
    void recordFeatures(const SampledSpectrum& albedo, const glm::vec3& normal) {
        result_.denoiseAlbedo = featureSurvival_ * reflectanceToScene(albedo, lambda_);
        result_.denoiseNormal = featureSurvival_ * normal;
        featurePending_ = false;
    }

    void anchorChain(const std::optional<ManifoldStart>& start, const glm::vec3& direction, float pdf, float firing) {
        chainStart_ = start;
        chainLimit_ = pass_.settings.maxBounces - bounce_;
        chainDirection_ = direction;
        chainPdf_ = pdf;
        chainFiring_ = firing;
        scratch_.chain.clear();
        if (start) {
            scratch_.anchorMedia.assign(mediumStack_.begin(), mediumStack_.end());
        }
    }

    // A caster chain to a light whose straight segment from its start meets a caster first is manifold NEE's too: its density there.
    std::optional<float> chainDensity(const LightPoint& reached) {
        const std::size_t chainLength = scratch_.chain.size();
        if (!chainStart_ || chainLength < 1 || chainLength > static_cast<std::size_t>(chainLimit_)) {
            return std::nullopt;
        }
        const ProfileScope scope(tag_, Zone::ManifoldNee);
        if (!throughCaster(manifold_, *chainStart_, reached, rays_)) {
            return std::nullopt;
        }
        return chainFiring_ * manifoldDensity(manifold_, *chainStart_, scratch_.anchorMedia, scratch_.chain, chainDirection_, reached, heroLane_,
                                              scratch_, rays_);
    }

    // A light the continuation met: lightPdf as NEE from misParent would have drawn it, covered as the walk would have where it reaches.
    void addHit(const SampledSpectrum& radiance, float lightPdf, std::optional<float> covered) {
        graph_.lights.push_back({LightTechnique::BsdfHit, misParent_, radiance, covered.value_or(lightPdf), 0.0F, false, 0, 0, Route::Bucket, pathBucket_,
                                 directHit(), {}, covered.has_value(), chainPdf_});
    }

    // A chain's light is the Refraction bucket's once it refracts, as a drawn continuation's would be, unless it is Subsurface.
    [[nodiscard]] std::optional<PathBucket> chainBucket(bool refracts) const {
        return refracts && pathBucket_ != PathBucket::Subsurface ? std::optional(PathBucket::Refraction) : pathBucket_;
    }

    // Roulette's continuation odds: the guide-corrected albedo product (Herholz et al. 2025 eq. 18) in basic radiance (pbrt-v4 etaScale).
    [[nodiscard]] float rouletteOdds() const {
        return std::clamp(maxChannel(throughput_ * rouletteCorrection_) * etaScale_, pass_.settings.rrMinProb, pass_.settings.rrMaxProb);
    }

    // Manifold NEE fires at roulette's odds, 1 before its start bounce, and divides by them: unbiased, cost where the path carries most.
    [[nodiscard]] float walkOdds() const { return bounce_ < pass_.settings.russianRouletteStartBounce ? 1.0F : rouletteOdds(); }

    bool walkFires(float odds) { return odds >= 1.0F || streams_.manifold.next1D() < odds; }

    // Russian roulette from its start bounce, and at every walk event, the walk's sole termination as one bounce: false ends the path.
    bool survivesRoulette(bool walkEvent) {
        if (!walkEvent && bounce_ < pass_.settings.russianRouletteStartBounce) {
            return true;
        }
        const float continueProb = rouletteOdds();
        if (streams_.path.next1D() >= continueProb) {
            return false;
        }
        throughput_ /= continueProb;
        if (featurePending_) {
            featureSurvival_ /= continueProb;
        }
        return true;
    }

    // Intersects the ray, then finds the first scattering before the hit, each medium's weight folded into the throughput.
    Segment traceSegment() {
        (bounce_ == 0 ? rays_.primary : rays_.bounce) += 1;
        Segment segment;
        const PassThroughScene& scene = pass_.scene;
        segment.hit = profiled(tag_, Zone::PathRays, [&] {
            return bounce_ == 0 ? intersectFromCamera(scene.accel, scene.triangles, scene.instances, ray_) : scene.accel.intersect(ray_);
        });
        if (training_) {
            graph_.end = segment.hit ? std::optional(ray_.origin + (segment.hit->t * ray_.dir)) : std::nullopt;
        }
        if (!mediumStack_.empty()) {
            leaveThroughHoles(segment.hit);
        }
        // The interior this segment ran through: a scattering one draws its first collision in closed form, a clear one attenuates.
        segment.medium = mediumStack_.empty() ? nullptr : &mediumStack_.back().medium;
        segment.inWalk = segment.medium != nullptr && scatters(*segment.medium);
        float flightEnd = ray_.tMax;
        if (segment.hit.has_value()) {
            segment.t = segment.hit->t;
            flightEnd = segment.hit->t;
        }
        if (segment.inWalk) {
            const float t = segmentStart_ + sampleCollision(*segment.medium, heroLane_.value_or(0), streams_.volume.next1D());
            if (t < flightEnd) {
                segment.end = SegmentEnd::Walk;
                segment.t = t;
                flightEnd = t;
            }
        }
        // Free flight through the VDB media to that collision or the segment's end: the earlier of two independent processes wins.
        if (!pass_.scene.volumes.empty()) {
            const ProfileScope flightScope(tag_, Zone::VolumeFlight);
            const pathtracer::debug::ProfileOwnerScope owner(tag_, pathtracer::debug::kVolumeOwner);
            const FreeFlight flight =
                pass_.scene.volumes.sampleFreeFlight(ray_, segmentStart_, flightEnd, throughput_, lambda_, streams_.volume);
            if (flight.event == FreeFlightEvent::Scattered) {
                segment.end = SegmentEnd::Volume;
                segment.t = flight.t;
                segment.g = flight.g;
            }
            throughput_ *= flight.weight;
            if (featurePending_) {
                featureWeight_ *= flight.weight;
            }
        }
        if (bounce_ == 0) {
            // E[mean(1 - w) 1{escape}] = 1 - mean(T): opacity projected, white's E[projection] = 1 a control variate; 0 exactly when clear.
            result_.alpha = segment.hit.has_value() || pass_.showSky || segment.end == SegmentEnd::Volume
                                ? 1.0F
                                : channelMean(reflectanceToScene(1.0F - throughput_, lambda_));
        }
        if (segment.medium != nullptr) {
            attenuate(segment, *segment.medium);
        }
        return segment;
    }

    // The interior's weight to the event that ended the flight, or its own collision's; a miss is unbounded, t = inf.
    void attenuate(const Segment& segment, const HomogeneousMedium& medium) {
        const SampledSpectrum surviving = transmittance(medium, segment.t - segmentStart_);
        SampledSpectrum weight = surviving;
        if (segment.inWalk) {
            // The balance heuristic over every lane that could have been the hero, for the whole path so far.
            const bool collided = segment.end == SegmentEnd::Walk;
            const SampledSpectrum drawn = laneOdds_ * flightDensity(medium, surviving, collided);
            const float density = channelSum(drawn);
            weight = (collided ? surviving * medium.scattering : surviving) / density;
            laneOdds_ = drawn / density;
        }
        throughput_ *= weight;
        // A walk's weights are its albedo estimate, so the feature chain carries them; a clear interior's colour it never did.
        if (featurePending_ && segment.inWalk) {
            featureWeight_ *= weight;
        }
    }

    bool scatterInVolume(const Segment& segment) {
        // The depth cap's extra iteration only collects the final ray's miss or emitter hit, which this scattering stops short of.
        if (bounce_ > pass_.settings.maxBounces) {
            return false;
        }
        pathtracer::debug::setOwner(tag_, pathtracer::debug::kVolumeOwner);
        VolumeVertex at{ray_.origin + (segment.t * ray_.dir), glm::normalize(ray_.dir), segment.g, 0, 0.0F};
        if (bounce_ == 0) {
            pathBucket_ = PathBucket::Volume;
        }
        // The phase function integrates to 1, so the albedo estimate is the tracking weight already carried; no surface, no normal.
        if (featurePending_) {
            recordFeatures(featureWeight_, glm::vec3(0.0F));
        }
        at.vertex = addVertex({at.position}, 0.0F, false);
        at.guideOdds = volumeGuideOdds(at);
        addVolumeNee(at, segment.medium);
        ManifoldFiring firing;
        if (!pass_.casters.empty() && bounce_ < pass_.settings.maxBounces) {
            firing = {ManifoldStart{at.position, std::nullopt, 0.0F, 0.0F, glm::vec3(0.0F), false, std::nullopt}, walkOdds()};
        }
        addVolumeManifoldNee(at, firing);
        return continueFromVolume(at, firing, segment.t);
    }

    // The phase function has no delta, so the guide may stand in for its whole draw; its HG product (Herholz et al. 2019).
    float volumeGuideOdds(const VolumeVertex& at) {
        if (guide_ == nullptr) {
            return 0.0F;
        }
        const ProfileScope guideScope(tag_, Zone::PathGuiding);
        float u = streams_.guide.next1D();
        if (!guide_->volume.Init(&guide_->field, toPgl(at.position), u)) {
            return 0.0F;
        }
        guide_->volume.ApplySingleLobeHenyeyGreensteinProduct(toPgl(at.dir), at.g);
        return guide_->probability;
    }

    [[nodiscard]] ContinuationMix volumeMix(const VolumeVertex& at, const glm::vec3& w) const {
        return {1.0F - at.guideOdds, 0.0F, at.guideOdds > 0.0F ? at.guideOdds * guide_->volume.PDF(toPgl(w)) : 0.0F};
    }

    // RIS over lightCandidates draws (Talbot et al. 2005 eq. 1): weigh appends each that can light the vertex, and one is kept by weight.
    template <typename Weigh>
    std::optional<ResampledLight> resampleLight(const LightReceiver& receiver, Weigh weigh) {
        const int choices = pass_.lights.choices();
        if (choices == 0) {
            return std::nullopt;
        }
        // Drawn before any outcome is known: a dimension only some outcomes consumed would shift every later one on the path.
        const int count = pass_.settings.lightCandidates;
        const float uPick = choices > 1 ? streams_.path.next1D() : 0.0F;
        const float uKeep = count > 1 ? streams_.path.next1D() : 0.0F;
        candidates_.clear();
        for (int i = 0; i < count; ++i) {
            // Strata of one pick, balance-weighted (Veach 1997): a candidate divides by their densities' mean, which is the pick's own.
            const float u = std::min((static_cast<float>(i) + uPick) / static_cast<float>(count), kBelowOne);
            const glm::vec2 uPoint = streams_.path.next2D();
            if (const std::optional<LightSample> light =
                    profiled(tag_, Zone::LightSampling, [&] { return pass_.lights.sample(receiver, u, uPoint, lambda_); })) {
                weigh(*light);
            }
        }
        if (candidates_.empty()) {
            return std::nullopt;
        }
        float total = 0.0F;
        for (const LightCandidate& candidate : candidates_) {
            total += candidate.weight;
        }
        std::size_t kept = 0;
        for (float u = uKeep * total; kept + 1 < candidates_.size() && u >= candidates_[kept].weight; ++kept) {
            u -= candidates_[kept].weight;
        }
        return ResampledLight{candidates_[kept], total / (static_cast<float>(count) * candidates_[kept].weight)};
    }

    // NEE from the scattering point, against the phase-sampled continuation by the power heuristic on directional pdfs.
    void addVolumeNee(const VolumeVertex& at, const HomogeneousMedium* medium) {
        const auto phaseToward = [&at](const LightSample& light) { return henyeyGreenstein(glm::dot(at.dir, light.direction), at.g); };
        const std::optional<ResampledLight> drawn = resampleLight({at.position}, [&](const LightSample& light) {
            const float phase = phaseToward(light);
            const ContinuationMix mix = volumeMix(at, light.direction);
            const float weight = channelMean(throughput_ * light.estimate) * phase * powerHeuristic(light.pdf, mix.density(phase)) / light.pdf;
            if (weight > 0.0F) {
                candidates_.push_back({light, weight, mix});
            }
        });
        if (!drawn) {
            return;
        }
        const LightSample& light = drawn->candidate.light;
        const SampledSpectrum radiance = profiled(tag_, Zone::LightSampling, [&] { return pass_.lights.radianceOf(light, lambda_); });
        const float phase = phaseToward(light);
        const Ray shadowRay{at.position, light.direction, 0.0F, light.distance * (1.0F - kShadowDistanceEpsilon)};
        ++rays_.shadow;
        const SampledSpectrum visibility =
            transmittanceAlong(shadowRay, pass_.scene, lambda_, heroLane_, mediumHere(medium), rays_.shadow, tag_);
        if (bounce_ == 0) {
            recordShadow(throughput_ * radiance * (phase / light.pdf) * drawn->scale, visibility);
        }
        if (!isBlack(visibility)) {
            graph_.lights.push_back({LightTechnique::VolumeNee, at.vertex, visibility * throughput_ * radiance * drawn->scale, light.pdf,
                                     phase, false, 0, 0, bounce_ == 0 ? Route::DirectVolume : Route::Bucket, pathBucket_, false,
                                     drawn->candidate.mix});
        }
    }

    // Manifold NEE from the scattering point, the phase function in place of a BSDF; a chain's light is indirect.
    void addVolumeManifoldNee(const VolumeVertex& at, const ManifoldFiring& firing) {
        if (!firing.start || !walkFires(firing.odds)) {
            return;
        }
        const ProfileScope manifoldScope(tag_, Zone::ManifoldNee);
        if (const std::optional<ManifoldLight> chain =
                sampleManifoldLight(manifold_, *firing.start, mediumStack_, pass_.settings.maxBounces - bounce_, throughput_, heroLane_,
                                    streams_.manifold, scratch_, rays_)) {
            const float phase = henyeyGreenstein(glm::dot(at.dir, chain->direction), at.g);
            graph_.lights.push_back({LightTechnique::Manifold, at.vertex, throughput_ * chain->radiance * (phase / firing.odds),
                                     firing.odds * chain->density, 0.0F, false, 0, 0, Route::Bucket, chainBucket(chain->refracts), false, {}, false,
                                     volumeMix(at, chain->direction).density(phase) * chain->odds});
        }
    }

    // One-sample MIS of phase and guide draws, balance heuristic: phase / their mixture's density, 1 unguided.
    bool continueFromVolume(const VolumeVertex& at, const ManifoldFiring& firing, float t) {
        const bool guided = at.guideOdds > 0.0F && streams_.guide.next1D() < at.guideOdds;
        const glm::vec3 wi = guided ? fromPgl(guide_->volume.Sample(toPgl(streams_.guide.next2D())))
                                    : sampleHenyeyGreenstein(at.dir, at.g, streams_.path.next2D());
        const float phase = henyeyGreenstein(glm::dot(at.dir, wi), at.g);
        const float density = volumeMix(at, wi).density(phase);
        throughput_ *= phase / density;
        rouletteCorrection_ *= density / phase;  // phase sampling alone weighs 1
        PathVertex& scattering = vertexAt(at.vertex);
        scattering.pdf = density;
        scattering.drawPdf = density;
        scattering.inVolume = true;
        scattering.wi = wi;
        scattering.wo = -at.dir;
        scattering.normal = -at.dir;  // any unit vector in a medium; Open PGL reads it only at a refraction
        scattering.roughness = 1.0F - std::abs(at.g);
        misParent_ = at.vertex;
        anchorChain(firing.start, wi, density, firing.odds);
        leftPrimaryWalk_ = false;
        if (!survivesRoulette(false)) {
            return false;
        }
        coneWidth_ += coneSpread_ * t;
        coneSpread_ = lobeSpread(coneSpread_, pass_.invSamples / density);
        scattering.throughput = throughput_;
        spawn(at.position, wi);
        return true;
    }

    // A walk collision, past an entry vertex as every path starts outside: its shadow ray would meet the bulk boundary, so no NEE.
    bool collideInWalk(const Segment& segment) {
        // The depth cap's extra iteration only collects the final ray's miss or emitter hit, which this collision stops short of.
        if (bounce_ > pass_.settings.maxBounces) {
            return false;
        }
        ++result_.walkLength;
        const float anisotropy = segment.medium->anisotropy;
        const glm::vec3 position = ray_.origin + (segment.t * ray_.dir);
        // The phase sample weighs f/pdf = 1; with no NEE beside it, its miss or emitter hit takes full weight.
        const glm::vec3 dir = glm::normalize(ray_.dir);
        const glm::vec3 wi = sampleHenyeyGreenstein(dir, anisotropy, streams_.path.next2D());
        misParent_ = addVertex({position}, 0.0F, true);
        anchorChain(std::nullopt, wi, 0.0F, 0.0F);
        if (!survivesRoulette(true)) {
            return false;
        }
        PathVertex& collision = vertexAt(misParent_);
        collision.wi = wi;
        collision.wo = -dir;
        collision.normal = -dir;
        collision.throughput = throughput_;
        coneWidth_ += coneSpread_ * segment.t;
        coneSpread_ = lobeSpread(coneSpread_, pass_.invSamples / henyeyGreenstein(glm::dot(dir, wi), anisotropy));
        spawn(position, wi);
        // The walk is one bounce, counted at its entry: its collisions consume none of maxBounces.
        --bounce_;
        return true;
    }

    void addSky() {
        // showSky gates only the primary ray's miss; indirect bounces and NEE always sample real environment radiance.
        if (bounce_ == 0 && !pass_.showSky) {
            return;
        }
        const LightSet& lights = pass_.lights;
        const LightPoint sky{.direction = glm::normalize(ray_.dir)};
        const std::optional<float> covered = chainDensity(sky);
        // Filtered only at full MIS weight: both NEEs read the sky at a point, and strategies MIS blends must share one integrand.
        const SampledSpectrum envRadiance = profiled(tag_, Zone::EnvironmentLookup, [&] {
            return bounce_ == 0                ? lights.environmentRadiance(ray_.dir, primary_.dirFootprint, lambda_)
                   : parentDelta() && !covered ? lights.environmentRadiance(ray_.dir, spreadAcross(sky.direction, coneSpread_), lambda_)
                                               : lights.environmentRadiance(ray_.dir, lambda_);
        });
        addHit(throughput_ * envRadiance, parentDelta() ? 0.0F : lights.pdfEnvironment(ray_.dir), covered);
    }

    // Light met at a point on an emitter, weighed against both NEEs' draws of it: at full weight where neither draws it, emitter -1.
    void addEmission(const SampledSpectrum& emitted, const LightPoint& reached) {
        if (reached.emitter < 0) {
            addHit(throughput_ * emitted, 0.0F, std::nullopt);
            return;
        }
        const float lightPdf =
            parentDelta() ? 0.0F : pass_.lights.pdfEmitter(reached.emitter, vertexAt(misParent_).receiver, reached.point, reached.normal);
        addHit(throughput_ * emitted, lightPdf, chainDensity(reached));
    }

    // An emitter hit, every light's surface in the BVH: Le MIS-weighted like a miss, ending the path. True if the hit was one.
    bool addEmitterHit(const Hit& hit) {
        const PassThroughScene& scene = pass_.scene;
        // Only lights have shapes.
        const int hitInstance = hit.shape >= 0 ? scene.accel.shapes()[static_cast<std::size_t>(hit.shape)].instanceIndex
                                               : scene.triangles.instanceOf(hit.triangle());
        pathtracer::debug::setOwner(tag_, pathtracer::debug::kFirstInstanceOwner + static_cast<std::uint32_t>(hitInstance));
        const int lightIndex = pass_.instanceLightIndex[static_cast<std::size_t>(hitInstance)];
        if (lightIndex < 0) {
            return false;
        }
        const glm::vec3 point = ray_.origin + (hit.t * ray_.dir);
        const glm::vec3 lightNormal = hit.shape >= 0 ? shadingAt(scene.accel.shapes()[static_cast<std::size_t>(hit.shape)], point).normal
                                                     : geometricNormalOf(scene.triangles.at(hit.triangle()));
        // An emitter is a surface with no BSDF: its normal, and no albedo.
        if (featurePending_) {
            recordFeatures(SampledSpectrum(0.0F), lightNormal);
        }
        const SampledSpectrum emitted = pass_.lights.radianceToward(lightIndex, ray_.dir, lightNormal, lambda_);
        const EmitterSet& emitters = pass_.lights.emitters();
        const int emitter = hit.shape >= 0 ? emitters.ofLight[static_cast<std::size_t>(lightIndex)]
                                           : emitters.at(hit.triangle());
        addEmission(emitted, {emitter, point, lightNormal, {hit.u, hit.v}});
        return true;
    }

    // A surface: absent, the ray passes on; present, it emits, then scatters unless the depth cap ends the path here.
    bool meetSurface(const Segment& segment, const Hit& hit) {
        const SurfaceTriangle triangle = pass_.scene.triangles.at(hit.triangle());
        const auto instance = static_cast<std::size_t>(triangle.instanceIndex);
        // Bounce 0 keeps the stratum's anisotropic differentials; later vertices read the cone, |width| across the ray at the hit.
        const float width = coneWidth_ + (coneSpread_ * hit.t);
        SurfaceHit at{.hit = hit,
                      .triangle = triangle,
                      .instance = instance,
                      .material = pass_.scene.instances[instance].material,
                      .width = width,
                      .footprint = bounce_ == 0 ? primaryHitFootprint(triangle, ray_, hit.t, primary_.dirFootprint)
                                                : coneHitFootprint(triangle, ray_, width),
                      .shading = interpolateShading(triangle, hit.u, hit.v)};
        // Filtered only at full MIS weight, as the sky: an emitter a NEE may also draw reads its glow and opacity at the point NEE does.
        const int emitter = pass_.lights.emitters().at(hit.triangle());
        const bool weighed = emitter >= 0 && (!parentDelta() || (chainStart_ && !scratch_.chain.empty()));
        const pathtracer::gfx::TextureFootprint presence = weighed ? pathtracer::gfx::TextureFootprint{} : at.footprint;
        // OpenPBR's presence, mix(ambient, surface, alpha) (spec eq. 23): absent, the same ray continues, no bounce and no vertex.
        if (pass_.scene.mayPassThrough[instance]) {
            const float opacity = profiled(tag_, Zone::Textures, [&] { return opacityAt(at.material, at.shading.uv, presence); });
            if (opacity < 1.0F && streams_.path.next1D() >= opacity) {
                continuePast(hit.t);
                --bounce_;
                return true;
            }
        }
        at.geoNormal = geometricNormalOf(triangle);
        at.shading.normal = viewAdaptedNormal(at.shading.normal, at.geoNormal, -ray_.dir);
        // Before the depth cap, as an emitter hit.
        const SampledSpectrum emitted = profiled(
            tag_, Zone::Textures, [&] { return emittedRadiance(at.material, triangle, at.shading, -ray_.dir, presence, lambda_); });
        if (!isBlack(emitted)) {
            addEmission(emitted, {emitter, at.shading.position, at.geoNormal, {hit.u, hit.v}});
        }
        // Depth cap. The extra iteration exists only so the final BSDF ray can collect its MIS-weighted miss or emitter hit.
        if (bounce_ > pass_.settings.maxBounces && !pass_.scene.mayPassThrough[instance]) {
            return false;
        }
        return shadeSurface(segment, at);
    }

    bool shadeSurface(const Segment& segment, const SurfaceHit& at) {
        const ShadingTriangle& triangle = at.triangle;
        const OpenPbrInputs<Constant> authored = profiled(
            tag_, Zone::Textures, [&] { return resolveInputs(at.material, at.shading.uv, at.footprint, at.shading.colour); });
        const OpenPbrInputs<Spectral> inputs = profiled(tag_, Zone::RgbToSpectrum, [&] { return toSpectral(authored, lambda_); });
        // The medium beyond this boundary as seen from its inside: its index is the ambient one this interface refracts against.
        const MediumEntry* ambient = enclosingMedium(mediumStack_, triangle.instanceIndex);
        if (!heroLane_.has_value() && isDispersive(authored, ambient != nullptr && disperses(ambient->index))) {
            commitLane();
        }
        const glm::vec3 wo = -ray_.dir;
        const float ambientIor = indexOf(ambient, heroNm_);
        const ShadingFrame frame =
            profiled(tag_, Zone::MaterialSetup, [&] { return buildShadingFrame(triangle, at.shading, at.material.geometryNormal); });
        const NormalMappedBsdf closure = profiled(tag_, Zone::MaterialSetup, [&] {
            return closureAt(at.material, triangle, at.shading, inputs, frame, wo, lambda_, heroLane_, ambientIor);
        });
        // Past the cap a window still passes the final ray on to its emitter, by its expected undeviated share, as NEE's shadow rays do.
        if (bounce_ > pass_.settings.maxBounces) {
            const SampledSpectrum through = passThrough(closure);
            if (isBlack(through)) {
                return false;
            }
            throughput_ *= through;
            continuePast(at.hit.t);
            --bounce_;
            return true;
        }
        leftPrimaryWalk_ = false;
        if (bounce_ == 0) {
            recordPrimaryLanes(at, frame, closure, wo);
        }
        // A zero BSDF, emission alone, carries no light onward: the path ends here, its AO and Fresnel lanes already written.
        if (!scatters(closure)) {
            if (featurePending_) {
                recordFeatures(SampledSpectrum(0.0F), frame[2]);
            }
            return false;
        }
        // A bulk boundary leaves the interior the path is inside, or enters its own; the medium on each side follows.
        const bool bulk = hasInterior(inputs);
        bool inside = isInside(triangle.instanceIndex);
        // Meeting a back face from outside, the path came in through a hole.
        if (bulk && !inside && glm::dot(wo, at.geoNormal) < 0.0F) {
            mediumStack_.push_back({triangle.instanceIndex, interiorMedium(inputs), bulkIndexOf(inputs)});
            inside = true;
        }
        return scatterAtSurface(segment, SurfaceVertex{at, inputs, ambient, ambientIor, frame, closure, wo, glm::dot(wo, at.geoNormal) > 0.0F,
                                                       bulk, bulk && !inside ? std::optional(interiorMedium(inputs)) : std::nullopt});
    }

    // Commits to one lane at the first dispersive interface (Wilkie et al. 2014's limit at a delta); rrMinProb keeps zero sums alive.
    void commitLane() {
        const float sum = channelSum(throughput_);
        if (!(sum > 0.0F)) {
            return;
        }
        const int lane = drawLane(throughput_, streams_.path.next1D() * sum);
        // The one-sample spectral estimator: the drawn lane over its selection odds throughput[lane] / sum.
        if (featurePending_) {
            const float feature = featureWeight_[lane] * sum / throughput_[lane];
            featureWeight_ = SampledSpectrum(0.0F);
            featureWeight_.lanes[lane] = feature;
        }
        throughput_ = SampledSpectrum(0.0F);
        throughput_.lanes[lane] = sum;
        laneOdds_ = SampledSpectrum(0.0F);
        laneOdds_.lanes[lane] = 1.0F;
        heroLane_ = lane;
        heroNm_ = lambda_.nm[lane];
    }

    void recordPrimaryLanes(const SurfaceHit& at, const ShadingFrame& frame, const NormalMappedBsdf& closure, const glm::vec3& wo) {
        // The Fresnel the microfacet lobe evaluates here, one VNDF draw per sample, on its own stream. No ray and no BVH query.
        result_.fresnel = profiled(
            tag_, Zone::FresnelEstimate, [&] { return reflectanceToScene(fresnelAtMicrofacet(closure, streams_.fresnel), lambda_); });
        // Obscurance (Zhukov 1998; Iones 2003): sampling at pdf = cos/pi cancels both factors, so the estimator is the mean of rho.
        const bool frontSide = glm::dot(at.geoNormal, wo) > 0.0F;
        const glm::vec3 aoDir = frame * sampleCosineHemisphere(streams_.ao) * (frontSide ? 1.0F : -1.0F);
        const glm::vec3 aoOrigin = spawnOrigin(at.triangle, at.hit.u, at.hit.v, at.geoNormal, frontSide);
        const float maxDistance = pass_.settings.aoMaxDistance;
        ++rays_.ao;
        result_.ao = profiled(
            tag_, Zone::AoRays, [&] { return obscuranceAlong(Ray{aoOrigin, aoDir, 0.0F, maxDistance}, pass_.scene, maxDistance); });
    }

    // Draws the continuation, estimates direct light by both NEEs, then follows the draw: two independent estimators at one vertex.
    bool scatterAtSurface(const Segment& segment, const SurfaceVertex& surface) {
        const SurfaceGuide guide = guideAt(surface);
        SurfaceDraw draw;
        drawContinuation(surface, guide, draw);
        classifyDraw(segment, surface, draw);
        assignBucket(surface, draw);
        addSurfaceVertex(surface, guide, draw);
        addSurfaceNee(segment, surface, guide, draw);
        ManifoldFiring firing;
        const SurfaceHit& at = surface.at;
        // Casters themselves have no lobe to evaluate toward a chain.
        if (!pass_.casters.empty() && pass_.casters.isCaster[at.instance] == 0 && bounce_ < pass_.settings.maxBounces) {
            const std::optional<MediumEntry> crossing =
                surface.bulk ? std::optional(MediumEntry{at.triangle.instanceIndex, surface.interior.value_or(HomogeneousMedium{}),
                                                         bulkIndexOf(surface.inputs)})
                             : std::nullopt;
            firing = {ManifoldStart{at.shading.position, at.triangle, at.hit.u, at.hit.v, at.geoNormal, surface.woAbove, crossing}, walkOdds()};
        }
        addSurfaceManifoldNee(surface, guide, draw, firing);
        // No continuation direction could be sampled: terminate, NEE having already taken this vertex's direct lighting.
        if (!draw.sample.has_value()) {
            // A failed draw is the albedo estimator's zero, not a skipped sample; the surface's normal stands.
            if (featurePending_) {
                recordFeatures(SampledSpectrum(0.0F), surface.frame[2]);
            }
            return false;
        }
        return continueFromSurface(surface, guide, draw, *draw.sample, firing);
    }

    SurfaceGuide guideAt(const SurfaceVertex& surface) {
        SurfaceGuide guide;
        if (guide_ == nullptr) {
            return guide;
        }
        {
            const ProfileScope guideScope(tag_, Zone::PathGuiding);
            guide.share = closedFormShare(surface.closure);
            float u = streams_.guide.next1D();
            if (guide.share > 0.0F && guide_->surface.Init(&guide_->field, toPgl(surface.at.shading.position), u)) {
                // The cosine product (Ruppert et al. 2020) about the normal facing wo; a transmitting vertex's far side it would starve.
                if (!transmits(surface.closure)) {
                    const glm::vec3& normal = surface.frame[2];
                    guide_->surface.ApplyCosineProduct(toPgl(glm::dot(normal, surface.wo) > 0.0F ? normal : -normal));
                }
                guide.guiding = true;
            }
        }
        guide.resampled = guide.guiding && !surface.closure.perturbed;
        guide.odds = guide.guiding && surface.closure.perturbed ? guide_->probability * guide.share : 0.0F;
        guide.guided = guide.odds > 0.0F && streams_.guide.next1D() < guide.odds;
        return guide;
    }

    [[nodiscard]] ContinuationMix surfaceMix(const SurfaceGuide& guide, const glm::vec3& w) const {
        if (!guide.guiding) {
            return {};
        }
        const float g = guide_->surface.PDF(toPgl(w));
        // RIS draws its closed-form candidates half from those techniques and half from the guide (Herholz et al. 2025 eq. 9).
        return guide.resampled ? ContinuationMix{1.0F, -0.5F, 0.5F * guide.share * g} : ContinuationMix{1.0F - guide.odds, 0.0F, guide.odds * g};
    }

    // A guide pick named as BSDF sampling names it (Herholz et al. 2025 eq. 24): transmission across, else by its techniques' odds.
    LobeType guidedLobe(const SurfaceVertex& surface, const glm::vec3& wiLocal, std::span<const WalkOrder> orders) {
        if ((glm::dot(surface.frame * wiLocal, surface.at.geoNormal) > 0.0F) != surface.woAbove) {
            return LobeType::Transmission;
        }
        return streams_.guide.next1D() < diffuseOdds(orders) ? LobeType::Diffuse : LobeType::SpecularReflection;
    }

    void drawContinuation(const SurfaceVertex& surface, const SurfaceGuide& guide, SurfaceDraw& draw) {
        if (guide.resampled) {
            const ProfileScope guideScope(tag_, Zone::PathGuiding);
            // The BSDF picks the closed-form group by its mass as ever; within it a BSDF and a guide candidate are resampled.
            if (streams_.guide.next1D() < guide.share) {
                resampleClosedForms(surface, guide, draw);
                return;
            }
            // The rest draw as BSDF sampling does, at their own odds; only their MIS density takes the guide's candidates in.
            draw.sample = profiled(
                tag_, Zone::BsdfSampling, [&] { return sampleTechniqueGroup(surface.closure, false, streams_.path, streams_.walk); });
            if (draw.sample.has_value() && !draw.sample->delta) {
                draw.sample->pdf = surfaceMix(guide, surface.frame * draw.sample->wiLocal)
                                       .density(draw.sample->pdf, firstOrder(surface.closure, draw.sample->wiLocal).closed.pdf);
            }
            return;
        }
        // A guided vertex still walks a normal-mapped draw: NEE's later orders, and the guided estimate's, resume from its revisit.
        if (!guide.guided || surface.closure.perturbed) {
            draw.sample = profiled(
                tag_, Zone::BsdfSampling, [&] { return sampleBsdf(surface.closure, streams_.path, streams_.walk, draw.revisit); });
        }
        if (guide.guided) {
            drawGuided(surface, guide, draw);
        } else if (draw.sample.has_value() && guide.odds > 0.0F) {
            weighAgainstGuide(surface, guide, draw, *draw.sample);
        }
    }

    GuideCandidate guideCandidate(const SurfaceVertex& surface, float share, const glm::vec3& wiLocal, const BsdfEval& closed, float exitsPdf) {
        const float p = guide_->probability;
        const glm::vec3 w = surface.frame * wiLocal;
        const float g = guide_->surface.PDF(toPgl(w));
        const float radiance = guide_->surface.IncomingRadiancePDF(toPgl(w));
        // Defensive target (Herholz et al. 2025 eq. 10): L~ is normalised on the sphere, so 1/4pi is its uniform match.
        const float t = channelMean(closed.total()) * (((1.0F - p) / (4.0F * kPi)) + (p * radiance));
        const float balance = 0.5F * ((closed.pdf / share) + g);
        const float weight = balance > 0.0F ? t / balance : 0.0F;
        return {wiLocal, closed.total(), closed.transmission, closed.pdf, exitsPdf, g, t, weight};
    }

    void resampleClosedForms(const SurfaceVertex& surface, const SurfaceGuide& guide, SurfaceDraw& draw) {
        std::optional<GuideCandidate> fromBsdf;
        const std::optional<BsdfSample> drawn =
            profiled(tag_, Zone::BsdfSampling, [&] { return sampleTechniqueGroup(surface.closure, true, streams_.path, streams_.walk); });
        if (drawn.has_value()) {
            // A closed-form draw weighs their value over their density: its reflected and transmitted weights times that density.
            const float closedPdf = drawn->closedPdf;
            const BsdfEval closed{SampledSpectrum(0.0F), (drawn->throughputWeight - drawn->transmitWeight) * closedPdf,
                                  drawn->transmitWeight * closedPdf, closedPdf};
            fromBsdf = guideCandidate(surface, guide.share, drawn->wiLocal, closed, drawn->pdf);
            fromBsdf->type = drawn->type;
            fromBsdf->lobePdf = drawn->lobePdf;
        }
        const glm::vec3 guideWi = fromPgl(guide_->surface.Sample(toPgl(streams_.guide.next2D()))) * surface.frame;
        const WalkOrder guideOrder = profiled(tag_, Zone::BsdfEvaluation, [&] { return firstOrder(surface.closure, guideWi); });
        const GuideCandidate fromGuide = guideCandidate(surface, guide.share, guideWi, guideOrder.closed, guideOrder.exits.pdf);
        const float total = (fromBsdf ? fromBsdf->weight : 0.0F) + fromGuide.weight;
        if (!(total > 0.0F)) {
            return;
        }
        // With no BSDF candidate the total is the guide's own weight, which a draw in [0, 1) always falls under.
        const bool pickGuide = streams_.guide.next1D() * total < fromGuide.weight;
        GuideCandidate chosen = fromBsdf && !pickGuide ? *fromBsdf : fromGuide;
        // Eq. 14: f over the chosen target times the mean resampling weight, over the group's odds share.
        const float scale = 0.5F * total / (chosen.target * guide.share);
        // MIS weighs eq. 9's candidate density for RIS's own (sec. 3.3.1): half the closed forms' draws are the guide's.
        const float pdf = chosen.exitsPdf - (0.5F * chosen.closedPdf) + (0.5F * guide.share * chosen.guidePdf);
        const float resampledPdf = 1.0F / scale;
        if (pickGuide) {
            chosen.type = guidedLobe(surface, guideWi, {&guideOrder, 1});
            chosen.lobePdf = resampledPdf;
        }
        draw.resampledPdf = resampledPdf;
        draw.sample = BsdfSample{chosen.wiLocal, chosen.value * scale, chosen.transmission * scale, chosen.type, pdf, false, false,
                                 chosen.lobePdf, false, chosen.closedPdf};
        draw.unguided = draw.sample;
        draw.unguided->throughputWeight = chosen.value / chosen.closedPdf;
        draw.unguided->transmitWeight = chosen.transmission / chosen.closedPdf;
    }

    // One-sample MIS of closed-form and guide draws per walk order (balance heuristic); against NEE, each order's exit density mixed.
    void drawGuided(const SurfaceVertex& surface, const SurfaceGuide& guide, SurfaceDraw& draw) {
        const ProfileScope guideScope(tag_, Zone::PathGuiding);
        const glm::vec3 wiLocal = fromPgl(guide_->surface.Sample(toPgl(streams_.guide.next2D()))) * surface.frame;
        draw.mix = surfaceMix(guide, surface.frame * wiLocal);
        draw.guidedBegin = graph_.orders.size();
        closedFormOrders(surface.closure, wiLocal, draw.revisit, streams_.walk, graph_.orders);
        draw.guidedEnd = graph_.orders.size();
        const std::span<const WalkOrder> orders{graph_.orders.data() + draw.guidedBegin, draw.guidedEnd - draw.guidedBegin};
        const BsdfEval estimate = weighGuidedOrders(orders, draw.mix, 0.0F);
        const LobeType type = guidedLobe(surface, wiLocal, orders);
        const float density = draw.mix.density(graph_.orders[draw.guidedBegin].exits.pdf);
        draw.sample = BsdfSample{wiLocal, estimate.total(), estimate.transmission, type, density, false, false, density};
        const BsdfEval alone = weighGuidedOrders(orders, ContinuationMix{}, 0.0F);
        draw.unguided = draw.sample;
        draw.unguided->throughputWeight = alone.total();
        draw.unguided->transmitWeight = alone.transmission;
    }

    // A closed-form draw: f/pdf times its density over the group's mixture with the guide; a walk or delta over the BSDF's odds.
    void weighAgainstGuide(const SurfaceVertex& surface, const SurfaceGuide& guide, SurfaceDraw& draw, BsdfSample& sample) const {
        draw.unguided = sample;
        float scale = 1.0F / (1.0F - guide.odds);
        if (!sample.delta) {
            const ContinuationMix toward = surfaceMix(guide, surface.frame * sample.wiLocal);
            if (sample.closedPdf > 0.0F) {
                scale = sample.closedPdf / toward.density(sample.closedPdf);
            }
            sample.pdf = toward.density(sample.pdf);
        }
        sample.throughputWeight *= scale;
        sample.transmitWeight *= scale;
    }

    // The drawn direction in the world, and what it does at this boundary; a failed draw keeps the defaults, reflecting nowhere.
    void classifyDraw(const Segment& segment, const SurfaceVertex& surface, SurfaceDraw& draw) const {
        if (draw.sample.has_value()) {
            draw.wi = draw.sample->passThrough ? ray_.dir : surface.frame * draw.sample->wiLocal;
            // NEE's side rule: Schussler's microsurface keeps lobes on omega_g's sides, this the flat face's (his Fig. 18 residual).
            draw.crosses = (glm::dot(draw.wi, surface.at.geoNormal) > 0.0F) != surface.woAbove;
            draw.continues = !draw.sample->passThrough;
            if (draw.continues) {
                draw.pdf = draw.sample->pdf;
                draw.delta = draw.sample->delta;
            }
        }
        draw.bend = draw.crosses ? bendRatio(surface.closure) : 1.0F;
        draw.entersWalk = draw.crosses && surface.interior.has_value() && scatters(*surface.interior);
        draw.walkReflects = !draw.crosses && segment.inWalk && mediumStack_.back().instance == surface.at.triangle.instanceIndex;
    }

    // Bounce 0 sets the bucket from scratch, a later transmission overrides it to Refraction unless it is Subsurface.
    void assignBucket(const SurfaceVertex& surface, const SurfaceDraw& draw) {
        if (!draw.sample.has_value()) {
            return;
        }
        const LobeType type = draw.sample->type;
        if (bounce_ == 0) {
            pathBucket_ = draw.entersWalk                  ? PathBucket::Subsurface
                          : type == LobeType::Transmission ? PathBucket::Refraction
                          : type == LobeType::Diffuse      ? PathBucket::Diffuse
                                                           : PathBucket::SpecularReflection;
            primaryWalk_ = draw.entersWalk ? surface.at.triangle.instanceIndex : -1;
        } else if (type == LobeType::Transmission && pathBucket_ != PathBucket::Subsurface) {
            pathBucket_ = PathBucket::Refraction;
        }
    }

    // NEE's side rule as the light tree reads it: light from behind the surface counts only where it transmits.
    static LightReceiver receiverOf(const SurfaceVertex& surface) {
        return {surface.at.shading.position, surface.woAbove ? surface.at.geoNormal : -surface.at.geoNormal, transmits(surface.closure)};
    }

    // A passed-through or failed draw continues no density, so the vertex is NEE's parent only; a drawn one is the next hit's too.
    void addSurfaceVertex(const SurfaceVertex& surface, const SurfaceGuide& guide, SurfaceDraw& draw) {
        draw.vertex = addVertex(receiverOf(surface), draw.pdf, draw.delta);
        PathVertex& vertex = vertexAt(draw.vertex);
        if (draw.resampledPdf.has_value()) {
            vertex.drawPdf = *draw.resampledPdf;
        }
        if (training_ && draw.sample.has_value()) {
            vertex.wo = surface.wo;
            vertex.normal = surface.frame[2];
            vertex.roughness = draw.sample->type == LobeType::Diffuse ? 1.0F : surface.inputs.specularRoughness;
            vertex.eta = 1.0F / draw.bend;
        }
        if (guide.guided) {
            vertex.guidedBegin = draw.guidedBegin;
            vertex.guidedEnd = draw.guidedEnd;
            vertex.mix = draw.mix;
            vertex.crosses = draw.crosses;
        }
    }

    // Appends the light as a candidate by the BSDF's closed-form lobes toward it, its interfaces' costly walks left to the one kept.
    void weighSurfaceLight(const SurfaceVertex& surface, const SurfaceGuide& guide, const SurfaceDraw& draw, const Sampler& legs,
                           const LightSample& light) {
        // A light across the surface reaches wo only through a refracting interface: only then is the far side worth evaluating.
        const bool farSide = (glm::dot(light.direction, surface.at.geoNormal) > 0.0F) != surface.woAbove;
        if (farSide && !transmits(surface.closure)) {
            return;
        }
        const std::size_t ordersBegin = graph_.orders.size();
        // Every candidate replays one walk between facets, as the kept one's evaluation does; the stream goes on past it.
        streams_.walk = legs;
        profiled(tag_, Zone::BsdfEvaluation, [&] {
            closedFormOrders(surface.closure, light.direction * surface.frame, draw.revisit, streams_.walk, graph_.orders);
        });
        const ContinuationMix mix = surfaceMix(guide, light.direction);
        const std::span<const WalkOrder> orders{graph_.orders.data() + ordersBegin, graph_.orders.size() - ordersBegin};
        const float weight = channelMean(expectedOrders(orders, farSide, light.pdf, mix) * throughput_ * light.estimate) / light.pdf;
        graph_.orders.resize(ordersBegin);
        if (weight > 0.0F) {
            candidates_.push_back({light, weight, mix, farSide});
        }
    }

    // NEE: resample a light by its unshadowed light here, append it unweighted if unoccluded. Fired whatever lobe the draw took.
    void addSurfaceNee(const Segment& segment, const SurfaceVertex& surface, const SurfaceGuide& guide, const SurfaceDraw& draw) {
        const Sampler legs = streams_.walk;
        const std::optional<ResampledLight> drawn =
            resampleLight(receiverOf(surface), [&](const LightSample& light) { weighSurfaceLight(surface, guide, draw, legs, light); });
        if (!drawn) {
            return;
        }
        const LightSample& light = drawn->candidate.light;
        const bool farSide = drawn->candidate.farSide;
        // One evaluation for the value and per-lobe split, each lobe cosine-weighted about its own normal, its orders kept for MIS.
        const std::size_t ordersBegin = graph_.orders.size();
        const BsdfEval value = profiled(tag_, Zone::BsdfEvaluation, [&] {
            return evaluateForLight(surface.closure, light.direction * surface.frame, draw.revisit, legs, streams_.walk, graph_.orders);
        });
        const SampledSpectrum bsdfValue = farSide ? value.transmission : value.diffuse + value.specular;
        const std::size_t nodes = graph_.lights.size();
        if (maxChannel(bsdfValue) > 0.0F) {
            const SampledSpectrum radiance = profiled(tag_, Zone::LightSampling, [&] { return pass_.lights.radianceOf(light, lambda_); });
            const Ray shadowRay = shadowRayTo(surface.at, light, farSide != surface.woAbove);
            ++rays_.shadow;
            const SampledSpectrum visibility =
                transmittanceAlong(shadowRay, pass_.scene, lambda_, heroLane_, shadowMedium(segment, surface, farSide), rays_.shadow, tag_);
            if (bounce_ == 0) {
                recordShadow(bsdfValue * throughput_ * radiance / light.pdf * drawn->scale, visibility);
            }
            if (!isBlack(visibility)) {
                // Deeper bounces keep the sticky bucket; only the primary walk's boundary takes direct light past bounce 0.
                const Route route = bounce_ > 0 ? Route::Bucket : farSide ? Route::DirectRefraction : Route::DirectLobes;
                graph_.lights.push_back({LightTechnique::SurfaceNee, draw.vertex,
                                         visibility * throughput_ * radiance / light.pdf * drawn->scale, light.pdf, 0.0F, farSide,
                                         ordersBegin, graph_.orders.size(), route, pathBucket_, primaryWalk_ >= 0,
                                         drawn->candidate.mix});
            }
        }
        // Orders no node took: dropped, so the buffer holds only what the evaluation reads.
        if (graph_.lights.size() == nodes) {
            graph_.orders.resize(ordersBegin);
        }
    }

    // pbrt's SpawnRayTo: re-formed from the offset origin to the sampled point, which a back-off along wi cannot reach.
    static Ray shadowRayTo(const SurfaceHit& at, const LightSample& light, bool above) {
        const glm::vec3 origin = spawnOrigin(at.triangle, at.hit.u, at.hit.v, at.geoNormal, above);
        // The environment's point is at infinity.
        if (!(light.distance < std::numeric_limits<float>::max())) {
            return {origin, light.direction, 0.0F, light.distance * (1.0F - kShadowDistanceEpsilon)};
        }
        const glm::vec3 toLight = (at.shading.position - origin) + (light.direction * light.distance);
        const float distance = glm::length(toLight);
        return {origin, toLight / distance, 0.0F, distance * (1.0F - kShadowDistanceEpsilon)};
    }

    // Across a bulk boundary the shadow ray is in the interior it enters or the one enclosing it; else in this side's.
    [[nodiscard]] ShadowMedium shadowMedium(const Segment& segment, const SurfaceVertex& surface, bool farSide) const {
        if (!farSide || !surface.bulk) {
            return mediumHere(segment.medium);
        }
        if (surface.interior) {
            return {&*surface.interior, indexAt(bulkIndexOf(surface.inputs), heroNm_)};
        }
        return {surface.ambient != nullptr ? &surface.ambient->medium : nullptr, surface.ambientIor};
    }

    // The continuation's MIS density toward w, guided or not: both sides of manifold NEE's MIS read this one function of the start.
    [[nodiscard]] float continuationDensity(const SurfaceVertex& surface, const SurfaceGuide& guide, const glm::vec3& w) const {
        const WalkOrder order = firstOrder(surface.closure, w * surface.frame);
        return surfaceMix(guide, w).density(order.exits.pdf, order.closed.pdf);
    }

    // Manifold NEE: light through a chain of casters, this vertex's every lobe evaluated toward it.
    void addSurfaceManifoldNee(const SurfaceVertex& surface, const SurfaceGuide& guide, const SurfaceDraw& draw, const ManifoldFiring& firing) {
        if (!firing.start || !walkFires(firing.odds)) {
            return;
        }
        const ProfileScope manifoldScope(tag_, Zone::ManifoldNee);
        const std::optional<ManifoldLight> chain =
            sampleManifoldLight(manifold_, *firing.start, mediumStack_, pass_.settings.maxBounces - bounce_, throughput_, heroLane_,
                                streams_.manifold, scratch_, rays_);
        if (!chain) {
            return;
        }
        const bool farSide = (glm::dot(chain->direction, surface.at.geoNormal) > 0.0F) != surface.woAbove;
        if (farSide && !transmits(surface.closure)) {
            return;
        }
        const std::size_t ordersBegin = graph_.orders.size();
        const BsdfEval value = profiled(tag_, Zone::BsdfEvaluation, [&] {
            return evaluateBsdfSplit(surface.closure, chain->direction * surface.frame, draw.revisit, streams_.manifold);
        });
        graph_.orders.push_back({value, {}, SampledSpectrum(1.0F)});
        const Route route = bounce_ > 0                   ? Route::Bucket
                            : farSide || chain->refracts ? Route::DirectRefraction
                                                         : Route::IndirectLobes;
        graph_.lights.push_back({LightTechnique::Manifold, draw.vertex, throughput_ * chain->radiance / firing.odds, firing.odds * chain->density,
                                 0.0F, farSide, ordersBegin, ordersBegin + 1, route, chainBucket(chain->refracts), false, {}, false,
                                 continuationDensity(surface, guide, chain->direction) * chain->odds});
    }

    // Weighs the throughput by the draw, crosses its boundary, plays roulette and spawns the next ray.
    bool continueFromSurface(const SurfaceVertex& surface, const SurfaceGuide& guide, const SurfaceDraw& draw, const BsdfSample& sample,
                             const ManifoldFiring& firing) {
        // A window's undeviated transmission is a null vertex: MIS keeps the last scattering vertex, whose density this ray still carries.
        if (draw.continues) {
            misParent_ = draw.vertex;
            extendChain(surface, guide, draw, sample, firing);
        }
        const SampledSpectrum weight = draw.crosses ? sample.transmitWeight : sample.throughputWeight - sample.transmitWeight;
        // E[f cos / pdf] is the albedo; a lobe denser than 1/pixel solid angle stays open as a delta, as does a walk until its exit.
        if (featurePending_) {
            if (sample.delta || sample.lobePdf * primary_.pixelSolidAngle >= 1.0F || draw.entersWalk || draw.walkReflects) {
                featureWeight_ *= weight;
            } else {
                recordFeatures(featureWeight_ * weight, surface.frame[2]);
            }
        }
        if (isBlack(weight)) {
            return false;
        }
        if (draw.crosses && surface.bulk) {
            crossBoundary(surface, draw.bend);
        }
        throughput_ *= weight;
        if (draw.unguided.has_value()) {
            const BsdfSample& unguided = *draw.unguided;
            rouletteCorrection_ *= laneRatio(draw.crosses ? unguided.transmitWeight : unguided.throughputWeight - unguided.transmitWeight, weight);
        }
        if (!survivesRoulette(draw.walkReflects)) {
            return false;
        }
        // A boundary reflection inside a walk is part of that walk's one bounce.
        if (draw.walkReflects) {
            --bounce_;
        }
        PathVertex& vertex = vertexAt(draw.vertex);
        vertex.throughput = throughput_;
        if (sample.passThrough) {
            vertex.wi = glm::normalize(ray_.dir);
            continuePast(surface.at.hit.t);
            return true;
        }
        vertex.wi = draw.wi;
        leaveSurface(surface, draw, sample);
        return true;
    }

    // A drawn lobe anchors a chain where manifold NEE may run; a caster's delta extends it; any other delta ends it.
    void extendChain(const SurfaceVertex& surface, const SurfaceGuide& guide, const SurfaceDraw& draw, const BsdfSample& sample,
                     const ManifoldFiring& firing) {
        if (!sample.delta) {
            anchorChain(firing.start, draw.wi, firing.start ? continuationDensity(surface, guide, draw.wi) : 0.0F, firing.odds);
        } else if (pass_.casters.isCaster[surface.at.instance] != 0) {
            const bool refract = sample.type == LobeType::Transmission;
            chainPdf_ *= deltaOdds(surface.closure.facet, refract);
            scratch_.chain.push_back({surface.at.hit.triangle(), surface.at.hit.u, surface.at.hit.v, refract});
        } else {
            anchorChain(std::nullopt, draw.wi, 0.0F, 0.0F);
        }
    }

    // A bulk ray enters or leaves its interior exactly when it crosses the surface; a thin wall has no interior to enter.
    void crossBoundary(const SurfaceVertex& surface, float bend) {
        const int instance = surface.at.triangle.instanceIndex;
        if (surface.interior) {
            mediumStack_.push_back({instance, *surface.interior, bulkIndexOf(surface.inputs)});
        } else {
            leaveInterior(instance);
        }
        // The (etaI/etaT)^2 the crossing's lobe weighed by, undone for roulette: a change of units, not light lost.
        etaScale_ /= bend * bend;
    }

    void leaveSurface(const SurfaceVertex& surface, const SurfaceDraw& draw, const BsdfSample& sample) {
        const SurfaceHit& at = surface.at;
        // The cone through the shading normal facing the ray, curvature signed on the ray's side: convex spreads it, concave focuses it.
        const glm::vec3 incident = glm::normalize(ray_.dir);
        const glm::vec3& normal = surface.frame[2];
        const glm::vec3 facing = glm::dot(incident, normal) < 0.0F ? normal : -normal;
        const float curvature = glm::dot(incident, at.shading.normal) < 0.0F ? meanCurvature(at.triangle) : -meanCurvature(at.triangle);
        coneSpread_ = scatteredSpread(coneSpread_, at.width, incident, draw.wi, facing, curvature, draw.bend,
                                      sample.delta ? 0.0F : pass_.invSamples / sample.pdf);
        coneWidth_ = at.width;
        // On wi's side for every lobe: an unmirrored terminator lift desynced the medium stack on 0.93% of cornell's glass entries.
        spawn(spawnOrigin(at.triangle, at.hit.u, at.hit.v, at.geoNormal, glm::dot(draw.wi, at.geoNormal) > 0.0F), draw.wi);
    }

    const PassContext& pass_;
    const PrimarySample& primary_;
    SampleStreams& streams_;
    const SampledWavelengths& lambda_;
    std::vector<MediumEntry>& mediumStack_;
    PathGraph& graph_;
    std::vector<LightCandidate>& candidates_;
    ManifoldScratch& scratch_;
    ChunkGuide* guide_;
    pathtracer::debug::RayCounts& rays_;
    ProfileTag* tag_;
    ManifoldContext manifold_;
    bool training_;
    TraceResult result_;
    Ray ray_;
    int bounce_ = 0;
    // Radiance per lane at the path's wavelengths; every lane is projected onto scene RGB through the sensor as it is recorded.
    SampledSpectrum throughput_{1.0F};
    // Each lane's odds of being the hero, given the walks so far (Wilkie et al. 2014): lane 0 draws them all, so its stratification lasts.
    SampledSpectrum laneOdds_{1.0F / kSpectrumSamples};
    // Herholz et al. 2025 eq. 18: BSDF sampling's weight over the drawn one at each guided vertex, so roulette reads its albedo product.
    SampledSpectrum rouletteCorrection_{1.0F};
    // (n_here / n_camera)^2: the inverse of the radiance compression the throughput carries across bulk boundaries (Veach 1997 5.2).
    float etaScale_ = 1.0F;
    // The ray cone (Amanatides 1984): width at ray_.origin, spread^2 one sample's solid angle; a pinhole's starts at width 0.
    float coneWidth_ = 0.0F;
    float coneSpread_;
    // Where the ray's current segment began: a ray continued past an absent surface or through a window keeps its origin.
    float segmentStart_ = 0.0F;
    std::optional<PathBucket> pathBucket_;  // unset until bounce 0 successfully samples a lobe
    // The lane this path committed to at a dispersive interface, and its wavelength; unset, every lane follows the path.
    std::optional<int> heroLane_;
    std::optional<float> heroNm_;
    // The instance whose walk bounce 0 entered, -1 once left: NEE at that walk's boundary is direct subsurface light.
    int primaryWalk_ = -1;
    // The ray leaving that walk, until its next vertex: its emitter or sky hit is direct subsurface light too.
    bool leftPrimaryWalk_ = false;
    // The vertex whose drawn continuation the current ray is: a hit's MIS weighs against NEE from its shading position.
    int misParent_ = 0;
    // The chain since the vertex manifold NEE last could run at: its start, depth limit, continuation, density and firing odds there.
    std::optional<ManifoldStart> chainStart_;
    int chainLimit_ = 0;
    glm::vec3 chainDirection_{0.0F};
    float chainPdf_ = 0.0F;
    float chainFiring_ = 0.0F;
    // Denoiser features (OIDN): followed through deltas and sub-pixel lobes to the first rough vertex, apart from the throughput.
    SampledSpectrum featureWeight_{1.0F};
    float featureSurvival_ = 1.0F;  // 1 / Russian roulette's continuation odds while the chain is open, so both features stay unbiased
    bool featurePending_;
};

}  // namespace

PathTraceResult makePathTraceResult(int width, int height, int replicates) {
    PathTraceResult result;
    for (int i = 0; i < static_cast<int>(pathtracer::debug::AovId::Count); ++i) {
        const auto aov = static_cast<pathtracer::debug::AovId>(i);
        if (const pathtracer::debug::PathTracedLane lane = pathtracer::debug::pathTracedLane(aov)) {
            result.*lane = pathtracer::gfx::makeImage(width, height, pathtracer::debug::aovChannels(aov));
        }
    }
    for (const pathtracer::debug::PathTracedLane lane : pathtracer::debug::kDenoiseFeatureLanes) {
        result.*lane = pathtracer::gfx::makeImage(width, height, pathtracer::gfx::kRgbChannels);
    }
    for (const pathtracer::debug::PathTracedLane lane : pathtracer::debug::kShadowLanes) {
        result.*lane = pathtracer::gfx::makeImage(width, height, pathtracer::gfx::kScalarChannels);
    }
    result.replicateColour.assign(static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * replicateStride(replicates), 0.0F);
    result.replicates = replicates;
    result.texelSamples.assign(static_cast<std::size_t>(width) * static_cast<std::size_t>(height), 0);
    return result;
}

namespace {

// How a pass places its samples: on the film through the filter, or on the sphere through a compound-eye facet's lobe.
struct PrimarySampling {
    const Camera& camera;
    pathtracer::gfx::PixelLattice lattice;
    glm::vec2 frame;          // the film in column pitches: its ratio is the aspect once rows sit closer than columns
    Camera::ViewBasis basis;  // constant for the pass, so built once rather than per ray
    float estimateSamples;    // samples in a pixel's estimate; unbounded N as Sampler's
    glm::mat2 ndcPerStratum;
    glm::mat2 ndcPerPixel;  // a pixel's solid angle is what a mirror lobe must undercut to stay open in the feature chain
    float kappa;            // the facet lobe's concentration, 0 for a film
    float lobeSolidAngle;
};

PrimarySampling primarySampling(const Camera& camera, int width, int height, float estimateSamples) {
    const pathtracer::gfx::PixelLattice lattice = camera.pixelLattice();
    const glm::vec2 frame = pathtracer::gfx::frameExtent(lattice, width, height);
    // Sample spacing pixelSide/sqrt(N) (pbrt-v4's differential scale), so prefilter blur vanishes as N grows.
    const float strataPerAxis = std::sqrt(estimateSamples) / pathtracer::gfx::pixelSide(lattice);
    // A compound-eye facet's angular sensitivity replaces the film filter: each sample is drawn from its lobe about the pixel's axis.
    const float acceptance = camera.acceptanceAngleDegrees();
    const float kappa = acceptance > 0.0F ? acceptanceConcentration(acceptance) : 0.0F;
    return {.camera = camera,
            .lattice = lattice,
            .frame = frame,
            .basis = camera.viewBasis(frame.x / frame.y),
            .estimateSamples = estimateSamples,
            // d(ndc) across that spacing: two NDC units span the film, and +Y flips because row 0 is the top.
            .ndcPerStratum = glm::mat2(2.0F / (frame.x * strataPerAxis), 0.0F, 0.0F, -2.0F / (frame.y * strataPerAxis)),
            .ndcPerPixel = pathtracer::gfx::ndcPerPixel(lattice, frame),
            .kappa = kappa,
            .lobeSolidAngle = kappa > 0.0F ? acceptanceSolidAngle(kappa) : 0.0F};
}

// Nullopt is a sample outside a fisheye's image circle, where no ray exists. axis is the pixel's facet axis, read only by a facet.
std::optional<PrimarySample> drawPrimary(const PrimarySampling& sampling, glm::vec2 centre, const std::optional<Camera::RayDifferential>& axis,
                                         glm::vec2 placement, bool wantsSolidAngle) {
    if (sampling.kappa > 0.0F) {
        if (!axis) {
            return std::nullopt;
        }
        const AcceptanceSample facet = sampleAcceptance(axis->ray.dir, sampling.kappa, placement);
        Ray ray = axis->ray;
        ray.dir = facet.dir;
        // Each sample's share of the lobe, 1 / (N pdf) sr (Suykens & Willems 2001), at most the whole sphere.
        return PrimarySample{ray, spreadAcross(facet.dir, lobeSpread(0.0F, 1.0F / (sampling.estimateSamples * facet.pdf))),
                             wantsSolidAngle ? sampling.lobeSolidAngle : 0.0F};
    }
    // Reaches past the frame: rectilinear extrapolates, fisheye is rayless past its circle, lat-long wraps seam, pole.
    const glm::vec2 ndc = pathtracer::gfx::filmToNdc(centre + sampleFilmOffset(sampling.lattice, placement), sampling.frame);
    const std::optional<Camera::RayDifferential> primary = sampling.camera.primaryRayDifferential(sampling.basis, ndc.x, ndc.y);
    if (!primary) {
        return std::nullopt;
    }
    return PrimarySample{primary->ray, primary->dirPerNdc * sampling.ndcPerStratum,
                         wantsSolidAngle ? pixelSolidAngle(primary->dirPerNdc, sampling.ndcPerPixel) : 0.0F};
}

// Replicated RQMC: pass p draws from replicate p mod K at its position p div K, so each replicate is a prefix of its own sequence.
struct Replicate {
    std::uint32_t seed;
    int base;
    int count;
};

Replicate replicateOf(std::uint32_t scrambleSeed, int sampleBase, int sampleCount, const PathTraceSettings& settings) {
    const int pass = sampleBase / settings.samplesPerPass;
    return {replicateSeed(scrambleSeed, pass % settings.replicates), (pass / settings.replicates) * settings.samplesPerPass,
            sampleCount > 0 ? (sampleCount + settings.replicates - 1) / settings.replicates : sampleCount};
}

// The sample's every stream past its placement, each under its own scramble: dimensions taken from path would shift every later one.
SampleStreams streamsOf(const Sampler& path, const LightSet& lights) {
    Sampler ao = path.stream(kAoSeedOffset);
    Sampler fresnel = path.stream(kFresnelSeedOffset);
    // The hero's CDF position in the scene's wavelength density, stratified over the pixel's samples like any first dimension.
    Sampler wavelength = path.stream(kWavelengthSeedOffset);
    return {.path = path,
            .volume = path.stream(kVolumeSeedOffset),
            .walk = path.stream(kWalkSeedOffset),
            .guide = path.stream(kGuideSeedOffset),
            .manifold = path.stream(kManifoldSeedOffset),
            .ao = ao.next2D(),
            .fresnel = fresnel.next2D(),
            .lambda = sampleWavelengths(wavelength.next1D(), lights.wavelengthPdf())};
}

// A pass's work: what its chunks read beside what its paths do.
struct PassWork {
    const PassContext& paths;
    const PrimarySampling& sampling;
    Replicate replicate;
    int width;
    std::size_t interiors;
    const std::atomic<std::uint64_t>& generation;
    std::uint64_t requestedGeneration;

    // A newer request makes this pass stale: the caller discards it whole.
    [[nodiscard]] bool superseded() const { return generation.load(std::memory_order_relaxed) != requestedGeneration; }
};

// Writes one texel's lane means over the pass's samples.
template <bool kProfiling>
void renderTexel(const PassWork& work, int x, int y, ChunkScratch& chunk, ProfileTag* tag, PathTraceResult& out) {
    const PassContext& pass = work.paths;
    const PrimarySampling& sampling = work.sampling;
    const Replicate& replicate = work.replicate;
    const glm::vec2 centre = pathtracer::gfx::pixelCentre(sampling.lattice, x, y);
    // The facet's optical axis, once per pixel; nullopt past a fisheye's image circle, where the facet sees nothing.
    const glm::vec2 centreNdc = pathtracer::gfx::filmToNdc(centre, sampling.frame);
    const std::optional<Camera::RayDifferential> axis =
        sampling.kappa > 0.0F ? sampling.camera.primaryRayDifferential(sampling.basis, centreNdc.x, centreNdc.y) : std::nullopt;
    TraceResult sum;
    for (int s = 0; s < pass.settings.samplesPerPass; ++s) {
        std::optional<ProfileScope> setupScope(std::in_place, tag, Zone::SampleSetup);
        // base + s is this sample's position in its replicate's sequence: it must advance across passes to stratify.
        Sampler sampler(x, y, replicate.base + s, replicate.count, replicate.seed);
        // Dimension set 0 places the sample.
        const glm::vec2 placement = sampler.next2D();
        const std::optional<PrimarySample> primary = drawPrimary(sampling, centre, axis, placement, pass.settings.denoiseFeatures);
        if (!primary) {
            continue;  // no ray exists, so every lane reads zero for it
        }
        SampleStreams streams = streamsOf(sampler, pass.lights);
        setupScope.reset();
        const TraceResult traced = PathTrace<kProfiling>(pass, *primary, streams, chunk, tag).trace();
        std::apply([&](const auto&... lane) { ((sum.*lane.first += traced.*lane.first), ...); }, kTraceLanes);
    }
    // Unit weights make the estimate the plain mean.
    const auto samples = static_cast<float>(pass.settings.samplesPerPass);
    std::apply([&](const auto&... lane) { (writeMean(out.*lane.second, x, y, sum.*lane.first, samples), ...); }, kTraceLanes);
}

// Each instance is in a path's medium stack at most once, so the instances that may bound an interior are its exact capacity.
std::size_t interiorCapacity(const std::vector<MeshInstance>& instances) {
    return static_cast<std::size_t>(std::count_if(instances.begin(), instances.end(), [](const MeshInstance& instance) {
        const Material& material = instance.material;
        return !material.geometryThinWalled &&
               (!isConstant(material.transmissionWeight, 0.0F) || !isConstant(material.subsurfaceWeight, 0.0F));
    }));
}

// Marks the worker's profiler tag for as long as it runs a chunk.
class ChunkProfile {
public:
    explicit ChunkProfile(ProfileTag* tag) : tag_(tag) { pathtracer::debug::enterChunk(tag_); }
    ~ChunkProfile() { pathtracer::debug::leaveChunk(tag_); }
    ChunkProfile(const ChunkProfile&) = delete;
    ChunkProfile& operator=(const ChunkProfile&) = delete;
    ChunkProfile(ChunkProfile&&) = delete;
    ChunkProfile& operator=(ChunkProfile&&) = delete;

private:
    ProfileTag* tag_;
};

// One worker owns one chunk: filter importance sampling keeps each sample in its own pixel's estimate, so chunks share no work.
template <bool kProfiling>
void renderChunk(const PassWork& work, std::span<const std::uint32_t> texels, ChunkScratch& chunk, ProfileTag* tag,
                 pathtracer::debug::PassStats& stats, PathTraceResult& out) {
    const ChunkProfile chunkProfile(tag);
    for (const std::uint32_t texel : texels) {
        // Checked per texel, so a stale pass stops within one path however large the chunk.
        if (work.superseded()) {
            stats.addCancelledChunk(chunk.rays);  // its rays were paid for, so a cancelled pass must not read as a short one
            return;
        }
        const int x = static_cast<int>(texel % static_cast<std::uint32_t>(work.width));
        const int y = static_cast<int>(texel / static_cast<std::uint32_t>(work.width));
        renderTexel<kProfiling>(work, x, y, chunk, tag, out);
    }
    stats.addChunk(chunk.rays);
}

// Runs the chunks, trains the guide on a completed pass and reports the dispatch; profiler is null unless this pass is sampled.
template <typename RenderChunk>
void dispatchPass(const PassWork& work, int chunks, const RenderChunk& runChunk, GuideField* trained, pathtracer::debug::Profiler* profiler,
                  ThreadPool& threadPool, pathtracer::debug::PassStats& stats) {
    using Milliseconds = std::chrono::duration<double, std::milli>;
    const auto start = std::chrono::steady_clock::now();
    if (profiler != nullptr) {
        threadPool.parallelFor(chunks, [&](int chunk) { runChunk.template operator()<true>(chunk); });
    } else {
        threadPool.parallelFor(chunks, [&](int chunk) { runChunk.template operator()<false>(chunk); });
    }
    const auto end = std::chrono::steady_clock::now();
    stats.setCoreUse(threadPool.lastCoreUse());
    std::shared_ptr<const pathtracer::debug::ProfileTally> tally = profiler != nullptr ? profiler->endDispatch() : nullptr;
    // A stale pass is discarded whole, and its accumulation's guide with it, so only a completed pass trains.
    if (trained != nullptr && !work.superseded()) {
        trainGuide(*trained);
    }
    stats.setDispatch(Milliseconds(end - start).count(), Milliseconds(std::chrono::steady_clock::now() - end).count(), std::move(tally));
}

}  // namespace

void renderPathTraced(const Camera& camera, const EmbreeAccel& accel,
                       const SceneTriangles& triangles,
                       const std::vector<MeshInstance>& instances,
                       const std::vector<int>& instanceLightIndex, const LightSet& lights, const VolumeSet& volumes, PathGuide& guide,
                       int width, int height, std::span<const std::uint32_t> texels, bool showSky, const PathTraceSettings& settings,
                       std::uint32_t scrambleSeed, int sampleBase, int sampleCount,
                       const std::atomic<std::uint64_t>& generation,
                       std::uint64_t requestedGeneration, ThreadPool& threadPool,
                       pathtracer::debug::PassStats& stats, PathTraceResult& out) {
    const PrimarySampling sampling =
        primarySampling(camera, width, height, static_cast<float>(std::max(sampleCount, sampleBase + settings.samplesPerPass)));
    out.wrapsHorizontally = wrapsHorizontally(sampling.basis.lens.projection);
    out.pixelLattice = sampling.lattice;
    // Chunks of the list, not of the frame: as texels converge the work left stays split over the pool, wherever it lies.
    const std::vector<int> chunkBounds = pathTraceChunkBounds(static_cast<int>(texels.size()), threadPool.threadCount());
    const std::vector<std::uint8_t> mayPassThrough = passThroughInstances(instances);
    // The casters manifold NEE walks through: none, and no vertex walks, so a scene without them traces exactly as before.
    const CasterSet casters = buildCasterSet(triangles, instances);
    const PassThroughScene scene{accel, triangles, instances, mayPassThrough,
                                 std::any_of(mayPassThrough.begin(), mayPassThrough.end(), [](std::uint8_t may) { return may != 0; }),
                                 volumes};
    const PassContext pass{scene, instanceLightIndex, lights, casters, settings, showSky, 1.0F / sampling.estimateSamples};
    const PassWork work{pass,  sampling, replicateOf(scrambleSeed, sampleBase, sampleCount, settings), width, interiorCapacity(instances),
                        generation, requestedGeneration};
    const bool guiding = settings.guideProbability > 0.0F;
    // The field learns from the budget's first half and the rest draw from it frozen (Muller et al. 2017's schedule); unbounded, always.
    const bool training = guiding && (sampleCount <= 0 || 2 * sampleBase < sampleCount);
    GuideField& guideField = guide.field();
    // One record buffer per chunk: concatenated in chunk order they are the texel order, whatever thread ran each chunk.
    if (guiding) {
        guideField.chunks.resize(chunkBounds.size() - 1);
    }
    pathtracer::debug::Profiler* const profiler = stats.profiler();
    const bool profiling = profiler != nullptr && profiler->beginDispatch();
    const auto runChunk = [&]<bool kProfiling>(int chunkIndex) {
        const auto index = static_cast<std::size_t>(chunkIndex);
        // Stack-local, not thread_local: zeroed by construction, so the reset boundary is the chunk boundary with no bookkeeping.
        ChunkScratch chunk;
        chunk.mediumStack.reserve(work.interiors);
        if (guiding) {
            chunk.guide.emplace(guideField.field, settings.guideProbability, training, guideField.chunks[index]);
        }
        const auto begin = static_cast<std::size_t>(chunkBounds[index]);
        const auto end = static_cast<std::size_t>(chunkBounds[index + 1]);
        renderChunk<kProfiling>(work, texels.subspan(begin, end - begin), chunk, kProfiling ? profiler->tag(ThreadPool::currentWorker()) : nullptr,
                                stats, out);
    };
    dispatchPass(work, static_cast<int>(chunkBounds.size()) - 1, runChunk, training ? &guideField : nullptr, profiling ? profiler : nullptr,
                 threadPool, stats);
}

}  // namespace pathtracer::scene
