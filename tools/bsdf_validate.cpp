// Upper-bound checks on scene::bsdf: the combined pdf never exceeds the lobe-selection mass, no furnace returns more energy than it got.

#include <array>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#include <glm/glm.hpp>

#include "check.h"
#include "conductor_reference.h"
#include "fixtures.h"
#include "microfacet_quadrature.h"
#include "parallel.h"
#include "pathtracer/scene/bsdf.h"
#include "pathtracer/scene/cie.h"
#include "pathtracer/scene/fresnel_dielectric.h"
#include "pathtracer/scene/sampler.h"

#include "stats.h"

namespace {

using pathtracer::scene::Rgb;
using pathtracer::scene::SampledSpectrum;
using pathtracer::scene::Constant;
using pathtracer::scene::OpenPbrInputs;
using Surface = OpenPbrInputs<Constant>;
using tools::stats::simpson;

using tools::fixtures::kPi;
using tools::fixtures::sampleUniformHemisphere;
using tools::reference::cosineAverageFresnel;
using tools::reference::kMuBar;
using tools::reference::referenceF82;

constexpr double kPiDouble = tools::quadrature::kPi;

using tools::check::finish;

// Table accuracies the Exact checks assert, shared so a furnace's floor is the same bound: a row's floor sums its stacked lobes'.
constexpr double kAlbedoRoughnessAxisBound = 1e-3;  // albedo_table_interpolation, roughness axis with mu on nodes
constexpr double kAlbedoMuAxisBound = 3.7e-3;       // albedo_table_interpolation, mu axis with roughness on nodes
// Bilinear error splits as (I - I_r) + I_r (I - I_mu) with |I_r| = 1, so an off-node read is within the sum of the two axis bounds.
constexpr double kAlbedoTableBound = kAlbedoRoughnessAxisBound + kAlbedoMuAxisBound;
// glossy_diffuse_albedo_scaling: the escape table's trilinear read at 32 x 64 x 64 dominates; the references are exact to ~1e-9.
constexpr double kEscapeTableBound = 2e-3;
// fuzz_ltc_normalisation: the LTC's integral against E_fuzz, Simpson resolving its grazing lobe at the smallest roughness swept.
constexpr double kFuzzTableBound = 2e-3;
// filmed_albedo_matches_lobe: the kernel rule's order-8 residual plus its bilinear blend across the 32 x 32 grid.
constexpr double kKernelTableBound = 3e-3;
// anisotropic_albedo_matches_lobe: the 4D rule's order-8 residual plus its quadrilinear blend over (r, a, sqrt(mu), phi).
constexpr double kAnisoTableBound = 3e-3;
constexpr double kEonFitBound = 1e-3;       // eon.cpp's quartic E_FON fit, within 0.1% of the exact form (Portsmouth et al. 2025, eq. 14)

// OpenPBR inputs over a white base, worst case for albedo, edited by the caller and resolved as a hit resolves them.
template <typename Edit>
Surface paramsWith(Edit edit) {
    Surface inputs;
    inputs.baseColor = Rgb(1.0F);
    edit(inputs);
    return inputs;
}

// The slabs' reflected Fresnel at a view cosine, through a closure facing the macro normal, as the Fresnel AOV reads it.
glm::vec3 viewFresnel(const Surface& inputs, float cosTheta) {
    return tools::fixtures::channels(pathtracer::scene::fresnelAtViewAngle(tools::fixtures::closureOf(inputs, glm::vec3(0.0F, 0.0F, 1.0F)), cosTheta));
}

// OpenPBR's thin film over the inputs: thin_film_weight, thin_film_thickness in micrometres, thin_film_ior.
Surface filmed(Surface inputs, float weight, float thicknessUm, float ior) {
    inputs.thinFilmWeight = weight;
    inputs.thinFilmThickness = thicknessUm;
    inputs.thinFilmIor = ior;
    return inputs;
}

// specular_color defaults to white, F82's no-dip Schlick edge, so a tinted metal is a strict extension of the swept coverage.
Surface makeParams(float roughness, float metallic, float transmission, float diffuseRoughness = 0.0F,
                      glm::vec3 specularColor = glm::vec3(1.0F)) {
    return paramsWith([&](OpenPbrInputs<Constant>& inputs) {
        inputs.specularRoughness = roughness;
        inputs.baseMetalness = metallic;
        inputs.transmissionWeight = transmission;
        inputs.baseDiffuseRoughness = diffuseRoughness;
        inputs.specularColor = Rgb(specularColor);
    });
}

// A coloured dark metal (base_color 0.5): F0 below 1, so its Kulla-Conty lobe and F82 correction both carry weight.
Surface makeColoredMetalParams(float roughness, glm::vec3 specularColor = glm::vec3(1.0F)) {
    return paramsWith([&](OpenPbrInputs<Constant>& inputs) {
        inputs.baseColor = Rgb(0.5F);
        inputs.baseMetalness = 1.0F;
        inputs.specularRoughness = roughness;
        inputs.specularColor = Rgb(specularColor);
    });
}

// The full evaluation on a fresh walk stream: equal streams draw equal walks, so Exact comparisons hold over the stochastic 2+ orders.
pathtracer::scene::BsdfEval evaluateSeeded(const pathtracer::scene::BsdfClosure& closure, const glm::vec3& wi) {
    pathtracer::scene::Sampler walk(0, 0, 0, 1, 1U);
    return pathtracer::scene::evaluateBsdfSplit(closure, wi, walk);
}

pathtracer::scene::BsdfEval evaluateSeeded(const Surface& params, const glm::vec3& wo, const glm::vec3& wi) {
    return evaluateSeeded(tools::fixtures::closureOf(params, wo), wi);
}

// One replicate of a density's integral over wo's hemisphere: `draws` uniform and `draws` of its own, balance-combined (Veach 1997 9.2).
template <typename Density, typename Draw>
double misDensityIntegral(int draws, std::uint32_t seed, Density density, Draw draw) {
    const double uniformPdf = 1.0 / (2.0 * kPiDouble);
    // The balance-heuristic denominator shared by both proposals: N q_uniform + N q_own.
    const auto combined = [&](double p) { return draws * (uniformPdf + p); };
    std::mt19937 rng(seed);
    double integral = 0.0;
    for (int i = 0; i < draws; ++i) {
        const double p = density(sampleUniformHemisphere(rng));
        integral += p / combined(p);
    }
    for (int i = 0; i < draws; ++i) {
        pathtracer::scene::Sampler sampler(0, 0, i, draws, seed);
        if (const std::optional<double> p = draw(sampler)) {
            integral += *p / combined(*p);
        }
    }
    return integral;
}

// A row's replicated integrals: their mean and standard error, the one-sided bound's inputs.
template <typename Density, typename Draw>
tools::stats::Welford replicatedDensityIntegral(tools::check::Context& ctx, const std::string& label, int draws, Density density, Draw draw) {
    tools::stats::Welford integral;
    for (const double replicate : tools::fixtures::replicated(ctx.threads(), ctx.subSeed(label), [&](std::uint64_t seed) {
             return misDensityIntegral(draws, static_cast<std::uint32_t>(seed), density, draw);
         })) {
        integral.add(replicate);
    }
    return integral;
}

// A density integrates to at most 1, so the row fails only when its lower confidence limit, mean - t SE one-sided at alpha, exceeds 1.
bool integratesToAtMostOne(const tools::stats::Welford& integral, double alpha) {
    return integral.mean() - (tools::stats::studentTTwoSided(2.0 * alpha, tools::stats::kReplicates - 1) * integral.standardError()) <= 1.0;
}

// pdfBsdf over wo's hemisphere by uniform directions, balance-combined with sampleBsdf's own draws and densities.
PT_CHECK(pdf_normalization, Slow, Statistical) {
    constexpr int kDraws = 1 << 10;  // per replicate
    const std::array<float, 4> roughnesses = {0.05F, 0.25F, 0.5F, 1.0F};
    const std::array<float, 2> metallics = {0.0F, 1.0F};
    const std::array<float, 4> ndotVs = {0.2F, 0.6F, 1.0F, -0.6F};
    const std::array<float, 3> diffuseRoughnesses = {0.0F, 0.5F, 1.0F};

    ctx.plan(static_cast<int>(roughnesses.size() * metallics.size() * ndotVs.size() * diffuseRoughnesses.size()));
    const double alpha = ctx.alpha();
    double worstIntegral = 0.0;
    for (const float roughness : roughnesses) {
        for (const float metallic : metallics) {
            for (const float diffuseRoughness : diffuseRoughnesses) {
                for (const float ndotV : ndotVs) {
                    char label[128];
                    std::snprintf(label, sizeof(label), "roughness %g metallic %g diffuseRoughness %g ndotV %g", static_cast<double>(roughness),
                                  static_cast<double>(metallic), static_cast<double>(diffuseRoughness), static_cast<double>(ndotV));
                    const Surface params = makeParams(roughness, metallic, 0.0F, diffuseRoughness);
                    const glm::vec3 wo(std::sqrt(std::max(0.0F, 1.0F - (ndotV * ndotV))), 0.0F, ndotV);
                    const tools::stats::Welford integral = replicatedDensityIntegral(
                        ctx, label, kDraws,
                        [&](glm::vec3 wi) {
                            // pdfBsdf mirrors wi into wo's hemisphere, so a below-surface wo has zero +z density; the draw flips to match.
                            wi.z = ndotV < 0.0F ? -wi.z : wi.z;
                            return static_cast<double>(tools::fixtures::pdfBsdf(params, wo, wi));
                        },
                        // sampleBsdf returns wi in woLocal's convention with the density it drew: no second pdfBsdf call, no mirroring.
                        [&](pathtracer::scene::Sampler& sampler) -> std::optional<double> {
                            const std::optional<pathtracer::scene::BsdfSample> sample = tools::fixtures::sampleBsdf(params, wo, sampler);
                            return sample ? std::optional<double>(sample->pdf) : std::nullopt;
                        });
                    worstIntegral = std::max(worstIntegral, integral.mean());
                    char detail[192];
                    std::snprintf(detail, sizeof(detail), "%s: integral %.5f +/- %.2e (SE), must not exceed 1", label, integral.mean(),
                                  integral.standardError());
                    PT_EXPECT(ctx, integratesToAtMostOne(integral, alpha), detail);
                }
            }
        }
    }
    std::cout << "bsdf_validate: pdf normalization, worst integral " << worstIntegral << '\n';
}

// sampleBsdf's density must equal pdfBsdf at the direction returned: exact, both being the same arithmetic over one closure.
PT_CHECK(sample_density_consistency, Slow, Exact) {
    constexpr int kSampleCount = 8000;
    constexpr std::uint32_t kSeed = 11;
    const std::array<float, 4> roughnesses = {0.05F, 0.25F, 0.5F, 1.0F};
    const std::array<float, 3> metallics = {0.0F, 0.5F, 1.0F};
    const std::array<float, 3> transmissions = {0.0F, 0.5F, 1.0F};
    const std::array<float, 3> diffuseRoughnesses = {0.0F, 0.5F, 1.0F};
    const std::array<float, 4> ndotVs = {0.2F, 0.6F, 1.0F, -0.6F};

    bool ok = true;
    long long compared = 0;
    for (float roughness : roughnesses) {
        for (float metallic : metallics) {
            for (float transmission : transmissions) {
                for (float diffuseRoughness : diffuseRoughnesses) {
                    for (float ndotV : ndotVs) {
                        const Surface params =
                            makeParams(roughness, metallic, transmission, diffuseRoughness);
                        const glm::vec3 wo(std::sqrt(std::max(0.0F, 1.0F - (ndotV * ndotV))), 0.0F,
                                            ndotV);
                        for (int i = 0; i < kSampleCount && ok; ++i) {
                            pathtracer::scene::Sampler sampler(0, 0, i, kSampleCount, kSeed);
                            const std::optional<pathtracer::scene::BsdfSample> sample =
                                tools::fixtures::sampleBsdf(params, wo, sampler);
                            if (!sample.has_value()) {
                                continue;
                            }
                            ++compared;
                            const float reevaluated =
                                tools::fixtures::pdfBsdf(params, wo, sample->wiLocal);
                            if (reevaluated == sample->pdf) {
                                continue;
                            }
                            std::cerr << "bsdf_validate: FAILED sample/pdf consistency at roughness="
                                      << roughness << " metallic=" << metallic
                                      << " transmission=" << transmission
                                      << " diffuseRoughness=" << diffuseRoughness
                                      << " ndotV=" << ndotV << " sample->pdf=" << sample->pdf
                                      << " pdfBsdf=" << reevaluated << '\n';
                            ok = false;
                        }
                    }
                }
            }
        }
    }
    std::cout << "bsdf_validate: sample/pdf consistency, " << compared
              << " sampled directions re-evaluated (exact equality)\n";
    finish(ctx, ok, "sample_density_consistency failed; see the rows above");
    return;
}

// One replicate's mean throughput at L0 = 1 over `draws` RQMC directions, in double: a float sum's ulp at 1e5 draws rivals the band.
glm::dvec3 furnaceLo(const Surface& params, const glm::vec3& wo, int draws, std::uint32_t seed) {
    glm::dvec3 accum(0.0);
    for (int i = 0; i < draws; ++i) {
        pathtracer::scene::Sampler sampler(0, 0, i, draws, seed);
        const std::optional<pathtracer::scene::BsdfSample> sample = tools::fixtures::sampleBsdf(params, wo, sampler);
        if (sample.has_value()) {
            accum += glm::dvec3(tools::fixtures::channels(sample->throughputWeight));
        }
    }
    return accum / static_cast<double>(draws);
}

float maxChannel(const glm::vec3& v) { return std::max({v.x, v.y, v.z}); }
float minChannel(const glm::vec3& v) { return std::min({v.x, v.y, v.z}); }

using Replicates = std::array<glm::dvec3, tools::stats::kReplicates>;

// Replicate means reduced per channel: the row's centre and standard error come from their spread alone (Owen 1997b replicated RQMC).
struct ChannelEstimate {
    glm::dvec3 mean;
    glm::dvec3 standardError;
};

ChannelEstimate channelEstimate(const Replicates& replicates) {
    std::array<tools::stats::Welford, 3> channels;
    for (const glm::dvec3& replicate : replicates) {
        for (int c = 0; c < 3; ++c) {
            channels[static_cast<std::size_t>(c)].add(replicate[c]);
        }
    }
    ChannelEstimate estimate{};
    for (int c = 0; c < 3; ++c) {
        estimate.mean[c] = channels[static_cast<std::size_t>(c)].mean();
        estimate.standardError[c] = channels[static_cast<std::size_t>(c)].standardError();
    }
    return estimate;
}

// A furnace row: kReplicates replicates of `draws` each, scrambled from the row label's sub-seed; a power of two completes a Sobol net.
ChannelEstimate furnace(tools::check::Context& ctx, const std::string& label, const Surface& params, const glm::vec3& wo, int draws) {
    return channelEstimate(tools::fixtures::replicated(ctx.threads(), ctx.subSeed(label), [&](std::uint64_t seed) {
        return furnaceLo(params, wo, draws, static_cast<std::uint32_t>(seed));
    }));
}

// The replicates' two-sided t quantile at a row's alpha, Sidak-split over its three channels.
double channelT(double rowAlpha) { return tools::stats::studentTTwoSided(tools::stats::sidak(rowAlpha, 3), tools::stats::kReplicates - 1); }

// A row's standard error: its replicates' with any walk table's it reads, a fixed draw of independent noise, in quadrature.
glm::dvec3 rowError(const ChannelEstimate& estimate, double tableError) {
    return glm::sqrt((estimate.standardError * estimate.standardError) + (tableError * tableError));
}

// Pass form, so a NaN fails: every channel within t SE + floor of `expected`, the floor a model residual an Exact check asserts.
bool withinBand(const ChannelEstimate& estimate, double expected, double t, double floor, double tableError = 0.0) {
    const glm::dvec3 half = (t * rowError(estimate, tableError)) + floor;
    return glm::all(glm::lessThanEqual(glm::abs(estimate.mean - expected), half));
}

// One-sided pass form: no channel's lower confidence limit, mean - t SE at the row's alpha Sidak-split over channels, above `bound`.
bool belowBound(const ChannelEstimate& estimate, double bound, double rowAlpha, double tableError = 0.0) {
    const double t = tools::stats::studentTTwoSided(2.0 * tools::stats::sidak(rowAlpha, 3), tools::stats::kReplicates - 1);
    return glm::all(glm::lessThanEqual(estimate.mean - (t * rowError(estimate, tableError)), glm::dvec3(bound)));
}

// One row's verdict line: the measured mean per channel against the expectation and the derived half-width.
std::string rowDetail(const std::string& label, const ChannelEstimate& estimate, double expected, double t, double floor, double tableError = 0.0) {
    const glm::dvec3 half = (t * rowError(estimate, tableError)) + floor;
    char detail[256];
    std::snprintf(detail, sizeof(detail), "%s: Lo (%.5f, %.5f, %.5f) vs %.4f +/- (%.2e, %.2e, %.2e)", label.c_str(), estimate.mean.x,
                  estimate.mean.y, estimate.mean.z, expected, half.x, half.y, half.z);
    return detail;
}

// One furnace row: a surface seen from wo, against 1 within t SE plus the summed table bounds of the lobes it stacks.
struct FurnaceRow {
    std::string label;
    Surface surface;
    glm::vec3 wo;
    double floor;
};

// Each row's replicated furnace as one assertion, the check's alpha Sidak-split over its rows by plan().
void expectFurnaceRows(tools::check::Context& ctx, const char* title, const std::vector<FurnaceRow>& rows, int draws) {
    ctx.plan(static_cast<int>(rows.size()));
    const double t = channelT(ctx.alpha());
    std::cout << "bsdf_validate: " << title << " (1.0 = energy conserved)\n";
    for (const FurnaceRow& row : rows) {
        const ChannelEstimate lo = furnace(ctx, row.label, row.surface, row.wo, draws);
        const double tableError = pathtracer::scene::walkTableError(tools::fixtures::closureOf(row.surface, row.wo));
        const std::string detail = rowDetail(row.label, lo, 1.0, t, row.floor, tableError);
        std::cout << "  " << detail << '\n';
        PT_EXPECT(ctx, withinBand(lo, 1.0, t, row.floor, tableError), detail);
    }
}

// wo at cosine mu in the xz plane.
glm::vec3 viewAt(float mu) { return {std::sqrt(std::max(0.0F, 1.0F - (mu * mu))), 0.0F, mu}; }

// Support coverage: every direction with BSDF value must carry mixture density (Veach 1997 9.2 unbiasedness); exact, not a tolerance.
PT_CHECK(strategy_coverage, Fast, Exact) {
    constexpr int kMuNodes = 16;
    constexpr int kPhiNodes = 8;
    // 64 independent walks per zero-density direction: a side split's gap had value on 1 to 4 of 64, which one fixed draw missed.
    constexpr std::uint32_t kWalkDraws = 64;
    constexpr float kBandStep = 1.0F / 248.0F;
    std::vector<float> roughnesses = {0.05F, 0.25F, 0.5F, 1.0F};
    for (float roughness = 0.12F; roughness <= 0.18F; roughness += kBandStep) {
        roughnesses.push_back(roughness);
    }
    const std::array<float, 7> iors = {1.063F, 1.2F, 1.33F, 1.5F, 1.5168F, 2.0F, 2.4F};
    const std::array<float, 6> ndotVs = {0.95F, 0.6F, 0.2F, -0.2F, -0.6F, -0.95F};
    const std::array<float, 2> transmissions = {0.5F, 1.0F};

    bool ok = true;
    long long valued = 0;
    long long farValued = 0;
    long long uncovered = 0;
    for (float roughness : roughnesses) {
        for (float ior : iors) {
            for (float transmission : transmissions) {
                const Surface params = paramsWith([&](OpenPbrInputs<Constant>& inputs) {
                    inputs.specularRoughness = roughness;
                    inputs.specularIor = ior;
                    inputs.transmissionWeight = transmission;
                });
                for (float ndotV : ndotVs) {
                    const glm::vec3 wo(std::sqrt(std::max(0.0F, 1.0F - (ndotV * ndotV))), 0.0F, ndotV);
                    const pathtracer::scene::BsdfClosure closure = tools::fixtures::closureOf(params, wo);
                    for (int mi = 0; mi < 2 * kMuNodes; ++mi) {
                        const float z = -1.0F + ((static_cast<float>(mi) + 0.5F) / kMuNodes);
                        const float r = std::sqrt(std::max(0.0F, 1.0F - (z * z)));
                        for (int pi = 0; pi < kPhiNodes; ++pi) {
                            const float phi = 2.0F * kPi * (static_cast<float>(pi) + 0.5F) / kPhiNodes;
                            const glm::vec3 wi(r * std::cos(phi), r * std::sin(phi), z);
                            const bool hasValue = maxChannel(evaluateSeeded(closure, wi).total()) > 0.0F;
                            valued += hasValue ? 1 : 0;
                            farValued += hasValue && (wi.z * wo.z < 0.0F) ? 1 : 0;
                            if (pathtracer::scene::pdfBsdf(closure, wi) > 0.0F) {
                                continue;
                            }
                            // The 2+ orders are a walk's estimate, so a direction is uncovered only if one of the walks finds value there.
                            bool anyWalk = hasValue;
                            for (std::uint32_t seed = 2; seed <= kWalkDraws && !anyWalk; ++seed) {
                                pathtracer::scene::Sampler walk(0, 0, 0, 1, seed);
                                anyWalk = maxChannel(pathtracer::scene::evaluateBsdfSplit(closure, wi, walk).total()) > 0.0F;
                            }
                            if (!anyWalk) {
                                continue;
                            }
                            if (uncovered++ < 8) {
                                std::cerr << "bsdf_validate: FAILED strategy coverage at roughness=" << roughness
                                          << " ior=" << ior << " transmission=" << transmission
                                          << " ndotV=" << ndotV << " wi.z=" << wi.z << " phi=" << phi
                                          << " -- the BSDF has value here and no strategy samples it\n";
                            }
                            ok = false;
                        }
                    }
                }
            }
        }
    }
    // Anti-vacuity: the far hemisphere is where the gated lobe lives, so a sweep that never found value there tested nothing.
    if (farValued == 0) {
        std::cerr << "bsdf_validate: FAILED strategy coverage found no far-side direction with value\n";
        ok = false;
    }
    std::cout << "  strategy coverage: " << valued << " valued directions (" << farValued << " far-side), "
              << uncovered << " with zero mixture density\n";
    finish(ctx, ok, "strategy_coverage failed; see the rows above");
    return;
}

// Furnace through sampleBsdf over both hemispheres: bound 1.0, except on the exiting side below the critical angle where eta^2 is correct.
PT_CHECK(furnace_energy_bound, Slow, Statistical) {
    constexpr int kDraws = 1 << 10;  // per replicate
    constexpr float kIor = 1.5F;  // matches makeParams/makeColoredMetalParams
    const std::array<float, 4> roughnesses = {0.05F, 0.25F, 0.5F, 1.0F};
    const std::array<float, 2> metallics = {0.0F, 1.0F};
    const std::array<float, 3> transmissions = {0.0F, 0.5F, 1.0F};
    const std::array<float, 5> ndotVs = {0.2F, 0.6F, 1.0F, -0.9F, -0.3F};  // last two: exiting/TIR

    struct Row {
        std::string label;
        Surface surface;
        float ndotV;
        double bound;
        double floor;
    };
    std::vector<Row> rows;
    for (const float roughness : roughnesses) {
        for (const float metallic : metallics) {
            for (const float transmission : transmissions) {
                for (const float ndotV : ndotVs) {
                    const bool exitingTransmissive = ndotV < 0.0F && transmission > 0.0F && metallic == 0.0F;
                    rows.push_back({"roughness " + std::to_string(roughness) + " metallic " + std::to_string(metallic) + " transmission " +
                                        std::to_string(transmission) + " ndotV " + std::to_string(ndotV),
                                    makeParams(roughness, metallic, transmission), ndotV, exitingTransmissive ? kIor * kIor : 1.0,
                                    metallic == 1.0F ? kAlbedoTableBound : kEscapeTableBound});
                }
            }
        }
        // Coloured metal (base_color 0.5): below a white F0's perfect mirror, where the furnace has energy to lose or gain.
        for (const float ndotV : ndotVs) {
            rows.push_back({"coloured metal roughness " + std::to_string(roughness) + " ndotV " + std::to_string(ndotV),
                            makeColoredMetalParams(roughness), ndotV, 1.0, kAlbedoTableBound});
        }
    }

    ctx.plan(static_cast<int>(rows.size()));
    const double rowAlpha = ctx.alpha();
    for (const Row& row : rows) {
        const glm::vec3 wo(std::sqrt(std::max(0.0F, 1.0F - (row.ndotV * row.ndotV))), 0.0F, row.ndotV);
        const ChannelEstimate lo = furnace(ctx, row.label, row.surface, wo, kDraws);
        // The bound is physical; the tables' asserted error lets the expected energy sit that far above it.
        const double tableError = pathtracer::scene::walkTableError(tools::fixtures::closureOf(row.surface, wo));
        PT_EXPECT(ctx, belowBound(lo, row.bound + row.floor, rowAlpha, tableError),
                  rowDetail(row.label, lo, row.bound, 0.0, row.floor) + " (upper bound)");
    }
}

// Two-sided white furnace must return exactly 1.0: single-scatter GGX loses what Smith G2 masks (0.307 at roughness 1, Heitz 2016).
struct WhiteFurnaceCase {
    float roughness;
    float ndotV;
    bool offGrid;
};

PT_CHECK(white_furnace_two_sided, Slow, Statistical) {
    constexpr int kDraws = 1 << 13;  // per replicate
    const std::array<WhiteFurnaceCase, 16> cases = {{
        {0.0F, 1.0F, false},
        {0.0F, 0.4F, false},
        {0.05F, 1.0F, false},
        {0.05F, 0.4F, false},
        {0.25F, 1.0F, false},
        {0.25F, 0.4F, false},
        {0.50F, 1.0F, false},
        {0.50F, 0.4F, false},
        {1.00F, 1.0F, false},
        {1.00F, 0.4F, false},
        // Off-grid values, each the exact float at index k+0.5; deriving them from albedoGridRes() would follow the grid and never fail.
        {0.3666667F, 0.5464398F, true},
        {0.3666667F, 0.2949981F, true},
        {0.6333333F, 0.5464398F, true},
        {0.6333333F, 0.2949981F, true},
        {0.8215686F, 0.5464398F, true},
        {0.8215686F, 0.2949981F, true},
    }};
    // The metal's Kulla-Conty lobe reads the albedo table, the dielectric's albedo scaling the escape table.
    struct Lobe {
        const char* name;
        float metallic;
        double floor;
    };
    const std::array<Lobe, 2> lobes = {{{"metal", 1.0F, kAlbedoTableBound}, {"dielectric", 0.0F, kEscapeTableBound}}};

    ctx.plan(static_cast<int>(cases.size() * lobes.size()));
    const double t = channelT(ctx.alpha());
    std::cout << "bsdf_validate: white furnace energy (1.0 = perfectly energy-conserving)\n";
    for (const WhiteFurnaceCase& entry : cases) {
        const glm::vec3 wo(std::sqrt(std::max(0.0F, 1.0F - (entry.ndotV * entry.ndotV))), 0.0F, entry.ndotV);
        for (const Lobe& lobe : lobes) {
            const std::string label = std::string(lobe.name) + " r=" + std::to_string(entry.roughness) + " mu=" + std::to_string(entry.ndotV) +
                                      (entry.offGrid ? " (off-grid)" : "");
            const ChannelEstimate lo = furnace(ctx, label, makeParams(entry.roughness, lobe.metallic, 0.0F), wo, kDraws);
            const std::string detail = rowDetail(label, lo, 1.0, t, lobe.floor);
            std::cout << "  " << detail << '\n';
            PT_EXPECT(ctx, withinBand(lo, 1.0, t, lobe.floor), detail);
        }
    }
}

    // EON rough-diffuse energy preservation over diffuseRoughness: its multi-scatter term holds 1.0 where Oren-Nayar variants lose energy.
PT_CHECK(eon_diffuse_furnace, Slow, Statistical) {
    constexpr int kDraws = 1 << 13;  // per replicate
    constexpr float kRoughness = 0.5F;
    const std::array<float, 5> diffuseRoughnesses = {0.0F, 0.25F, 0.5F, 0.75F, 1.0F};
    const std::array<float, 3> ndotVs = {1.0F, 0.6F, 0.2F};
    const std::array<float, 2> metallics = {0.0F, 1.0F};

    // Every band row, plus the metal's invariance at each nonzero diffuseRoughness, an exact assertion.
    ctx.plan(static_cast<int>((metallics.size() * diffuseRoughnesses.size() * ndotVs.size()) + ((diffuseRoughnesses.size() - 1) * ndotVs.size())));
    const double t = channelT(ctx.alpha());
    std::cout << "bsdf_validate: EON diffuse-roughness furnace energy (1.0 = perfectly energy-conserving)\n";
    for (const float metallic : metallics) {
        // A metal reads the albedo table; the glossy-diffuse reads the escape table and EON's fit, whose 0.1% bounds its albedo.
        const double floor = metallic == 1.0F ? kAlbedoTableBound : kEscapeTableBound + kEonFitBound;
        std::array<ChannelEstimate, 3> baseline{};
        for (const float diffuseRoughness : diffuseRoughnesses) {
            for (std::size_t v = 0; v < ndotVs.size(); ++v) {
                const float ndotV = ndotVs[v];
                // Seeded by (metallic, ndotV) only, not diffuseRoughness: the exact assertion needs both readings to draw one sequence.
                const std::string seedLabel = "metallic " + std::to_string(metallic) + " mu " + std::to_string(ndotV);
                const glm::vec3 wo(std::sqrt(std::max(0.0F, 1.0F - (ndotV * ndotV))), 0.0F, ndotV);
                const ChannelEstimate lo = furnace(ctx, seedLabel, makeParams(kRoughness, metallic, 0.0F, diffuseRoughness), wo, kDraws);
                const std::string detail = rowDetail(seedLabel + " diffuseRoughness " + std::to_string(diffuseRoughness), lo, 1.0, t, floor);
                std::cout << "  " << detail << '\n';
                PT_EXPECT(ctx, withinBand(lo, 1.0, t, floor), detail);
                if (diffuseRoughness == 0.0F) {
                    baseline[v] = lo;
                } else if (metallic == 1.0F) {
                    PT_EXPECT(ctx, lo.mean == baseline[v].mean && lo.standardError == baseline[v].standardError,
                              detail + ": a metal has no diffuse lobe, so diffuseRoughness must reach nothing");
                }
            }
        }
    }
}

// Listing 1's E_EON at normal incidence, rho*E_F + rho_ms*(1-E_F), transcribed independently of evaluateEon so neither shares a mistake.
glm::vec3 referenceEonAlbedo(const glm::vec3& rho, float r) {
    const float c1 = 0.5F - (2.0F / (3.0F * kPi));
    const float c2 = (2.0F / 3.0F) - (28.0F / (15.0F * kPi));
    const float eFon = 1.0F / (1.0F + (c1 * r));
    const float avgEFon = eFon * (1.0F + (c2 * r));
    const glm::vec3 rhoMs = (rho * rho) * avgEFon / (glm::vec3(1.0F) - (rho * (1.0F - avgEFon)));
    return (rho * eFon) + (rhoMs * (1.0F - eFon));
}

// A bare EON diffuse surface; ior=1 zeroes dielectric Fresnel, so the glossy layer is absent and roughness is swept to show it inert.
Surface makeDiffuseParams(const glm::vec3& baseColor, float diffuseRoughness, float roughness = 0.5F, float ior = 1.0F) {
    return paramsWith([&](OpenPbrInputs<Constant>& inputs) {
        inputs.baseColor = Rgb(baseColor);
        inputs.baseDiffuseRoughness = diffuseRoughness;
        inputs.specularRoughness = roughness;
        inputs.specularIor = ior;
    });
}

// One replicate's cosine-weighted albedo of the shipped diffuse lobe at normal incidence, by uniform hemisphere draws summed in double.
glm::dvec3 measureDiffuseAlbedo(const Surface& params, int draws, std::uint32_t seed) {
    const glm::vec3 wo(0.0F, 0.0F, 1.0F);
    std::mt19937 rng(seed);
    glm::dvec3 sum(0.0);
    for (int i = 0; i < draws; ++i) {
        sum += glm::dvec3(tools::fixtures::channels(tools::fixtures::evaluateClosedForm(params, wo, sampleUniformHemisphere(rng)).diffuse)) * (2.0 * kPiDouble);
    }
    return sum / static_cast<double>(draws);
}

// OpenPBR's albedo scaling takes rho = base_color itself (spec 2.3): the shipped lobe's normal-incidence albedo is E_EON(rho = C).
PT_CHECK(eon_albedo_is_rho, Slow, Statistical) {
    constexpr int kDraws = 1 << 13;  // per replicate
    const std::array<float, 5> diffuseRoughnesses = {0.0F, 0.25F, 0.5F, 0.75F, 1.0F};
    const std::array<glm::vec3, 3> albedos = {glm::vec3(1.0F), glm::vec3(0.5F), glm::vec3(0.8F, 0.3F, 0.1F)};

    ctx.plan(static_cast<int>(albedos.size() * diffuseRoughnesses.size()));
    const double t = channelT(ctx.alpha());
    std::cout << "bsdf_validate: EON at rho = C, observed albedo vs E_EON(C) at normal incidence\n";
    for (const glm::vec3& authored : albedos) {
        for (const float diffuseRoughness : diffuseRoughnesses) {
            char label[96];
            std::snprintf(label, sizeof(label), "rho (%g, %g, %g) diffuseRoughness %g", static_cast<double>(authored.x),
                          static_cast<double>(authored.y), static_cast<double>(authored.z), static_cast<double>(diffuseRoughness));
            const Surface params = makeDiffuseParams(authored, diffuseRoughness);
            const ChannelEstimate measured = channelEstimate(tools::fixtures::replicated(ctx.threads(), ctx.subSeed(label), [&](std::uint64_t seed) {
                return measureDiffuseAlbedo(params, kDraws, static_cast<std::uint32_t>(seed));
            }));
            // The fit's 0.1% is relative, so the floor scales with each channel's albedo.
            const glm::dvec3 analytic(referenceEonAlbedo(authored, diffuseRoughness));
            const glm::dvec3 half = (t * measured.standardError) + (kEonFitBound * analytic);
            char detail[256];
            std::snprintf(detail, sizeof(detail), "%s: albedo (%.5f, %.5f, %.5f) vs E_EON (%.5f, %.5f, %.5f) +/- (%.2e, %.2e, %.2e)", label,
                          measured.mean.x, measured.mean.y, measured.mean.z, analytic.x, analytic.y, analytic.z, half.x, half.y, half.z);
            std::cout << "  " << detail << '\n';
            PT_EXPECT(ctx, glm::all(glm::lessThanEqual(glm::abs(measured.mean - analytic), half)), detail);
        }
    }
}

// EON BRDF value (eq. 16-19) in double, transcribed independently with c1/c2 re-derived; the 1e-7 floors are the model's guard at r=0.
glm::vec3 referenceEon(const glm::vec3& rho, float r, const glm::vec3& wi, const glm::vec3& wo) {
    const double c1 = 0.5 - (2.0 / (3.0 * kPi));
    const double c2 = (2.0 / 3.0) - (28.0 / (15.0 * kPi));
    const double muI = wi.z;
    const double muO = wo.z;
    const double s = static_cast<double>(glm::dot(wi, wo)) - (muI * muO);
    const double sOverT = s > 0.0 ? s / std::max(muI, muO) : s;
    const double af = 1.0 / (1.0 + (c1 * r));
    const double avgEFon = af * (1.0 + (c2 * r));
    // Paper eq. 14's quartic in (1 - mu), evaluated as an explicit polynomial rather than eon.cpp's Horner nesting.
    const auto eFon = [&](double mu) {
        const double m = 1.0 - mu;
        const double gOverPi = (0.0571085289 * m) + (0.491881867 * m * m) +
                                (-0.332181442 * m * m * m) + (0.0714429953 * m * m * m * m);
        return (1.0 + (r * gOverPi)) * af;
    };
    constexpr double kEps = 1e-7;
    const double shadow = (std::max(kEps, 1.0 - eFon(muO)) * std::max(kEps, 1.0 - eFon(muI))) /
                           std::max(kEps, 1.0 - avgEFon);
    glm::vec3 result(0.0F);
    for (int c = 0; c < 3; ++c) {
        const double rhoC = rho[c];
        const double rhoMs = (rhoC * rhoC * avgEFon) / (1.0 - (rhoC * (1.0 - avgEFon)));
        result[c] = static_cast<float>(((rhoC * af * (1.0 + (r * sOverT))) + (rhoMs * shadow)) / kPi);
    }
    return result;
}

// At ior 1 the glossy layer is optically absent: it reflects nothing, so the albedo scaling is exactly 1 and the diffuse is EON alone.
PT_CHECK(index_matched_glossy_layer, Fast, Exact) {
    // Exact from the collapse above; the second is a float32-vs-double residual, worst 2.03e-7.
    constexpr float kInvarianceTolerance = 0.0F;
    constexpr float kValueTolerance = 1e-6F;
    // 0.0 is the reference row every other is compared against; 0.3661 and 0.92 sit deliberately off the table's grid.
    const std::array<float, 8> roughnesses = {0.0F, 0.05F, 0.25F, 0.3661F, 0.5F, 0.75F, 0.92F, 1.0F};
    // The tail below 2.44e-4 (2^-12, where 1.0F-mu*mu rounds to 1.0F) is where the old Snell transcription falsely reported TIR.
    const std::array<float, 11> cosines = {1.0F,   0.8F,         0.6F,    0.4F,    0.2F, 0.05F,
                                           1e-2F, 1e-3F, 2.44e-4F, 1.7263349e-4F, 1e-5F};
    const std::array<float, 3> diffuseRoughnesses = {0.0F, 0.5F, 1.0F};
    // The chromatic row carries the value assertion: at baseColor 1 the inversion is the identity and proves nothing.
    const std::array<glm::vec3, 2> albedos = {glm::vec3(1.0F), glm::vec3(0.8F, 0.3F, 0.1F)};

    bool ok = true;
    int rowsChecked = 0;
    float worstOverall = 0.0F;
    float worstValueErr = 0.0F;
    std::cout << "bsdf_validate: index-matched glossy layer, diffuse channel vs specular roughness (ior 1)\n";
    std::cout << "  baseColor              diffuseRoughness  worst |delta|  at roughness/mu_o/mu_i\n";
    for (const glm::vec3& albedo : albedos) {
        for (float diffuseRoughness : diffuseRoughnesses) {
            float worst = 0.0F;
            float worstRoughness = 0.0F;
            float worstMuO = 0.0F;
            float worstMuI = 0.0F;
            for (float muO : cosines) {
                for (float muI : cosines) {
                    // Non-coplanar pair, checkReciprocity's construction: a shared azimuth would leave a swapped-phi bug invisible.
                    const float sinO = std::sqrt(std::max(0.0F, 1.0F - (muO * muO)));
                    const float sinI = std::sqrt(std::max(0.0F, 1.0F - (muI * muI)));
                    const glm::vec3 wo(sinO, 0.0F, muO);
                    const glm::vec3 wi(sinI * std::cos(1.1F), sinI * std::sin(1.1F), muI);
                    const glm::vec3 reference =
                        tools::fixtures::channels(tools::fixtures::evaluateClosedForm(
                            makeDiffuseParams(albedo, diffuseRoughness, roughnesses[0]), wo, wi)
                            .diffuse);
                    const glm::vec3 analytic = referenceEon(albedo, diffuseRoughness, wi, wo) * muI;
                    const float scale = std::max(maxChannel(analytic), 1e-6F);
                    const float valueErr = maxChannel(glm::abs(reference - analytic)) / scale;
                    worstValueErr = std::max(worstValueErr, valueErr);
                    if (!(valueErr <= kValueTolerance)) {
                        std::cerr << "bsdf_validate: FAILED index-matched glossy layer (value) at baseColor=["
                                   << albedo.x << ", " << albedo.y << ", " << albedo.z
                                   << "] diffuseRoughness=" << diffuseRoughness << " mu_o=" << muO
                                   << " mu_i=" << muI << " diffuse=[" << reference.x << ", "
                                   << reference.y << ", " << reference.z << "] reference EON=["
                                   << analytic.x << ", " << analytic.y << ", " << analytic.z
                                   << "] relative err=" << valueErr << " (expected <= "
                                   << kValueTolerance << ")\n";
                        ok = false;
                    }
                    for (std::size_t i = 1; i < roughnesses.size(); ++i) {
                        const glm::vec3 value =
                            tools::fixtures::channels(tools::fixtures::evaluateClosedForm(
                                makeDiffuseParams(albedo, diffuseRoughness, roughnesses[i]), wo, wi)
                                .diffuse);
                        const float delta = maxChannel(glm::abs(value - reference)) / scale;
                        ++rowsChecked;
                        if (delta > worst) {
                            worst = delta;
                            worstRoughness = roughnesses[i];
                            worstMuO = muO;
                            worstMuI = muI;
                        }
                        if (!(delta <= kInvarianceTolerance)) {
                            std::cerr << "bsdf_validate: FAILED index-matched glossy layer at baseColor=["
                                       << albedo.x << ", " << albedo.y << ", " << albedo.z
                                       << "] diffuseRoughness=" << diffuseRoughness
                                       << " roughness=" << roughnesses[i] << " mu_o=" << muO
                                       << " mu_i=" << muI << " diffuse=[" << value.x << ", "
                                       << value.y << ", " << value.z << "] vs roughness 0 ["
                                       << reference.x << ", " << reference.y << ", " << reference.z
                                       << "] relative delta=" << delta
                                       << " (expected exactly 0: at ior 1 the glossy layer is absent, so its roughness cannot reach the diffuse channel)\n";
                            ok = false;
                        }
                    }
                }
            }
            worstOverall = std::max(worstOverall, worst);
            std::cout << "  [" << albedo.x << ", " << albedo.y << ", " << albedo.z << "]         "
                       << diffuseRoughness << "               " << worst << "            "
                       << worstRoughness << " / " << worstMuO << " / " << worstMuI << '\n';
        }
    }
    std::cout << "  " << rowsChecked << " roughness comparisons, worst |delta| " << worstOverall
               << ", worst value error " << worstValueErr << '\n';
    // Anti-vacuity: a sweep that asserted nothing would print zeros too.
    if (rowsChecked == 0) {
        std::cerr << "bsdf_validate: FAILED index-matched glossy layer -- no rows asserted\n";
        ok = false;
    }
    finish(ctx, ok, "index_matched_glossy_layer failed; see the rows above");
    return;
}

// One replicate's mean throughput with transmitted draws divided by eta^2, putting every sample in the energy domain; summed in double.
glm::dvec3 transmissiveEnergyLo(const Surface& params, const glm::vec3& wo, int draws, std::uint32_t seed) {
    const double eta = wo.z < 0.0F ? params.specularIor : 1.0 / params.specularIor;  // etaI/etaT, exiting vs entering
    const double etaSq = eta * eta;
    glm::dvec3 accum(0.0);
    for (int i = 0; i < draws; ++i) {
        pathtracer::scene::Sampler sampler(0, 0, i, draws, seed);
        const std::optional<pathtracer::scene::BsdfSample> sample = tools::fixtures::sampleBsdf(params, wo, sampler);
        if (!sample.has_value()) {
            continue;
        }
        const glm::dvec3 weight(tools::fixtures::channels(sample->throughputWeight));
        accum += sample->type == pathtracer::scene::LobeType::Transmission ? weight / etaSq : weight;
    }
    return accum / static_cast<double>(draws);
}

// Two-sided energy balance, 1.0 in the energy domain: catches compensation over the wrong hemisphere and a double-counted escape budget.
PT_CHECK(transmissive_energy_balance, Slow, Statistical) {
    constexpr int kDraws = 1 << 12;  // per replicate
    const std::array<float, 4> roughnesses = {0.05F, 0.4F, 0.7F, 1.0F};
    const std::array<float, 4> ndotVs = {1.0F, 0.6F, -0.9F, -0.4F};  // entering, entering, exiting, TIR
    const std::array<float, 2> transmissions = {0.5F, 1.0F};
    const std::array<float, 2> metallics = {0.0F, 1.0F};
    // A sphere's rim: entry at impact parameter b has mu sqrt(1 - b^2), the chord meets the far side at Snell's cosine, TIR past mu_c.
    const float ior = makeParams(0.0F, 0.0F, 1.0F).specularIor;
    const auto inside = [ior](float b) { return -std::sqrt(1.0F - ((b * b) / (ior * ior))); };
    const std::array<float, 7> rimCosines = {std::sqrt(1.0F - (0.9F * 0.9F)), std::sqrt(1.0F - (0.95F * 0.95F)), std::sqrt(1.0F - (0.98F * 0.98F)),
                                             inside(0.9F), inside(0.95F), inside(0.98F), inside(1.0F)};
    const std::array<float, 7> rimRoughnesses = {0.05F, 0.1F, 0.2F, 0.3F, 0.4F, 0.7F, 1.0F};

    struct Row {
        std::string label;
        Surface surface;
        float ndotV;
    };
    std::vector<Row> rows;
    for (const float roughness : roughnesses) {
        for (const float transmission : transmissions) {
            for (const float metallic : metallics) {
                for (const float ndotV : ndotVs) {
                    rows.push_back({"roughness " + std::to_string(roughness) + " transmission " + std::to_string(transmission) + " metallic " +
                                        std::to_string(metallic) + " ndotV " + std::to_string(ndotV),
                                    makeParams(roughness, metallic, transmission), ndotV});
                }
            }
        }
    }
    for (const float roughness : rimRoughnesses) {
        for (const float ndotV : rimCosines) {
            rows.push_back({"rim roughness " + std::to_string(roughness) + " ndotV " + std::to_string(ndotV), makeParams(roughness, 0.0F, 1.0F), ndotV});
        }
    }

    ctx.plan(static_cast<int>(rows.size()));
    const double t = channelT(ctx.alpha());
    std::cout << "bsdf_validate: transmissive energy balance (1.0 = perfectly energy-conserving)\n";
    for (const Row& row : rows) {
        const glm::vec3 wo(std::sqrt(std::max(0.0F, 1.0F - (row.ndotV * row.ndotV))), 0.0F, row.ndotV);
        const ChannelEstimate lo = channelEstimate(tools::fixtures::replicated(ctx.threads(), ctx.subSeed(row.label), [&](std::uint64_t seed) {
            return transmissiveEnergyLo(row.surface, wo, kDraws, static_cast<std::uint32_t>(seed));
        }));
        // A metal reads the albedo table, every dielectric row the escape table.
        const double floor = row.surface.baseMetalness == 1.0F ? kAlbedoTableBound : kEscapeTableBound;
        const std::string detail = rowDetail(row.label, lo, 1.0, t, floor);
        std::cout << "  " << detail << '\n';
        PT_EXPECT(ctx, withinBand(lo, 1.0, t, floor), detail);
    }
}

// Round-trip closure of a rough dielectric slab, 1.0 by BSDF sampling alone; the floor is the table's 1e-3 accuracy over a worst 6.2e-4.
PT_CHECK(transmissive_slab_walk, Slow, Statistical) {
    // Sized so the band resolves the smallest shortfall the old table left, 0.6% at roughness 0.7; the band stays under it.
    constexpr int kPathsPerReplicate = 1 << 18;
    constexpr double kEscapeInterpolationFloor = 1e-3;
    // A cap, not a depth: the row asserts no path reaches it, so the walk is the untruncated closure.
    constexpr int kMaxVertices = 256;
    const std::array<float, 3> roughnesses = {0.4F, 0.7F, 1.0F};

    ctx.plan(static_cast<int>(2 * roughnesses.size()));
    std::cout << "bsdf_validate: white rough-glass slab by BSDF sampling alone (1.0 = energy closes)\n";
    for (float roughness : roughnesses) {
        char label[64];
        std::snprintf(label, sizeof(label), "slab walk r=%g", static_cast<double>(roughness));
        const std::uint64_t rowSeed = ctx.subSeed(label);
        const Surface params = makeParams(roughness, /*metallic=*/0.0F, /*transmission=*/1.0F);
        const auto replicates = tools::fixtures::replicated(ctx.threads(), rowSeed, [&](std::uint64_t seed) {
            return tools::fixtures::slabWalkLo(params, kPathsPerReplicate, static_cast<std::uint32_t>(seed), kMaxVertices);
        });
        tools::stats::Welford lo;
        tools::stats::Welford vertices;
        long long truncated = 0;
        for (const tools::fixtures::SlabWalk& replicate : replicates) {
            lo.add(replicate.mean);
            vertices.add(replicate.verticesPerPath);
            truncated += replicate.truncated;
        }
        const double half = (tools::stats::studentTTwoSided(ctx.alpha(), tools::stats::kReplicates - 1) * lo.standardError()) +
                            (kEscapeInterpolationFloor * vertices.mean());
        char detail[256];
        std::snprintf(detail, sizeof(detail), "%s: Lo %.5f vs 1 +/- %.5f over %.2f vertices per path", label, lo.mean(), half, vertices.mean());
        std::cout << "  " << detail << '\n';
        PT_EXPECT(ctx, std::abs(lo.mean() - 1.0) <= half, detail);
        std::snprintf(detail, sizeof(detail), "%s: %lld paths reached the depth cap, which would truncate the estimate", label, truncated);
        PT_EXPECT(ctx, truncated == 0, detail);
    }
}

// A non-absorbing transmissive dielectric with explicit base_color and transmission_color, at depth 0 so the colour tints the surface.
Surface makeTransmissiveTintParams(float roughness, const glm::vec3& baseColor, const glm::vec3& transmissionColor) {
    return paramsWith([&](OpenPbrInputs<Constant>& inputs) {
        inputs.baseColor = Rgb(baseColor);
        inputs.specularRoughness = roughness;
        inputs.transmissionWeight = 1.0F;
        inputs.transmissionColor = Rgb(transmissionColor);
    });
}

// Snell refraction of wo about +z, transcribed independently of microfacet.cpp, so a sign or eta error in either shows as a disagreement.
glm::vec3 refractAboutZ(const glm::vec3& wo, float eta) {
    const float sin2ThetaT = eta * eta * std::max(0.0F, 1.0F - (wo.z * wo.z));
    const float cosThetaT = std::sqrt(std::max(0.0F, 1.0F - sin2ThetaT));
    return {-eta * wo.x, -eta * wo.y, -cosThetaT};
}

// Throughput of sampleBsdf's smooth delta transmission branch, identified by pdf == 0, a rough sample returning a real density.
std::optional<glm::vec3> deltaTransmitThroughput(const Surface& params, const glm::vec3& wo,
                                                  std::uint32_t seed) {
    constexpr int kAttempts = 64;
    for (int i = 0; i < kAttempts; ++i) {
        pathtracer::scene::Sampler sampler(0, 0, i, kAttempts, seed);
        const std::optional<pathtracer::scene::BsdfSample> sample =
            tools::fixtures::sampleBsdf(params, wo, sampler);
        if (sample.has_value() && sample->type == pathtracer::scene::LobeType::Transmission &&
            sample->pdf == 0.0F) {
            return tools::fixtures::channels(sample->throughputWeight);
        }
    }
    return std::nullopt;
}

// The transmission-tint convention, the only instrument that sees it: every other transmissive case runs at baseColor 1, where they agree.
PT_CHECK(transmission_tint, Fast, Exact) {
    constexpr float kUlpBand = 1e-6F;
    constexpr float kSmoothRoughness = 0.0F;   // the smooth interface, so transmission is the delta branch
    const glm::vec3 baseColour(0.2F, 0.5F, 0.9F);
    const glm::vec3 tint(0.3F, 0.6F, 0.9F);
    const glm::vec3 white(1.0F);
    const std::array<float, 3> roughnesses = {0.3F, 0.6F, 1.0F};
    const std::array<float, 3> ndotVs = {0.95F, 0.7F, 0.35F};

    bool ok = true;
    int measured = 0;
    std::uint32_t seed = 31000;

    // One row's pair of assertions for both paths: T must not move with baseColor at all, and must scale exactly with the tint.
    const auto assertRow = [&](const char* lobe, float roughness, float ndotV,
                                const glm::vec3& tWhite, const glm::vec3& tBaseColoured,
                                const glm::vec3& tTinted, const glm::vec3& tBoth) {
        if (maxChannel(tWhite) <= 0.0F) {
            return;   // no transmission at this configuration; the backstop below catches an all-skipped run
        }
        ++measured;
        const glm::vec3 expected = tint * tWhite;
        std::cout << "  " << lobe << "  roughness " << roughness << "  ndotV " << ndotV
                  << "   T(white) [" << tWhite.x << ", " << tWhite.y << ", " << tWhite.z
                  << "]   tinted/expected [" << tTinted.x / expected.x << ", "
                  << tTinted.y / expected.y << ", " << tTinted.z / expected.z << "]\n";
        for (int c = 0; c < 3; ++c) {
            if (tBaseColoured[c] != tWhite[c] || tBoth[c] != tTinted[c]) {
                std::cerr << "bsdf_validate: FAILED transmission tint at " << lobe << " roughness="
                          << roughness << " ndotV=" << ndotV << " channel " << c
                          << " -- baseColor moved the transmitted value from " << tWhite[c]
                          << " to " << tBaseColoured[c]
                          << ". baseColor is a reflection quantity (OpenPBR base_color) and must not "
                             "reach the transmission lobe; transmission_color is what tints it.\n";
                ok = false;
            }
            if (std::fabs(tTinted[c] - expected[c]) > kUlpBand * std::fabs(expected[c])) {
                std::cerr << "bsdf_validate: FAILED transmission tint linearity at " << lobe
                          << " roughness=" << roughness << " ndotV=" << ndotV << " channel " << c
                          << " -- measured " << tTinted[c] << ", expected " << expected[c]
                          << ". transmission_color multiplies the transmitted value once, so the lobe "
                             "must be exactly linear in it.\n";
                ok = false;
            }
        }
    };

    std::cout << "bsdf_validate: transmission tint convention (transmissionColor tints transmission, baseColor does not)\n";
    for (float ndotV : ndotVs) {
        ++seed;
        const glm::vec3 wo(std::sqrt(std::max(0.0F, 1.0F - (ndotV * ndotV))), 0.0F, ndotV);
        const glm::vec3 wi = refractAboutZ(wo, 1.0F / 1.5F);
        for (float roughness : roughnesses) {
            const auto rough = [&](const glm::vec3& bc, const glm::vec3& tn) {
                return tools::fixtures::channels(evaluateSeeded(makeTransmissiveTintParams(roughness, bc, tn), wo, wi).transmission);
            };
            assertRow("rough ", roughness, ndotV, rough(white, white), rough(baseColour, white),
                       rough(white, tint), rough(baseColour, tint));
        }
        // The delta branch is the smooth interface, not a point of the roughness sweep, so it is measured once.
        const auto smooth = [&](const glm::vec3& bc, const glm::vec3& tn) {
            return deltaTransmitThroughput(makeTransmissiveTintParams(kSmoothRoughness, bc, tn), wo,
                                            seed)
                .value_or(glm::vec3(0.0F));
        };
        assertRow("smooth", kSmoothRoughness, ndotV, smooth(white, white), smooth(baseColour, white),
                   smooth(white, tint), smooth(baseColour, tint));
    }

    // Backstop: every assertion above is skipped where the interface transmits nothing, so a zeroed lobe would pass them all vacuously.
    if (measured == 0) {
        std::cerr << "bsdf_validate: FAILED transmission tint -- no row transmitted anything, so "
                     "nothing was asserted\n";
        ok = false;
    }
    finish(ctx, ok, "transmission_tint failed; see the rows above");
    return;
}

// Unpolarized dielectric Fresnel, entering orientation, in double: the reference the interface's Fresnel is measured against.
double referenceDielectricFresnel(double cosTheta, double ior) {
    const double c = std::clamp(cosTheta, 0.0, 1.0);
    const double sinT2 = (1.0 - (c * c)) / (ior * ior);
    if (sinT2 >= 1.0) {
        return 1.0;
    }
    const double cosT = std::sqrt(1.0 - sinT2);
    const double rs = (c - (ior * cosT)) / (c + (ior * cosT));
    const double rp = ((ior * c) - cosT) / ((ior * c) + cosT);
    return 0.5 * ((rs * rs) + (rp * rp));
}

// F_avg attenuates every repeated Kulla-Conty bounce and no furnace resolves an error in it; the metal's is closed-form, so float-tight.
PT_CHECK(average_fresnel, Fast, Exact) {
    // F0 + (1-F0)/21 - k/126 against the double quadrature: three float operations on terms below 2, a few ulps of 1.
    constexpr double kMetalTolerance = 2e-6;
    const std::array<double, 12> reflectivities = {1e-4, 0.01, 0.1,  0.25, 0.4,  0.48,
                                                    0.555, 0.7, 0.85, 0.95, 0.99, 1.0};
    const std::array<double, 8> tints = {0.0, 0.1, 0.25, 0.5, 0.6, 0.75, 0.9, 1.0};

    bool ok = true;
    std::cout << "bsdf_validate: average Fresnel vs quadrature (F_avg = 2*int F(mu)*mu dmu)\n";
    std::cout << "  metal: worst |metalFresnelAvg - truth| over specular_color, per F0\n";
    for (double reflectivity : reflectivities) {
        double worst = 0.0;
        double worstTint = 0.0;
        for (double tint : tints) {
            const double truth = cosineAverageFresnel([&](double mu) { return std::max(referenceF82(reflectivity, tint, mu), 0.0); });
            const pathtracer::scene::SampledSpectrum rule = pathtracer::scene::metalFresnelAvg(
                pathtracer::scene::SampledSpectrum(static_cast<float>(reflectivity)), pathtracer::scene::SampledSpectrum(static_cast<float>(tint)));
            const double error = std::abs(static_cast<double>(rule[0]) - truth);
            if (error > worst) {
                worst = error;
                worstTint = tint;
            }
            if (!(error <= kMetalTolerance)) {
                std::cerr << "bsdf_validate: FAILED metal F_avg at F0=" << reflectivity << " specular_color=" << tint << " rule=" << rule[0]
                          << " vs quadrature " << truth << " (error " << error << ", tolerance " << kMetalTolerance << ")\n";
                ok = false;
            }
        }
        std::cout << "    F0 " << reflectivity << "   worst " << worst << " at specular_color " << worstTint << '\n';
    }
    // The dielectric's closed form against the same quadrature, entering and (eta < 1) leaving, where Simpson meets the TIR kink.
    constexpr double kEnteringTolerance = 2e-6;
    constexpr double kLeavingTolerance = 1e-5;
    std::cout << "  dielectric: |fresnelAverage - truth| per relative index\n";
    for (double eta : {0.5, 0.8, 0.95, 1.0, 1.05, 1.33, 1.5, 1.6, 2.0, 3.0}) {
        const double truth = cosineAverageFresnel([&](double mu) { return referenceDielectricFresnel(mu, eta); });
        const double error = std::abs(static_cast<double>(pathtracer::scene::fresnelAverage(static_cast<float>(eta))) - truth);
        const double tolerance = eta < 1.0 ? kLeavingTolerance : kEnteringTolerance;
        std::cout << "    eta " << eta << "   error " << error << '\n';
        if (!(error <= tolerance)) {
            std::cerr << "bsdf_validate: FAILED dielectric F_avg at eta=" << eta << " error " << error << " (tolerance " << tolerance << ")\n";
            ok = false;
        }
    }

    finish(ctx, ok, "average_fresnel failed; see the rows above");
    return;
}

// --- Independent reference for the reflect-side albedo table: the generator's measure under a different rule, Simpson in phi.

// The shared Gauss-Legendre rule of N nodes, built once per node count.
template <int N>
const tools::quadrature::GaussLegendre& gaussLegendreRule() {
    static const tools::quadrature::GaussLegendre rule = tools::quadrature::gaussLegendre(N);
    return rule;
}

// Gauss-Legendre over [lower, upper], on any value type with + and scalar *, matching simpson's shape.
template <int N, typename F>
auto gaussLegendre(double lower, double upper, F f) -> decltype(f(lower)) {
    const tools::quadrature::GaussLegendre& rule = gaussLegendreRule<N>();
    decltype(f(lower)) sum = f(lower) * 0.0;
    for (std::size_t i = 0; i < rule.node.size(); ++i) {
        sum = sum + (rule.weight[i] * f(lower + ((upper - lower) * rule.node[i])));
    }
    return (upper - lower) * sum;
}

// OpenPBR's alpha = r^2, mirrored so every reference evaluates the alpha the lobe ships at.
double alphaAt(double roughness) { return roughness * roughness; }

// F82-split directional albedo (a, b, c): E(F0, k) = F0*a + b - k*c, and a + b = E.
glm::dvec3 referenceDirectionalAlbedo(double mu, double alpha) {
    constexpr int kPanels = 48;     // phi, even for Simpson; doubling it moves no worst by over 1%, far inside the tolerances
    constexpr int kPsiNodes = 192;  // psi, twice the generator's, so the control row compares two rules and not one
    const double sinTv = std::sqrt(std::max(0.0, 1.0 - (mu * mu)));
    const auto azimuth = [&](double phi) {
        const double horizontal = sinTv * std::cos(phi);
        const double radius = std::sqrt((horizontal * horizontal) + (mu * mu));
        const double delta = std::atan2(horizontal, mu);
        const double psiMax = std::atan(std::tan(0.5 * (delta + (0.5 * kPiDouble))) / alpha);
        return gaussLegendre<kPsiNodes>(0.0, psiMax, [&](double psi) {
            const double thetaH = std::atan(alpha * std::tan(psi));
            const double woDotH = radius * std::cos(thetaH - delta);
            const double wiZ = radius * std::cos((2.0 * thetaH) - delta);
            const double weight = (woDotH / std::cos(thetaH)) *
                                   tools::quadrature::HeightCorrelated::reflect(mu, wiZ, alpha) * std::sin(psi) * std::cos(psi);
            const double fc = std::pow(std::clamp(1.0 - woDotH, 0.0, 1.0), 5.0);
            return glm::dvec3(weight * (1.0 - fc), weight * fc, weight * woDotH * std::pow(std::clamp(1.0 - woDotH, 0.0, 1.0), 6.0));
        });
    };
    const glm::dvec3 half = simpson(0.0, 0.5 * kPiDouble, kPanels, azimuth) +
                             simpson(0.5 * kPiDouble, kPiDouble, kPanels, azimuth);
    return (2.0 / kPiDouble) * half;
}

// Cosine-weighted mean, 2*int_0^1 E(mu)*mu dmu; the mu=0 endpoint contributes exactly 0, the mu weight killing a bounded E.
glm::dvec3 referenceAverageAlbedo(double alpha) {
    constexpr int kPanels = 64;
    return 2.0 * simpson(0.0, 1.0, kPanels,
                          [&](double mu) { return referenceDirectionalAlbedo(mu, alpha) * mu; });
}


// --- Instrument for albedo_table.inc's interpolation error, which only the 2% furnace otherwise bounds: four measurements, reported apart.
struct InterpolationError {
    double worst;
    double roughness;
    double mu;
};

void recordWorst(InterpolationError& error, double delta, double roughness, double mu) {
    if (delta > error.worst) {
        error = {delta, roughness, mu};
    }
}

// Worst over the three F82 channels of the shipped lookup against the reference, at one (mu, roughness).
double directionalAlbedoError(double mu, double roughness) {
    const glm::dvec4 shipped(pathtracer::scene::directionalAlbedoSplit(static_cast<float>(mu), static_cast<float>(roughness)));
    const glm::dvec3 exact = referenceDirectionalAlbedo(mu, alphaAt(roughness));
    const glm::dvec3 error = glm::abs(glm::dvec3(shipped) - exact);
    // The deficit channel is 1 - E as baked, clipped at 0, so it is measured against the same quantity.
    const double deficitError = std::abs(shipped.w - std::max(1.0 - (exact.x + exact.y), 0.0));
    return std::max({error.x, error.y, error.z, deficitError});
}

    // Evenly spread node indices over [first, last]: the "held on exact nodes" coordinate, where that axis adds no interpolation error.
std::vector<int> spreadNodes(int first, int last, int count) {
    std::vector<int> nodes(static_cast<std::size_t>(count));
    for (int k = 0; k < count; ++k) {
        nodes[static_cast<std::size_t>(k)] = first + ((k * (last - first)) / (count - 1));
    }
    return nodes;
}

PT_CHECK(albedo_table_interpolation, Slow, Exact) {
    // Each bound is the measured worst plus ~1.7x; the three directional worsts sit at roughness <= 0.022 and mu <= 4.4e-3.
    constexpr double kControlTolerance = 5e-5;
    // In E*mu: measured worst 7.1e-8 at roughness 1/255, where the grazing layer (width ~alpha) is narrower than the cell.
    constexpr double kFirstMuCellTolerance = 1.2e-7;
    constexpr double kAverageAlbedoTolerance = 8e-6;
    // Fractions across the first mu cell: the layer sits at the mu = 0 edge, so where the worst falls depends on its width vs the cell's.
    const std::array<double, 4> firstCellFractions = {0.2, 0.4, 0.6, 0.8};
    constexpr int kSpread = 16;

    const glm::ivec2 res = pathtracer::scene::albedoGridRes();
    const std::vector<int> muNodes = spreadNodes(0, res.y - 1, kSpread);
    const std::vector<int> roughnessNodes = spreadNodes(0, res.x - 1, kSpread);

    // Control first: both axes on exact nodes, so no interpolation happens and what is left is this file's Simpson against the generator.
    std::vector<InterpolationError> controlRows(static_cast<std::size_t>(res.x));
    tools::parallelFor(res.x, ctx.threads(), [&](int ri) {
        const double roughness = pathtracer::scene::albedoGridRoughness(static_cast<float>(ri));
        InterpolationError row{0.0, roughness, 0.0};
        for (int mi : muNodes) {
            const double mu = pathtracer::scene::albedoGridMu(static_cast<float>(mi));
            recordWorst(row, directionalAlbedoError(mu, roughness), roughness, mu);
        }
        controlRows[static_cast<std::size_t>(ri)] = row;
    });

    // Roughness axis: every cell midpoint on that axis, held on exact mu nodes.
    std::vector<InterpolationError> roughnessRows(static_cast<std::size_t>(res.x - 1));
    tools::parallelFor(res.x - 1, ctx.threads(), [&](int ri) {
        const double roughness = pathtracer::scene::albedoGridRoughness(static_cast<float>(ri) + 0.5F);
        InterpolationError row{0.0, roughness, 0.0};
        for (int mi : muNodes) {
            const double mu = pathtracer::scene::albedoGridMu(static_cast<float>(mi));
            recordWorst(row, directionalAlbedoError(mu, roughness), roughness, mu);
        }
        roughnessRows[static_cast<std::size_t>(ri)] = row;
    });

    // mu axis: every cell midpoint but the first, on exact roughness nodes; folding it in would let one boundary layer set the whole bound.
    std::vector<InterpolationError> muRows(roughnessNodes.size());
    tools::parallelFor(static_cast<int>(roughnessNodes.size()), ctx.threads(), [&](int k) {
        const int ri = roughnessNodes[static_cast<std::size_t>(k)];
        const double roughness = pathtracer::scene::albedoGridRoughness(static_cast<float>(ri));
        InterpolationError row{0.0, roughness, 0.0};
        for (int mi = 1; mi + 1 < res.y; ++mi) {
            const double mu = pathtracer::scene::albedoGridMu(static_cast<float>(mi) + 0.5F);
            recordWorst(row, directionalAlbedoError(mu, roughness), roughness, mu);
        }
        muRows[static_cast<std::size_t>(k)] = row;
    });

    // First mu cell: dense in roughness, on exact nodes there, so what is left is the cell alone, measured as energy sees it.
    std::vector<InterpolationError> firstCellRows(static_cast<std::size_t>(res.x));
    tools::parallelFor(res.x, ctx.threads(), [&](int ri) {
        const double roughness = pathtracer::scene::albedoGridRoughness(static_cast<float>(ri));
        InterpolationError row{0.0, roughness, 0.0};
        for (double fraction : firstCellFractions) {
            const double mu = pathtracer::scene::albedoGridMu(static_cast<float>(fraction));
            // In E*mu, the projected-solid-angle integrand every albedo integral sums, as the cell carries energy.
            recordWorst(row, directionalAlbedoError(mu, roughness) * mu, roughness, mu);
        }
        firstCellRows[static_cast<std::size_t>(ri)] = row;
    });

    // Eavg's own 1-D lerp, reaching every Kulla-Conty tint: a different route in, so its own number.
    std::vector<InterpolationError> averageRows(static_cast<std::size_t>(res.x - 1));
    tools::parallelFor(res.x - 1, ctx.threads(), [&](int ri) {
        const double roughness = pathtracer::scene::albedoGridRoughness(static_cast<float>(ri) + 0.5F);
        const double shipped = pathtracer::scene::averageAlbedoDeficit(static_cast<float>(roughness));
        const glm::dvec3 exact = referenceAverageAlbedo(alphaAt(roughness));
        const double delta = std::abs(shipped - std::max(1.0 - (exact.x + exact.y), 0.0));
        averageRows[static_cast<std::size_t>(ri)] = {delta, roughness, -1.0};
    });

    const auto reduce = [](const std::vector<InterpolationError>& rows) {
        InterpolationError worst{0.0, 0.0, 0.0};
        for (const InterpolationError& row : rows) {
            recordWorst(worst, row.worst, row.roughness, row.mu);
        }
        return worst;
    };

    const std::array<std::tuple<const char*, InterpolationError, double>, 5> measurements = {{
        {"control: both axes on nodes    ", reduce(controlRows), kControlTolerance},
        {"roughness axis, mu on nodes    ", reduce(roughnessRows), kAlbedoRoughnessAxisBound},
        {"mu axis cells 1..n, r on nodes ", reduce(muRows), kAlbedoMuAxisBound},
        {"first mu cell in E*mu, r on nodes", reduce(firstCellRows), kFirstMuCellTolerance},
        {"Eavg lerp, 1-D in roughness    ", reduce(averageRows), kAverageAlbedoTolerance},
    }};

    bool ok = true;
    std::cout << "bsdf_validate: albedo table interpolation error vs independent quadrature, worst F82 channel\n";
    std::cout << "  measurement                                 worst        at roughness   mu\n";
    for (const auto& [name, worst, tolerance] : measurements) {
        std::cout << "  " << name << "   " << worst.worst << "   " << worst.roughness << "   "
                  << worst.mu << '\n';
        if (!(worst.worst <= tolerance)) {
            std::cerr << "bsdf_validate: FAILED albedo table interpolation on the " << name
                       << " -- worst " << worst.worst << " at roughness " << worst.roughness << " mu "
                       << worst.mu << " exceeds " << tolerance
                       << ". The committed src/scene/albedo_table.inc lost accuracy on this axis.\n";
            ok = false;
        }
    }
    finish(ctx, ok, "albedo_table_interpolation failed; see the rows above");
    return;
}

// Exact-Fresnel dielectric reflection albedo R(mu) in double, the escape table's reflect channel on the reflect side's measure.
double referenceDielectricReflectAlbedo(double mu, double alpha, double ior) {
    constexpr int kPanels = 48;
    constexpr int kPsiNodes = 192;
    const double sinTv = std::sqrt(std::max(0.0, 1.0 - (mu * mu)));
    const auto azimuth = [&](double phi) {
        const double horizontal = sinTv * std::cos(phi);
        const double radius = std::sqrt((horizontal * horizontal) + (mu * mu));
        const double delta = std::atan2(horizontal, mu);
        const double psiMax = std::atan(std::tan(0.5 * (delta + (0.5 * kPiDouble))) / alpha);
        return gaussLegendre<kPsiNodes>(0.0, psiMax, [&](double psi) {
            const double thetaH = std::atan(alpha * std::tan(psi));
            const double woDotH = radius * std::cos(thetaH - delta);
            const double wiZ = radius * std::cos((2.0 * thetaH) - delta);
            return (woDotH / std::cos(thetaH)) * tools::quadrature::HeightCorrelated::reflect(mu, wiZ, alpha) * std::sin(psi) * std::cos(psi) *
                   referenceDielectricFresnel(woDotH, ior);
        });
    };
    return (2.0 / kPiDouble) * (simpson(0.0, 0.5 * kPiDouble, kPanels, azimuth) + simpson(0.5 * kPiDouble, kPiDouble, kPanels, azimuth));
}

// OpenPBR's glossy-diffuse is albedo scaling, f_spec + (1 - E_spec(mu_o)) f_diffuse: the diffuse weight is a function of wo alone.
PT_CHECK(glossy_diffuse_albedo_scaling, Slow, Exact) {
    // Simpson over the hemisphere against the lobe's own normalisation: the GGX peak at roughness 0.25 is the hardest panel.
    constexpr double kClosureTolerance = 2e-3;
    constexpr int kPanels = 256;
    constexpr double kWiInvarianceTolerance = 1e-6;
    const std::array<double, 4> iors = {1.33, 1.5, 2.0, 2.5};
    const std::array<double, 4> roughnesses = {0.25, 0.5, 0.75, 1.0};
    const std::array<double, 3> cosines = {0.4, 0.7, 1.0};
    const glm::vec3 albedo(0.8F, 0.3F, 0.1F);
    constexpr float kDiffuseRoughness = 0.5F;

    struct Worst {
        double table = 0.0;
        double closure = 0.0;
        double invariance = 0.0;
    };
    std::vector<Worst> worstByIor(iors.size());
    tools::parallelFor(static_cast<int>(iors.size()), ctx.threads(), [&](int k) {
        const double ior = iors[static_cast<std::size_t>(k)];
        Worst& worst = worstByIor[static_cast<std::size_t>(k)];
        for (double roughness : roughnesses) {
            const Surface params = makeDiffuseParams(albedo, kDiffuseRoughness, static_cast<float>(roughness), static_cast<float>(ior));
            for (double muO : cosines) {
                const float sinO = std::sqrt(std::max(0.0F, 1.0F - static_cast<float>(muO * muO)));
                const glm::vec3 wo(sinO, 0.0F, static_cast<float>(muO));
                const pathtracer::scene::BsdfClosure closure = tools::fixtures::closureOf(params, wo);
                const pathtracer::scene::DielectricSlab& slab = closure.dielectric;
                // The single-scattering albedo the scaling reads, against an exact-Fresnel quadrature of the same lobe.
                worst.table = std::max(worst.table, std::abs(slab.reflectSingle[0] - referenceDielectricReflectAlbedo(muO, alphaAt(roughness), ior)));
                // Single scattering's reflection must carry the energy the table gives it; the walks' share is smith_walk_matches_tables'.
                const double reflected = simpson(0.0, 1.0, kPanels, [&](double mu) {
                    const double sine = std::sqrt(std::max(0.0, 1.0 - (mu * mu)));
                    return simpson(0.0, 2.0 * kPiDouble, kPanels, [&](double phi) {
                        const glm::vec3 wi(static_cast<float>(sine * std::cos(phi)), static_cast<float>(sine * std::sin(phi)), static_cast<float>(mu));
                        return static_cast<double>(pathtracer::scene::evaluateClosedForm(closure, wi).specular[0]);
                    });
                });
                worst.closure = std::max(worst.closure, std::abs(reflected - slab.reflectSingle[0]));
                // diffuse / (EON * mu_i) is the weight itself, the same at every wi; the reference EON is independent of the shipped one.
                for (double muI : cosines) {
                    const float sinI = std::sqrt(std::max(0.0F, 1.0F - static_cast<float>(muI * muI)));
                    const glm::vec3 wi(sinI * std::cos(1.1F), sinI * std::sin(1.1F), static_cast<float>(muI));
                    const double measured = pathtracer::scene::evaluateClosedForm(closure, wi).diffuse[0] /
                                            (static_cast<double>(referenceEon(albedo, kDiffuseRoughness, wi, wo).x) * muI);
                    const double expected = 1.0 - (slab.reflectSingle[0] + slab.multiReflect);
                    worst.invariance = std::max(worst.invariance, std::abs(measured - expected) / expected);
                }
            }
        }
    });
    bool ok = true;
    std::cout << "bsdf_validate: glossy-diffuse albedo scaling, worst |R_ss - reference|, |int f_spec - E_spec|, wi-invariance\n";
    for (std::size_t k = 0; k < iors.size(); ++k) {
        const Worst& worst = worstByIor[k];
        std::cout << "    ior " << iors[k] << "   " << worst.table << "   " << worst.closure << "   " << worst.invariance << '\n';
        if (!(worst.table <= kEscapeTableBound && worst.closure <= kClosureTolerance && worst.invariance <= kWiInvarianceTolerance)) {
            std::cerr << "bsdf_validate: FAILED glossy-diffuse albedo scaling at ior=" << iors[k] << '\n';
            ok = false;
        }
    }
    finish(ctx, ok, "glossy_diffuse_albedo_scaling failed; see the rows above");
}

// Cauchy dispersion against its contract: (ior, abbe) means n_d with V_d = (n_d-1)/(n_F-n_C), so those identities are the specification.
PT_CHECK(cauchy_dispersion, Fast, Exact) {
    // Both bands are rounding headroom, not fit error: the Abbe band is relative for n_F-n_C's ~187x cancellation, the d-line absolute.
    constexpr float kDLineTolerance = 1e-6F;
    constexpr float kAbbeRelativeTolerance = 1e-4F;

    struct Glass {
        const char* name;
        float iorD;
        float abbe;
    };
    // Real catalogue materials spanning the range, including the two OpenPBR names as mid-dispersion; published constants, not fits.
    const std::array<Glass, 4> glasses{{
        {"Schott N-BK7 (crown)", 1.5168F, 64.17F},
        {"Schott SF10 (dense flint)", 1.72825F, 28.53F},
        {"water, 20C", 1.333F, 55.4F},
        {"diamond", 2.417F, 55.3F},
    }};
    // OpenPBR's Fraunhofer lines d, F and C, the wavelengths V_d is defined at.
    constexpr float kLambdaDNm = 587.6F;
    constexpr float kLambdaFNm = 486.1F;
    constexpr float kLambdaCNm = 656.3F;
    // The sampled range's long end, the photopic peak and the short end: every index a path's lanes can disperse to lies between.
    constexpr auto kLongNm = static_cast<float>(pathtracer::scene::cie::kLambdaMaxNm);
    constexpr float kPeakNm = 555.0F;
    constexpr auto kShortNm = static_cast<float>(pathtracer::scene::cie::kLambdaMinNm);

    bool ok = true;
    std::cout << "bsdf_validate: Cauchy dispersion inverted from (ior, abbe)\n";
    for (const Glass& glass : glasses) {
        const float nD = pathtracer::scene::cauchyIor(glass.iorD, glass.abbe, kLambdaDNm);
        const float nF = pathtracer::scene::cauchyIor(glass.iorD, glass.abbe, kLambdaFNm);
        const float nC = pathtracer::scene::cauchyIor(glass.iorD, glass.abbe, kLambdaCNm);
        const float measuredAbbeDifference = nF - nC;
        // The Abbe number's definition, rearranged. Computed here from the authored inputs alone.
        const float expectedAbbeDifference = (glass.iorD - 1.0F) / glass.abbe;

        const float nRed = pathtracer::scene::cauchyIor(glass.iorD, glass.abbe, kLongNm);
        const float nGreen = pathtracer::scene::cauchyIor(glass.iorD, glass.abbe, kPeakNm);
        const float nBlue = pathtracer::scene::cauchyIor(glass.iorD, glass.abbe, kShortNm);

        std::cout << "  " << glass.name;
        for (std::size_t pad = std::string(glass.name).size(); pad < 28; ++pad) {
            std::cout << ' ';
        }
        std::cout << "n_d " << nD << "   n_F-n_C " << measuredAbbeDifference << " (expected "
                  << expectedAbbeDifference << ")   830/555/360 nm [" << nRed << ", " << nGreen << ", " << nBlue
                  << "]   dn(B-R) " << (nBlue - nRed) << '\n';

        if (!(std::fabs(nD - glass.iorD) <= kDLineTolerance)) {
            std::cerr << "bsdf_validate: FAILED d-line index for " << glass.name << " -- n(lambda_d) "
                      << nD << ", authored ior " << glass.iorD
                      << ". The authored ior IS the index at the d line; a dispersion curve that does not"
                         " pass through it has changed the material, not just spread it.\n";
            ok = false;
        }
        if (!(std::fabs(measuredAbbeDifference - expectedAbbeDifference) <=
              kAbbeRelativeTolerance * expectedAbbeDifference)) {
            std::cerr << "bsdf_validate: FAILED Abbe difference for " << glass.name << " -- n_F - n_C "
                      << measuredAbbeDifference << ", expected " << expectedAbbeDifference
                      << " = (ior-1)/abbe. That equation is the definition of the Abbe number, so the"
                         " authored abbe does not mean what it says.\n";
            ok = false;
        }
        // Normal dispersion: index falls with wavelength, so the short end bends most, pinning B's sign.
        if (!(nBlue > nGreen && nGreen > nRed)) {
            std::cerr << "bsdf_validate: FAILED normal dispersion ordering for " << glass.name
                      << " -- indices at 830/555/360 nm [" << nRed << ", " << nGreen << ", " << nBlue
                      << "] are not increasing toward short wavelengths. A transparent dielectric has no anomalous"
                         " dispersion in the visible band.\n";
            ok = false;
        }
    }

    // V_d infinite, dispersion scale 0, is the off switch every non-dispersive material relies on: B = 0, so the ior returns bit-exact.
    std::cout << "  infinite V_d returns the authored ior unchanged at every wavelength\n";
    for (const Glass& glass : glasses) {
        for (float lambda : {kShortNm, kLambdaFNm, kLambdaDNm, kLambdaCNm, kLongNm}) {
            const float n = pathtracer::scene::cauchyIor(glass.iorD, std::numeric_limits<float>::infinity(), lambda);
            if (n != glass.iorD) {
                std::cerr << "bsdf_validate: FAILED infinite-V_d no-op at ior " << glass.iorD << " lambda "
                          << lambda << " -- returned " << n
                          << ", expected the authored ior bit-for-bit.\n";
                ok = false;
            }
        }
    }
    finish(ctx, ok, "cauchy_dispersion failed; see the rows above");
    return;
}

// Metal F82 via the public API at the mirrored pair, smooth enough that multiple scattering is negligible: f = K * F82, so ratios are F's.
PT_CHECK(metal_fresnel, Fast, Exact) {
    // A quotient of float BSDF values against a double reference: relative, a few float roundings of the lobe and the ratio.
    constexpr double kRelativeTolerance = 2e-5;
    constexpr float kSmoothRoughness = 0.05F;
    // The property Schlick structurally cannot have: at grazing a black specular_color must sit well below a white one.
    constexpr double kMinGrazingSeparation = 0.05;
    const std::array<float, 4> reflectivities = {0.1F, 0.5F, 0.95F, 1.0F};
    const std::array<float, 5> tints = {0.0F, 0.25F, 0.5F, 0.75F, 1.0F};
    const std::array<float, 4> cosines = {1.0F, 0.6F, static_cast<float>(kMuBar), 0.05F};
    const std::array<float, 3> weights = {0.5F, 1.0F, 1.5F};

    bool ok = true;
    int rowsChecked = 0;
    std::cout << "bsdf_validate: metal F82-tint Fresnel against the specification's formula\n";
    for (float reflectivity : reflectivities) {
        for (float tint : tints) {
            for (float weight : weights) {
                const Surface params = paramsWith([&](OpenPbrInputs<Constant>& inputs) {
                    inputs.baseColor = Rgb(reflectivity);
                    inputs.baseMetalness = 1.0F;
                    inputs.specularRoughness = kSmoothRoughness;
                    inputs.specularColor = Rgb(tint);
                    inputs.specularWeight = weight;
                });
                for (float cosine : cosines) {
                    // viewFresnel is the macro Fresnel the lobe evaluates at its own facet: the curve itself, not a BSDF reading.
                    const double measured = viewFresnel(params, cosine).x;
                    const double expected = weight * referenceF82(reflectivity, tint, cosine);
                    ++rowsChecked;
                    // Floored at 1e-2 of a unit reflectance: where F82 is 0 by definition, float rounding leaves a few 1e-8 either side.
                    if (!(std::abs(measured - expected) <= kRelativeTolerance * std::max(std::abs(expected), 1e-2))) {
                        std::cerr << "bsdf_validate: FAILED metal F82 at F0=" << reflectivity << " specular_color=" << tint
                                  << " specular_weight=" << weight << " cos=" << cosine << " measured " << measured << " vs " << expected << '\n';
                        ok = false;
                    }
                }
                // F(1) = specular_weight * F0 and F(1/7) = specular_weight * tint * Schlick(1/7): the two points the tint is defined by.
                const double schlickAtMuBar = reflectivity + ((1.0 - reflectivity) * std::pow(1.0 - kMuBar, 5.0));
                const double atMuBar = viewFresnel(params, static_cast<float>(kMuBar)).x;
                if (!(std::abs(atMuBar - (weight * tint * schlickAtMuBar)) <= kRelativeTolerance * std::max(weight * schlickAtMuBar, 1e-2))) {
                    std::cerr << "bsdf_validate: FAILED F82 definition at F0=" << reflectivity << " specular_color=" << tint
                              << ": F(1/7) " << atMuBar << " is not specular_color * Schlick(1/7)\n";
                    ok = false;
                }
            }
        }
        // The dip Schlick cannot express: below a perfect mirror a black tint reflects less at grazing than a white one.
        if (reflectivity < 1.0F) {
            const auto atGrazing = [&](float tint) {
                return viewFresnel(makeColoredMetalParams(kSmoothRoughness, glm::vec3(tint)), static_cast<float>(kMuBar)).x;
            };
            const double separation = (atGrazing(1.0F) - atGrazing(0.0F)) / atGrazing(1.0F);
            if (!(separation >= kMinGrazingSeparation)) {
                std::cerr << "bsdf_validate: FAILED F82 grazing dip at F0 0.5: separation " << separation << '\n';
                ok = false;
            }
        }
    }
    std::cout << "  " << rowsChecked << " points against the formula\n";
    finish(ctx, ok, "metal_fresnel failed; see the rows above");
}

// base_metalness mixes two complete bases, so every lobe value is exactly linear in it: metal is weighted once, not twice.
PT_CHECK(fractional_metal_is_linear, Fast, Exact) {
    constexpr float kRelativeTolerance = 1e-5F;
    const std::array<float, 3> roughnesses = {0.1F, 0.4F, 0.9F};
    const std::array<float, 3> metalnesses = {0.25F, 0.5F, 0.75F};
    const std::array<float, 2> transmissions = {0.0F, 0.6F};
    const std::array<float, 4> cosines = {1.0F, 0.7F, 0.4F, 0.15F};
    const glm::vec3 baseColor(0.9F, 0.6F, 0.3F);
    const glm::vec3 tint(0.8F, 0.7F, 0.95F);

    bool ok = true;
    int rowsChecked = 0;
    for (float roughness : roughnesses) {
        for (float transmission : transmissions) {
            const auto at = [&](float metalness) {
                return paramsWith([&](OpenPbrInputs<Constant>& inputs) {
                    inputs.baseColor = Rgb(baseColor);
                    inputs.specularColor = Rgb(tint);
                    inputs.specularRoughness = roughness;
                    inputs.transmissionWeight = transmission;
                    inputs.baseMetalness = metalness;
                });
            };
            const Surface dielectric = at(0.0F);
            const Surface metal = at(1.0F);
            for (float metalness : metalnesses) {
                const Surface mixed = at(metalness);
                for (float muA : cosines) {
                    for (float muB : cosines) {
                        const float sinA = std::sqrt(std::max(0.0F, 1.0F - (muA * muA)));
                        const float sinB = std::sqrt(std::max(0.0F, 1.0F - (muB * muB)));
                        const glm::vec3 wo(sinA, 0.0F, muA);
                        const glm::vec3 wi(sinB * std::cos(1.1F), sinB * std::sin(1.1F), muB);
                        const SampledSpectrum expected = ((1.0F - metalness) * evaluateSeeded(dielectric, wo, wi).total()) +
                                                   (metalness * evaluateSeeded(metal, wo, wi).total());
                        const SampledSpectrum measured = evaluateSeeded(mixed, wo, wi).total();
                        ++rowsChecked;
                        if (!(maxChannel(abs(measured - expected)) <= kRelativeTolerance * std::max(maxChannel(expected), 1e-4F))) {
                            std::cerr << "bsdf_validate: FAILED fractional metal linearity at roughness=" << roughness
                                      << " transmission=" << transmission << " metalness=" << metalness << " muO=" << muA << " muI=" << muB
                                      << " f=" << measured[0] << " vs mix " << expected[0] << '\n';
                            ok = false;
                        }
                    }
                }
            }
        }
    }
    std::cout << "bsdf_validate: fractional metal, " << rowsChecked << " pairs exactly linear in base_metalness\n";
    finish(ctx, ok, "fractional_metal_is_linear failed; see the rows above");
}

// specular_weight scales the dielectric's normal-incidence reflectance, F0 = xi * F_s, through the modulated ior OpenPBR specifies.
PT_CHECK(specular_weight_modulates_f0, Fast, Exact) {
    constexpr double kRelativeTolerance = 4e-6;
    const std::array<float, 4> iors = {1.33F, 1.5F, 2.0F, 2.5F};
    bool ok = true;
    for (float ior : iors) {
        const double reflectance = std::pow((ior - 1.0) / (ior + 1.0), 2.0);
        for (double weight : {0.0, 0.25, 0.5, 1.0, 1.5, 0.5 / reflectance}) {
            const Surface params = paramsWith([&](OpenPbrInputs<Constant>& inputs) {
                inputs.specularIor = ior;
                inputs.specularWeight = static_cast<float>(weight);
            });
            const double measured = viewFresnel(params, 1.0F).x;
            const double expected = std::min(weight * reflectance, 1.0);
            if (!(std::abs(measured - expected) <= kRelativeTolerance * std::max(expected, 1e-6))) {
                std::cerr << "bsdf_validate: FAILED specular_weight at ior=" << ior << " weight=" << weight << " F(1) " << measured
                          << " vs xi*F_s " << expected << '\n';
                ok = false;
            }
        }
    }
    finish(ctx, ok, "specular_weight_modulates_f0 failed; see the rows above");
}

// specular_color tints the dielectric's reflection from above, OpenPBR's non-physical highlight tint; transmission stays untinted.
PT_CHECK(specular_color_tints_reflection_only, Fast, Exact) {
    constexpr float kRelativeTolerance = 1e-6F;
    const glm::vec3 tint(0.9F, 0.5F, 0.2F);
    bool ok = true;
    for (float roughness : {0.2F, 0.6F}) {
        const auto make = [&](glm::vec3 colour) {
            return paramsWith([&](OpenPbrInputs<Constant>& inputs) {
                inputs.specularRoughness = roughness;
                inputs.transmissionWeight = 1.0F;
                inputs.specularColor = Rgb(colour);
            });
        };
        const Surface white = make(glm::vec3(1.0F));
        const Surface tinted = make(tint);
        const glm::vec3 wo(0.6F, 0.0F, 0.8F);
        const glm::vec3 reflected(-0.6F, 0.0F, 0.8F);
        const glm::vec3 refracted = glm::refract(-wo, glm::vec3(0.0F, 0.0F, 1.0F), 1.0F / 1.5F);
        const SampledSpectrum specularWhite = evaluateSeeded(white, wo, reflected).specular;
        const SampledSpectrum specularTinted = evaluateSeeded(tinted, wo, reflected).specular;
        const SampledSpectrum transmitWhite = evaluateSeeded(white, wo, refracted).transmission;
        const SampledSpectrum transmitTinted = evaluateSeeded(tinted, wo, refracted).transmission;
        if (!(maxChannel(abs(specularTinted - (tools::fixtures::lanesOf(Rgb(tint)) * specularWhite))) <= kRelativeTolerance * maxChannel(specularWhite))) {
            std::cerr << "bsdf_validate: FAILED specular_color does not scale the reflection at roughness " << roughness << '\n';
            ok = false;
        }
        if (transmitTinted != transmitWhite || !(maxChannel(transmitWhite) > 0.0F)) {
            std::cerr << "bsdf_validate: FAILED specular_color reached the transmission at roughness " << roughness << '\n';
            ok = false;
        }
    }
    finish(ctx, ok, "specular_color_tints_reflection_only failed; see the rows above");
}

// The specular lobe's closed form at the mirrored pair in double: nh is exactly +z, so D = 1/(pi*alpha^2) exactly and G2 uses one cosine.
double specularGeometry(double alpha, double cosine) {
    const double alpha2 = alpha * alpha;
    const double d = 1.0 / (kPiDouble * alpha2);
    const double tan2 = (1.0 - (cosine * cosine)) / (cosine * cosine);
    const double lambda = 0.5 * (-1.0 + std::sqrt(1.0 + (alpha2 * tan2)));
    const double g2 = 1.0 / (1.0 + (2.0 * lambda));
    return (d * g2) / (4.0 * cosine * cosine);
}

// The only instrument reading the specular lobe's absolute magnitude, sampleBsdf's f/pdf cancelling a common factor; grazing to cos 1e-7.
PT_CHECK(dielectric_fresnel, Fast, Exact) {
    // Float32 round-off against a double reference, relative to F since rounding is; M is not resolvable at these roughnesses.
    constexpr double kFresnelTolerance = 4.7e-7;
    // Normal incidence is an exact identity, not a fit: referenceDielectricFresnel(1, n) is ((n-1)/(n+1))^2, both polarisations equal.
    constexpr double kNormalIncidenceTolerance = 3e-8;
    const std::array<double, 4> iors = {1.1, 1.5, 1.5168, 2.5};   // 1.5168 is glass.json's own N-BK7 value
    const std::array<float, 3> roughnesses = {0.02F, 0.05F, 0.1F};
    const std::array<float, 14> cosines = {1.0F,  0.9F,  0.7F,  0.5F,  0.35F, 0.25F, 0.15F,
                                           0.08F, 0.02F, 4e-4F, 2e-4F, 1e-4F, 1e-5F, 1e-7F};

    bool ok = true;
    int rowsChecked = 0;
    std::cout << "bsdf_validate: dielectric Fresnel, absolute lobe magnitude vs exact unpolarized\n";
    std::cout << "  ior      rough   worst |err|/tol   F(cos=1e-7) measured / exact\n";
    for (double ior : iors) {
        for (float roughness : roughnesses) {
            const double alpha =
                static_cast<double>(roughness) * roughness;
            const Surface params = paramsWith([&](OpenPbrInputs<Constant>& inputs) {
                inputs.specularRoughness = roughness;
                inputs.specularIor = static_cast<float>(ior);
            });
            double worstError = 0.0;
            double previous = -1.0;
            double atGrazing = 0.0;
            for (float cosine : cosines) {
                const float sine = std::sqrt(std::max(0.0F, 1.0F - (cosine * cosine)));
                const glm::vec3 wo(sine, 0.0F, cosine);
                const glm::vec3 wi(-sine, 0.0F, cosine);
                // The single-scattering lobe alone, the closed form: the walks' 2+ orders are not the Fresnel this checks.
                const double measured = static_cast<double>(tools::fixtures::evaluateClosedForm(params, wo, wi).specular[0]) /
                                        (specularGeometry(alpha, cosine) * cosine);
                const double expected = referenceDielectricFresnel(cosine, ior);
                const double tolerance = cosine == 1.0F ? kNormalIncidenceTolerance : kFresnelTolerance * expected;
                ++rowsChecked;
                worstError = std::max(worstError, std::abs(measured - expected) / tolerance);
                atGrazing = measured;
                if (!(std::abs(measured - expected) <= tolerance)) {
                    std::cerr << "bsdf_validate: FAILED dielectric Fresnel at ior=" << ior
                              << " roughness=" << roughness << " cos=" << cosine << " measured " << measured
                              << " vs reference " << expected << " (tolerance " << tolerance
                              << "); the lobe's absolute magnitude is D*G2*F/(4*muO), so this fires on an "
                                 "error in any of the three\n";
                    ok = false;
                }
                // Strict, no epsilon: unpolarized external reflection is monotone in theta for n > 1, and the smallest step clears noise.
                if (previous >= 0.0 && !(measured > previous)) {
                    std::cerr << "bsdf_validate: FAILED dielectric Fresnel monotonicity at ior=" << ior
                              << " roughness=" << roughness << " cos=" << cosine << " gave " << measured
                              << " after " << previous
                              << "; reflectance must rise strictly as the view approaches grazing\n";
                    ok = false;
                }
                previous = measured;
            }
            std::cout << "  " << ior << "      " << roughness << "    " << worstError << "    " << atGrazing
                      << " / " << referenceDielectricFresnel(cosines.back(), ior) << '\n';
        }
    }
    // Index match, out of the sweep: at ior 1 the curve is identically zero; the cosines run to 1e-5, where the old Snell form hit TIR.
    const std::array<float, 8> indexMatchedCosines = {1.0F,     0.5F,          0.02F,  1e-3F,
                                                      2.44e-4F, 1.7263349e-4F, 1e-4F, 1e-5F};
    int indexMatchedRows = 0;
    for (float roughness : roughnesses) {
        const Surface params = paramsWith([&](OpenPbrInputs<Constant>& inputs) {
            inputs.specularRoughness = roughness;
            inputs.specularIor = 1.0F;
        });
        for (float cosine : indexMatchedCosines) {
            const float sine = std::sqrt(std::max(0.0F, 1.0F - (cosine * cosine)));
            const glm::vec3 wo(sine, 0.0F, cosine);
            const glm::vec3 wi(-sine, 0.0F, cosine);
            const float measured = maxChannel(evaluateSeeded(params, wo, wi).specular);
            ++indexMatchedRows;
            if (!(measured == 0.0F)) {
                std::cerr << "bsdf_validate: FAILED dielectric Fresnel at index match, roughness="
                          << roughness << " cos=" << cosine << " gave " << measured
                          << "; an ior-1 interface has no critical angle and reflects nothing, so the "
                             "specular lobe must be exactly zero at every angle\n";
                ok = false;
            }
        }
    }
    // No anti-vacuity guard here: both arrays are non-empty at compile time, every row is compared, and the count is fixed.
    std::cout << "  dielectric Fresnel: " << rowsChecked << " points vs reference, "
              << indexMatchedRows << " index-matched rows at exactly zero\n";
    finish(ctx, ok, "dielectric_fresnel failed; see the rows above");
    return;
}

// Helmholtz reciprocity per slab: the reflections and EON are symmetric; OpenPBR's albedo-scaling weight on the diffuse is wo's alone.
PT_CHECK(reciprocity, Fast, Exact) {
    constexpr float kRelativeTolerance = 1e-4F;
    const std::array<float, 4> roughnesses = {0.05F, 0.25F, 0.5F, 1.0F};
    const std::array<float, 3> metallics = {0.0F, 0.5F, 1.0F};
    const std::array<float, 4> cosines = {1.0F, 0.7F, 0.4F, 0.15F};
    // At 0 the diffuse lobe is Lambertian and reciprocal for free, so the sweep is what puts EON under this check.
    const std::array<float, 3> diffuseRoughnesses = {0.0F, 0.5F, 1.0F};

    bool ok = true;
    for (float roughness : roughnesses) {
        for (float metallic : metallics) {
            for (float diffuseRoughness : diffuseRoughnesses) {
                const Surface params = makeParams(roughness, metallic, 0.0F, diffuseRoughness);
                for (float muA : cosines) {
                    for (float muB : cosines) {
                        // Non-coplanar pair: a shared azimuth would leave a swapped-phi bug invisible.
                        const float sinA = std::sqrt(std::max(0.0F, 1.0F - (muA * muA)));
                        const float sinB = std::sqrt(std::max(0.0F, 1.0F - (muB * muB)));
                        const glm::vec3 wo(sinA, 0.0F, muA);
                        const glm::vec3 wi(sinB * std::cos(1.1F), sinB * std::sin(1.1F), muB);
                        const pathtracer::scene::BsdfClosure out = tools::fixtures::closureOf(params, wo);
                        const pathtracer::scene::BsdfClosure back = tools::fixtures::closureOf(params, wi);
                        const pathtracer::scene::BsdfEval forward = pathtracer::scene::evaluateClosedForm(out, wi);
                        const pathtracer::scene::BsdfEval reverse = pathtracer::scene::evaluateClosedForm(back, wo);
                        const auto check = [&](const SampledSpectrum& f, const SampledSpectrum& g, const char* slab) {
                            const float scale = std::max(maxChannel(f), maxChannel(g));
                            if (!(maxChannel(abs(f - g)) <= kRelativeTolerance * std::max(scale, 1e-4F))) {
                                std::cerr << "bsdf_validate: FAILED " << slab << " reciprocity at roughness=" << roughness
                                          << " metallic=" << metallic << " diffuseRoughness=" << diffuseRoughness << " muO=" << muA
                                          << " muI=" << muB << " f(wo->wi)=" << f[0] << " f(wi->wo)=" << g[0] << '\n';
                                ok = false;
                            }
                        };
                        // Bare f from the cosine-weighted values; the diffuse also divides out the weight albedo scaling puts on it at wo.
                        check(forward.specular / muB, reverse.specular / muA, "specular");
                        if (metallic < 1.0F) {
                            check(forward.diffuse / (out.diffuseWeight * muB), reverse.diffuse / (back.diffuseWeight * muA), "diffuse");
                        }
                    }
                }
            }
        }
    }
    finish(ctx, ok, "reciprocity failed; see the rows above");
    return;
}

// eta^2-corrected transmission reciprocity of the closed forms; the walks' 2+ orders hold it in expectation (dielectric_multi_reciprocity).
PT_CHECK(transmission_reciprocity, Fast, Exact) {
    // Not checkReciprocity's 1e-4: D is sharply peaked at these alphas and the two queries build ht from differently scaled sums.
    constexpr float kRelativeTolerance = 1e-2F;
    const std::array<float, 2> roughnesses = {0.05F, 0.10F};
    const std::array<float, 3> iors = {1.2F, 1.5F, 2.0F};
    const std::array<float, 4> cosines = {1.0F, 0.9F, 0.7F, 0.5F};
    const std::array<float, 5> offsets = {0.0F, 0.5F, 1.0F, 2.0F, 4.0F};  // multiples of alpha
    // Perturbation axes: out-of-plane and diagonal put wo and wi at different azimuths, so a swapped-phi error cannot hide.
    const std::array<glm::vec3, 3> axes = {
        {{0.0F, 1.0F, 0.0F}, {1.0F, 0.0F, 0.0F}, {0.70710678F, 0.70710678F, 0.0F}}};

    bool ok = true;
    int pairsSeen = 0;
    for (float roughness : roughnesses) {
        const float alpha = roughness * roughness;
        for (float ior : iors) {
            const Surface params = paramsWith([&](OpenPbrInputs<Constant>& inputs) {
                inputs.specularRoughness = roughness;
                inputs.specularIor = ior;
                inputs.transmissionWeight = 1.0F;
            });
            for (float mu : cosines) {
                const glm::vec3 wo(std::sqrt(std::max(0.0F, 1.0F - (mu * mu))), 0.0F, mu);
                const glm::vec3 refracted =
                    glm::refract(-wo, glm::vec3(0.0F, 0.0F, 1.0F), 1.0F / ior);
                for (float offset : offsets) {
                    const float angle = offset * alpha;
                    for (std::size_t axisIndex = 0; axisIndex < axes.size(); ++axisIndex) {
                        // A zero offset lands on the refracted direction whatever the axis, so only the first pass over it is distinct.
                        if (offset == 0.0F && axisIndex > 0) {
                            continue;
                        }
                        const glm::vec3& axis = axes[axisIndex];
                        const glm::vec3 tangent =
                            glm::normalize(axis - (refracted * glm::dot(axis, refracted)));
                        const glm::vec3 wi = glm::normalize((std::cos(angle) * refracted) +
                                                             (std::sin(angle) * tangent));
                        // Bare f from the cosine-weighted values: each direction's own |cos| divides out.
                        const SampledSpectrum forward = tools::fixtures::evaluateClosedForm(params, wo, wi).total() * ior * ior / std::abs(wi.z);
                        const SampledSpectrum reverse = tools::fixtures::evaluateClosedForm(params, wi, wo).total() / std::abs(wo.z);
                        const float scale = std::max(maxChannel(forward), maxChannel(reverse));
                        if (scale <= 0.0F) {
                            continue;
                        }
                        ++pairsSeen;
                        if (!(maxChannel(abs(forward - reverse)) <= kRelativeTolerance * scale)) {
                            std::cerr << "bsdf_validate: FAILED transmission reciprocity at roughness="
                                      << roughness << " ior=" << ior << " muO=" << mu
                                      << " offset=" << offset << "*alpha"
                                      << " f(wo->wi)*ior^2=" << maxChannel(forward)
                                      << " f(wi->wo)=" << maxChannel(reverse) << '\n';
                            ok = false;
                        }
                    }
                }
            }
        }
    }
    if (pairsSeen == 0) {
        std::cerr << "bsdf_validate: FAILED transmission reciprocity observed zero non-zero pairs -- "
                     "every constructed wi missed the lobe, so nothing was tested\n";
        ok = false;
    }
    std::cout << "  transmission reciprocity: " << pairsSeen << " non-zero pairs\n";
    finish(ctx, ok, "transmission_reciprocity failed; see the rows above");
    return;
}

// Transmission at ior 1, needing no reference: the only check reaching the Snell block's cos^2 TIR predicate there, at every roughness.
PT_CHECK(index_matched_transmission, Fast, Exact) {
    // Straight-through is algebraic at r == 1, but it is reached through the shipped code path rather than asserted of it.
    constexpr float kDirectionTolerance = 1.2e-7F;
    // Not throughput == tint: sampleBsdf returns f/pdf, so a draw carries tint/P; chromaticity is the noise-free invariant instead.
    constexpr float kChromaticityTolerance = 1.2e-7F;
    constexpr int kRoughDraws = 4096;
    constexpr float kSmoothRoughness = 0.0F;   // the smooth interface: the delta branch
    constexpr float kRoughRoughness = 0.3F;     // alpha 0.09, comfortably above it: the refractAbout branch
    // Reaches 1e-5 as checkIndexMatchedCoat does: 2.44e-4 is 2^-12, and every row at or below it returned nullopt on the pre-fix code.
    const std::array<float, 8> cosines = {1.0F,     0.7F,          0.1F,   1e-3F,
                                          2.44e-4F, 1.7263349e-4F, 1e-4F, 1e-5F};
    // Chromatic on purpose: a white tint cannot distinguish a preserved throughput from one that merely kept its brightness.
    const glm::vec3 tint(0.8F, 0.5F, 0.2F);

    bool ok = true;
    int rowsChecked = 0;
    float worstDirection = 0.0F;
    float worstChromaticity = 0.0F;
    int roughRejections = 0;
    int transmittedAtNormal = -1;   // set by the first row, cos 1, where no formulation can report TIR
    std::cout << "bsdf_validate: index-matched transmission, straight through at every angle (ior 1)\n";
    for (float cosine : cosines) {
        const float sine = std::sqrt(std::max(0.0F, 1.0F - (cosine * cosine)));
        const glm::vec3 wo(sine, 0.0F, cosine);
        Surface smoothParams = makeTransmissiveTintParams(kSmoothRoughness, glm::vec3(1.0F), tint);
        smoothParams.specularIor = 1.0F;
        pathtracer::scene::Sampler sampler(0, 0, 0, 1, 9100U);
        const std::optional<pathtracer::scene::BsdfSample> smooth =
            tools::fixtures::sampleBsdf(smoothParams, wo, sampler);
        ++rowsChecked;
        if (!smooth.has_value()) {
            std::cerr << "bsdf_validate: FAILED index-matched transmission at cos=" << cosine
                      << " -- the smooth branch returned no sample; an ior-1 interface has no critical "
                         "angle, so refraction cannot fail at any angle and the energy is simply lost\n";
            ok = false;
            continue;
        }
        const float directionErr = maxChannel(glm::abs(smooth->wiLocal + wo));
        const glm::vec3 ratio = tools::fixtures::channels(smooth->throughputWeight) / tint;
        const float chromaticityErr = maxChannel(ratio) - minChannel(ratio);
        worstDirection = std::max(worstDirection, directionErr);
        worstChromaticity = std::max(worstChromaticity, chromaticityErr);
        if (!(directionErr <= kDirectionTolerance)) {
            std::cerr << "bsdf_validate: FAILED index-matched transmission direction at cos=" << cosine
                      << " -- got (" << smooth->wiLocal.x << ", " << smooth->wiLocal.y << ", "
                      << smooth->wiLocal.z << "), expected -wo; an index-matched interface cannot bend a ray\n";
            ok = false;
        }
        if (!(chromaticityErr <= kChromaticityTolerance)) {
            std::cerr << "bsdf_validate: FAILED index-matched transmission chromaticity at cos=" << cosine
                      << " -- throughput/tint is (" << ratio.x << ", " << ratio.y << ", " << ratio.z
                      << "), not one scalar; at ior 1 nothing but the tint can colour a transmitted ray\n";
            ok = false;
        }

        // The rough draws must select that same delta branch and carry that same throughput; every draw is asserted, not merely counted.
        Surface roughParams = smoothParams;
        roughParams.specularRoughness = kRoughRoughness;
        int rejected = 0;
        int transmitted = 0;
        int notDelta = 0;
        int notFinite = 0;
        float roughDirection = 0.0F;
        float roughChromaticity = 0.0F;
        for (int i = 0; i < kRoughDraws; ++i) {
            pathtracer::scene::Sampler roughSampler(0, 0, i, kRoughDraws, 9200U);
            const std::optional<pathtracer::scene::BsdfSample> rough =
                tools::fixtures::sampleBsdf(roughParams, wo, roughSampler);
            if (!rough.has_value()) {
                ++rejected;
                continue;
            }
            if (rough->type != pathtracer::scene::LobeType::Transmission) {
                continue;
            }
            ++transmitted;
            const SampledSpectrum weight = rough->throughputWeight;
            if (!std::isfinite(weight[0]) || !std::isfinite(weight[1]) || !std::isfinite(weight[2])) {
                ++notFinite;
                continue;
            }
            if (rough->pdf != 0.0F) {
                ++notDelta;
            }
            const glm::vec3 roughRatio = tools::fixtures::channels(weight) / tint;
            roughDirection = std::max(roughDirection, maxChannel(glm::abs(rough->wiLocal + wo)));
            roughChromaticity =
                std::max(roughChromaticity, maxChannel(roughRatio) - minChannel(roughRatio));
        }
        worstDirection = std::max(worstDirection, roughDirection);
        worstChromaticity = std::max(worstChromaticity, roughChromaticity);
        roughRejections += rejected;
        if (transmittedAtNormal < 0) {
            transmittedAtNormal = transmitted;
        }
        std::cout << "  cos " << cosine << ": rough draws " << kRoughDraws << ", transmission "
                  << transmitted << ", rejected " << rejected << ", non-delta " << notDelta
                  << ", non-finite " << notFinite << '\n';
        if (notFinite != 0) {
            std::cerr << "bsdf_validate: FAILED index-matched rough transmission at cos=" << cosine
                      << " -- " << notFinite << " of " << transmitted
                      << " transmission draws carried a non-finite throughput; at ior 1 the lobe is a "
                         "delta and every draw must carry tint/P, so a NaN here is the zero half-vector "
                         "an index-matched rough refraction forms\n";
            ok = false;
        }
        if (notDelta != 0) {
            std::cerr << "bsdf_validate: FAILED index-matched rough transmission at cos=" << cosine
                      << " -- " << notDelta << " of " << transmitted
                      << " transmission draws reported a continuous pdf; an index-matched interface has "
                         "no rough lobe to sample at any roughness\n";
            ok = false;
        }
        // Nothing may reflect: exact dielectric Fresnel is identically zero at ior 1, so the reflection lobe has no value to carry.
        for (float wiZ : {0.9F, 0.5F, 0.15F}) {
            const glm::vec3 wi(std::sqrt(std::max(0.0F, 1.0F - (wiZ * wiZ))), 0.0F, wiZ);
            const SampledSpectrum reflected = evaluateSeeded(roughParams, wo, wi).specular;
            if (maxChannel(reflected) != 0.0F) {
                std::cerr << "bsdf_validate: FAILED index-matched reflection at cos=" << cosine
                          << " wi.z=" << wiZ << " -- reflected (" << reflected[0] << ", " << reflected[1]
                          << ", " << reflected[2]
                          << "), expected exactly 0; an index-matched interface reflects nothing at any "
                             "angle, so this is multiple-scattering compensation returning a deficit that "
                             "does not exist\n";
                ok = false;
            }
        }

        // The same two backstops the smooth row carries: existing and finite is not enough, the sample must point the right way.
        if (!(roughDirection <= kDirectionTolerance)) {
            std::cerr << "bsdf_validate: FAILED index-matched rough transmission direction at cos="
                      << cosine << " -- worst |wi + wo| " << roughDirection
                      << " over the rough draws; an index-matched interface cannot bend a ray whatever "
                         "microfacet normal it draws\n";
            ok = false;
        }
        if (!(roughChromaticity <= kChromaticityTolerance)) {
            std::cerr << "bsdf_validate: FAILED index-matched rough transmission chromaticity at cos="
                      << cosine << " -- worst throughput/tint spread " << roughChromaticity
                      << " over the rough draws; at ior 1 nothing but the tint can colour a transmitted "
                         "ray\n";
            ok = false;
        }
        // The count of transmission samples, not of rejections: at ior 1 the reflection lobe is zero, so every draw is a transmission.
        if (transmitted != transmittedAtNormal) {
            std::cerr << "bsdf_validate: FAILED index-matched rough transmission at cos=" << cosine
                      << " -- " << transmitted << " transmission samples against "
                      << transmittedAtNormal
                      << " at normal incidence; the lobe selection is angle-independent at ior 1, so a "
                         "deficit is refraction failing at an interface whose critical angle does not exist\n";
            ok = false;
        }
    }
    // The rough assertions are all per-draw, so a change that stopped the interface transmitting would satisfy every one vacuously.
    if (transmittedAtNormal <= 0) {
        std::cerr << "bsdf_validate: FAILED index-matched transmission -- no rough draw transmitted, so "
                     "every rough assertion above was made about nothing\n";
        ok = false;
    }
    // No anti-vacuity guard on the angle count: cosines is non-empty at compile time and the counter increments unconditionally.
    std::cout << "  " << rowsChecked << " angles asserted, worst direction error " << worstDirection
              << ", worst chromaticity spread " << worstChromaticity << ", rough rejections "
              << roughRejections << " of " << kRoughDraws * static_cast<int>(cosines.size()) << '\n';
    finish(ctx, ok, "index_matched_transmission failed; see the rows above");
    return;
}


// --- Total internal reflection past the critical angle: the interface reflects all the energy, no transmitted direction existing.
namespace {

// cos of the critical angle leaving the denser medium, sqrt(1 - (etaT/etaI)^2), stated independently of cos2Transmitted.
double criticalCosine(double iorDense) {
    const double ratio = 1.0 / iorDense;
    return std::sqrt(std::max(0.0, 1.0 - (ratio * ratio)));
}

}  // namespace

    // Inside the TIR cone there is no transmitted direction at all, so a draw reporting one is energy arriving where Snell cannot reach.
PT_CHECK(critical_angle_onset, Fast, Exact) {
    // Spans the shipped range: glass.json 1.5, clay.json 1.55, with 1.33/2.4 bracketing it so the cone width varies by over 2x.
    const std::array<double, 5> iors = {1.33, 1.5, 1.5168, 1.55, 2.4};
    // Offsets in cos straddling the critical cosine; the two smallest are below 2^-12, where the old 1 - cos^2 form lost the distinction.
    const std::array<double, 6> offsets = {1e-5, 2.44e-4, 1e-3, 1e-2, 0.1, 0.3};

    bool ok = true;
    int rowsChecked = 0;
    float worstOutside = 0.0F;
    std::cout << "bsdf_validate: total internal reflection onset at the critical angle (ior > 1)\n";
    for (double ior : iors) {
        const double muC = criticalCosine(ior);
        for (double offset : offsets) {
            // Exiting orientation: etaI is the dense medium. Inside the cone means a SMALLER cosine than critical.
            const double inside = muC - offset;
            if (inside > 0.0) {
                ++rowsChecked;
                const float f = pathtracer::scene::fresnelDielectric(static_cast<float>(inside),
                                                                  static_cast<float>(ior), 1.0F);
                if (!(f == 1.0F)) {
                    std::cerr << "bsdf_validate: FAILED TIR onset at ior=" << ior << " cos=" << inside
                              << " (critical " << muC << ", inside the cone by " << offset << ") -- reflectance "
                              << f << ", must be exactly 1.0: past the critical angle cosThetaT is zero and both "
                                 "polarisation terms are exactly one\n";
                    ok = false;
                }
            }
            const double outside = muC + offset;
            if (outside <= 1.0) {
                ++rowsChecked;
                const float f = pathtracer::scene::fresnelDielectric(static_cast<float>(outside),
                                                                  static_cast<float>(ior), 1.0F);
                worstOutside = std::max(worstOutside, f);
                if (!(f < 1.0F)) {
                    std::cerr << "bsdf_validate: FAILED TIR onset at ior=" << ior << " cos=" << outside
                              << " (critical " << muC << ", outside the cone by " << offset << ") -- reflectance "
                              << f << ", must be below 1.0: this direction refracts, so reporting total internal "
                                 "reflection deletes the transmitted energy entirely\n";
                    ok = false;
                }
            }
        }
    }
    // A sweep that checked nothing would pass vacuously, and the bracket above is conditional on both sides.
    if (rowsChecked == 0) {
        std::cerr << "bsdf_validate: FAILED TIR onset -- no rows checked\n";
        ok = false;
    }
    std::cout << "  rows " << rowsChecked << ", worst reflectance just outside the cone " << worstOutside << '\n';
    finish(ctx, ok, "critical_angle_onset failed; see the rows above");
    return;
}

// The two macro-normal TIR sites share one cos2Transmitted predicate; not asserted on the rough branch, which decides per microfacet.
PT_CHECK(tir_predicate_agreement, Fast, Exact) {
    // Enough draws that reachability is not one lucky selection: just outside the cone ~26% transmit (1068/4096 at ior 1.33).
    constexpr int kDraws = 4096;
    // Angular resolution is set by the finest offset below: a divergence moving the critical cosine less would fall between rows.
    constexpr float kSmoothRoughness = 0.0F;  // the smooth interface: the delta branch
    const std::array<double, 3> iors = {1.33, 1.5, 2.4};
    const std::array<double, 4> offsets = {1e-3, 1e-2, 0.1, 0.25};

    bool ok = true;
    int rowsChecked = 0;
    std::cout << "bsdf_validate: TIR predicate agreement, fresnelDielectric vs the smooth refraction branch\n";
    for (double ior : iors) {
        const double muC = criticalCosine(ior);
        for (double offset : offsets) {
            for (const bool insideCone : {true, false}) {
                const double mu = insideCone ? muC - offset : muC + offset;
                if (mu <= 0.0 || mu > 1.0) {
                    continue;
                }
                ++rowsChecked;
                const float muF = static_cast<float>(mu);
                const bool fresnelSaysTir =
                    pathtracer::scene::fresnelDielectric(muF, static_cast<float>(ior), 1.0F) == 1.0F;

                // Exiting side: woLocal.z < 0 makes the dense medium incident, the only orientation where a critical angle exists.
                const float sine = std::sqrt(std::max(0.0F, 1.0F - (muF * muF)));
                const glm::vec3 wo(sine, 0.0F, -muF);
                // ior from the row, not makeParams' fixed 1.5: the critical angle above derives from this same value.
                Surface params = makeParams(kSmoothRoughness, 0.0F, 1.0F);
                params.specularIor = static_cast<float>(ior);

                int transmitted = 0;
                for (int i = 0; i < kDraws; ++i) {
                    pathtracer::scene::Sampler sampler(0, 0, i, kDraws, 5100U);
                    const std::optional<pathtracer::scene::BsdfSample> sample =
                        tools::fixtures::sampleBsdf(params, wo, sampler);
                    transmitted +=
                        sample.has_value() && sample->type == pathtracer::scene::LobeType::Transmission ? 1 : 0;
                }

                // Stated as the agreement itself rather than two independent thresholds, so the check cannot pass by both being wrong.
                if (!(fresnelSaysTir == (transmitted == 0))) {
                    std::cerr << "bsdf_validate: FAILED TIR agreement at ior=" << ior << " cos=" << mu
                              << " (critical " << muC << ") -- fresnelDielectric "
                              << (fresnelSaysTir ? "reports" : "does not report")
                              << " total internal reflection, but the smooth branch transmitted " << transmitted
                              << " of " << kDraws << " draws; the two sites decide from the same cos2Transmitted and "
                                 "must agree\n";
                    ok = false;
                }
                // Inside the cone the count must be exactly zero: a delta lobe has one Snell direction and there it does not exist.
                if (fresnelSaysTir && !(transmitted == 0)) {
                    std::cerr << "bsdf_validate: FAILED TIR agreement at ior=" << ior << " cos=" << mu
                              << " -- " << transmitted << " transmitted draws inside the critical cone\n";
                    ok = false;
                }
            }
        }
    }
    if (rowsChecked == 0) {
        std::cerr << "bsdf_validate: FAILED TIR agreement -- no rows checked\n";
        ok = false;
    }
    std::cout << "  rows " << rowsChecked << '\n';
    finish(ctx, ok, "tir_predicate_agreement failed; see the rows above");
    return;
}

}  // namespace

// --- Pearson chi-square over equal-solid-angle bins between the closed-form draws and their density; rejected and walked draws one cell.
struct ChiSquareCase {
    float roughness;
    float metallic;
    float transmission;
    float ndotV;
    float coat = 0.0F;
    float coatRoughness = 0.0F;
    float fuzz = 0.0F;
    float fuzzRoughness = 0.5F;
    float filmThickness = 0.0F;  // micrometres; a film of weight 1 where positive
    float anisotropy = 0.0F;     // specular_roughness_anisotropy
    float coatAnisotropy = 0.0F;
    float woAzimuth = 0.0F;      // wo's azimuth from the tangent, which only an anisotropic lobe distinguishes
    bool thinWalled = false;     // geometry_thin_walled, its translucent share the sheet and its subsurface the albedo-1 split
    float subsurface = 0.0F;
    float subsurfaceAnisotropy = 0.0F;
};

PT_CHECK(sampling_chi_square, Slow, Statistical) {
    constexpr int kCosBins = 16;
    constexpr int kPhiBins = 8;
    // Even, for Simpson, per axis per bin. Measured: the peaked refraction lobe at roughness 0.2 still fails at 64 panels, passes from 96.
    constexpr int kPanels = 256;
    // Sized for power at the suite's family-wise rate: 200000 draws scaled by the noncentrality ratio, so power is unchanged.
    constexpr int kSampleCount = 280000;
    // Cochran's rule: the count below which a cell's chi-square term is not trustworthy and must be pooled.
    constexpr double kMinExpected = 5.0;

    // Each layer's closed lobes in the draw; rough glass draws by its walk alone, which interface_walk_sampling_matches_evaluation checks.
    const std::array<ChiSquareCase, 15> cases = {{
        {0.3F, 1.0F, 0.0F, 0.7F},  {0.8F, 1.0F, 0.0F, 0.7F},
        {0.5F, 0.0F, 0.0F, 0.5F},  {1.0F, 0.0F, 0.0F, 0.5F},
        {0.5F, 0.0F, 0.0F, 0.6F, 1.0F, 0.3F}, {0.3F, 1.0F, 0.0F, 0.7F, 0.5F, 0.6F},
        {0.5F, 0.0F, 0.0F, 0.6F, 0.0F, 0.0F, 1.0F, 0.5F}, {0.3F, 1.0F, 0.0F, 0.4F, 0.5F, 0.3F, 0.7F, 0.8F},
        {0.3F, 1.0F, 0.0F, 0.6F, 0.0F, 0.0F, 0.0F, 0.5F, 0.4F},
        {0.6F, 1.0F, 0.0F, 0.7F, 0.0F, 0.0F, 0.0F, 0.5F, 0.0F, 0.8F, 0.0F, 0.6F}, {0.5F, 0.0F, 0.0F, 0.6F, 0.0F, 0.0F, 0.0F, 0.5F, 0.0F, 0.9F, 0.0F, 1.0F},
        {0.5F, 1.0F, 0.0F, 0.7F, 1.0F, 0.5F, 0.0F, 0.5F, 0.0F, 0.0F, 0.8F, 0.6F},
        {.roughness = 0.4F, .metallic = 0.0F, .transmission = 1.0F, .ndotV = 0.7F, .thinWalled = true},
        {.roughness = 0.6F, .metallic = 0.0F, .transmission = 0.6F, .ndotV = -0.5F, .anisotropy = 0.5F, .woAzimuth = 0.6F, .thinWalled = true},
        {.roughness = 0.5F, .metallic = 0.0F, .transmission = 0.0F, .ndotV = 0.6F, .thinWalled = true, .subsurface = 1.0F, .subsurfaceAnisotropy = 0.4F},
    }};
    // The suite's corrected significance, split across the grid by Sidak so the independent cases share it.
    ctx.plan(1);
    const double perCase = tools::stats::sidak(ctx.alpha(), static_cast<int>(cases.size()));

    bool ok = true;
    double worstP = 1.0;
    for (const ChiSquareCase& testCase : cases) {
        Surface params = makeParams(testCase.roughness, testCase.metallic, testCase.transmission);
        params.coatWeight = testCase.coat;
        params.coatRoughness = testCase.coatRoughness;
        params.fuzzWeight = testCase.fuzz;
        params.fuzzRoughness = testCase.fuzzRoughness;
        params = filmed(params, testCase.filmThickness > 0.0F ? 1.0F : 0.0F, testCase.filmThickness, 1.33F);
        params.specularRoughnessAnisotropy = testCase.anisotropy;
        params.coatRoughnessAnisotropy = testCase.coatAnisotropy;
        params.geometryThinWalled = testCase.thinWalled;
        params.subsurfaceWeight = testCase.subsurface;
        params.subsurfaceScatterAnisotropy = testCase.subsurfaceAnisotropy;
        const float sinV = std::sqrt(std::max(0.0F, 1.0F - (testCase.ndotV * testCase.ndotV)));
        const glm::vec3 wo(sinV * std::cos(testCase.woAzimuth), sinV * std::sin(testCase.woAzimuth), testCase.ndotV);

        std::vector<double> expected(static_cast<std::size_t>(kCosBins) * kPhiBins + 1, 0.0);
        double mass = 0.0;
        for (int ci = 0; ci < kCosBins; ++ci) {
            const double c0 = -1.0 + (2.0 * ci / kCosBins);
            const double c1 = -1.0 + (2.0 * (ci + 1.0) / kCosBins);
            for (int pi = 0; pi < kPhiBins; ++pi) {
                const double p0 = 2.0 * kPiDouble * pi / kPhiBins;
                const double p1 = 2.0 * kPiDouble * (pi + 1.0) / kPhiBins;
                const double integral = simpson(c0, c1, kPanels, [&](double cosTheta) {
                    const double sinTheta = std::sqrt(std::max(0.0, 1.0 - (cosTheta * cosTheta)));
                    return simpson(p0, p1, kPanels, [&](double phi) {
                        const glm::vec3 wi(static_cast<float>(sinTheta * std::cos(phi)),
                                            static_cast<float>(sinTheta * std::sin(phi)),
                                            static_cast<float>(cosTheta));
                        return static_cast<double>(tools::fixtures::evaluateClosedForm(params, wo, wi).pdf);
                    });
                });
                expected[static_cast<std::size_t>((ci * kPhiBins) + pi)] = integral * kSampleCount;
                mass += integral;
            }
        }
        expected.back() = std::max(1.0 - mass, 0.0) * kSampleCount;

        std::vector<double> observed(expected.size(), 0.0);
        // Each case's own stream from its index, so adding a case leaves every other case's draws bit-identical.
        std::mt19937 rng(static_cast<std::uint32_t>(ctx.subSeed("case " + std::to_string(&testCase - cases.data()))));
        for (int i = 0; i < kSampleCount; ++i) {
            pathtracer::scene::Sampler sampler(0, 0, 0, 1, rng());
            const std::optional<pathtracer::scene::BsdfSample> sample = tools::fixtures::sampleBsdf(params, wo, sampler);
            // A walk's exits follow no closed-form density: with the failures, they fill the closed forms' unclaimed mass.
            if (!sample.has_value() || sample->pdf <= 0.0F || sample->walked) {
                observed.back() += 1.0;
                continue;
            }
            const glm::vec3 wi = sample->wiLocal;
            const int ci = std::min(static_cast<int>((wi.z + 1.0F) * 0.5F * kCosBins), kCosBins - 1);
            float phi = std::atan2(wi.y, wi.x);
            if (phi < 0.0F) { phi += static_cast<float>(2.0 * kPiDouble); }
            const int pi = std::min(static_cast<int>(phi / static_cast<float>(2.0 * kPiDouble) * kPhiBins), kPhiBins - 1);
            observed[static_cast<std::size_t>((ci * kPhiBins) + pi)] += 1.0;
        }

        // Cells too sparse to trust individually are merged into one, which keeps the statistic chi-square distributed, not merely shaped.
        double chiSquare = 0.0;
        int cells = 0;
        double pooledExpected = 0.0;
        double pooledObserved = 0.0;
        for (std::size_t i = 0; i < expected.size(); ++i) {
            if (expected[i] < kMinExpected) {
                pooledExpected += expected[i];
                pooledObserved += observed[i];
                continue;
            }
            const double delta = observed[i] - expected[i];
            chiSquare += (delta * delta) / expected[i];
            ++cells;
        }
        if (pooledExpected >= kMinExpected) {
            const double delta = pooledObserved - pooledExpected;
            chiSquare += (delta * delta) / pooledExpected;
            ++cells;
        }
        const int dof = cells - 1;
        const double p = tools::stats::chiSquareUpperTail(chiSquare, dof);
        worstP = std::min(worstP, p);
        if (p >= perCase) {
            continue;
        }
        std::cerr << "bsdf_validate: FAILED sampling chi-square at roughness=" << testCase.roughness
                  << " metallic=" << testCase.metallic << " transmission=" << testCase.transmission << " coat=" << testCase.coat << " fuzz=" << testCase.fuzz
                  << " anisotropy=" << testCase.anisotropy << " coatAnisotropy=" << testCase.coatAnisotropy
                  << " ndotV=" << testCase.ndotV << " chi2=" << chiSquare << " dof=" << dof << " p=" << p
                  << " (threshold " << perCase << ", sampled mass " << mass << ")\n";
        ok = false;
    }
    std::cout << "bsdf_validate: sampling chi-square over " << cases.size() << " configurations, "
              << kSampleCount << " draws each, worst p-value " << worstP << " against a Sidak threshold of "
              << perCase << "\n";
    finish(ctx, ok, "sampling_chi_square failed; see the rows above");
    return;
}

// Roughness 0 reflects as a delta (OpenPBR's smooth limit): every reflection draw is the mirror at pdf 0, and there is no continuous value.
PT_CHECK(smooth_reflection_is_a_delta, Fast, Exact) {
    constexpr int kDraws = 256;
    const std::array<float, 3> ndotVs = {1.0F, 0.6F, 0.2F};
    struct SmoothCase {
        const char* name;
        Surface params;
        bool onlyStrategy;  // a lone strategy is drawn with probability 1, so its throughput is the Fresnel itself
    };
    const std::array<SmoothCase, 4> cases{{
        {"white metal", makeParams(0.0F, 1.0F, 0.0F), true},
        {"tinted metal", makeColoredMetalParams(0.0F, glm::vec3(0.9F, 0.6F, 0.3F)), true},
        {"glossy dielectric", makeParams(0.0F, 0.0F, 0.0F), false},
        {"glass", makeParams(0.0F, 0.0F, 1.0F), false},
    }};
    bool ok = true;
    int reflections = 0;
    for (const SmoothCase& testCase : cases) {
        for (float ndotV : ndotVs) {
            const glm::vec3 wo(std::sqrt(std::max(0.0F, 1.0F - (ndotV * ndotV))), 0.0F, ndotV);
            const glm::vec3 mirror(-wo.x, -wo.y, wo.z);
            const glm::vec3 fresnel = viewFresnel(testCase.params, ndotV);
            if (!(maxChannel(evaluateSeeded(testCase.params, wo, mirror).specular) == 0.0F)) {
                std::cerr << "bsdf_validate: FAILED " << testCase.name << " at ndotV=" << ndotV << " has a continuous mirror value\n";
                ok = false;
            }
            for (int i = 0; i < kDraws; ++i) {
                pathtracer::scene::Sampler sampler(0, 0, i, kDraws, 4242U);
                const std::optional<pathtracer::scene::BsdfSample> sample = tools::fixtures::sampleBsdf(testCase.params, wo, sampler);
                if (!sample.has_value() || sample->type != pathtracer::scene::LobeType::SpecularReflection) {
                    continue;
                }
                ++reflections;
                // A lone strategy's mass is total * (1/total), 1 to an ulp or two, so the throughput is F to those roundings.
                const bool exactFresnel =
                    !testCase.onlyStrategy ||
                    maxChannel(glm::abs(tools::fixtures::channels(sample->throughputWeight) - fresnel)) <= 4.0F * FLT_EPSILON * maxChannel(fresnel);
                if (!sample->delta || sample->pdf != 0.0F || sample->wiLocal != mirror || !exactFresnel) {
                    std::cerr << "bsdf_validate: FAILED " << testCase.name << " at ndotV=" << ndotV << ": delta " << sample->delta << " pdf "
                              << sample->pdf << " throughput " << sample->throughputWeight[0] << " vs F " << fresnel.x << '\n';
                    ok = false;
                    break;
                }
            }
        }
    }
    if (reflections == 0) {
        std::cerr << "bsdf_validate: FAILED smooth reflection -- no reflection was drawn, so nothing was asserted\n";
        ok = false;
    }
    finish(ctx, ok, "smooth_reflection_is_a_delta failed; see the rows above");
}

// fresnelAtMicrofacet, the Fresnel AOV's estimator: the half-vector must come from sampleBsdf's VNDF, and E[F(wo.wh)] varies with alpha.
PT_CHECK(microfacet_fresnel, Slow, Statistical) {
    constexpr int kPerReplicate = 1 << 12;
    ctx.plan(3);
    // Both statistical rows are one-sided: t at their per-assertion alpha, doubled for the single tail.
    const double t = tools::stats::studentTTwoSided(2.0 * ctx.alpha(), tools::stats::kReplicates - 1);
    // One replicate's mean of F over D_vis at this roughness and view angle, by the same draws the renderer makes.
    const auto expectation = [](const Surface& params, float ndotV, std::uint32_t seed) {
        const pathtracer::scene::BsdfClosure closure = tools::fixtures::closureOf(params, viewAt(ndotV));
        glm::dvec3 sum(0.0);
        for (int i = 0; i < kPerReplicate; ++i) {
            pathtracer::scene::Sampler sampler(0, 0, i, kPerReplicate, seed);
            sum += glm::dvec3(tools::fixtures::channels(pathtracer::scene::fresnelAtMicrofacet(closure, sampler.next2D())));
        }
        return sum / static_cast<double>(kPerReplicate);
    };

    // Roughness 0, the smooth surface: its visible normals are the macro normal, so E[F] is the macro Fresnel exactly.
    double worstSmooth = 0.0;
    for (const float ndotV : {0.1F, 0.4F, 0.7F, 1.0F}) {
        for (const float metallic : {0.0F, 1.0F}) {
            const Surface params = makeParams(0.0F, metallic, 0.0F);
            const glm::dvec3 macro(viewFresnel(params, ndotV));
            const glm::dvec3 mean = expectation(params, ndotV, static_cast<std::uint32_t>(ctx.subSeed("smooth")));
            worstSmooth = std::max({worstSmooth, std::abs(mean.x - macro.x), std::abs(mean.y - macro.y), std::abs(mean.z - macro.z)});
        }
    }
    // Exact: every draw returns the macro Fresnel itself, and a double sum of identical floats divides back to it.
    char smoothDetail[192];
    std::snprintf(smoothDetail, sizeof(smoothDetail), "worst |E[F(wo.wh)] - F(n.wo)| on the smooth surface is %.3e, which must be 0", worstSmooth);
    PT_EXPECT(ctx, worstSmooth == 0.0, smoothDetail);

    // Grazing, where the macro ramp is steepest and the lobe average therefore departs from it most.
    constexpr float kGrazing = 0.1F;
    const Surface rough = makeParams(0.6F, 0.0F, 0.0F);
    const double roughMacro = viewFresnel(rough, kGrazing).x;
    tools::stats::Welford roughMean;
    for (const glm::dvec3& replicate : tools::fixtures::replicated(ctx.threads(), ctx.subSeed("rough grazing"), [&](std::uint64_t seed) {
             return expectation(rough, kGrazing, static_cast<std::uint32_t>(seed));
         })) {
        roughMean.add(replicate.x);
    }
    char flatDetail[192];
    std::snprintf(flatDetail, sizeof(flatDetail), "at roughness 0.6, grazing: E[F] = %.4f +/- %.1e against a macro F of %.4f, which it must fall below",
                  roughMean.mean(), t * roughMean.standardError(), roughMacro);
    PT_EXPECT(ctx, roughMean.mean() + (t * roughMean.standardError()) < roughMacro, flatDetail);

    // A coloured metal, the reason the lane carries RGB: F82's specular_color tints per channel, so the mean is chromatic.
    const Surface tinted = makeColoredMetalParams(0.2F, glm::vec3(0.9F, 0.6F, 0.3F));
    tools::stats::Welford spread;
    for (const glm::dvec3& replicate : tools::fixtures::replicated(ctx.threads(), ctx.subSeed("tinted grazing"), [&](std::uint64_t seed) {
             return expectation(tinted, kGrazing, static_cast<std::uint32_t>(seed));
         })) {
        spread.add(std::max({replicate.x, replicate.y, replicate.z}) - std::min({replicate.x, replicate.y, replicate.z}));
    }
    char chromaDetail[192];
    std::snprintf(chromaDetail, sizeof(chromaDetail), "F82-tinted metal spans %.4f +/- %.1e across RGB; a greyscale lane would report none",
                  spread.mean(), t * spread.standardError());
    PT_EXPECT(ctx, spread.mean() - (t * spread.standardError()) > 0.0, chromaDetail);
}


// --- OpenPBR's coat: a dielectric slab over the whole base, absorbing by coat_color and darkening it.
Surface coated(Surface inputs, float weight, const glm::vec3& color, float roughness, float ior, float darkening) {
    inputs.coatWeight = weight;
    inputs.coatColor = Rgb(color);
    inputs.coatRoughness = roughness;
    inputs.coatIor = ior;
    inputs.coatDarkening = darkening;
    return inputs;
}

// Non-coplanar (wo, wi) at two cosines, checkReciprocity's construction: a shared azimuth would leave a swapped-phi bug invisible.
std::pair<glm::vec3, glm::vec3> pairAt(float muO, float muI) {
    const float sinO = std::sqrt(std::max(0.0F, 1.0F - (muO * muO)));
    const float sinI = std::sqrt(std::max(0.0F, 1.0F - (muI * muI)));
    return {glm::vec3(sinO, 0.0F, muO), glm::vec3(sinI * std::cos(1.1F), sinI * std::sin(1.1F), muI)};
}

// coat_weight 0 is no coat whatever its other inputs: every value, density and draw bit-identical to the uncoated surface.
PT_CHECK(coat_weight_zero_is_identity, Fast, Exact) {
    constexpr int kDraws = 64;
    const std::array<Surface, 4> bases = {makeParams(0.4F, 0.0F, 0.0F), makeParams(0.0F, 1.0F, 0.0F), makeParams(0.3F, 0.0F, 1.0F),
                                          makeColoredMetalParams(0.6F)};
    const std::array<float, 4> cosines = {1.0F, 0.6F, 0.2F, -0.6F};
    bool ok = true;
    for (const Surface& base : bases) {
        const Surface inert = coated(base, 0.0F, glm::vec3(0.3F, 0.6F, 0.9F), 0.5F, 2.0F, 1.0F);
        for (float muO : cosines) {
            for (float muI : cosines) {
                const auto [wo, wi] = pairAt(muO, muI);
                const pathtracer::scene::BsdfEval a = evaluateSeeded(base, wo, wi);
                const pathtracer::scene::BsdfEval b = evaluateSeeded(inert, wo, wi);
                ok = ok && a.total() == b.total() && a.pdf == b.pdf;
            }
            const auto [wo, unused] = pairAt(muO, 1.0F);
            for (int i = 0; i < kDraws; ++i) {
                pathtracer::scene::Sampler first(0, 0, i, kDraws, 77U);
                pathtracer::scene::Sampler second(0, 0, i, kDraws, 77U);
                const auto a = tools::fixtures::sampleBsdf(base, wo, first);
                const auto b = tools::fixtures::sampleBsdf(inert, wo, second);
                ok = ok && a.has_value() == b.has_value() &&
                     (!a || (a->wiLocal == b->wiLocal && a->throughputWeight == b->throughputWeight && a->pdf == b->pdf));
            }
        }
    }
    finish(ctx, ok, "coat_weight 0 changed a value, density or draw: an absent coat must not reach the base");
}

// Two closures that must agree to the bit: every value and density at each (wo, wi), and every draw from one sample stream.
bool sameClosure(const pathtracer::scene::BsdfClosure& a, const pathtracer::scene::BsdfClosure& b, const std::vector<float>& wiCosines) {
    constexpr int kDraws = 64;
    bool same = true;
    for (float muI : wiCosines) {
        const glm::vec3 wi = pairAt(a.wo.z * a.sign, muI).second;
        const pathtracer::scene::BsdfEval x = evaluateSeeded(a, wi);
        const pathtracer::scene::BsdfEval y = evaluateSeeded(b, wi);
        same = same && x.diffuse == y.diffuse && x.specular == y.specular && x.transmission == y.transmission && x.pdf == y.pdf;
    }
    for (int i = 0; i < kDraws; ++i) {
        pathtracer::scene::Sampler first(0, 0, i, kDraws, 77U);
        pathtracer::scene::Sampler second(0, 0, i, kDraws, 77U);
        const auto x = pathtracer::scene::sampleBsdf(a, first, first);
        const auto y = pathtracer::scene::sampleBsdf(b, second, second);
        same = same && x.has_value() == y.has_value() &&
               (!x || (x->wiLocal == y->wiLocal && x->throughputWeight == y->throughputWeight && x->pdf == y->pdf && x->type == y->type));
    }
    return same;
}

// Bulk subsurface refracts into its medium through transmission's interface (Adobe's trans + sss): from either side, the same BSDF.
PT_CHECK(bulk_subsurface_interface_is_transmissions, Fast, Exact) {
    const std::vector<float> cosines = {1.0F, 0.6F, 0.2F, -0.2F, -0.6F, -1.0F};
    bool ok = true;
    for (float roughness : {0.0F, 0.3F, 0.7F}) {
        const Surface glass = makeParams(roughness, 0.0F, 1.0F);
        const Surface wax = paramsWith([&](Surface& inputs) {
            inputs.specularRoughness = roughness;
            inputs.subsurfaceWeight = 1.0F;
            inputs.subsurfaceColor = Rgb(0.3F, 0.6F, 0.9F);
        });
        for (float muO : {1.0F, 0.5F, 0.1F, -0.1F, -0.5F, -1.0F}) {
            const glm::vec3 wo = pairAt(muO, 1.0F).first;
            ok = ok && sameClosure(tools::fixtures::closureOf(glass, wo), tools::fixtures::closureOf(wax, wo), cosines);
        }
    }
    finish(ctx, ok, "bulk subsurface's interface left transmission's: a value, density or draw differs");
}

// OpenPBR's zero-MFP limit is the glossy-diffuse BSDF: a bulk at radius 0 reflects as the albedo-1 lobe a thin wall at g = -1 does.
PT_CHECK(zero_mfp_subsurface_is_its_glossy_diffuse_limit, Fast, Exact) {
    const std::vector<float> cosines = {1.0F, 0.6F, 0.2F, -0.2F, -0.6F, -1.0F};
    bool ok = true;
    for (float roughness : {0.0F, 0.4F}) {
        const auto subsurface = [&](bool thinWalled) {
            return paramsWith([&](Surface& inputs) {
                inputs.specularRoughness = roughness;
                inputs.baseDiffuseRoughness = 0.5F;
                inputs.subsurfaceWeight = 1.0F;
                inputs.subsurfaceColor = Rgb(0.3F, 0.6F, 0.9F);
                inputs.subsurfaceRadius = thinWalled ? 1.0F : 0.0F;
                inputs.subsurfaceScatterAnisotropy = thinWalled ? -1.0F : 0.0F;
                inputs.geometryThinWalled = thinWalled;
            });
        };
        // From outside alone: from inside, a bulk is its interface, where a thin wall is the same either side.
        for (float muO : {1.0F, 0.5F, 0.1F}) {
            const glm::vec3 wo = pairAt(muO, 1.0F).first;
            ok = ok && sameClosure(tools::fixtures::closureOf(subsurface(false), wo),
                                   tools::fixtures::closureOf(subsurface(true), wo), cosines);
        }
    }
    finish(ctx, ok, "a zero-MFP bulk subsurface left the thin wall's all-reflected albedo-1 lobe");
}

// Optics see index ratios and optical paths alone: an ambient index a equals every index over a and the film's thickness times a.
PT_CHECK(ambient_index_is_a_ratio, Fast, Exact) {
    constexpr float kAmbient = 1.33F;
    const std::vector<float> cosines = {1.0F, 0.6F, 0.2F, -0.2F, -0.6F, -1.0F};
    const Surface embedded = filmed(paramsWith([](Surface& inputs) {
                                        inputs.specularRoughness = 0.3F;
                                        inputs.transmissionWeight = 0.5F;
                                        inputs.specularIor = 1.7F;
                                        inputs.coatWeight = 0.5F;
                                        inputs.coatIor = 1.6F;
                                    }),
                                    0.7F, 0.4F, 1.3F);
    Surface relative = embedded;
    relative.specularIor = embedded.specularIor / kAmbient;
    relative.coatIor = embedded.coatIor / kAmbient;
    relative.thinFilmIor = embedded.thinFilmIor / kAmbient;
    relative.thinFilmThickness = embedded.thinFilmThickness * kAmbient;
    const glm::vec3 up(0.0F, 0.0F, 1.0F);
    const glm::vec3 tangent(1.0F, 0.0F, 0.0F);
    bool ok = true;
    for (float muO : {1.0F, 0.5F, 0.1F, -0.1F, -0.5F, -1.0F}) {
        const glm::vec3 wo = pairAt(muO, 1.0F).first;
        ok = ok && sameClosure(tools::fixtures::closureOf(embedded, wo, std::nullopt, up, tangent, kAmbient),
                               tools::fixtures::closureOf(relative, wo), cosines);
    }
    finish(ctx, ok, "an ambient index differed from its ratios: base, coat or film read an absolute index");
}

// An index-matched coat (coat_ior 1) reflects and darkens nothing: the base under it is the base times (1-C) + C T(mu_o) T(mu_i).
PT_CHECK(index_matched_coat_is_absorption, Fast, Exact) {
    // Base roughening at coat_roughness 0 is lerp(r, (r^4)^(1/4), C): r up to the two square roots' rounding.
    constexpr float kRelativeTolerance = 1e-5F;
    const glm::vec3 color(0.3F, 0.6F, 0.9F);
    const std::array<Surface, 2> bases = {makeParams(0.4F, 0.0F, 0.0F), makeColoredMetalParams(0.5F)};
    const std::array<float, 3> cosines = {1.0F, 0.6F, 0.25F};
    bool ok = true;
    for (const Surface& base : bases) {
        for (float weight : {0.5F, 1.0F}) {
            const Surface coat = coated(base, weight, color, 0.0F, 1.0F, 1.0F);
            for (float muO : cosines) {
                for (float muI : cosines) {
                    const auto [wo, wi] = pairAt(muO, muI);
                    const SampledSpectrum plain = evaluateSeeded(base, wo, wi).total();
                    const SampledSpectrum measured = evaluateSeeded(coat, wo, wi).total();
                    const glm::vec3 absorbed = glm::vec3(1.0F - weight) + (weight * glm::pow(color, glm::vec3((0.5F / muO) + (0.5F / muI))));
                    const glm::vec3 expected = tools::fixtures::channels(plain) * absorbed;
                    if (!(maxChannel(glm::abs(tools::fixtures::channels(measured) - expected)) <= kRelativeTolerance * maxChannel(expected))) {
                        std::cerr << "bsdf_validate: FAILED index-matched coat at C=" << weight << " muO=" << muO << " muI=" << muI << " f "
                                  << measured[0] << " vs " << expected.x << '\n';
                        ok = false;
                    }
                }
            }
        }
    }
    finish(ctx, ok, "index_matched_coat_is_absorption failed; see the rows above");
}

// Over a base that reflects all, a clear coat conserves energy exactly: E_coat + (1 - E_coat) * 1, darkening being 1 at E_b = 1.
PT_CHECK(coated_white_furnace, Slow, Statistical) {
    // The coat's escape table over each base's own; opaque only, darkening's normal-incidence E_b (spec) loses 1.8% over glass at mu 0.25
    const std::array<std::pair<Surface, double>, 3> bases = {{{makeParams(0.2F, 1.0F, 0.0F), kAlbedoTableBound},
                                                              {makeParams(0.6F, 1.0F, 0.0F), kAlbedoTableBound},
                                                              {makeParams(0.5F, 0.0F, 0.0F), kEscapeTableBound}}};
    std::vector<FurnaceRow> rows;
    for (const auto& [base, baseFloor] : bases) {
        for (const float weight : {0.5F, 1.0F}) {
            for (const float coatRoughness : {0.0F, 0.3F, 0.7F}) {
                for (const float ndotV : {1.0F, 0.6F, 0.25F}) {
                    rows.push_back({"metal " + std::to_string(base.baseMetalness) + " ior " + std::to_string(base.specularIor) + " C " +
                                        std::to_string(weight) + " coat_roughness " + std::to_string(coatRoughness) + " ndotV " + std::to_string(ndotV),
                                    coated(base, weight, glm::vec3(1.0F), coatRoughness, 1.5F, 1.0F), viewAt(ndotV), kEscapeTableBound + baseFloor});
                }
            }
        }
    }
    expectFurnaceRows(ctx, "clear coat over white bases", rows, 1 << 12);
}

// Over a base that reflects nothing, the coat alone remains: a GGX interface whose multiple scattering is Kulla-Conty's symmetric form.
PT_CHECK(coat_reciprocity, Fast, Exact) {
    constexpr float kRelativeTolerance = 1e-4F;
    const Surface black = paramsWith([](Surface& inputs) {
        inputs.baseWeight = 0.0F;
        inputs.specularWeight = 0.0F;
    });
    const std::array<float, 4> cosines = {1.0F, 0.7F, 0.4F, 0.15F};
    bool ok = true;
    int rows = 0;
    for (float coatRoughness : {0.1F, 0.3F, 0.6F, 1.0F}) {
        for (float ior : {1.3F, 1.6F, 2.0F}) {
            const Surface coat = coated(black, 0.7F, glm::vec3(1.0F), coatRoughness, ior, 1.0F);
            for (float muA : cosines) {
                for (float muB : cosines) {
                    const auto [wo, wi] = pairAt(muA, muB);
                    const SampledSpectrum f = tools::fixtures::evaluateClosedForm(coat, wo, wi).specular / muB;
                    const SampledSpectrum g = tools::fixtures::evaluateClosedForm(coat, wi, wo).specular / muA;
                    const float scale = std::max(maxChannel(f), maxChannel(g));
                    rows += scale > 0.0F ? 1 : 0;
                    if (!(maxChannel(abs(f - g)) <= kRelativeTolerance * std::max(scale, 1e-4F))) {
                        std::cerr << "bsdf_validate: FAILED coat reciprocity at coat_roughness=" << coatRoughness << " ior=" << ior
                                  << " muO=" << muA << " muI=" << muB << " f=" << f[0] << " vs " << g[0] << '\n';
                        ok = false;
                    }
                }
            }
        }
    }
    // Anti-vacuity: a coat reflecting nothing would pass every pair at zero.
    finish(ctx, ok && rows > 0, "coat_reciprocity failed; see the rows above");
}

// A tilted geometry_coat_normal: every draw's density is pdfBsdf's exactly, and the mixture integrates to at most one.
PT_CHECK(tilted_coat_normal_sampling, Slow, Statistical) {
    constexpr int kDraws = 1 << 10;  // per replicate
    const std::array<glm::vec3, 2> normals = {glm::normalize(glm::vec3(0.0F, std::sin(0.3F), std::cos(0.3F))),
                                              glm::normalize(glm::vec3(0.25F, 0.25F, 1.0F))};
    const std::array<Surface, 2> bases = {makeParams(0.4F, 0.0F, 0.0F), makeColoredMetalParams(0.3F)};
    constexpr int kRows = 8;
    // Per row its integral bound, plus one exact assertion over every draw's density and the anti-vacuity count.
    ctx.plan(kRows + 1);
    const double alpha = ctx.alpha();
    std::atomic<long long> compared{0};
    std::atomic<long long> mismatched{0};
    for (std::size_t n = 0; n < normals.size(); ++n) {
        for (std::size_t b = 0; b < bases.size(); ++b) {
            for (const float ndotV : {0.9F, 0.5F}) {
                const std::string label = "normal " + std::to_string(n) + " base " + std::to_string(b) + " ndotV " + std::to_string(ndotV);
                const Surface coat = coated(bases[b], 0.8F, glm::vec3(0.9F, 0.8F, 0.7F), 0.3F, 1.5F, 1.0F);
                const pathtracer::scene::BsdfClosure closure = tools::fixtures::closureOf(coat, viewAt(ndotV), std::nullopt, normals[n]);
                const tools::stats::Welford integral = replicatedDensityIntegral(
                    ctx, label, kDraws, [&](const glm::vec3& wi) { return static_cast<double>(pathtracer::scene::pdfBsdf(closure, wi)); },
                    [&](pathtracer::scene::Sampler& sampler) -> std::optional<double> {
                        const auto sample = pathtracer::scene::sampleBsdf(closure, sampler, sampler);
                        if (!sample || sample->delta) {
                            return std::nullopt;
                        }
                        ++compared;
                        mismatched += pathtracer::scene::pdfBsdf(closure, sample->wiLocal) == sample->pdf ? 0 : 1;
                        return static_cast<double>(sample->pdf);
                    });
                char detail[192];
                std::snprintf(detail, sizeof(detail), "%s: pdf integral %.5f +/- %.2e (SE), must not exceed 1", label.c_str(), integral.mean(),
                              integral.standardError());
                std::cout << "  " << detail << '\n';
                PT_EXPECT(ctx, integratesToAtMostOne(integral, alpha), detail);
            }
        }
    }
    const std::string detail = std::to_string(mismatched.load()) + " of " + std::to_string(compared.load()) +
                               " draws carried a density pdfBsdf does not re-evaluate to exactly";
    PT_EXPECT(ctx, compared > 0 && mismatched == 0, detail);
}

// OpenPBR's darkening over a smooth metal, where E_b = F0 and K = F_coat(mu_o) exactly: Delta = (1-K)/(1-F0 K), lerp(1, Delta, C delta).
PT_CHECK(coat_darkening, Fast, Exact) {
    constexpr double kRelativeTolerance = 1e-5;
    constexpr double kF0 = 0.5;
    constexpr double kCoatIor = 1.5;
    bool ok = true;
    for (float weight : {0.5F, 1.0F}) {
        for (float darkening : {0.0F, 0.5F, 1.0F}) {
            for (float mu : {1.0F, 0.6F, 0.2F}) {
                const Surface coat = coated(makeParams(0.0F, 1.0F, 0.0F), weight, glm::vec3(1.0F), 0.0F, static_cast<float>(kCoatIor), darkening);
                Surface metal = coat;
                metal.baseColor = Rgb(static_cast<float>(kF0));
                const glm::vec3 wo(std::sqrt(std::max(0.0F, 1.0F - (mu * mu))), 0.0F, mu);
                const pathtracer::scene::BsdfClosure closure = tools::fixtures::closureOf(metal, wo);
                const double fresnel = referenceDielectricFresnel(mu, kCoatIor);
                const double delta = (1.0 - fresnel) / (1.0 - (kF0 * fresnel));
                const double factor = 1.0 + (weight * darkening * (delta - 1.0));
                const double bare = (1.0 - weight) * factor;
                const double under = weight * (1.0 - fresnel) * factor;
                const auto close = [&](double measured, double expected) {
                    return std::abs(measured - expected) <= kRelativeTolerance * std::max(std::abs(expected), 1e-6);
                };
                if (!close(closure.baseBare[0], bare) || !close(closure.baseUnder[0], under)) {
                    std::cerr << "bsdf_validate: FAILED coat darkening at C=" << weight << " delta=" << darkening << " mu=" << mu << " bare "
                              << closure.baseBare[0] << " vs " << bare << ", under " << closure.baseUnder[0] << " vs " << under << '\n';
                    ok = false;
                }
            }
        }
    }
    finish(ctx, ok, "coat_darkening failed; see the rows above");
}

// The coat's one-pass transmittance: a white coat is no absorber, normal incidence crosses sqrt(coat_color), grazing paths are longer.
PT_CHECK(coat_transmittance, Fast, Exact) {
    const glm::vec3 color(0.25F, 0.5F, 0.81F);
    bool ok = true;
    for (float ior : {1.0F, 1.5F, 2.5F}) {
        for (float mu : {1.0F, 0.5F, 0.1F}) {
            ok = ok && pathtracer::scene::coatTransmittance(SampledSpectrum(1.0F), ior, mu) == SampledSpectrum(1.0F);
        }
        ok = ok && maxChannel(glm::abs(tools::fixtures::channels(pathtracer::scene::coatTransmittance(tools::fixtures::lanesOf(Rgb(color)), ior, 1.0F)) - glm::sqrt(color))) <= 1e-6F;
        ok = ok && glm::all(glm::lessThan(tools::fixtures::channels(pathtracer::scene::coatTransmittance(tools::fixtures::lanesOf(Rgb(color)), ior, 0.3F)),
                                          tools::fixtures::channels(pathtracer::scene::coatTransmittance(tools::fixtures::lanesOf(Rgb(color)), ior, 0.9F))));
    }
    finish(ctx, ok, "coat_transmittance broke an identity: white is clear, mu = 1 gives sqrt(coat_color), grazing absorbs more");
}


// --- OpenPBR's fuzz: the sheen LTC of Zeltner, Burley and Chiang 2022 over the coated base, withholding what it reflects.
Surface fuzzed(Surface inputs, float weight, const glm::vec3& color, float roughness) {
    inputs.fuzzWeight = weight;
    inputs.fuzzColor = Rgb(color);
    inputs.fuzzRoughness = roughness;
    return inputs;
}

// The published table read through the same two-name shim the renderer compiles it with: the oracle is the file, not the lookup.
namespace published {
struct Vector3f {
    float aInv;
    float bInv;
    float albedo;
    constexpr Vector3f(float a, float b, float r) : aInv(a), bInv(b), albedo(r) {}
};
struct SheenLTC {
    static const Vector3f _ltcParamTableVolume[32][32];
};
#include "ltc-sheen/ltc_table_sheen_volume.cpp"
}  // namespace published

// fuzz_weight 0 is no fuzz whatever its other inputs: every value, density and draw bit-identical to the unfuzzed surface.
PT_CHECK(fuzz_weight_zero_is_identity, Fast, Exact) {
    constexpr int kDraws = 64;
    const std::array<Surface, 3> bases = {makeParams(0.4F, 0.0F, 0.0F), makeParams(0.3F, 0.0F, 1.0F), coated(makeColoredMetalParams(0.6F), 1.0F,
                                                                                                             glm::vec3(0.8F), 0.2F, 1.5F, 1.0F)};
    bool ok = true;
    for (const Surface& base : bases) {
        const Surface inert = fuzzed(base, 0.0F, glm::vec3(0.3F, 0.6F, 0.9F), 0.7F);
        for (float muO : {1.0F, 0.5F, -0.6F}) {
            for (float muI : {1.0F, 0.3F, -0.6F}) {
                const auto [wo, wi] = pairAt(muO, muI);
                const pathtracer::scene::BsdfEval a = evaluateSeeded(base, wo, wi);
                const pathtracer::scene::BsdfEval b = evaluateSeeded(inert, wo, wi);
                ok = ok && a.total() == b.total() && a.pdf == b.pdf;
            }
            const auto [wo, unused] = pairAt(muO, 1.0F);
            for (int i = 0; i < kDraws; ++i) {
                pathtracer::scene::Sampler first(0, 0, i, kDraws, 79U);
                pathtracer::scene::Sampler second(0, 0, i, kDraws, 79U);
                const auto a = tools::fixtures::sampleBsdf(base, wo, first);
                const auto b = tools::fixtures::sampleBsdf(inert, wo, second);
                ok = ok && a.has_value() == b.has_value() &&
                     (!a || (a->wiLocal == b->wiLocal && a->throughputWeight == b->throughputWeight && a->pdf == b->pdf));
            }
        }
    }
    finish(ctx, ok, "fuzz_weight 0 changed a value, density or draw: an absent fuzz must not reach the layers beneath");
}

// E_fuzz at every node of the published 32x32 table is the table's own entry: [alpha][cos theta], neither axis transposed.
PT_CHECK(fuzz_table_matches_published, Fast, Exact) {
    // At a node the bilinear weights are 0 and 1 up to the index's float rounding; the entries are given to 1e-5.
    constexpr float kTolerance = 1e-6F;
    float worst = 0.0F;
    for (int r = 0; r < 32; ++r) {
        for (int m = 0; m < 32; ++m) {
            const float measured = pathtracer::scene::fuzzAlbedo(static_cast<float>(r) / 31.0F, static_cast<float>(m) / 31.0F);
            worst = std::max(worst, std::abs(measured - published::SheenLTC::_ltcParamTableVolume[r][m].albedo));
        }
    }
    std::cout << "bsdf_validate: fuzz albedo against the published table, worst node error " << worst << '\n';
    finish(ctx, worst <= kTolerance, "fuzzAlbedo does not reproduce the published sheen table at its nodes");
}

// Over a base that reflects nothing the fuzz alone remains: its density integrates to one and its value to E_fuzz(mu_o).
PT_CHECK(fuzz_ltc_normalisation, Slow, Exact) {
    // Simpson over the hemisphere, panels resolving the LTC's grazing lobe at the smallest roughness swept.
    constexpr int kPanels = 256;
    const Surface black = paramsWith([](Surface& inputs) {
        inputs.baseWeight = 0.0F;
        inputs.specularWeight = 0.0F;
    });
    bool ok = true;
    double worst = 0.0;
    for (float roughness : {0.2F, 0.5F, 1.0F}) {
        for (float mu : {1.0F, 0.6F, 0.2F}) {
            const Surface fuzz = fuzzed(black, 1.0F, glm::vec3(1.0F), roughness);
            const glm::vec3 wo(std::sqrt(std::max(0.0F, 1.0F - (mu * mu))), 0.0F, mu);
            const pathtracer::scene::BsdfClosure closure = tools::fixtures::closureOf(fuzz, wo);
            const auto integrate = [&](auto read) {
                return simpson(0.0, 1.0, kPanels, [&](double z) {
                    const double sine = std::sqrt(std::max(0.0, 1.0 - (z * z)));
                    return simpson(0.0, 2.0 * kPiDouble, kPanels, [&](double phi) {
                        const glm::vec3 wi(static_cast<float>(sine * std::cos(phi)), static_cast<float>(sine * std::sin(phi)), static_cast<float>(z));
                        return static_cast<double>(read(evaluateSeeded(closure, wi)));
                    });
                });
            };
            const double pdf = integrate([](const pathtracer::scene::BsdfEval& eval) { return eval.pdf; });
            const double albedo = integrate([](const pathtracer::scene::BsdfEval& eval) { return eval.specular[0]; });
            const double expected = pathtracer::scene::fuzzAlbedo(roughness, mu);
            worst = std::max({worst, std::abs(pdf - 1.0), std::abs(albedo - expected)});
            if (!(std::abs(pdf - 1.0) <= kFuzzTableBound && std::abs(albedo - expected) <= kFuzzTableBound)) {
                std::cerr << "bsdf_validate: FAILED fuzz LTC at roughness=" << roughness << " mu=" << mu << ": pdf integral " << pdf
                          << ", value integral " << albedo << " vs E_fuzz " << expected << '\n';
                ok = false;
            }
        }
    }
    std::cout << "bsdf_validate: fuzz LTC normalisation, worst |integral - expected| " << worst << '\n';
    finish(ctx, ok, "fuzz_ltc_normalisation failed; see the rows above");
}

// White fuzz over a base that reflects all conserves energy exactly: F E_fuzz + (1 - F E_fuzz) * 1.
PT_CHECK(fuzzed_white_furnace, Slow, Statistical) {
    // The fuzz's LTC bound over each base's: escape for the glossy-diffuse, albedo for the metal, two escape reads for the coated one.
    const std::array<std::pair<Surface, double>, 3> bases = {
        {{makeParams(0.5F, 0.0F, 0.0F), kEscapeTableBound},
         {makeParams(0.3F, 1.0F, 0.0F), kAlbedoTableBound},
         {coated(makeParams(0.5F, 0.0F, 0.0F), 1.0F, glm::vec3(1.0F), 0.2F, 1.5F, 1.0F), 2.0 * kEscapeTableBound}}};
    std::vector<FurnaceRow> rows;
    for (std::size_t b = 0; b < bases.size(); ++b) {
        for (const float weight : {0.5F, 1.0F}) {
            for (const float roughness : {0.3F, 0.8F}) {
                for (const float ndotV : {1.0F, 0.5F, 0.15F}) {
                    rows.push_back({"base " + std::to_string(b) + " F " + std::to_string(weight) + " roughness " + std::to_string(roughness) +
                                        " ndotV " + std::to_string(ndotV),
                                    fuzzed(bases[b].first, weight, glm::vec3(1.0F), roughness), viewAt(ndotV), kFuzzTableBound + bases[b].second});
                }
            }
        }
    }
    expectFurnaceRows(ctx, "white fuzz over white bases", rows, 1 << 12);
}


// --- OpenPBR's thin film: Belcour & Barla 2017's Airy reflectance in the base's Fresnel, its spectrum integrated in Rec.709.

// Gulbrandsen 2014's (n, k) from reflectance r and edge tint g, transcribed apart from the shading path's for the reference below.
std::complex<double> referenceConductorIor(double r, double g) {
    const double n = (g * (1.0 - r) / (1.0 + r)) + ((1.0 - g) * (1.0 + std::sqrt(r)) / (1.0 - std::sqrt(r)));
    return {n, std::sqrt(std::max(((r * (n + 1.0) * (n + 1.0)) - ((n - 1.0) * (n - 1.0))) / (1.0 - r), 0.0))};
}

// The exact film at lane c's wavelength: the all-order Airy amplitude (r12 + r23 e^{i d}) / (1 + r12 r23 e^{i d}), in complex double.
glm::dvec3 referenceFilm(double cosTheta, double filmIor, double thicknessNm, const std::array<std::complex<double>, 3>& substrate) {
    using complex = std::complex<double>;
    const double sin2 = 1.0 - (cosTheta * cosTheta);
    const complex cosFilm = std::sqrt(complex(1.0 - (sin2 / (filmIor * filmIor))));
    glm::dvec3 scene(0.0);
    for (int c = 0; c < 3; ++c) {
        const complex n3 = substrate[static_cast<std::size_t>(c)];
        const complex cos3 = std::sqrt(1.0 - (sin2 / (n3 * n3)));
        const auto amplitudes = [](complex na, complex ca, complex nb, complex cb) {
            return std::pair{((na * ca) - (nb * cb)) / ((na * ca) + (nb * cb)), ((nb * ca) - (na * cb)) / ((nb * ca) + (na * cb))};
        };
        const auto [r12s, r12p] = amplitudes(1.0, cosTheta, filmIor, cosFilm);
        const auto [r23s, r23p] = amplitudes(filmIor, cosFilm, n3, cos3);
        const double lambda = tools::fixtures::pinnedWavelengths().nm[c];
        const complex phase = std::exp(complex(0.0, 4.0 * kPiDouble * filmIor * thicknessNm / lambda) * cosFilm);
        const complex rs = (r12s + (r23s * phase)) / (1.0 + (r12s * r23s * phase));
        const complex rp = (r12p + (r23p * phase)) / (1.0 + (r12p * r23p * phase));
        scene[c] = 0.5 * (std::norm(rs) + std::norm(rp));
    }
    return scene;
}

// The film's reflectance per lane against the exact complex amplitude at that lane's wavelength: the closed-form series in float.
PT_CHECK(thin_film_against_spectral_reference, Fast, Exact) {
    // Float closed form against double complex amplitudes: a handful of roundings through sqrt, cos and the series' quotient.
    constexpr double kDielectricTolerance = 1e-5;
    constexpr double kConductorTolerance = 1e-5;
    bool ok = true;
    double worstDielectric = 0.0;
    double worstConductor = 0.0;
    for (double filmIor : {1.33, 1.8}) {
        for (double thickness : {0.1, 0.3, 0.5, 1.0}) {
            for (float cosine : {1.0F, 0.7F, 0.3F}) {
                const Surface glass = filmed(makeParams(0.0F, 0.0F, 0.0F), 1.0F, static_cast<float>(thickness), static_cast<float>(filmIor));
                const glm::dvec3 measured(viewFresnel(glass, cosine));
                const glm::dvec3 expected = referenceFilm(cosine, filmIor, thickness * 1000.0, {1.5, 1.5, 1.5});
                const double error = maxChannel(glm::vec3(glm::abs(measured - expected)));
                worstDielectric = std::max(worstDielectric, error);
                const glm::vec3 r(0.9F, 0.6F, 0.3F);
                const glm::vec3 g(0.8F, 0.5F, 0.9F);
                Surface metal = filmed(makeParams(0.0F, 1.0F, 0.0F), 1.0F, static_cast<float>(thickness), static_cast<float>(filmIor));
                metal.baseColor = Rgb(r);
                metal.specularColor = Rgb(g);
                const glm::dvec3 metallic(viewFresnel(metal, cosine));
                const glm::dvec3 reference = referenceFilm(cosine, filmIor, thickness * 1000.0,
                                                           {referenceConductorIor(r.x, g.x), referenceConductorIor(r.y, g.y), referenceConductorIor(r.z, g.z)});
                worstConductor = std::max(worstConductor, static_cast<double>(maxChannel(glm::vec3(glm::abs(metallic - reference)))));
                if (!(error <= kDielectricTolerance) || !(maxChannel(glm::vec3(glm::abs(metallic - reference))) <= kConductorTolerance)) {
                    std::cerr << "bsdf_validate: FAILED thin film at n=" << filmIor << " d=" << thickness << "um cos=" << cosine << ": glass "
                              << measured.x << " vs " << expected.x << ", metal " << metallic.x << " vs " << reference.x << '\n';
                    ok = false;
                }
            }
        }
    }
    std::cout << "bsdf_validate: thin film vs spectral reference, worst over glass " << worstDielectric << ", over metal " << worstConductor << '\n';
    finish(ctx, ok, "thin_film_against_spectral_reference failed; see the rows above");
}

// thin_film_weight 0, and a film of zero thickness, are no film: every value, density and draw bit-identical to the bare base.
PT_CHECK(thin_film_identity, Fast, Exact) {
    constexpr int kDraws = 64;
    const std::array<Surface, 3> bases = {makeParams(0.4F, 0.0F, 0.0F), makeParams(0.3F, 1.0F, 0.0F), makeParams(0.2F, 0.0F, 1.0F)};
    bool ok = true;
    for (const Surface& base : bases) {
        for (const Surface& inert : {filmed(base, 0.0F, 0.5F, 1.8F), filmed(base, 1.0F, 0.0F, 1.8F)}) {
            for (float muO : {1.0F, 0.5F, -0.6F}) {
                for (float muI : {1.0F, 0.3F, -0.6F}) {
                    const auto [wo, wi] = pairAt(muO, muI);
                    const pathtracer::scene::BsdfEval a = evaluateSeeded(base, wo, wi);
                    const pathtracer::scene::BsdfEval b = evaluateSeeded(inert, wo, wi);
                    ok = ok && a.total() == b.total() && a.pdf == b.pdf;
                }
                const auto [wo, unused] = pairAt(muO, 1.0F);
                for (int i = 0; i < kDraws; ++i) {
                    pathtracer::scene::Sampler first(0, 0, i, kDraws, 81U);
                    pathtracer::scene::Sampler second(0, 0, i, kDraws, 81U);
                    const auto a = tools::fixtures::sampleBsdf(base, wo, first);
                    const auto b = tools::fixtures::sampleBsdf(inert, wo, second);
                    ok = ok && a.has_value() == b.has_value() &&
                         (!a || (a->wiLocal == b->wiLocal && a->throughputWeight == b->throughputWeight && a->pdf == b->pdf));
                }
            }
        }
    }
    finish(ctx, ok, "a weightless or zero-thickness film changed the base");
}

// A non-absorbing film over a perfect conductor reflects everything: the Airy series' incoherent term is 1 and its orders vanish.
PT_CHECK(thin_film_over_perfect_conductor, Fast, Exact) {
    constexpr float kTolerance = 1e-6F;
    float worst = 0.0F;
    for (float thickness : {0.1F, 0.5F, 2.0F}) {
        for (float cosine : {1.0F, 0.6F, 0.2F, 0.0F}) {
            const glm::vec3 f = viewFresnel(filmed(makeParams(0.0F, 1.0F, 0.0F), 1.0F, thickness, 1.5F), cosine);
            worst = std::max(worst, maxChannel(glm::abs(f - 1.0F)));
        }
    }
    finish(ctx, worst <= kTolerance, "a film over a perfect mirror did not reflect exactly all the light");
}

// A filmed base over a white substrate conserves energy: the film only moves light between reflection and transmission.
PT_CHECK(filmed_white_furnace, Slow, Statistical) {
    // The film's kernel rule over each base's own table.
    const std::array<std::pair<Surface, double>, 3> bases = {
        {{makeParams(0.4F, 0.0F, 0.0F), kEscapeTableBound}, {makeParams(0.8F, 0.0F, 0.0F), kEscapeTableBound}, {makeParams(0.3F, 1.0F, 0.0F), kAlbedoTableBound}}};
    std::vector<FurnaceRow> rows;
    for (const auto& [base, baseFloor] : bases) {
        for (const float thickness : {0.3F, 0.7F}) {
            for (const float ndotV : {1.0F, 0.5F, 0.2F}) {
                rows.push_back({"metal " + std::to_string(base.baseMetalness) + " roughness " + std::to_string(base.specularRoughness) + " d " +
                                    std::to_string(thickness) + "um ndotV " + std::to_string(ndotV),
                                filmed(base, 1.0F, thickness, 1.33F), viewAt(ndotV), kKernelTableBound + baseFloor});
            }
        }
    }
    expectFurnaceRows(ctx, "thin film over white bases", rows, 1 << 12);
}

// The film's reflected energy, the kernel's Gauss rule over its Fresnel, is what the lobe integrates to: albedo scaling stays exact.
PT_CHECK(filmed_albedo_matches_lobe, Slow, Exact) {
    constexpr int kPanels = 256;
    double worst = 0.0;
    for (float roughness : {0.3F, 0.6F, 1.0F}) {
        for (float thickness : {0.3F, 0.8F}) {
            for (float mu : {1.0F, 0.6F, 0.25F}) {
                const Surface surface = filmed(makeParams(roughness, 0.0F, 0.0F), 1.0F, thickness, 1.33F);
                const glm::vec3 wo(std::sqrt(std::max(0.0F, 1.0F - (mu * mu))), 0.0F, mu);
                const pathtracer::scene::BsdfClosure closure = tools::fixtures::closureOf(surface, wo);
                const glm::dvec3 integral = simpson(0.0, 1.0, kPanels, [&](double z) {
                    const double sine = std::sqrt(std::max(0.0, 1.0 - (z * z)));
                    return simpson(0.0, 2.0 * kPiDouble, kPanels, [&](double phi) {
                        const glm::vec3 wi(static_cast<float>(sine * std::cos(phi)), static_cast<float>(sine * std::sin(phi)), static_cast<float>(z));
                        return glm::dvec3(tools::fixtures::channels(pathtracer::scene::evaluateClosedForm(closure, wi).specular));
                    });
                });
                const glm::dvec3 albedo(tools::fixtures::channels(closure.dielectric.reflectSingle));
                worst = std::max(worst, static_cast<double>(maxChannel(glm::vec3(glm::abs(integral - albedo)))));
            }
        }
    }
    std::cout << "bsdf_validate: filmed albedo vs integrated lobe, worst " << worst << '\n';
    finish(ctx, worst <= kKernelTableBound, "a filmed interface's albedo does not match the energy its lobe reflects");
}

// specular_roughness_anisotropy and coat_roughness_anisotropy over the inputs.
Surface anisotropic(Surface inputs, float anisotropy, float coatAnisotropy) {
    inputs.specularRoughnessAnisotropy = anisotropy;
    inputs.coatRoughnessAnisotropy = coatAnisotropy;
    return inputs;
}

// The direction at cosine mu and azimuth phi from the tangent.
glm::vec3 directionAt(float mu, float phi) {
    const float sine = std::sqrt(std::max(0.0F, 1.0F - (mu * mu)));
    return {sine * std::cos(phi), sine * std::sin(phi), mu};
}

// White metal, glossy-diffuse and a coat over white metal at every anisotropy regime, a = 1 the one-dimensional lobe, across azimuth.
PT_CHECK(anisotropic_white_furnace, Slow, Statistical) {
    std::vector<FurnaceRow> rows;
    for (const float anisotropy : {0.25F, 0.5F, 0.9F, 1.0F}) {
        for (const float roughness : {0.4F, 1.0F}) {
            // The anisotropic slab reads the 4D tables; the coated metal's coat adds an escape read over its isotropic metal's albedo.
            const std::array<std::tuple<const char*, Surface, double>, 3> surfaces = {{
                {"metal", anisotropic(makeParams(roughness, 1.0F, 0.0F), anisotropy, 0.0F), kAnisoTableBound},
                {"glossy-diffuse", anisotropic(makeParams(roughness, 0.0F, 0.0F), anisotropy, 0.0F), kAnisoTableBound},
                {"coated metal", anisotropic(coated(makeParams(0.4F, 1.0F, 0.0F), 1.0F, glm::vec3(1.0F), roughness, 1.5F, 1.0F), 0.0F, anisotropy),
                 kAnisoTableBound + kAlbedoTableBound},
            }};
            for (const auto& [name, surface, floor] : surfaces) {
                for (const float phi : {0.0F, 0.25F * kPi, 0.5F * kPi}) {
                    for (const float mu : {0.8F, 0.35F}) {
                        rows.push_back({std::string(name) + " roughness " + std::to_string(roughness) + " anisotropy " + std::to_string(anisotropy) +
                                            " phi " + std::to_string(phi) + " mu " + std::to_string(mu),
                                        surface, directionAt(mu, phi), floor});
                    }
                }
            }
        }
    }
    expectFurnaceRows(ctx, "anisotropic white furnaces", rows, 1 << 12);
}

// Anisotropic GGX and its Kulla-Conty lobe are symmetric in (wo, wi) at any azimuth: f(wo, wi) = f(wi, wo) for metal and dielectric.
PT_CHECK(anisotropic_reciprocity, Fast, Exact) {
    constexpr float kRelativeTolerance = 1e-4F;
    bool ok = true;
    for (float anisotropy : {0.5F, 0.9F, 1.0F}) {
        for (float roughness : {0.3F, 0.7F, 1.0F}) {
            for (float metallic : {0.0F, 1.0F}) {
                const Surface params = anisotropic(makeParams(roughness, metallic, 0.0F), anisotropy, 0.0F);
                for (float muA : {0.9F, 0.5F, 0.2F}) {
                    for (float muB : {0.8F, 0.4F, 0.15F}) {
                        const glm::vec3 wo = directionAt(muA, 0.3F);
                        const glm::vec3 wi = directionAt(muB, 1.9F);
                        const SampledSpectrum f = tools::fixtures::evaluateClosedForm(params, wo, wi).specular / muB;
                        const SampledSpectrum g = tools::fixtures::evaluateClosedForm(params, wi, wo).specular / muA;
                        const float scale = std::max(maxChannel(f), maxChannel(g));
                        if (!(maxChannel(abs(f - g)) <= kRelativeTolerance * std::max(scale, 1e-4F))) {
                            std::cerr << "bsdf_validate: FAILED anisotropic reciprocity at roughness=" << roughness << " anisotropy=" << anisotropy
                                      << " metallic=" << metallic << " muO=" << muA << " muI=" << muB << " f(wo->wi)=" << f[0]
                                      << " f(wi->wo)=" << g[0] << '\n';
                            ok = false;
                        }
                    }
                }
            }
        }
    }
    finish(ctx, ok, "anisotropic_reciprocity failed; see the rows above");
}

// Every anisotropic draw re-evaluates to the density it was drawn at, a = 1's groove included, which no binned test can integrate.
PT_CHECK(anisotropic_sample_density_consistency, Fast, Exact) {
    constexpr int kSampleCount = 2000;
    bool ok = true;
    long long compared = 0;
    for (float anisotropy : {0.5F, 0.9F, 1.0F}) {
        for (float roughness : {0.3F, 0.8F}) {
            for (float metallic : {0.0F, 1.0F}) {
                for (float transmission : {0.0F, 1.0F}) {
                    const Surface params = anisotropic(coated(makeParams(roughness, metallic, transmission), 0.5F, glm::vec3(1.0F), roughness,
                                                              1.5F, 1.0F),
                                                       anisotropy, anisotropy);
                    for (float mu : {0.7F, 0.2F, -0.5F}) {
                        const glm::vec3 wo = directionAt(mu, 0.7F);
                        for (int i = 0; i < kSampleCount; ++i) {
                            pathtracer::scene::Sampler sampler(0, 0, i, kSampleCount, 23U);
                            const std::optional<pathtracer::scene::BsdfSample> sample = tools::fixtures::sampleBsdf(params, wo, sampler);
                            if (!sample.has_value() || sample->delta) {
                                continue;
                            }
                            ++compared;
                            const float reevaluated = tools::fixtures::pdfBsdf(params, wo, sample->wiLocal);
                            if (reevaluated != sample->pdf) {
                                std::cerr << "bsdf_validate: FAILED anisotropic sample/pdf consistency at anisotropy=" << anisotropy
                                          << " roughness=" << roughness << " metallic=" << metallic << " transmission=" << transmission
                                          << " mu=" << mu << " sample->pdf=" << sample->pdf << " pdfBsdf=" << reevaluated << '\n';
                                ok = false;
                            }
                        }
                    }
                }
            }
        }
    }
    std::cout << "bsdf_validate: anisotropic sample/pdf consistency, " << compared << " draws re-evaluated\n";
    finish(ctx, ok && compared > 0, "an anisotropic draw's density differs from its re-evaluation");
}

// The albedo each anisotropic slab reports, its selection mass and albedo-scaling weight, is the energy its lobe reflects.
PT_CHECK(anisotropic_albedo_matches_lobe, Slow, Exact) {
    constexpr int kPanels = 512;
    double worst = 0.0;
    for (float anisotropy : {0.5F, 0.9F}) {
        for (float roughness : {0.6F, 1.0F}) {
            for (float metallic : {0.0F, 1.0F}) {
                const Surface surface = anisotropic(metallic > 0.0F ? makeColoredMetalParams(roughness, glm::vec3(0.9F, 0.6F, 0.3F))
                                                                    : makeParams(roughness, 0.0F, 0.0F),
                                                    anisotropy, 0.0F);
                for (float phi : {0.0F, 0.25F * kPi, 0.5F * kPi}) {
                    for (float mu : {1.0F, 0.6F, 0.25F}) {
                        const pathtracer::scene::BsdfClosure closure = tools::fixtures::closureOf(surface, directionAt(mu, phi));
                        const glm::dvec3 integral = simpson(0.0, 1.0, kPanels, [&](double z) {
                            const double sine = std::sqrt(std::max(0.0, 1.0 - (z * z)));
                            return simpson(0.0, 2.0 * kPiDouble, kPanels, [&](double azimuth) {
                                const glm::vec3 wi(static_cast<float>(sine * std::cos(azimuth)), static_cast<float>(sine * std::sin(azimuth)),
                                                   static_cast<float>(z));
                                return glm::dvec3(tools::fixtures::channels(pathtracer::scene::evaluateClosedForm(closure, wi).specular));
                            });
                        });
                        // The closed forms against their albedos: the metal's Kulla-Conty lobe in full, the interface's single scattering.
                        const glm::dvec3 albedo(tools::fixtures::channels(metallic > 0.0F ? closure.metal.albedo : closure.dielectric.reflectSingle));
                        const double delta = static_cast<double>(maxChannel(glm::vec3(glm::abs(integral - albedo))));
                        if (delta > worst) {
                            std::cout << "  roughness=" << roughness << " anisotropy=" << anisotropy << " metallic=" << metallic << " phi=" << phi
                                      << " mu=" << mu << " |lobe - albedo|=" << delta << '\n';
                        }
                        worst = std::max(worst, delta);
                    }
                }
            }
        }
    }
    std::cout << "bsdf_validate: anisotropic albedo vs integrated lobe, worst " << worst << '\n';
    finish(ctx, worst <= kAnisoTableBound, "an anisotropic slab's albedo does not match the energy its lobe reflects");
}

// A thin wall over the inputs: transmission_weight its translucent share, subsurface_weight the rest's white subsurface share.
Surface thinWalled(Surface inputs, float transmission, float subsurface = 0.0F, float anisotropy = 0.0F) {
    inputs.geometryThinWalled = true;
    inputs.subsurfaceColor = Rgb(1.0F);
    inputs.transmissionWeight = transmission;
    inputs.subsurfaceWeight = subsurface;
    inputs.subsurfaceScatterAnisotropy = anisotropy;
    return inputs;
}

// A white, lossless thin wall reflects or transmits all it receives (R + T = 1) at every roughness, layer and subsurface anisotropy.
PT_CHECK(thin_wall_white_furnace, Slow, Statistical) {
    const Surface clear = makeParams(0.3F, 0.0F, 0.0F);
    // Every sheet's ladder reads the escape table; a layer over it adds its own table's bound, the anisotropic sheet reads the 4D tables.
    const std::array<std::tuple<const char*, Surface, double>, 11> surfaces = {{
        {"smooth sheet", thinWalled(makeParams(0.0F, 0.0F, 0.0F), 1.0F), kEscapeTableBound},
        {"sheet r=0.3", thinWalled(clear, 1.0F), kEscapeTableBound},
        {"sheet r=1", thinWalled(makeParams(1.0F, 0.0F, 0.0F), 1.0F), kEscapeTableBound},
        {"anisotropic sheet", anisotropic(thinWalled(makeParams(0.5F, 0.0F, 0.0F), 1.0F), 0.7F, 0.0F), kAnisoTableBound},
        {"half sheet, half glossy-diffuse", thinWalled(clear, 0.5F), kEscapeTableBound},
        {"coated sheet", coated(thinWalled(clear, 1.0F), 1.0F, glm::vec3(1.0F), 0.2F, 1.6F, 0.0F), 2.0 * kEscapeTableBound},
        {"fuzzed sheet", fuzzed(thinWalled(clear, 1.0F), 1.0F, glm::vec3(1.0F), 0.5F), kFuzzTableBound + kEscapeTableBound},
        {"filmed sheet", filmed(thinWalled(clear, 1.0F), 1.0F, 0.4F, 1.33F), kKernelTableBound + kEscapeTableBound},
        {"subsurface g=-1", thinWalled(clear, 0.0F, 1.0F, -1.0F), kEscapeTableBound},
        {"subsurface g=0", thinWalled(clear, 0.0F, 1.0F, 0.0F), kEscapeTableBound},
        {"subsurface g=1", thinWalled(clear, 0.0F, 1.0F, 1.0F), kEscapeTableBound},
    }};
    std::vector<FurnaceRow> rows;
    for (const auto& [name, surface, floor] : surfaces) {
        for (const float mu : {1.0F, 0.5F, 0.2F, -0.6F}) {
            rows.push_back({std::string(name) + " mu " + std::to_string(mu), surface, directionAt(mu, 0.4F), floor});
        }
    }
    expectFurnaceRows(ctx, "white thin walls", rows, 1 << 12);
}

// One polarisation's reflectance from index 1 onto n at cosine mu, in double (Born & Wolf 1.5.3).
std::pair<double, double> referencePolarisedFresnel(double mu, double n) {
    const double cosT = std::sqrt(1.0 - ((1.0 - (mu * mu)) / (n * n)));
    const double parallel = ((n * mu) - cosT) / ((n * mu) + cosT);
    const double perpendicular = (mu - (n * cosT)) / (mu + (n * cosT));
    return {parallel * parallel, perpendicular * perpendicular};
}

// The smooth sheet's closed forms against the ladder summed bounce by bounce in double, per polarisation, with absorption between faces.
PT_CHECK(thin_wall_ladder_series, Fast, Exact) {
    constexpr double kTolerance = 1e-5;
    const glm::dvec3 color(0.9, 0.6, 0.3);
    double worst = 0.0;
    for (const float ior : {1.5F, 1.33F, 2.4F}) {
        for (const float mu : {1.0F, 0.7F, 0.3F, 0.05F}) {
            Surface surface = thinWalled(makeParams(0.0F, 0.0F, 0.0F), 1.0F);
            surface.specularIor = ior;
            surface.transmissionColor = Rgb(color);
            const pathtracer::scene::BsdfClosure closure = tools::fixtures::closureOf(surface, directionAt(mu, 0.0F));
            const double cosT = std::sqrt(1.0 - ((1.0 - (static_cast<double>(mu) * mu)) / (static_cast<double>(ior) * ior)));
            const glm::dvec3 crossing = glm::pow(color, glm::dvec3(1.0 / cosT));
            const auto [rp, rs] = referencePolarisedFresnel(mu, ior);
            glm::dvec3 reflect(0.0);
            glm::dvec3 transmit(0.0);
            for (const double r : {rp, rs}) {
                // Entry reflection, then each round trip: T1 down, n bounces between the faces, T1 or T2 out.
                glm::dvec3 inside = (1.0 - r) * crossing;
                reflect += 0.5 * glm::dvec3(r);
                for (int bounce = 0; bounce < 200; ++bounce) {
                    transmit += 0.5 * inside * (1.0 - r);
                    inside *= r * crossing;
                    reflect += 0.5 * inside * (1.0 - r);
                    inside *= r * crossing;
                }
            }
            const glm::dvec3 closureReflect(tools::fixtures::channels(closure.sheet.reflect));
            const glm::dvec3 closureTransmit(tools::fixtures::channels(closure.sheet.transmit));
            const double delta = std::max(static_cast<double>(maxChannel(glm::vec3(glm::abs(closureReflect - reflect)))),
                                          static_cast<double>(maxChannel(glm::vec3(glm::abs(closureTransmit - transmit)))));
            if (delta > kTolerance) {
                std::cerr << "  ior=" << ior << " mu=" << mu << " |closed form - series|=" << delta << '\n';
            }
            worst = std::max(worst, delta);
        }
    }
    std::cout << "bsdf_validate: thin-wall ladder against its bounce series, worst " << worst << '\n';
    finish(ctx, worst <= kTolerance, "the thin wall's ladder sums differ from the bounce-by-bounce series");
}

// A thin wall has no inside: viewed from its back it is the same closure, every value, density and draw mirrored through it.
PT_CHECK(thin_wall_two_sided, Fast, Exact) {
    constexpr int kDraws = 64;
    const Surface clear = makeParams(0.3F, 0.0F, 0.0F);
    const std::array<Surface, 5> surfaces = {thinWalled(clear, 1.0F), thinWalled(makeParams(0.0F, 0.0F, 0.0F), 0.7F),
                                             thinWalled(clear, 0.0F, 1.0F, 0.3F),
                                             coated(thinWalled(clear, 0.5F, 0.5F), 1.0F, glm::vec3(0.8F), 0.2F, 1.6F, 1.0F),
                                             fuzzed(thinWalled(clear, 1.0F), 1.0F, glm::vec3(0.7F), 0.5F)};
    const auto mirrored = [](const glm::vec3& w) { return glm::vec3(w.x, w.y, -w.z); };
    bool ok = true;
    for (std::size_t c = 0; c < surfaces.size(); ++c) {
        for (const float mu : {0.9F, 0.4F}) {
            const glm::vec3 wo = directionAt(mu, 0.3F);
            const pathtracer::scene::BsdfClosure front = tools::fixtures::closureOf(surfaces[c], wo);
            const pathtracer::scene::BsdfClosure back = tools::fixtures::closureOf(surfaces[c], mirrored(wo));
            bool same = true;
            for (const float muI : {0.8F, 0.3F, -0.5F}) {
                const glm::vec3 wi = directionAt(muI, 1.7F);
                const pathtracer::scene::BsdfEval a = evaluateSeeded(front, wi);
                const pathtracer::scene::BsdfEval b = evaluateSeeded(back, mirrored(wi));
                same = same && a.total() == b.total() && a.transmission == b.transmission && a.pdf == b.pdf;
            }
            for (int i = 0; i < kDraws; ++i) {
                pathtracer::scene::Sampler frontSampler(0, 0, i, kDraws, 71000U);
                pathtracer::scene::Sampler backSampler(0, 0, i, kDraws, 71000U);
                const std::optional<pathtracer::scene::BsdfSample> a = pathtracer::scene::sampleBsdf(front, frontSampler, frontSampler);
                const std::optional<pathtracer::scene::BsdfSample> b = pathtracer::scene::sampleBsdf(back, backSampler, backSampler);
                same = same && a.has_value() == b.has_value() &&
                       (!a || (a->wiLocal == mirrored(b->wiLocal) && a->throughputWeight == b->throughputWeight && a->pdf == b->pdf));
            }
            if (!same) {
                std::cerr << "bsdf_validate: FAILED thin wall two-sidedness for surface " << c << " at mu=" << mu << '\n';
                ok = false;
            }
        }
    }
    finish(ctx, ok, "a thin wall seen from its back differs from its front");
}

// A smooth sheet's pass-through is its undeviated delta's weight times the probability of drawing it, and nothing else passes.
PT_CHECK(thin_wall_pass_through, Fast, Exact) {
    constexpr int kDraws = 256;
    const std::array<Surface, 3> smooth = {thinWalled(makeParams(0.0F, 0.0F, 0.0F), 1.0F),
                                           coated(thinWalled(makeParams(0.0F, 0.0F, 0.0F), 0.6F), 1.0F, glm::vec3(0.7F), 0.3F, 1.5F, 1.0F),
                                           fuzzed(filmed(thinWalled(makeParams(0.0F, 0.0F, 0.0F), 1.0F), 1.0F, 0.3F, 1.4F), 0.5F, glm::vec3(1.0F), 0.4F)};
    bool ok = true;
    int passes = 0;
    for (const Surface& surface : smooth) {
        for (const float mu : {0.9F, 0.4F, -0.7F}) {
            const glm::vec3 wo = directionAt(mu, 0.8F);
            const pathtracer::scene::BsdfClosure closure = tools::fixtures::closureOf(surface, wo);
            const SampledSpectrum through = pathtracer::scene::passThrough(closure);
            const float drawn = closure.mass[static_cast<std::size_t>(pathtracer::scene::Technique::SheetSingle)] * (1.0F - closure.sheet.reflectShare);
            for (int i = 0; i < kDraws; ++i) {
                pathtracer::scene::Sampler sampler(0, 0, i, kDraws, 72000U);
                const std::optional<pathtracer::scene::BsdfSample> sample = pathtracer::scene::sampleBsdf(closure, sampler, sampler);
                if (!sample || !sample->passThrough) {
                    continue;
                }
                ++passes;
                const SampledSpectrum delta = abs((sample->throughputWeight * drawn) - through);
                ok = ok && sample->wiLocal == -wo && sample->delta && maxChannel(delta) <= 1e-6F * maxChannel(through);
            }
        }
    }
    const pathtracer::scene::BsdfClosure rough = tools::fixtures::closureOf(thinWalled(makeParams(0.3F, 0.0F, 0.0F), 1.0F), directionAt(0.7F, 0.0F));
    const pathtracer::scene::BsdfClosure glass = tools::fixtures::closureOf(makeParams(0.0F, 0.0F, 1.0F), directionAt(0.7F, 0.0F));
    ok = ok && pathtracer::scene::passThrough(rough) == SampledSpectrum(0.0F) && pathtracer::scene::passThrough(glass) == SampledSpectrum(0.0F);
    std::cout << "bsdf_validate: thin-wall pass-through over " << passes << " undeviated draws\n";
    finish(ctx, ok && passes > 0, "a smooth sheet's pass-through differs from its delta, or a rough sheet or bulk glass passes light");
}

// A closure that draws one technique alone: every draw is that technique's, so its throughput is its estimate and nothing else's.
pathtracer::scene::BsdfClosure drawingOnly(pathtracer::scene::BsdfClosure closure, pathtracer::scene::Technique technique) {
    closure.mass.fill(0.0F);
    closure.mass[static_cast<std::size_t>(technique)] = 1.0F;
    return closure;
}

// The walks' 2+ orders alone at wi on a fresh stream: the full evaluation less the closed forms, which evaluate to the same arithmetic.
glm::vec3 multipleAt(const pathtracer::scene::BsdfClosure& closure, const glm::vec3& wi, std::uint32_t seed) {
    pathtracer::scene::Sampler walk(0, 0, 0, 1, seed);
    return tools::fixtures::channels(pathtracer::scene::evaluateBsdfSplit(closure, wi, walk).total() - pathtracer::scene::evaluateClosedForm(closure, wi).total());
}

// The walk-drawn interface's every order at wi on a fresh stream: a closure drawing that walk alone, with no metal beside it.
glm::vec3 walkedAt(pathtracer::scene::BsdfClosure closure, const glm::vec3& wi, std::uint32_t seed) {
    closure.metalWeight = 0.0F;
    pathtracer::scene::Sampler walk(0, 0, 0, 1, seed);
    return tools::fixtures::channels(pathtracer::scene::evaluateBsdfSplit(closure, wi, walk).total());
}

// Rough glass at specular_ior, transmission_weight 1 and white tints: each walk exit carries its untinted weight.
Surface roughGlass(float roughness, float ior) {
    Surface glass = makeParams(roughness, 0.0F, 1.0F);
    glass.specularIor = ior;
    return glass;
}

// The runtime walk's energy per side against the tables (albedo_table's own double walks): glass, and opaque slabs and coats too.
PT_CHECK(smith_walk_matches_tables, Slow, Statistical) {
    constexpr int kDraws = 1 << 12;  // per replicate
    using pathtracer::scene::Technique;
    struct Row {
        std::string label;
        Surface surface;
        glm::vec3 wo;
        Technique technique;
    };
    // On the escape tables' nodes (roughness i/31, sqrt(mu) j/63, log eta k/63 over [1/3, 3]), so no interpolation enters.
    const auto etaNode = [](int k) { return std::exp(std::log(1.0 / 3.0) + (k / 63.0 * 2.0 * std::log(3.0))); };
    std::vector<Row> rows;
    for (const int ri : {6, 16, 31}) {
        const auto roughness = static_cast<float>(ri / 31.0);
        for (const int ei : {20, 6}) {
            const auto ior = static_cast<float>(1.0 / etaNode(ei));
            const std::string name = "roughness " + std::to_string(roughness) + " ior " + std::to_string(ior);
            Surface plastic = makeParams(roughness, 0.0F, 0.0F);
            plastic.specularIor = ior;
            const Surface coat = coated(makeParams(0.4F, 1.0F, 0.0F), 1.0F, glm::vec3(1.0F), roughness, ior, 1.0F);
            for (const int mj : {60, 45, 24, -45}) {
                const auto mu = static_cast<float>((mj < 0 ? -1.0 : 1.0) * (mj / 63.0) * (mj / 63.0));
                rows.push_back({"glass " + name + " mu " + std::to_string(mu), roughGlass(roughness, ior), viewAt(mu), Technique::DielectricWalk});
                if (mu > 0.0F) {
                    rows.push_back({"glossy-diffuse " + name + " mu " + std::to_string(mu), plastic, viewAt(mu), Technique::DielectricWalk});
                    rows.push_back({"coat " + name + " mu " + std::to_string(mu), coat, viewAt(mu), Technique::CoatWalk});
                }
            }
        }
    }
    ctx.plan(static_cast<int>(rows.size()));
    const double t = channelT(ctx.alpha());
    std::cout << "bsdf_validate: walk exits (reflected, transmitted) vs tables\n";
    for (const Row& row : rows) {
        const pathtracer::scene::BsdfClosure closure = tools::fixtures::closureOf(row.surface, row.wo);
        const pathtracer::scene::BsdfClosure walkOnly = drawingOnly(closure, row.technique);
        const ChannelEstimate exits = channelEstimate(tools::fixtures::replicated(ctx.threads(), ctx.subSeed(row.label), [&](std::uint64_t seed) {
            glm::dvec3 sum(0.0);
            for (int i = 0; i < kDraws; ++i) {
                pathtracer::scene::Sampler sampler(0, 0, i, kDraws, static_cast<std::uint32_t>(seed));
                if (const std::optional<pathtracer::scene::BsdfSample> sample = pathtracer::scene::sampleBsdf(walkOnly, sampler, sampler)) {
                    (sample->type == pathtracer::scene::LobeType::Transmission ? sum.y : sum.x) += sample->throughputWeight[0];
                }
            }
            return sum / static_cast<double>(kDraws);
        }));
        const bool coatRow = row.technique == Technique::CoatWalk;
        const pathtracer::scene::DielectricSlab& slab = coatRow ? closure.coat : closure.dielectric;
        const glm::vec3 slabWo = coatRow ? closure.toCoat * closure.wo : closure.wo;
        const double crossed = slab.refractWeight * slab.etaSq;
        const glm::dvec3 expected(slab.reflectSingle[0] + slab.multiReflect, (slab.transmitSingle[0] + slab.multiTransmit) * crossed, 0.0);
        // The split's local walk error on both sides (deficit less multiReflect), and on nodes two quadrature residuals of 0.000316536.
        const double tableError = pathtracer::scene::multiReflectError(slab, slabWo);
        const glm::dvec3 tables(tableError, tableError * crossed, 0.0);
        const glm::dvec3 half = (t * glm::sqrt((exits.standardError * exits.standardError) + (tables * tables))) + (2.0 * 0.000316536);
        char detail[256];
        std::snprintf(detail, sizeof(detail), "%s: (%.5f, %.5f) vs (%.5f, %.5f) +/- (%.1e, %.1e)", row.label.c_str(), exits.mean.x, exits.mean.y,
                      expected.x, expected.y, half.x, half.y);
        std::cout << "  " << detail << '\n';
        PT_EXPECT(ctx, std::abs(exits.mean.x - expected.x) <= half.x && std::abs(exits.mean.y - expected.y) <= half.y, detail);
    }
}

// Whole-walk draws against order 1's closed form plus the two-ended 2+ evaluation: per bin, E[weight 1{bin}] against the bin's integral.
PT_CHECK(interface_walk_sampling_matches_evaluation, Slow, Statistical) {
    constexpr int kCosBins = 8;
    constexpr int kPhiBins = 8;
    constexpr int kBins = kCosBins * kPhiBins;
    // A bin holding a peaked lobe's tail sees few draws: these counts keep each bin's mean near normal for the band's t.
    constexpr int kSampleCount = 2000000;
    constexpr int kEvaluationsPerBin = 40000;
    using pathtracer::scene::Technique;
    struct Case {
        const char* name;
        Surface surface;
        float mu;
        Technique technique;
    };
    // Below roughness 0.3, reflections off facets met from below put f_ms in lobes uniform bins need ~1e7 evaluations each to resolve.
    const std::array<Case, 7> cases{{
        {"rough glass", roughGlass(0.3F, 1.5F), 0.6F, Technique::DielectricWalk},
        {"rough glass from inside", roughGlass(0.3F, 1.5F), -0.6F, Technique::DielectricWalk},
        {"very rough dense glass, grazing", roughGlass(0.8F, 2.4F), 0.2F, Technique::DielectricWalk},
        {"glossy plastic", makeParams(0.6F, 0.0F, 0.0F), 0.5F, Technique::DielectricWalk},
        {"anisotropic glass", anisotropic(roughGlass(0.5F, 1.5F), 0.8F, 0.0F), 0.5F, Technique::DielectricWalk},
        {"filmed glass", filmed(roughGlass(0.4F, 1.5F), 1.0F, 0.4F, 1.33F), 0.6F, Technique::DielectricWalk},
        {"coat over metal", coated(makeColoredMetalParams(0.4F), 1.0F, glm::vec3(1.0F), 0.6F, 1.5F, 1.0F), 0.5F, Technique::CoatWalk},
    }};
    ctx.plan(1);
    // Each case tests its bins and its walk's total energy.
    const double perBin = tools::stats::sidak(ctx.alpha(), static_cast<int>(cases.size()) * (kBins + 1));
    const auto binOf = [](const glm::vec3& w) {
        const int ci = std::min(static_cast<int>((w.z + 1.0F) * 0.5F * kCosBins), kCosBins - 1);
        float phi = std::atan2(w.y, w.x);
        phi += phi < 0.0F ? static_cast<float>(2.0 * kPiDouble) : 0.0F;
        return (ci * kPhiBins) + std::min(static_cast<int>(phi / static_cast<float>(2.0 * kPiDouble) * kPhiBins), kPhiBins - 1);
    };
    bool ok = true;
    for (const Case& c : cases) {
        const pathtracer::scene::BsdfClosure closure = tools::fixtures::closureOf(c.surface, directionAt(c.mu, 0.8F));
        const pathtracer::scene::BsdfClosure walkOnly = drawingOnly(closure, c.technique);
        std::vector<tools::stats::Welford> drawn(kBins);
        tools::stats::Welford drawnTotal;
        double maxWeight = 0.0;
        std::mt19937 rng(static_cast<std::uint32_t>(ctx.subSeed(c.name)));
        for (int i = 0; i < kSampleCount; ++i) {
            pathtracer::scene::Sampler sampler(0, 0, 0, 1, rng());
            const std::optional<pathtracer::scene::BsdfSample> sample = pathtracer::scene::sampleBsdf(walkOnly, sampler, sampler);
            const int hit = sample ? binOf(sample->wiLocal) : -1;
            drawnTotal.add(sample ? static_cast<double>(sample->throughputWeight[0]) : 0.0);
            maxWeight = std::max(maxWeight, sample ? static_cast<double>(sample->throughputWeight[0]) : 0.0);
            for (int b = 0; b < kBins; ++b) {
                drawn[static_cast<std::size_t>(b)].add(b == hit ? static_cast<double>(sample->throughputWeight[0]) : 0.0);
            }
        }
        // The bins' evaluations are independent, so their total's variance is the sum of theirs.
        double evaluatedTotal = 0.0;
        double evaluatedVariance = 0.0;
        for (int b = 0; b < kBins; ++b) {
            // Uniform over the bin's solid angle, (dz, dphi) being area-preserving on the sphere: value times the bin's area.
            const double z0 = -1.0 + (2.0 * (b / kPhiBins) / kCosBins);
            const double phi0 = 2.0 * kPiDouble * (b % kPhiBins) / kPhiBins;
            const double area = (2.0 / kCosBins) * (2.0 * kPiDouble / kPhiBins);
            tools::stats::Welford evaluated;
            for (int i = 0; i < kEvaluationsPerBin; ++i) {
                const double z = z0 + ((2.0 / kCosBins) * std::uniform_real_distribution<double>()(rng));
                const double phi = phi0 + ((2.0 * kPiDouble / kPhiBins) * std::uniform_real_distribution<double>()(rng));
                const double sine = std::sqrt(std::max(0.0, 1.0 - (z * z)));
                const glm::vec3 wi(static_cast<float>(sine * std::cos(phi)), static_cast<float>(sine * std::sin(phi)), static_cast<float>(z));
                evaluated.add(area * static_cast<double>(walkedAt(walkOnly, wi, rng()).x));
            }
            const tools::stats::Welford& sampled = drawn[static_cast<std::size_t>(b)];
            evaluatedTotal += evaluated.mean();
            evaluatedVariance += evaluated.standardError() * evaluated.standardError();
            // Under H0 a draw X in the bin has E[X^2] <= max(X) E[X], E[X] the evaluated mean; a rarely hit bin's sample variance misses.
            const double drawnVariance = std::max(sampled.sampleVariance(), maxWeight * std::max(evaluated.mean(), 0.0)) / kSampleCount;
            const double evaluatedError = evaluated.standardError();
            const double half = tools::stats::studentTTwoSided(perBin, kEvaluationsPerBin - 1.0) *
                                std::sqrt(drawnVariance + (evaluatedError * evaluatedError));
            if (!(std::abs(sampled.mean() - evaluated.mean()) <= half)) {
                std::cerr << "bsdf_validate: FAILED " << c.name << " bin " << b << ": drawn " << sampled.mean() << ", evaluated "
                          << evaluated.mean() << ", band +-" << half << '\n';
                ok = false;
            }
        }
        const double totalError = std::sqrt((drawnTotal.standardError() * drawnTotal.standardError()) + evaluatedVariance);
        const double totalHalf = tools::stats::studentTTwoSided(perBin, kEvaluationsPerBin - 1.0) * totalError;
        const bool totalOk = std::abs(drawnTotal.mean() - evaluatedTotal) <= totalHalf;
        ok = ok && totalOk;
        std::cout << "  " << c.name << ": walk energy drawn " << drawnTotal.mean() << ", evaluated " << evaluatedTotal << " +/- " << totalHalf
                  << (totalOk ? "" : "  FAILED") << '\n';
    }
    PT_EXPECT(ctx, ok, "the interface walk's draws and its evaluation disagree; see the rows above");
}

// eta^2 reciprocity of the walks' 2+ orders in expectation, f(wo, wi) eta_wi^2 = f(wi, wo) eta_wo^2 (Veach 1997 5.2), on paired means.
PT_CHECK(dielectric_multi_reciprocity, Slow, Statistical) {
    constexpr int kEvaluations = 1 << 15;
    constexpr float kIor = 1.5F;
    struct Pair {
        float muO;
        float muI;
    };
    // Reflection outside, reflection inside, and refraction both ways round.
    const std::array<Pair, 4> pairs{{{0.8F, 0.4F}, {-0.7F, -0.3F}, {0.6F, -0.5F}, {0.25F, -0.9F}}};
    const std::array<float, 3> roughnesses = {0.3F, 0.6F, 1.0F};
    ctx.plan(static_cast<int>(pairs.size() * roughnesses.size()));
    const double alpha = ctx.alpha();
    for (const float roughness : roughnesses) {
        const Surface glass = roughGlass(roughness, kIor);
        for (const Pair& pair : pairs) {
            const glm::vec3 wo = directionAt(pair.muO, 0.0F);
            const glm::vec3 wi = directionAt(pair.muI, 2.1F);
            const auto index = [&](const glm::vec3& w) { return w.z > 0.0F ? 1.0 : static_cast<double>(kIor); };
            const pathtracer::scene::BsdfClosure out = tools::fixtures::closureOf(glass, wo);
            const pathtracer::scene::BsdfClosure back = tools::fixtures::closureOf(glass, wi);
            std::mt19937 rng(static_cast<std::uint32_t>(ctx.subSeed("roughness " + std::to_string(roughness) + " muO " + std::to_string(pair.muO))));
            tools::stats::Welford forward;
            tools::stats::Welford reverse;
            for (int i = 0; i < kEvaluations; ++i) {
                forward.add(static_cast<double>(multipleAt(out, wi, rng()).x) / std::abs(wi.z) * index(wi) * index(wi));
                reverse.add(static_cast<double>(multipleAt(back, wo, rng()).x) / std::abs(wo.z) * index(wo) * index(wo));
            }
            char detail[192];
            std::snprintf(detail, sizeof(detail), "roughness %.2f mu (%.2f, %.2f): f eta_i^2 %.5f vs %.5f", static_cast<double>(roughness),
                          static_cast<double>(pair.muO), static_cast<double>(pair.muI), forward.mean(), reverse.mean());
            std::cout << "  " << detail << '\n';
            PT_EXPECT(ctx, tools::stats::differenceBand(forward, reverse, alpha).contains(forward.mean() - reverse.mean()), detail);
        }
    }
}

// The interpolated normal in the perturbed frame, the map having tilted the facet by tilt radians about the bitangent.
glm::vec3 geometricAt(float tilt) { return {std::sin(tilt), 0.0F, std::cos(tilt)}; }

// The direction at cosine mu about g and azimuth phi around it, in the perturbed frame.
glm::vec3 aboutGeometric(const glm::vec3& g, float mu, float phi) {
    const glm::vec3 u = glm::normalize(glm::cross(glm::vec3(0.0F, 1.0F, 0.0F), g));
    const glm::vec3 v = glm::cross(g, u);
    const float sine = std::sqrt(std::max(0.0F, 1.0F - (mu * mu)));
    return (mu * g) + (sine * ((std::cos(phi) * u) + (std::sin(phi) * v)));
}

pathtracer::scene::NormalMappedBsdf normalMapped(const Surface& surface, const glm::vec3& wo, std::optional<glm::vec3> geometric) {
    return pathtracer::scene::makeNormalMappedBsdf(tools::fixtures::laneInputs(surface), wo, geometric, tools::fixtures::pinnedWavelengths().nm,
                                                   std::nullopt, glm::vec3(0.0F, 0.0F, 1.0F), glm::vec3(1.0F, 0.0F, 0.0F));
}

// A white Lambertian facet: base colour 1 under an index-matched, so absent, specular layer; each draw weighs its albedo, 1.
Surface whiteLambert() {
    Surface surface = makeParams(0.0F, 0.0F, 0.0F);
    surface.specularIor = 1.0F;
    return surface;
}

// A draw that keeps no revisit, where only the draw's own exit matters.
std::optional<pathtracer::scene::BsdfSample> drawFrom(const pathtracer::scene::NormalMappedBsdf& bsdf, pathtracer::scene::Sampler& sampler,
                                                      pathtracer::scene::Sampler& walk) {
    std::optional<pathtracer::scene::WalkVertex> revisit;
    return pathtracer::scene::sampleBsdf(bsdf, sampler, walk, revisit);
}

// NEE's evaluation as the integrator makes it: the later orders resume from a fresh draw's revisit, on that draw's walk stream.
pathtracer::scene::BsdfEval evaluateAfterDraw(const pathtracer::scene::NormalMappedBsdf& bsdf, const glm::vec3& wi, std::mt19937& rng) {
    pathtracer::scene::Sampler sampler(0, 0, 0, 1, rng());
    pathtracer::scene::Sampler walk(0, 0, 0, 1, rng());
    std::optional<pathtracer::scene::WalkVertex> revisit;
    static_cast<void>(pathtracer::scene::sampleBsdf(bsdf, sampler, walk, revisit));
    return pathtracer::scene::evaluateBsdfSplit(bsdf, wi, revisit, walk);
}

// No normal or bump input: the microsurface is the closure itself, every value, density and draw bit-identical.
PT_CHECK(normal_map_unperturbed_is_identity, Fast, Exact) {
    constexpr int kDraws = 64;
    const std::array<Surface, 4> surfaces = {makeParams(0.4F, 0.0F, 0.0F), makeParams(0.0F, 1.0F, 0.0F), makeParams(0.3F, 0.0F, 1.0F),
                                             thinWalled(makeParams(0.0F, 0.0F, 0.0F), 1.0F)};
    bool ok = true;
    for (const Surface& surface : surfaces) {
        for (const float mu : {0.9F, 0.3F, -0.6F}) {
            const glm::vec3 wo = directionAt(mu, 0.5F);
            const pathtracer::scene::BsdfClosure closure = tools::fixtures::closureOf(surface, wo);
            const pathtracer::scene::NormalMappedBsdf wrapped = normalMapped(surface, wo, std::nullopt);
            for (const float muI : {0.8F, 0.2F, -0.4F}) {
                // Equal walk streams on both sides: the interface walks' 2+ orders must then agree to the bit as well.
                pathtracer::scene::Sampler walkA(0, 0, 0, 1, 73001U);
                pathtracer::scene::Sampler walkB(0, 0, 0, 1, 73001U);
                const pathtracer::scene::BsdfEval a = pathtracer::scene::evaluateBsdfSplit(closure, directionAt(muI, 2.0F), walkA);
                const pathtracer::scene::BsdfEval b = pathtracer::scene::evaluateBsdfSplit(wrapped, directionAt(muI, 2.0F), std::nullopt, walkB);
                ok = ok && a.diffuse == b.diffuse && a.specular == b.specular && a.transmission == b.transmission && a.pdf == b.pdf;
            }
            for (int i = 0; i < kDraws; ++i) {
                pathtracer::scene::Sampler first(0, 0, i, kDraws, 73000U);
                pathtracer::scene::Sampler second(0, 0, i, kDraws, 73000U);
                pathtracer::scene::Sampler walkA(0, 0, i, kDraws, 73001U);
                pathtracer::scene::Sampler walkB(0, 0, i, kDraws, 73001U);
                const std::optional<pathtracer::scene::BsdfSample> a = pathtracer::scene::sampleBsdf(closure, first, walkA);
                const std::optional<pathtracer::scene::BsdfSample> b = drawFrom(wrapped, second, walkB);
                ok = ok && a.has_value() == b.has_value() && (!a || (a->wiLocal == b->wiLocal && a->throughputWeight == b->throughputWeight &&
                                                                     a->pdf == b->pdf && a->passThrough == b->passThrough));
            }
        }
    }
    finish(ctx, ok, "an unperturbed microsurface differs from its closure");
}

// The first scattering transcribed in double: eq. 23's three paths and the t-p-t exit, areas (eq. 8), lambda (eq. 9), masking (eq. 13).
PT_CHECK(normal_map_first_scattering_matches_paper, Fast, Exact) {
    constexpr double kTolerance = 1e-5;
    const std::array<Surface, 3> surfaces = {makeParams(0.4F, 1.0F, 0.0F), makeParams(0.5F, 0.0F, 0.0F, 0.6F),
                                             coated(makeColoredMetalParams(0.3F), 1.0F, glm::vec3(0.9F), 0.2F, 1.5F, 1.0F)};
    double worst = 0.0;
    for (const Surface& surface : surfaces) {
        for (const float tilt : {0.2F, 0.6F, 1.1F}) {
            const glm::dvec3 g(geometricAt(tilt));
            const glm::dvec3 p(0.0, 0.0, 1.0);
            const glm::dvec3 t = -glm::normalize(p - (g.z * g));
            const double sinP = std::sin(static_cast<double>(tilt));
            const auto areaP = [&](const glm::dvec3& w) { return std::max(glm::dot(w, p), 0.0) / g.z; };
            const auto areaT = [&](const glm::dvec3& w) { return std::max(glm::dot(w, t), 0.0) * sinP / g.z; };
            const auto g1 = [&](const glm::dvec3& w, const glm::dvec3& m) {
                return glm::dot(w, m) > 0.0 ? std::clamp(glm::dot(w, g) / (areaP(w) + areaT(w)), 0.0, 1.0) : 0.0;
            };
            const auto reflectT = [&](const glm::dvec3& w) { return w - (2.0 * glm::dot(w, t) * t); };
            for (const float phiO : {0.0F, 1.3F, 3.1F}) {
                for (const float muO : {0.9F, 0.4F, 0.1F}) {
                    // wo above omega_g in the perturbed frame: the paper's eye direction omega_i.
                    const glm::dvec3 wo(aboutGeometric(glm::vec3(g), muO, phiO));
                    const pathtracer::scene::NormalMappedBsdf bsdf = normalMapped(surface, glm::vec3(wo), glm::vec3(g));
                    const double lambdaP = areaP(wo) / (areaP(wo) + areaT(wo));
                    const auto f = [&](const glm::dvec3& eye, const glm::dvec3& light) {
                        return glm::dvec3(tools::fixtures::channels(tools::fixtures::evaluateClosedForm(surface, glm::vec3(eye), glm::vec3(light)).total()));
                    };
                    for (const float muI : {0.8F, 0.3F}) {
                        for (const float phiI : {0.4F, 2.5F, 4.4F}) {
                            const glm::dvec3 wi(aboutGeometric(glm::vec3(g), muI, phiI));
                            // The facet first, each branch leaving off the facet or off the wall; the wall first, then the same two exits.
                            const auto exits = [&](const glm::dvec3& eye) {
                                return (f(eye, wi) * g1(wi, p)) + (f(eye, reflectT(wi)) * (1.0 - g1(reflectT(wi), p)) * g1(wi, t));
                            };
                            glm::dvec3 reference = lambdaP * exits(wo);
                            if (lambdaP < 1.0) {
                                reference += (1.0 - lambdaP) * exits(reflectT(wo));
                            }
                            const glm::dvec3 ours(tools::fixtures::channels(pathtracer::scene::evaluateFirstScattering(bsdf, glm::vec3(wi), nullptr).total()));
                            const double scale = std::max(maxChannel(glm::vec3(reference)), 1e-3F);
                            worst = std::max(worst, static_cast<double>(maxChannel(glm::vec3(glm::abs(ours - reference)))) / scale);
                        }
                    }
                }
            }
        }
    }
    std::cout << "bsdf_validate: first scattering against eq. 23 and the t-p-t exit in double, worst relative " << worst << '\n';
    finish(ctx, worst <= kTolerance, "the microsurface's first scattering differs from Schussler et al.'s paths");
}

// Each scattering order is symmetric for a reciprocal facet BRDF, so the closed-form first one is too: f(wo, wi) = f(wi, wo).
PT_CHECK(normal_map_reciprocity, Fast, Exact) {
    constexpr float kRelativeTolerance = 1e-4F;
    const std::array<Surface, 2> surfaces = {makeColoredMetalParams(0.4F), whiteLambert()};
    float worst = 0.0F;
    for (const Surface& surface : surfaces) {
        for (const float tilt : {0.3F, 0.9F}) {
            const glm::vec3 g = geometricAt(tilt);
            for (const auto& [muA, muB] : {std::pair{0.9F, 0.5F}, std::pair{0.4F, 0.7F}, std::pair{0.2F, 0.85F}}) {
                const glm::vec3 a = aboutGeometric(g, muA, 0.7F);
                const glm::vec3 b = aboutGeometric(g, muB, 2.9F);
                // f itself: the microsurface's value is f <wi, omega_g>, the cosine about the geometric normal.
                const auto value = [&](const glm::vec3& wo, const glm::vec3& wi) {
                    return pathtracer::scene::evaluateFirstScattering(normalMapped(surface, wo, g), wi, nullptr).total() / glm::dot(wi, g);
                };
                const SampledSpectrum forward = value(a, b);
                const SampledSpectrum backward = value(b, a);
                worst = std::max(worst, maxChannel(abs(forward - backward)) / std::max(maxChannel(forward), 1e-6F));
            }
        }
    }
    std::cout << "bsdf_validate: microsurface reciprocity, worst relative " << worst << '\n';
    finish(ctx, worst <= kRelativeTolerance, "the microsurface's first scattering is not reciprocal for a reciprocal facet BRDF");
}

// NEE's share of f per bin, a light of density 1/area: draws by the light's MIS weight at their exit pdf against NEE's per-vertex weights.
PT_CHECK(normal_map_sampling_matches_evaluation, Slow, Statistical) {
    constexpr int kCosBins = 8;
    constexpr int kPhiBins = 8;
    constexpr int kBins = kCosBins * kPhiBins;
    constexpr int kSampleCount = 200000;
    constexpr int kEvaluationsPerBin = 4000;
    struct Case {
        const char* name;
        Surface surface;
        float mu;
        float tilt;
    };
    const std::array<Case, 8> cases{{
        {"rough metal, tilt 10", makeParams(0.4F, 1.0F, 0.0F), 0.7F, 0.17F},
        {"rough metal, tilt 60, grazing", makeParams(0.4F, 1.0F, 0.0F), 0.25F, 1.05F},
        {"glossy diffuse, tilt 30", makeParams(0.5F, 0.0F, 0.0F), 0.5F, 0.52F},
        {"white Lambert, tilt 45", whiteLambert(), 0.6F, 0.79F},
        {"rough glass, tilt 30", makeParams(0.3F, 0.0F, 1.0F), 0.6F, 0.52F},
        {"rough glass from inside, tilt 30", makeParams(0.3F, 0.0F, 1.0F), -0.6F, 0.52F},
        {"coated glossy diffuse, tilt 60", coated(makeParams(0.5F, 0.0F, 0.0F), 1.0F, glm::vec3(1.0F), 0.2F, 1.5F, 1.0F), 0.6F, 1.05F},
        {"smooth-coated glossy diffuse, tilt 60", coated(makeParams(0.5F, 0.0F, 0.0F), 1.0F, glm::vec3(1.0F), 0.0F, 1.5F, 1.0F), 0.6F, 1.05F},
    }};
    ctx.plan(1);
    // Each case tests its bins and NEE's total share.
    const double perBin = tools::stats::sidak(ctx.alpha(), static_cast<int>(cases.size()) * (kBins + 1));
    // Uniform over a bin's solid angle, (dz, dphi) being area-preserving on the sphere; every bin has this area.
    const double area = (2.0 / kCosBins) * (2.0 * kPiDouble / kPhiBins);
    const auto lightPdf = static_cast<float>(1.0 / area);
    const auto binOf = [](const glm::vec3& w) {
        const int ci = std::min(static_cast<int>((w.z + 1.0F) * 0.5F * kCosBins), kCosBins - 1);
        float phi = std::atan2(w.y, w.x);
        phi += phi < 0.0F ? static_cast<float>(2.0 * kPiDouble) : 0.0F;
        return (ci * kPhiBins) + std::min(static_cast<int>(phi / static_cast<float>(2.0 * kPiDouble) * kPhiBins), kPhiBins - 1);
    };
    bool ok = true;
    for (const Case& c : cases) {
        const pathtracer::scene::NormalMappedBsdf bsdf = normalMapped(c.surface, directionAt(c.mu, 0.8F), geometricAt(c.tilt));
        std::vector<tools::stats::Welford> drawn(kBins);
        tools::stats::Welford drawnTotal;
        double maxShare = 0.0;
        std::mt19937 rng(static_cast<std::uint32_t>(ctx.subSeed("case " + std::to_string(&c - cases.data()))));
        bool pdfShared = true;
        for (int i = 0; i < kSampleCount; ++i) {
            pathtracer::scene::Sampler sampler(0, 0, 0, 1, rng());
            pathtracer::scene::Sampler walk(0, 0, 0, 1, rng());
            std::optional<pathtracer::scene::WalkVertex> revisit;
            const std::optional<pathtracer::scene::BsdfSample> sample = pathtracer::scene::sampleBsdf(bsdf, sampler, walk, revisit);
            // A delta exit has no density NEE could weigh it against: its light hit keeps full weight, NEE's share of it is zero.
            const bool weighs = sample && !sample->delta;
            const double share =
                weighs ? static_cast<double>(sample->throughputWeight[0] * pathtracer::scene::powerHeuristic(lightPdf, sample->pdf)) : 0.0;
            const int hit = weighs ? binOf(sample->wiLocal) : -1;
            drawnTotal.add(share);
            maxShare = std::max(maxShare, share);
            for (int b = 0; b < kBins; ++b) {
                drawn[static_cast<std::size_t>(b)].add(b == hit ? share : 0.0);
            }
            // A first exit's density is the first scattering's, the one NEE weighs its first order by.
            pdfShared = pdfShared && (!weighs || revisit ||
                                      sample->pdf == pathtracer::scene::evaluateFirstScattering(bsdf, sample->wiLocal, nullptr).pdf);
        }
        std::vector<tools::stats::Welford> evaluated(kBins);
        double maxEvaluated = 0.0;
        std::vector<pathtracer::scene::WalkOrder> orders;
        for (int b = 0; b < kBins; ++b) {
            const double z0 = -1.0 + (2.0 * (b / kPhiBins) / kCosBins);
            const double phi0 = 2.0 * kPiDouble * (b % kPhiBins) / kPhiBins;
            for (int i = 0; i < kEvaluationsPerBin; ++i) {
                const double z = z0 + ((2.0 / kCosBins) * std::uniform_real_distribution<double>()(rng));
                const double phi = phi0 + ((2.0 * kPiDouble / kPhiBins) * std::uniform_real_distribution<double>()(rng));
                const double sine = std::sqrt(std::max(0.0, 1.0 - (z * z)));
                const glm::vec3 wi(static_cast<float>(sine * std::cos(phi)), static_cast<float>(sine * std::sin(phi)), static_cast<float>(z));
                // NEE as the integrator makes it: the later orders resume from a fresh draw's revisit, on that draw's walk stream.
                pathtracer::scene::Sampler sampler(0, 0, 0, 1, rng());
                pathtracer::scene::Sampler walk(0, 0, 0, 1, rng());
                std::optional<pathtracer::scene::WalkVertex> revisit;
                static_cast<void>(pathtracer::scene::sampleBsdf(bsdf, sampler, walk, revisit));
                orders.clear();
                static_cast<void>(pathtracer::scene::evaluateForLight(bsdf, wi, revisit, walk, orders));
                const double value = area * static_cast<double>(pathtracer::scene::weighOrders(orders, lightPdf).total()[0]);
                evaluated[static_cast<std::size_t>(b)].add(value);
                maxEvaluated = std::max(maxEvaluated, value);
            }
        }
        // The bins' evaluations are independent, so their total's variance is the sum of theirs.
        double evaluatedTotal = 0.0;
        double evaluatedVariance = 0.0;
        for (int b = 0; b < kBins; ++b) {
            const tools::stats::Welford& sampled = drawn[static_cast<std::size_t>(b)];
            const tools::stats::Welford& estimate = evaluated[static_cast<std::size_t>(b)];
            evaluatedTotal += estimate.mean();
            evaluatedVariance += estimate.standardError() * estimate.standardError();
            // Under H0 either side's X has E[X^2] <= max(X) E[X], E[X] the other's mean: rare spikes a bin's sample variance misses.
            const double drawnVariance = std::max(sampled.sampleVariance(), maxShare * std::max(estimate.mean(), 0.0)) / kSampleCount;
            const double evaluatedVarianceOfMean =
                std::max(estimate.sampleVariance(), maxEvaluated * std::max(sampled.mean(), 0.0)) / kEvaluationsPerBin;
            const double half =
                tools::stats::studentTTwoSided(perBin, kEvaluationsPerBin - 1.0) * std::sqrt(drawnVariance + evaluatedVarianceOfMean);
            if (!(std::abs(sampled.mean() - estimate.mean()) <= half)) {
                std::cerr << "bsdf_validate: FAILED " << c.name << " bin " << b << ": drawn " << sampled.mean() << ", evaluated "
                          << estimate.mean() << ", band +-" << half << '\n';
                ok = false;
            }
        }
        const double totalError = std::sqrt((drawnTotal.standardError() * drawnTotal.standardError()) + evaluatedVariance);
        const double totalHalf = tools::stats::studentTTwoSided(perBin, kEvaluationsPerBin - 1.0) * totalError;
        const bool totalOk = std::abs(drawnTotal.mean() - evaluatedTotal) <= totalHalf;
        ok = ok && totalOk && pdfShared;
        std::cout << "  " << c.name << ": NEE's share drawn " << drawnTotal.mean() << ", evaluated " << evaluatedTotal << " +/- " << totalHalf
                  << (totalOk ? "" : "  FAILED") << (pdfShared ? "" : "  FAILED: a first exit's pdf is not the first scattering's") << '\n';
    }
    PT_EXPECT(ctx, ok, "the microsurface's walk and its per-vertex MIS evaluation disagree; see the rows above");
}

// The microsurface keeps each lobe in its medium: reflection only on wo's side of omega_g, transmission only across it.
PT_CHECK(normal_map_confines_lobes_to_their_side, Fast, Exact) {
    constexpr int kDraws = 256;
    bool ok = true;
    for (const Surface& surface : {makeParams(0.4F, 0.0F, 1.0F), makeParams(0.5F, 0.0F, 0.0F), thinWalled(makeParams(0.3F, 0.0F, 0.0F), 0.6F, 0.4F)}) {
        for (const float tilt : {0.3F, 1.0F}) {
            const glm::vec3 g = geometricAt(tilt);
            for (const float muO : {0.7F, 0.15F, -0.5F}) {
                const glm::vec3 wo = aboutGeometric(g, muO, 1.0F);
                const pathtracer::scene::NormalMappedBsdf bsdf = normalMapped(surface, wo, g);
                std::mt19937 rng(73100U);
                pathtracer::scene::Sampler walk(0, 0, 0, 1, 73101U);
                for (const float muI : {0.9F, 0.4F, 0.05F, -0.05F, -0.4F, -0.9F}) {
                    for (const float phi : {0.0F, 1.6F, 3.2F, 4.8F}) {
                        const glm::vec3 wi = aboutGeometric(g, muI, phi);
                        const pathtracer::scene::BsdfEval eval = evaluateAfterDraw(bsdf, wi, rng);
                        const bool sameSide = (muI > 0.0F) == (muO > 0.0F);
                        ok = ok && (sameSide ? eval.transmission == SampledSpectrum(0.0F) : eval.diffuse + eval.specular == SampledSpectrum(0.0F));
                    }
                }
                // A walk exits on wo's side exactly when it reflected: its transmit share is the whole weight across, none on wo's side.
                for (int i = 0; i < kDraws; ++i) {
                    pathtracer::scene::Sampler sampler(0, 0, i, kDraws, 73200U);
                    if (const std::optional<pathtracer::scene::BsdfSample> sample = drawFrom(bsdf, sampler, walk)) {
                        const bool sameSide = (glm::dot(sample->wiLocal, g) > 0.0F) == (muO > 0.0F);
                        const bool transmitted = sample->type == pathtracer::scene::LobeType::Transmission;
                        ok = ok && sameSide != transmitted &&
                             sample->transmitWeight == (transmitted ? sample->throughputWeight : SampledSpectrum(0.0F));
                    }
                }
            }
        }
    }
    finish(ctx, ok, "a microsurface lobe reached the far medium by reflection or the near one by transmission");
}

// Seen from below, the microsurface is the point reflection of the one above: an isotropic thin wall answers alike from both.
PT_CHECK(normal_map_point_symmetry, Fast, Exact) {
    constexpr float kRelativeTolerance = 1e-4F;
    float worst = 0.0F;
    for (const Surface& surface : {thinWalled(makeParams(0.4F, 0.0F, 0.0F), 0.7F), thinWalled(makeParams(0.5F, 0.0F, 0.0F), 0.0F, 1.0F, 0.3F)}) {
        const glm::vec3 g = geometricAt(0.6F);
        for (const float muO : {0.8F, 0.3F}) {
            const glm::vec3 wo = aboutGeometric(g, muO, 0.9F);
            const pathtracer::scene::NormalMappedBsdf above = normalMapped(surface, wo, g);
            const pathtracer::scene::NormalMappedBsdf below = normalMapped(surface, -wo, g);
            for (const float muI : {0.7F, 0.2F, -0.3F, -0.8F}) {
                const glm::vec3 wi = aboutGeometric(g, muI, 2.3F);
                const SampledSpectrum a = pathtracer::scene::evaluateFirstScattering(above, wi, nullptr).total();
                const SampledSpectrum b = pathtracer::scene::evaluateFirstScattering(below, -wi, nullptr).total();
                worst = std::max(worst, maxChannel(abs(a - b)) / std::max(maxChannel(a), 1e-6F));
            }
        }
    }
    std::cout << "bsdf_validate: microsurface point symmetry, worst relative " << worst << '\n';
    finish(ctx, worst <= kRelativeTolerance, "the microsurface seen from below is not the point reflection of the one above");
}

// The limits: a vanishing tilt is the closure itself to first order, and a facet past 90 degrees has no microsurface to scatter.
PT_CHECK(normal_map_limits, Fast, Exact) {
    const Surface surface = makeColoredMetalParams(0.4F);
    const glm::vec3 wo = directionAt(0.6F, 0.3F);
    std::mt19937 rng(74001U);
    pathtracer::scene::Sampler walk(0, 0, 0, 1, 74002U);
    float worst = 0.0F;
    for (const float muI : {0.9F, 0.5F, 0.1F}) {
        const glm::vec3 wi = directionAt(muI, 2.0F);
        const SampledSpectrum flat = evaluateAfterDraw(normalMapped(surface, wo, std::nullopt), wi, rng).total();
        const SampledSpectrum nearly = evaluateAfterDraw(normalMapped(surface, wo, geometricAt(1e-4F)), wi, rng).total();
        worst = std::max(worst, maxChannel(abs(flat - nearly)) / maxChannel(flat));
    }
    const pathtracer::scene::NormalMappedBsdf past = normalMapped(surface, wo, geometricAt(1.7F));
    pathtracer::scene::Sampler sampler(0, 0, 0, 1, 74000U);
    ctx.plan(2);
    PT_EXPECT(ctx, worst <= 1e-3F, "a vanishing tilt moved the closure by more than first order");
    PT_EXPECT(ctx, !pathtracer::scene::scatters(past) && !drawFrom(past, sampler, walk) &&
                       evaluateAfterDraw(past, directionAt(0.5F, 0.0F), rng).total() == SampledSpectrum(0.0F),
              "a facet tilted past 90 degrees still scattered");
}

// A window under a map passes light along -wo by its expected undeviated share: the walk's draws average to passThrough.
PT_CHECK(normal_map_pass_through, Slow, Statistical) {
    constexpr int kPerReplicate = 1 << 12;
    const Surface window = thinWalled(makeParams(0.0F, 0.0F, 0.0F), 1.0F);
    // Per row its band, plus one exact assertion: every undeviated draw leaves along -wo and every row passes some light.
    ctx.plan(5);
    const double t = channelT(ctx.alpha());
    std::atomic<bool> exact{true};
    for (const float tilt : {0.3F, 0.8F}) {
        const glm::vec3 g = geometricAt(tilt);
        for (const float muO : {0.8F, 0.3F}) {
            const std::string label = "tilt " + std::to_string(tilt) + " mu " + std::to_string(muO);
            const glm::vec3 wo = aboutGeometric(g, muO, 2.6F);
            const pathtracer::scene::NormalMappedBsdf bsdf = normalMapped(window, wo, g);
            const glm::dvec3 through(tools::fixtures::channels(pathtracer::scene::passThrough(bsdf)));
            exact = exact && through.x > 0.0;
            const std::uint64_t rowSeed = ctx.subSeed(label);
            // The walk's stream sits a fixed offset from the draw's, so no replicate's walk reuses another replicate's draw seed.
            const std::uint64_t walkOffset = ctx.subSeed(label + " walk") - rowSeed;
            const ChannelEstimate mean = channelEstimate(tools::fixtures::replicated(ctx.threads(), rowSeed, [&](std::uint64_t seed) {
                glm::dvec3 sum(0.0);
                for (int i = 0; i < kPerReplicate; ++i) {
                    pathtracer::scene::Sampler sampler(0, 0, i, kPerReplicate, static_cast<std::uint32_t>(seed));
                    pathtracer::scene::Sampler walk(0, 0, i, kPerReplicate, static_cast<std::uint32_t>(seed + walkOffset));
                    const std::optional<pathtracer::scene::BsdfSample> sample = drawFrom(bsdf, sampler, walk);
                    if (sample && sample->passThrough) {
                        exact = exact && sample->wiLocal == -wo;
                        sum += glm::dvec3(tools::fixtures::channels(sample->throughputWeight));
                    }
                }
                return sum / static_cast<double>(kPerReplicate);
            }));
            const glm::dvec3 half = t * mean.standardError;
            char detail[192];
            std::snprintf(detail, sizeof(detail), "%s: undeviated walk %.5f vs passThrough %.5f +/- %.2e", label.c_str(), mean.mean.x, through.x,
                          half.x);
            std::cout << "  " << detail << '\n';
            PT_EXPECT(ctx, glm::all(glm::lessThanEqual(glm::abs(mean.mean - through), half)), detail);
        }
    }
    PT_EXPECT(ctx, exact.load(), "an undeviated draw left off -wo, or a mapped window passed no light");
}

// Energy at all orders (the paper's Fig. 13 and 18): a facet that absorbs nothing loses nothing, by its draws and by its evaluation.
PT_CHECK(normal_map_white_furnace, Slow, Statistical) {
    constexpr int kDraws = 20000;
    constexpr int kEvaluations = 200000;
    // A white Lambert draw weighs 1 to a few ulps; a walk compounds one rounding per facet vertex, so its throughput is 1 to 1e-5.
    constexpr float kRounding = 1e-5F;
    struct Case {
        const char* name;
        Surface surface;
        bool continuous;  // a smooth mirror's walk is all deltas: its draws carry the energy and its evaluation is zero
    };
    const std::array<Case, 2> cases{{{"white Lambert", whiteLambert(), true}, {"white mirror", makeParams(0.0F, 1.0F, 0.0F), false}}};
    ctx.plan(1);
    const double perRow = tools::stats::sidak(ctx.alpha(), 9);
    bool ok = true;
    for (const Case& c : cases) {
        for (const float tilt : {0.3F, 0.8F, 1.2F}) {
            const glm::vec3 g = geometricAt(tilt);
            for (const float mu : {0.9F, 0.4F, 0.1F}) {
                char label[64];
                std::snprintf(label, sizeof(label), "%s tilt %g mu %g", c.name, static_cast<double>(tilt), static_cast<double>(mu));
                const auto seed = static_cast<std::uint32_t>(ctx.subSeed(label));
                const pathtracer::scene::NormalMappedBsdf bsdf = normalMapped(c.surface, aboutGeometric(g, mu, 0.0F), g);
                // Every draw: each facet event weighs 1, so no walk is absorbed and each one's throughput is 1.
                float worstDraw = 0.0F;
                for (int i = 0; i < kDraws; ++i) {
                    pathtracer::scene::Sampler sampler(0, 0, i, kDraws, seed);
                    pathtracer::scene::Sampler walk(0, 0, i, kDraws, seed + 1U);
                    const std::optional<pathtracer::scene::BsdfSample> sample = drawFrom(bsdf, sampler, walk);
                    worstDraw = std::max(worstDraw, sample ? maxChannel(abs(sample->throughputWeight - 1.0F)) : 1.0F);
                }
                ok = ok && worstDraw <= kRounding;
                std::cout << "  " << c.name << " tilt " << tilt << " mu " << mu << ": worst draw |w - 1| " << worstDraw;
                if (!c.continuous) {
                    std::cout << '\n';
                    continue;
                }
                // Uniform directions over the sphere: 4 pi times the mean value, against 1, with the first scattering's share beside it.
                tools::stats::Welford all;
                tools::stats::Welford first;
                std::mt19937 rng(seed + 2U);
                for (int i = 0; i < kEvaluations; ++i) {
                    glm::vec3 wi = sampleUniformHemisphere(rng);
                    wi.z = (rng() & 1U) != 0U ? -wi.z : wi.z;  // the lower hemisphere's mirror at equal odds: uniform over the sphere
                    all.add(4.0 * kPiDouble * static_cast<double>(evaluateAfterDraw(bsdf, wi, rng).total()[0]));
                    pathtracer::scene::Sampler walk(0, 0, 0, 1, rng());
                    first.add(4.0 * kPiDouble * static_cast<double>(pathtracer::scene::evaluateFirstScattering(bsdf, wi, &walk).total()[0]));
                }
                const double half = tools::stats::studentTTwoSided(perRow, static_cast<double>(all.count() - 1)) * all.standardError();
                std::cout << ", evaluated " << all.mean() << " +- " << half << ", first scattering " << first.mean() << '\n';
                ok = ok && std::abs(all.mean() - 1.0) <= half;
            }
        }
    }
    PT_EXPECT(ctx, ok, "a white microsurface lost or gained energy at all orders; see the rows above");
}

// The layer branches the sweeps above leave untouched, each an audit regression: every draw finite, non-negative and self-consistent.
PT_CHECK(layer_branch_invariants, Fast, Exact) {
    struct Case {
        const char* name;
        Surface surface;
        float mu;  // wo's cosine, negative inside a transmissive base
        std::optional<int> hero;
        glm::vec3 coatNormal;
    };
    constexpr int kDraws = 4000;
    const glm::vec3 up(0.0F, 0.0F, 1.0F);
    const glm::vec3 tilt = glm::normalize(glm::vec3(0.0F, std::sin(0.4F), std::cos(0.4F)));
    const Surface glass = makeParams(0.3F, 0.0F, 1.0F);
    const Surface whiteMirror = makeParams(0.0F, 1.0F, 0.0F);
    Surface dispersive = coated(makeParams(0.2F, 0.0F, 1.0F), 1.0F, glm::vec3(1.0F), 0.1F, 1.6F, 1.0F);
    dispersive.transmissionDispersionScale = 1.0F;
    // specular_ior 1 bends nothing, so refraction is a delta, while the coat's n_b/n_c still reflects and leaves an escape deficit.
    Surface unbent = coated(makeParams(0.4F, 0.0F, 1.0F), 1.0F, glm::vec3(1.0F), 0.1F, 1.5F, 1.0F);
    unbent.specularIor = 1.0F;
    Surface rare = thinWalled(makeParams(0.3F, 0.0F, 0.0F), 1.0F);
    rare.specularIor = 0.7F;
    const std::array<Case, 16> cases{{
        {"coat exiting a transmissive base", coated(glass, 1.0F, glm::vec3(0.8F), 0.2F, 1.5F, 1.0F), -0.6F, std::nullopt, up},
        {"fuzz exiting a transmissive base", fuzzed(glass, 1.0F, glm::vec3(0.9F), 0.5F), -0.6F, std::nullopt, up},
        {"film under a coat", filmed(coated(makeParams(0.3F, 0.0F, 0.0F), 1.0F, glm::vec3(1.0F), 0.1F, 1.6F, 1.0F), 1.0F, 0.4F, 1.3F), 0.7F,
         std::nullopt, up},
        {"film met from inside the base", filmed(glass, 1.0F, 0.4F, 1.3F), -0.7F, std::nullopt, up},
        {"smooth tilted coat", coated(makeColoredMetalParams(0.3F), 1.0F, glm::vec3(1.0F), 0.0F, 1.5F, 1.0F), 0.8F, std::nullopt, tilt},
        {"tilted coat under fuzz", fuzzed(coated(makeParams(0.4F, 0.0F, 0.0F), 1.0F, glm::vec3(0.9F), 0.2F, 1.5F, 1.0F), 1.0F, glm::vec3(0.8F), 0.4F),
         0.6F, std::nullopt, tilt},
        {"dispersion under a coat, red hero", dispersive, 0.7F, 0, up},
        {"dispersion under a coat, blue hero", dispersive, 0.7F, 2, up},
        {"index-matched bend under the coat's Fresnel shift", unbent, 0.6F, std::nullopt, up},
        {"darkening's 0/0: white mirror under coat_ior < 1 past its critical angle", coated(whiteMirror, 1.0F, glm::vec3(1.0F), 0.0F, 0.8F, 1.0F),
         0.3F, std::nullopt, up},
        {"Airy series as r12 r23 -> 1: film on a perfect conductor at grazing", filmed(makeParams(0.3F, 1.0F, 0.0F), 1.0F, 0.4F, 2.0F), 1e-3F,
         std::nullopt, up},
        {"smooth thin wall from behind", thinWalled(makeParams(0.0F, 0.0F, 0.0F), 1.0F), -0.6F, std::nullopt, up},
        {"rough thin wall under coat and fuzz from behind", fuzzed(coated(thinWalled(glass, 0.7F), 1.0F, glm::vec3(0.8F), 0.2F, 1.5F, 1.0F), 1.0F,
                                                                   glm::vec3(0.9F), 0.4F), -0.5F, std::nullopt, tilt},
        {"thin-wall subsurface, all reflected", thinWalled(makeParams(0.4F, 0.0F, 0.0F), 0.0F, 1.0F, -1.0F), 0.7F, std::nullopt, up},
        {"filmed thin wall with a dispersive hero ignored", filmed(thinWalled(dispersive, 1.0F), 1.0F, 0.4F, 1.3F), 0.6F, 2, up},
        {"thin wall past its critical angle, specular_ior < 1", rare, 0.2F, std::nullopt, up},
    }};
    const auto finiteNonNegative = [](const glm::vec3& v) {
        return glm::all(glm::greaterThanEqual(v, glm::vec3(0.0F))) && glm::all(glm::lessThan(v, glm::vec3(std::numeric_limits<float>::infinity())));
    };
    bool ok = true;
    long long draws = 0;
    for (const Case& c : cases) {
        const glm::vec3 wo(std::sqrt(1.0F - (c.mu * c.mu)), 0.0F, c.mu);
        const pathtracer::scene::BsdfClosure closure = tools::fixtures::closureOf(c.surface, wo, c.hero, c.coatNormal);
        bool caseOk = true;
        int caseDraws = 0;
        for (int i = 0; i < kDraws; ++i) {
            pathtracer::scene::Sampler sampler(0, 0, i, kDraws, 9100U);
            const std::optional<pathtracer::scene::BsdfSample> sample = pathtracer::scene::sampleBsdf(closure, sampler, sampler);
            if (!sample) {
                continue;
            }
            ++caseDraws;
            caseOk = caseOk && finiteNonNegative(tools::fixtures::channels(sample->throughputWeight)) && finiteNonNegative(tools::fixtures::channels(sample->transmitWeight));
            // A closed-form draw weighs f over its techniques' density; a walk's carries its own estimate. Both share the MIS density.
            if (!sample->delta) {
                caseOk = caseOk && pathtracer::scene::pdfBsdf(closure, sample->wiLocal) == sample->pdf;
            }
            if (!sample->delta && !sample->walked) {
                const pathtracer::scene::BsdfEval eval = pathtracer::scene::evaluateClosedTechniques(closure, sample->wiLocal);
                caseOk = caseOk && eval.total() / eval.pdf == sample->throughputWeight;
            }
        }
        draws += caseDraws;
        if (!caseOk || caseDraws == 0) {
            std::cerr << "bsdf_validate: FAILED layer branch invariants for " << c.name << " over " << caseDraws << " draws\n";
            ok = false;
        }
    }
    std::cout << "bsdf_validate: layer branch invariants over " << cases.size() << " configurations, " << draws << " draws\n";
    finish(ctx, ok, "a layer branch drew a non-finite, negative or self-inconsistent sample, or none; see the rows above");
}

// Each technique alone: lobePdf is its density, the mixture's for a branchless lobe and above it where a discrete branch splits it.
PT_CHECK(lobe_pdf_is_the_drawn_technique_density, Fast, Exact) {
    using pathtracer::scene::Technique;
    struct Case {
        const char* name;
        Surface surface;
        float mu;
    };
    constexpr int kDraws = 2000;
    const Surface glass = makeParams(0.3F, 0.0F, 1.0F);
    // specular_ior 1 under a 1.5 coat: refraction does not bend, a delta, while the coat-shifted Fresnel still reflects a rough lobe.
    Surface matched = glass;
    matched.specularIor = 1.0F;
    const std::array<Case, 8> cases{{
        {"rough glass from outside", glass, 0.7F},
        {"rough glass from inside", glass, -0.6F},
        {"coloured rough metal", makeColoredMetalParams(0.4F), 0.6F},
        {"rough dielectric over EON", makeParams(0.5F, 0.0F, 0.0F, 0.5F), 0.5F},
        {"fuzz over a coated dielectric", fuzzed(coated(makeParams(0.4F, 0.0F, 0.0F), 1.0F, glm::vec3(0.9F), 0.3F, 1.5F, 1.0F), 1.0F,
                                                 glm::vec3(0.8F), 0.4F), 0.6F},
        {"rough thin wall", thinWalled(glass, 0.7F), 0.6F},
        {"thin-wall subsurface", thinWalled(makeParams(0.4F, 0.0F, 0.0F), 0.0F, 1.0F), 0.7F},
        {"index-matched glass under a coat", coated(matched, 1.0F, glm::vec3(1.0F), 0.3F, 1.5F, 1.0F), 0.6F},
    }};
    // Facet Fresnel or wall side picks a branch inside these techniques: pdf carries that choice's odds, lobePdf is conditioned on it.
    const auto branched = [](Technique technique) {
        return technique == Technique::CoatSingle || technique == Technique::DielectricSingle || technique == Technique::SheetSingle ||
               technique == Technique::SheetMulti || technique == Technique::DiffuseSubsurface;
    };
    std::array<bool, pathtracer::scene::kTechniqueCount> drawn{};
    bool ok = true;
    for (const Case& c : cases) {
        const glm::vec3 wo(std::sqrt(1.0F - (c.mu * c.mu)), 0.0F, c.mu);
        const pathtracer::scene::BsdfClosure closure = tools::fixtures::closureOf(c.surface, wo);
        for (std::size_t t = 0; t < pathtracer::scene::kTechniqueCount; ++t) {
            if (!(closure.mass[t] > 0.0F)) {
                continue;
            }
            // All mass on t: the draw is t's and the mixture density t's alone, while every slab's own density is still evaluated.
            pathtracer::scene::BsdfClosure single = closure;
            single.mass.fill(0.0F);
            single.mass[t] = 1.0F;
            const auto technique = static_cast<Technique>(t);
            for (int i = 0; i < kDraws; ++i) {
                pathtracer::scene::Sampler sampler(0, 0, i, kDraws, 9200U);
                const std::optional<pathtracer::scene::BsdfSample> sample = pathtracer::scene::sampleBsdf(single, sampler, sampler);
                if (!sample || sample->delta) {
                    continue;
                }
                drawn[t] = true;
                const bool valid = sample->lobePdf > 0.0F && std::isfinite(sample->lobePdf) &&
                                   (branched(technique) ? sample->lobePdf >= sample->pdf : sample->lobePdf == sample->pdf);
                if (!valid) {
                    std::cerr << "bsdf_validate: FAILED lobePdf for " << c.name << ", technique " << t << ": lobePdf " << sample->lobePdf
                              << ", pdf " << sample->pdf << '\n';
                    ok = false;
                    break;
                }
            }
        }
    }
    // DielectricRefract and CoatSingle are deltas alone, never weighed; every other must have drawn for the identity to mean anything.
    for (std::size_t t = 0; t < pathtracer::scene::kTechniqueCount; ++t) {
        const auto technique = static_cast<Technique>(t);
        if (!drawn[t] && technique != Technique::DielectricRefract && technique != Technique::CoatSingle) {
            std::cerr << "bsdf_validate: FAILED lobePdf coverage, technique " << t << " never drew a continuous sample\n";
            ok = false;
        }
    }
    finish(ctx, ok, "a drawn technique's lobePdf is not its own density; see the rows above");
}

// deltaValue sums what each smooth technique's draw weighs alone at mass 1, in technique order: the mirror's, or the refraction's.
PT_CHECK(delta_value_is_the_delta_draws, Fast, Exact) {
    struct Case {
        const char* name;
        Surface surface;
        float mu;
    };
    const Surface glass = makeParams(0.0F, 0.0F, 1.0F);
    const std::array<Case, 5> cases{{
        {"smooth glass from outside", glass, 0.7F},
        {"smooth glass from inside", glass, -0.6F},
        {"smooth glass past the critical angle", glass, -0.2F},
        {"smooth coloured metal", makeColoredMetalParams(0.0F, glm::vec3(0.9F, 0.7F, 0.5F)), 0.5F},
        {"smooth coat over smooth glass", coated(glass, 1.0F, glm::vec3(0.9F), 0.0F, 1.6F, 1.0F), 0.6F},
    }};
    bool ok = true;
    for (const Case& c : cases) {
        const glm::vec3 wo(std::sqrt(1.0F - (c.mu * c.mu)), 0.0F, c.mu);
        const pathtracer::scene::BsdfClosure closure = tools::fixtures::closureOf(c.surface, wo);
        SampledSpectrum mirror(0.0F);
        SampledSpectrum refract(0.0F);
        float mirrorOdds = 0.0F;
        float refractOdds = 0.0F;
        bool allDelta = true;
        for (std::size_t t = 0; t < pathtracer::scene::kTechniqueCount; ++t) {
            if (!(closure.mass[t] > 0.0F)) {
                continue;
            }
            pathtracer::scene::BsdfClosure single = closure;
            single.mass.fill(0.0F);
            single.mass[t] = 1.0F;
            pathtracer::scene::Sampler sampler(0, 0, 0, 1, 1U);
            pathtracer::scene::Sampler walk(0, 0, 0, 1, 2U);
            const std::optional<pathtracer::scene::BsdfSample> sample = pathtracer::scene::sampleBsdf(single, sampler, walk);
            allDelta = allDelta && sample && sample->delta;
            if (sample) {
                const bool refracts = sample->type == pathtracer::scene::LobeType::Transmission;
                (refracts ? refract : mirror) += sample->throughputWeight;
                (refracts ? refractOdds : mirrorOdds) += closure.mass[t];
            }
        }
        const bool same = mirror == pathtracer::scene::deltaValue(closure, false) && refract == pathtracer::scene::deltaValue(closure, true) &&
                          mirrorOdds == pathtracer::scene::deltaOdds(closure, false) && refractOdds == pathtracer::scene::deltaOdds(closure, true);
        if (!allDelta || !same) {
            std::cerr << "bsdf_validate: FAILED " << c.name << ": "
                      << (allDelta ? "deltaValue or deltaOdds differs from the draws" : "a lobe is not a delta") << '\n';
            ok = false;
        }
    }
    finish(ctx, ok, "deltaValue and deltaOdds must be the smooth draws' own weights and masses, summed per side, on an all-delta closure");
}

PT_CHECK_MAIN("bsdf")
