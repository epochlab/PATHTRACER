// Correctness checks for volume.cpp and medium.cpp: VDB loading, regular tracking, bounded media, Henyey-Greenstein.
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <functional>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <openvdb/io/File.h>
#include <openvdb/openvdb.h>

#include "check.h"
#include "fixtures.h"
#include "pathtracer/debug/aov_routing.h"
#include "pathtracer/scene/camera.h"
#include "pathtracer/scene/embree_accel.h"
#include "pathtracer/scene/light.h"
#include "pathtracer/scene/path_tracer.h"
#include "pathtracer/scene/rotation.h"
#include "pathtracer/scene/sampler.h"
#include "pathtracer/scene/shading_scene.h"
#include "pathtracer/scene/volume.h"
#include "medium.h"
#include "stats.h"

namespace {

using pathtracer::config::VolumeConfig;
using pathtracer::scene::Rgb;
using pathtracer::scene::SampledSpectrum;
using pathtracer::scene::SampledWavelengths;
using pathtracer::scene::kSpectrumSamples;
using pathtracer::scene::FreeFlightEvent;
using pathtracer::scene::Ray;
using pathtracer::scene::Sampler;
using pathtracer::scene::VolumeSet;
using pathtracer::scene::Camera;
using pathtracer::scene::EmbreeAccel;
using pathtracer::scene::MeshInstance;
using pathtracer::scene::PathTraceResult;
using pathtracer::scene::ShadingTriangle;
using pathtracer::scene::ShadingVertex;
using pathtracer::scene::Triangle;
using tools::fixtures::kPi;

// A per-check directory under the system temp: grids reach the renderer as files, through the one loading path a scene uses.
class Scratch {
public:
    explicit Scratch(tools::check::Context& ctx)
        : root_(std::filesystem::temp_directory_path() / ("volume_validate_" + std::to_string(ctx.seed()))) {
        openvdb::initialize();  // registers the grid types file I/O needs
        std::filesystem::create_directories(root_);
    }
    ~Scratch() { std::filesystem::remove_all(root_); }
    Scratch(const Scratch&) = delete;
    Scratch& operator=(const Scratch&) = delete;

    [[nodiscard]] std::string root() const { return root_.string(); }

    // Writes `grids` to <root>/<name>.vdb and returns the asset-relative path.
    std::string writeGrids(const std::string& name, const openvdb::GridPtrVec& grids) const {
        openvdb::io::File file((root_ / (name + ".vdb")).string());
        file.write(grids);
        file.close();
        return name + ".vdb";
    }

    std::string writeText(const std::string& name, const std::string& text) const {
        std::ofstream((root_ / name).string()) << text;
        return name;
    }

    // A volume material file with the given coefficients, per grid unit at density 1.
    std::string writeMaterial(const std::string& name, const glm::vec3& absorption, const glm::vec3& scattering, float anisotropy) const {
        const auto rgb = [](const glm::vec3& c) {
            return "[" + std::to_string(c.x) + ", " + std::to_string(c.y) + ", " + std::to_string(c.z) + "]";
        };
        return writeText(name + ".json", "{\"absorption\": " + rgb(absorption) + ", \"scattering\": " + rgb(scattering) +
                                             ", \"anisotropy\": " + std::to_string(anisotropy) + "}");
    }

private:
    std::filesystem::path root_;
};

openvdb::FloatGrid::Ptr makeGrid(double voxelSize) {
    openvdb::FloatGrid::Ptr grid = openvdb::FloatGrid::create(0.0F);
    grid->setName("density");
    grid->setGridClass(openvdb::GRID_FOG_VOLUME);
    grid->setTransform(openvdb::math::Transform::createLinearTransform(voxelSize));
    return grid;
}

// Density 1 over index voxels [0, n)^3: box-reconstructed, 1 over [-1/2, n - 1/2) per index axis and 0 outside.
openvdb::FloatGrid::Ptr makeBox(int n, double voxelSize) {
    openvdb::FloatGrid::Ptr grid = makeGrid(voxelSize);
    grid->tree().fill(openvdb::CoordBBox(openvdb::Coord(0), openvdb::Coord(n - 1)), 1.0F, /*active=*/true);
    return grid;
}

VolumeConfig volumeConfig(const std::string& vdbPath, const std::string& materialPath) {
    return VolumeConfig{vdbPath, "density", glm::vec3(0.0F), glm::vec3(0.0F), 1.0F, materialPath};
}

VolumeSet loadOrDie(const std::vector<VolumeConfig>& configs, const std::string& root) {
    std::string error;
    std::optional<VolumeSet> set = VolumeSet::load(configs, root, error);
    if (!set) {
        std::fprintf(stderr, "volume_validate: %s\n", error.c_str());
        std::abort();
    }
    return *set;
}

// The config's own placement, transcribed: translate * rotationXyz * scale, the map from grid space to world.
glm::mat4 worldFromGrid(const VolumeConfig& config) {
    return glm::translate(glm::mat4(1.0F), config.position) * glm::mat4(pathtracer::scene::rotationXyz(config.rotation)) *
           glm::scale(glm::mat4(1.0F), glm::vec3(config.scale));
}

// One ray through a chromatic box and a staircase ramp, placed, rotated, scaled and with a non-unit direction: regular tracking's exact T.
PT_CHECK(transmittance_matches_closed_form, Fast, Exact) {
    const Scratch scratch(ctx);
    constexpr int kVoxels = 64;
    constexpr double kVoxelSize = 0.5;
    openvdb::FloatGrid::Ptr ramp = makeBox(kVoxels, kVoxelSize);
    ramp->setName("ramp");
    // Density i/63 at voxel column i, held over the voxel: the row's sum is 32 voxels of density 1.
    openvdb::FloatGrid::Accessor rampAccessor = ramp->getAccessor();
    for (auto it = openvdb::CoordBBox(openvdb::Coord(0), openvdb::Coord(kVoxels - 1)).begin(); it; ++it) {
        rampAccessor.setValue(*it, static_cast<float>((*it).x()) / static_cast<float>(kVoxels - 1));
    }
    const std::string vdb = scratch.writeGrids("box", {makeBox(kVoxels, kVoxelSize), ramp});
    const glm::vec3 absorption(0.02F, 0.04F, 0.07F);
    const glm::vec3 scattering(0.05F, 0.0F, 0.01F);
    const std::string material = scratch.writeMaterial("medium", absorption, scattering, 0.3F);
    // The same medium as twice the coefficients at density 0.5: density scales both, so the closed form is unchanged.
    const std::string halved = scratch.writeText(
        "halved.json", "{\"absorption\": [0.04, 0.08, 0.14], \"scattering\": [0.1, 0.0, 0.02], \"anisotropy\": 0.3, \"density\": 0.5}");
    struct Row {
        std::string grid;
        std::string material;
        double voxels;  // optical depth along x in voxels of density 1: the box's 64, the ramp's sum of i/63
    };
    const std::array<Row, 3> rows{{{"density", material, 64.0}, {"ramp", material, 32.0}, {"density", halved, 64.0}}};
    // Recursive summation of at most kVoxels + 2 span terms (Higham 2002 eq. 4.4), each span's length one more rounding.
    constexpr double kTolerance = 2.0 * (kVoxels + 2) * std::numeric_limits<float>::epsilon();
    ctx.plan(3 * kSpectrumSamples);
    for (const auto& [name, materialPath, voxels] : rows) {
        VolumeConfig config = volumeConfig(vdb, materialPath);
        config.grid = name;
        config.position = glm::vec3(1.0F, -2.0F, 0.5F);
        config.rotation = glm::vec3(30.0F, 40.0F, 50.0F);
        config.scale = 2.0F;
        const VolumeSet set = loadOrDie({config}, scratch.root());
        // A row at the box's y, z centre, from well outside to well past it, mapped to world with a length-3 direction.
        const glm::mat4 toWorld = worldFromGrid(config);
        const float centre = 0.5F * static_cast<float>(kVoxels - 1) * static_cast<float>(kVoxelSize);
        const glm::vec3 start(toWorld * glm::vec4(-8.0F, centre, centre, 1.0F));
        const glm::vec3 end(toWorld * glm::vec4((static_cast<float>(kVoxels) * static_cast<float>(kVoxelSize)) + 8.0F, centre, centre, 1.0F));
        const glm::vec3 dir = 3.0F * glm::normalize(end - start);
        const Ray ray{start, dir, 0.0F, std::numeric_limits<float>::infinity()};
        const double depth = voxels * kVoxelSize;
        // Every lane's closed form at its own upsampled coefficients: tracking is checked, not the fit that set them.
        const SampledWavelengths& lambda = tools::fixtures::pinnedWavelengths();
        const SampledSpectrum extinction = pathtracer::scene::unboundedSpectrum(Rgb(absorption), lambda) +
                                           pathtracer::scene::unboundedSpectrum(Rgb(scattering), lambda);
        const SampledSpectrum transmittance = set.transmittance(ray, 0.0F, std::numeric_limits<float>::infinity(), lambda);
        for (int c = 0; c < kSpectrumSamples; ++c) {
            const double expected = static_cast<double>(extinction[c]) * depth;
            const double measured = -std::log(static_cast<double>(transmittance[c]));
            PT_EXPECT(ctx, std::abs(measured - expected) <= kTolerance * expected,
                      name + " " + materialPath + " lane " + std::to_string(c) + ": depth " + std::to_string(measured) + " vs " +
                          std::to_string(expected));
        }
    }
}

// Regular tracking through a chromatic staircase: E[w 1{scatter in voxel i}] = (s/t) T(entry) (1 - exp(-t d_i)), E[w 1{escape}] = T.
PT_CHECK(regular_tracking_is_unbiased, Slow, Statistical) {
    const Scratch scratch(ctx);
    constexpr int kVoxels = 64;
    openvdb::FloatGrid::Ptr ramp = makeBox(kVoxels, 1.0);
    // Density (i + 1)/64 at voxel column i: every span a different rate, so a weight right only on average over the ray fails a bin.
    openvdb::FloatGrid::Accessor accessor = ramp->getAccessor();
    for (auto it = openvdb::CoordBBox(openvdb::Coord(0), openvdb::Coord(kVoxels - 1)).begin(); it; ++it) {
        accessor.setValue(*it, static_cast<float>((*it).x() + 1) / kVoxels);
    }
    const glm::vec3 absorption(0.02F, 0.10F, 0.04F);
    const glm::vec3 scattering(0.12F, 0.02F, 0.06F);
    const VolumeSet set =
        loadOrDie({volumeConfig(scratch.writeGrids("ramp", {ramp}), scratch.writeMaterial("medium", absorption, scattering, 0.0F))}, scratch.root());
    // From x = -4, outside, to x = 70, past the far face: voxel i spans t in [i + 3.5, i + 4.5).
    constexpr float kStart = -4.0F;
    constexpr float kLength = 74.0F;
    const Ray ray{glm::vec3(kStart, 31.0F, 31.0F), glm::vec3(1.0F, 0.0F, 0.0F), 0.0F, kLength};
    // A coloured history, which the lane odds follow and the weights undo.
    const SampledSpectrum throughput(glm::vec4(0.7F, 1.0F, 0.4F, 0.85F));
    const SampledWavelengths& lambda = tools::fixtures::pinnedWavelengths();
    const SampledSpectrum sigmaA = pathtracer::scene::unboundedSpectrum(Rgb(absorption), lambda);
    const SampledSpectrum sigmaS = pathtracer::scene::unboundedSpectrum(Rgb(scattering), lambda);
    constexpr int kBins = 8;  // eight voxel columns each
    constexpr int kTrials = 1 << 16;
    std::array<tools::stats::Welford, kSpectrumSamples> escaped;
    std::array<std::array<tools::stats::Welford, kSpectrumSamples>, kBins> scattered;
    bool inside = true;
    for (int i = 0; i < kTrials; ++i) {
        Sampler sampler(0, 0, i, kTrials, static_cast<std::uint32_t>(ctx.seed()));
        const pathtracer::scene::FreeFlight flight = set.sampleFreeFlight(ray, 0.0F, kLength, throughput, lambda, sampler);
        const bool scatter = flight.event == FreeFlightEvent::Scattered;
        const int voxel = scatter ? static_cast<int>(std::floor(kStart + flight.t + 0.5F)) : -1;
        inside = inside && (!scatter || (voxel >= 0 && voxel < kVoxels));
        for (int c = 0; c < kSpectrumSamples; ++c) {
            escaped[c].add(scatter ? 0.0F : flight.weight[c]);
            for (int b = 0; b < kBins; ++b) {
                scattered[static_cast<std::size_t>(b)][c].add(scatter && voxel / (kVoxels / kBins) == b ? flight.weight[c] : 0.0F);
            }
        }
    }
    ctx.plan((kBins + 1) * kSpectrumSamples + 1);
    const double t = tools::stats::studentTTwoSided(ctx.alpha(), static_cast<double>(kTrials - 1));
    for (int c = 0; c < kSpectrumSamples; ++c) {
        const double extinction = static_cast<double>(sigmaA[c] + sigmaS[c]);
        double depth = 0.0;
        std::array<double, kBins> bins{};
        for (int i = 0; i < kVoxels; ++i) {
            const double density = static_cast<double>(i + 1) / kVoxels;
            bins[static_cast<std::size_t>(i / (kVoxels / kBins))] +=
                (static_cast<double>(sigmaS[c]) / extinction) * std::exp(-depth) * -std::expm1(-extinction * density);
            depth += extinction * density;
        }
        const std::string lane = "lane " + std::to_string(c);
        PT_EXPECT(ctx, std::abs(escaped[c].mean() - std::exp(-depth)) <= t * escaped[c].standardError(),
                  lane + " escape " + std::to_string(escaped[c].mean()) + " vs " + std::to_string(std::exp(-depth)));
        for (int b = 0; b < kBins; ++b) {
            const tools::stats::Welford& bin = scattered[static_cast<std::size_t>(b)][c];
            PT_EXPECT(ctx, std::abs(bin.mean() - bins[static_cast<std::size_t>(b)]) <= t * bin.standardError(),
                      lane + " bin " + std::to_string(b) + " scatter " + std::to_string(bin.mean()) + " vs " +
                          std::to_string(bins[static_cast<std::size_t>(b)]));
        }
    }
    PT_EXPECT(ctx, inside, "a scattering fell outside the ramp's voxels");
}

// A bounded medium's chromatic free flight over [0, L): E[escape weight] = T(L) and E[collision weight] = (sigma_s/sigma_t)(1 - T(L)).
PT_CHECK(bounded_medium_free_flight_is_unbiased, Slow, Statistical) {
    struct Case {
        const char* name;
        pathtracer::scene::HomogeneousMedium medium;
    };
    // The second leaves lane 2 clear, so its odds are 0 and its escape weight must still read exactly T = 1.
    const std::array<Case, 2> cases{{
        {"chromatic", {SampledSpectrum(glm::vec4(0.01F, 0.05F, 0.02F, 0.03F)), SampledSpectrum(glm::vec4(0.06F, 0.01F, 0.03F, 0.02F)), 0.0F}},
        {"clear lane", {SampledSpectrum(glm::vec4(0.02F, 0.0F, 0.0F, 0.01F)), SampledSpectrum(glm::vec4(0.05F, 0.08F, 0.0F, 0.04F)), 0.0F}},
    }};
    constexpr float kLength = 40.0F;
    const SampledSpectrum throughput(glm::vec4(0.7F, 1.0F, 0.4F, 0.85F));  // a coloured history, which the odds follow and the weights undo
    constexpr int kTrials = 1 << 15;
    ctx.plan(static_cast<int>(cases.size()) * 2 * kSpectrumSamples);
    const double t = tools::stats::studentTTwoSided(ctx.alpha(), static_cast<double>(kTrials - 1));
    for (const Case& testCase : cases) {
        const pathtracer::scene::HomogeneousMedium& medium = testCase.medium;
        const SampledSpectrum odds = pathtracer::scene::channelOdds(medium, throughput);
        std::array<tools::stats::Welford, kSpectrumSamples> escaped;
        std::array<tools::stats::Welford, kSpectrumSamples> scattered;
        const auto seed = static_cast<std::uint32_t>(ctx.subSeed(testCase.name));
        for (int i = 0; i < kTrials; ++i) {
            Sampler sampler(0, 0, i, kTrials, seed);
            const float d = pathtracer::scene::sampleCollision(medium, odds, sampler.next2D());
            const SampledSpectrum escape =
                d < kLength ? SampledSpectrum(0.0F) : pathtracer::scene::passWeight(odds, pathtracer::scene::transmittance(medium, kLength));
            const SampledSpectrum scatter = d < kLength ? pathtracer::scene::collisionWeight(odds, pathtracer::scene::transmittance(medium, d),
                                                                                             medium.scattering, medium.absorption + medium.scattering)
                                                        : SampledSpectrum(0.0F);
            for (int c = 0; c < kSpectrumSamples; ++c) {
                escaped[c].add(escape[c]);
                scattered[c].add(scatter[c]);
            }
        }
        for (int c = 0; c < kSpectrumSamples; ++c) {
            const double extinction = static_cast<double>(medium.absorption[c] + medium.scattering[c]);
            const double transmittance = std::exp(-extinction * kLength);
            const double scatter = extinction > 0.0 ? (static_cast<double>(medium.scattering[c]) / extinction) * (1.0 - transmittance) : 0.0;
            const std::string where = std::string(testCase.name) + " lane " + std::to_string(c) + ": ";
            PT_EXPECT(ctx, std::abs(escaped[c].mean() - transmittance) <= t * escaped[c].standardError(),
                      where + "escape " + std::to_string(escaped[c].mean()) + " vs " + std::to_string(transmittance));
            PT_EXPECT(ctx, std::abs(scattered[c].mean() - scatter) <= t * scattered[c].standardError(),
                      where + "scatter " + std::to_string(scattered[c].mean()) + " vs " + std::to_string(scatter));
        }
    }
}

// Transmittance's limits where mu_t d is undefined, and OpenPBR's clear and scattering interiors from their inputs.
PT_CHECK(bounded_medium_limits, Fast, Exact) {
    using pathtracer::scene::HomogeneousMedium;
    constexpr float kInf = std::numeric_limits<float>::infinity();
    const HomogeneousMedium opaque{SampledSpectrum(glm::vec4(kInf, 0.0F, 0.5F, 0.5F)), SampledSpectrum(0.0F), 0.0F};
    pathtracer::scene::OpenPbrInputs<pathtracer::scene::Constant> glass;
    glass.transmissionWeight = 1.0F;
    glass.transmissionColor = Rgb(0.0F, 0.5F, 1.0F);
    glass.transmissionDepth = 0.5F;
    pathtracer::scene::OpenPbrInputs<pathtracer::scene::Constant> fog = glass;
    fog.transmissionScatter = Rgb(0.2F);
    fog.transmissionScatterAnisotropy = 1.0F;
    pathtracer::scene::OpenPbrInputs<pathtracer::scene::Constant> wax;
    wax.subsurfaceWeight = 1.0F;
    wax.subsurfaceColor = pathtracer::scene::Rgb(0.8F);
    pathtracer::scene::OpenPbrInputs<pathtracer::scene::Constant> limit = wax;
    limit.subsurfaceRadiusScale = Rgb(0.0F);
    const SampledWavelengths& lambda = tools::fixtures::pinnedWavelengths();
    const HomogeneousMedium waxMedium = pathtracer::scene::interiorMedium(pathtracer::scene::toSpectral(wax, lambda));
    const SampledSpectrum scale = pathtracer::scene::reflectanceSpectrum(wax.subsurfaceRadiusScale, lambda);
    ctx.plan(7);
    PT_EXPECT(ctx, pathtracer::scene::transmittance(opaque, 0.0F) == SampledSpectrum(1.0F), "T(0) must be 1 at infinite extinction");
    PT_EXPECT(ctx, pathtracer::scene::transmittance(opaque, kInf) == SampledSpectrum(glm::vec4(0.0F, 1.0F, 0.0F, 0.0F)),
              "T(inf) must be 0 or, clear, 1");
    PT_EXPECT(ctx, pathtracer::scene::transmittance(opaque, 2.0F) == SampledSpectrum(glm::vec4(0.0F, 1.0F, std::exp(-1.0F), std::exp(-1.0F))),
              "T(2) off the closed form");
    PT_EXPECT(ctx, !pathtracer::scene::scatters(pathtracer::scene::interiorMedium(pathtracer::scene::toSpectral(glass, lambda))),
              "an absorbing interior scattered");
    PT_EXPECT(ctx, !pathtracer::scene::scatters(pathtracer::scene::interiorMedium(pathtracer::scene::toSpectral(fog, lambda))),
              "a g = 1 interior's forward delta scattered");
    // The radius scale is a spectrum: each lane's 1/MFP over its own scale, so scattering times scale is one constant across lanes.
    bool inverse = true;
    for (int c = 1; c < kSpectrumSamples; ++c) {
        inverse = inverse && std::abs((waxMedium.scattering[c] * scale[c]) - (waxMedium.scattering[0] * scale[0])) <=
                                 4.0F * std::numeric_limits<float>::epsilon() * waxMedium.scattering[0] * scale[0];
    }
    PT_EXPECT(ctx, inverse, "a lane's coefficients are not 1/MFP of its own radius scale");
    // A zero radius scale is the zero-MFP limit in every lane: OpenPBR's glossy-diffuse lobe, no medium.
    PT_EXPECT(ctx, !pathtracer::scene::scatters(pathtracer::scene::interiorMedium(pathtracer::scene::toSpectral(limit, lambda))),
              "a zero-MFP subsurface entered a medium");
}

// A grey scattering-only medium's free-flight distances binned against 1 - exp(-sigma t): the exponential law itself, not its mean.
PT_CHECK(free_flight_distance_distribution, Slow, Statistical) {
    const Scratch scratch(ctx);
    const std::string vdb = scratch.writeGrids("box", {makeBox(64, 1.0)});
    constexpr float kSigma = 0.1F;
    const VolumeSet set =
        loadOrDie({volumeConfig(vdb, scratch.writeMaterial("medium", glm::vec3(0.0F), glm::vec3(kSigma), 0.0F))}, scratch.root());
    constexpr float kLength = 30.0F;
    const Ray ray{glm::vec3(31.0F, 31.0F, 15.0F), glm::vec3(0.0F, 0.0F, 1.0F), 0.0F, kLength};
    constexpr int kBins = 16;  // equal-width in t, plus one bin for the escapes
    constexpr int kTrials = 1 << 15;
    std::array<int, kBins + 1> counts{};
    bool unitWeights = true;
    for (int i = 0; i < kTrials; ++i) {
        Sampler sampler(0, 0, i, kTrials, static_cast<std::uint32_t>(ctx.seed()));
        const pathtracer::scene::FreeFlight flight =
            set.sampleFreeFlight(ray, 0.0F, kLength, SampledSpectrum(1.0F), tools::fixtures::pinnedWavelengths(), sampler);
        // A grey albedo-1 weight is T sigma / sum_c p_c T sigma: 1 up to the 4-term sum's 3u and the division's u (Higham 2002 eq. 4.4).
        unitWeights = unitWeights && maxChannel(abs(flight.weight - 1.0F)) <= 2.0F * std::numeric_limits<float>::epsilon();
        const int bin = flight.event == FreeFlightEvent::Scattered
                            ? std::min(static_cast<int>(flight.t / kLength * static_cast<float>(kBins)), kBins - 1)
                            : kBins;
        ++counts[static_cast<std::size_t>(bin)];
    }
    double chi2 = 0.0;
    for (int b = 0; b <= kBins; ++b) {
        const double lo = static_cast<double>(b) * kLength / kBins;
        const double hi = static_cast<double>(b + 1) * kLength / kBins;
        const double p = b < kBins ? std::exp(-kSigma * lo) - std::exp(-kSigma * hi) : std::exp(-static_cast<double>(kSigma) * kLength);
        const double expected = p * kTrials;
        chi2 += (counts[static_cast<std::size_t>(b)] - expected) * (counts[static_cast<std::size_t>(b)] - expected) / expected;
    }
    ctx.plan(2);
    PT_EXPECT(ctx, tools::stats::chiSquareUpperTail(chi2, kBins) > ctx.alpha(), "chi2 " + std::to_string(chi2));
    PT_EXPECT(ctx, unitWeights, "a grey scattering medium's weight left 1");
}

// A chromatic medium's flight distances binned against the lane mixture sum_c p_c sigma_c exp(-sigma_c t): the pdf regular tracking has.
PT_CHECK(free_flight_matches_lane_mixture, Slow, Statistical) {
    const Scratch scratch(ctx);
    const glm::vec3 absorption(0.01F, 0.05F, 0.02F);
    const glm::vec3 scattering(0.06F, 0.01F, 0.03F);
    const VolumeSet set =
        loadOrDie({volumeConfig(scratch.writeGrids("box", {makeBox(64, 1.0)}), scratch.writeMaterial("medium", absorption, scattering, 0.0F))},
                  scratch.root());
    constexpr float kLength = 40.0F;
    const Ray ray{glm::vec3(10.0F, 31.0F, 31.0F), glm::vec3(1.0F, 0.0F, 0.0F), 0.0F, kLength};
    const SampledSpectrum throughput(glm::vec4(0.7F, 1.0F, 0.4F, 0.85F));
    const SampledWavelengths& lambda = tools::fixtures::pinnedWavelengths();
    const pathtracer::scene::HomogeneousMedium unit{pathtracer::scene::unboundedSpectrum(Rgb(absorption), lambda),
                                                    pathtracer::scene::unboundedSpectrum(Rgb(scattering), lambda), 0.0F};
    const SampledSpectrum odds = pathtracer::scene::channelOdds(unit, throughput);
    constexpr int kBins = 16;  // equal-width in t, plus one bin for the escapes
    constexpr int kTrials = 1 << 15;
    std::array<int, kBins + 1> counts{};
    for (int i = 0; i < kTrials; ++i) {
        Sampler sampler(0, 0, i, kTrials, static_cast<std::uint32_t>(ctx.seed()));
        const pathtracer::scene::FreeFlight flight = set.sampleFreeFlight(ray, 0.0F, kLength, throughput, lambda, sampler);
        const int bin = flight.event == FreeFlightEvent::Scattered
                            ? std::min(static_cast<int>(flight.t / kLength * static_cast<float>(kBins)), kBins - 1)
                            : kBins;
        ++counts[static_cast<std::size_t>(bin)];
    }
    // Each lane's exponential survival to t, mixed by the odds the tracker drew its lane with.
    const auto survival = [&](double t) {
        double mixed = 0.0;
        for (int c = 0; c < kSpectrumSamples; ++c) {
            mixed += static_cast<double>(odds[c]) * std::exp(-static_cast<double>(unit.absorption[c] + unit.scattering[c]) * t);
        }
        return mixed;
    };
    double chi2 = 0.0;
    for (int b = 0; b <= kBins; ++b) {
        const double lo = static_cast<double>(b) * kLength / kBins;
        const double hi = static_cast<double>(b + 1) * kLength / kBins;
        const double expected = (b < kBins ? survival(lo) - survival(hi) : survival(kLength)) * kTrials;
        chi2 += (counts[static_cast<std::size_t>(b)] - expected) * (counts[static_cast<std::size_t>(b)] - expected) / expected;
    }
    ctx.plan(1);
    PT_EXPECT(ctx, tools::stats::chiSquareUpperTail(chi2, kBins) > ctx.alpha(), "chi2 " + std::to_string(chi2));
}

// Two overlapping chromatic boxes sum their coefficients: T in closed form, each volume's scattering E[w] its integral of T sigma_s.
PT_CHECK(overlapping_volumes_sum_coefficients, Slow, Statistical) {
    const Scratch scratch(ctx);
    const std::string vdb = scratch.writeGrids("box", {makeBox(64, 1.0)});
    struct Medium {
        glm::vec3 absorption;
        glm::vec3 scattering;
        float g;  // distinct per volume, so a scattering names the volume chosen
    };
    const std::array<Medium, 2> media{{{glm::vec3(0.01F, 0.03F, 0.02F), glm::vec3(0.05F, 0.02F, 0.04F), 0.3F},
                                       {glm::vec3(0.02F, 0.01F, 0.0F), glm::vec3(0.01F, 0.06F, 0.03F), -0.5F}}};
    VolumeConfig first = volumeConfig(vdb, scratch.writeMaterial("first", media[0].absorption, media[0].scattering, media[0].g));
    VolumeConfig second = volumeConfig(vdb, scratch.writeMaterial("second", media[1].absorption, media[1].scattering, media[1].g));
    second.position = glm::vec3(32.0F, 0.0F, 0.0F);
    const VolumeSet set = loadOrDie({first, second}, scratch.root());
    // Along x from 10 to 90: the first box alone to 31.5, both to 63.5, the second alone to 90.
    constexpr float kLength = 80.0F;
    const Ray ray{glm::vec3(10.0F, 31.0F, 31.0F), glm::vec3(1.0F, 0.0F, 0.0F), 0.0F, kLength};
    const std::array<std::array<double, 2>, 3> coverage{{{21.5, 0.0}, {32.0, 32.0}, {0.0, 26.5}}};  // each span's length in each box
    const SampledSpectrum throughput(glm::vec4(0.7F, 1.0F, 0.4F, 0.85F));
    const SampledWavelengths& lambda = tools::fixtures::pinnedWavelengths();
    std::array<SampledSpectrum, 2> sigmaS{};
    std::array<SampledSpectrum, 2> sigmaT{};
    for (std::size_t v = 0; v < 2; ++v) {
        sigmaS[v] = pathtracer::scene::unboundedSpectrum(Rgb(media[v].scattering), lambda);
        sigmaT[v] = pathtracer::scene::unboundedSpectrum(Rgb(media[v].absorption), lambda) + sigmaS[v];
    }
    constexpr int kTrials = 1 << 16;
    std::array<tools::stats::Welford, kSpectrumSamples> escaped;
    std::array<std::array<tools::stats::Welford, kSpectrumSamples>, 2> scattered;
    for (int i = 0; i < kTrials; ++i) {
        Sampler sampler(0, 0, i, kTrials, static_cast<std::uint32_t>(ctx.seed()));
        const pathtracer::scene::FreeFlight flight = set.sampleFreeFlight(ray, 0.0F, kLength, throughput, lambda, sampler);
        for (int c = 0; c < kSpectrumSamples; ++c) {
            escaped[c].add(flight.event == FreeFlightEvent::Escaped ? flight.weight[c] : 0.0F);
            for (std::size_t v = 0; v < 2; ++v) {
                scattered[v][c].add(flight.event == FreeFlightEvent::Scattered && flight.g == media[v].g ? flight.weight[c] : 0.0F);
            }
        }
    }
    // Recursive summation of at most kLength + 2 span terms per volume (Higham 2002 eq. 4.4), each span's length one more rounding.
    constexpr double kTolerance = 2.0 * 2.0 * (static_cast<double>(kLength) + 2.0) * std::numeric_limits<float>::epsilon();
    const SampledSpectrum transmittance = set.transmittance(ray, 0.0F, kLength, lambda);
    ctx.plan(4 * kSpectrumSamples);
    const double t = tools::stats::studentTTwoSided(ctx.alpha(), static_cast<double>(kTrials - 1));
    for (int c = 0; c < kSpectrumSamples; ++c) {
        // Span by span: sum_v sigma_s,v T(a) (1 - exp(-mu L)) / mu with mu the span's summed extinction, T(a) its entry transmittance.
        double depth = 0.0;
        std::array<double, 2> scatter{};
        for (const auto& lengths : coverage) {
            const double mu = (lengths[0] > 0.0 ? sigmaT[0][c] : 0.0) + (lengths[1] > 0.0 ? sigmaT[1][c] : 0.0);
            const double length = std::max(lengths[0], lengths[1]);
            for (std::size_t v = 0; v < 2; ++v) {
                if (lengths[v] > 0.0) {
                    scatter[v] += static_cast<double>(sigmaS[v][c]) * std::exp(-depth) * -std::expm1(-mu * length) / mu;
                }
            }
            depth += mu * length;
        }
        const std::string where = "lane " + std::to_string(c) + ": ";
        PT_EXPECT(ctx, std::abs(-std::log(static_cast<double>(transmittance[c])) - depth) <= kTolerance * depth,
                  where + "depth " + std::to_string(-std::log(static_cast<double>(transmittance[c]))) + " vs " + std::to_string(depth));
        PT_EXPECT(ctx, std::abs(escaped[c].mean() - std::exp(-depth)) <= t * escaped[c].standardError(),
                  where + "escape " + std::to_string(escaped[c].mean()) + " vs " + std::to_string(std::exp(-depth)));
        for (std::size_t v = 0; v < 2; ++v) {
            PT_EXPECT(ctx, std::abs(scattered[v][c].mean() - scatter[v]) <= t * scattered[v][c].standardError(),
                      where + "volume " + std::to_string(v) + " scatter " + std::to_string(scattered[v][c].mean()) + " vs " +
                          std::to_string(scatter[v]));
        }
    }
}

// Inactive density is density: a leaf of only inactive, varying voxels walks voxel by voxel, and an inactive tile as one span.
PT_CHECK(inactive_density_is_walked, Fast, Exact) {
    const Scratch scratch(ctx);
    openvdb::FloatGrid::Ptr grid = makeGrid(1.0);
    openvdb::FloatGrid::Accessor accessor = grid->getAccessor();
    constexpr int kRow = 16;
    for (int x = 0; x < kRow; ++x) {
        accessor.setValueOff(openvdb::Coord(x, 0, 0), static_cast<float>(x + 1) / kRow);
    }
    grid->tree().fill(openvdb::CoordBBox(openvdb::Coord(32, 0, 0), openvdb::Coord(39, 7, 7)), 0.5F, /*active=*/false);
    const glm::vec3 absorption(0.1F, 0.2F, 0.05F);
    const VolumeSet set = loadOrDie(
        {volumeConfig(scratch.writeGrids("inactive", {grid}), scratch.writeMaterial("ink", absorption, glm::vec3(0.0F), 0.0F))}, scratch.root());
    // Along the voxels' row from x = -4 to 44: sum_x (x + 1)/16 = 8.5, then the tile's 8 voxels at 0.5.
    constexpr float kLength = 48.0F;
    const Ray ray{glm::vec3(-4.0F, 0.0F, 0.0F), glm::vec3(1.0F, 0.0F, 0.0F), 0.0F, kLength};
    constexpr double kVoxels = 8.5 + 4.0;
    // Recursive summation of at most kLength + 2 span terms (Higham 2002 eq. 4.4), each span's length one more rounding.
    constexpr double kTolerance = 2.0 * (static_cast<double>(kLength) + 2.0) * std::numeric_limits<float>::epsilon();
    const SampledWavelengths& lambda = tools::fixtures::pinnedWavelengths();
    const SampledSpectrum sigma = pathtracer::scene::unboundedSpectrum(Rgb(absorption), lambda);
    const SampledSpectrum transmittance = set.transmittance(ray, 0.0F, kLength, lambda);
    ctx.plan(kSpectrumSamples);
    for (int c = 0; c < kSpectrumSamples; ++c) {
        const double expected = static_cast<double>(sigma[c]) * kVoxels;
        const double measured = -std::log(static_cast<double>(transmittance[c]));
        PT_EXPECT(ctx, std::abs(measured - expected) <= kTolerance * expected,
                  "lane " + std::to_string(c) + ": depth " + std::to_string(measured) + " vs " + std::to_string(expected));
    }
}

// The pdf integrates to 1, E[cos] = g pins the sign convention, and drawn cosines bin to the pdf's own mass, for g across its range.
PT_CHECK(henyey_greenstein_sampling, Slow, Statistical) {
    constexpr int kBins = 32;
    constexpr int kTrials = 1 << 16;
    const std::array<float, 5> gs{-0.8F, -0.3F, 0.0F, 0.5F, 0.877F};
    ctx.plan(static_cast<int>(gs.size()) * 3);
    for (const float g : gs) {
        // Simpson over cos in [-1, 1] at 2 * 4096 panels: the pdf is smooth for |g| < 1, so the rule's error is far below the 1e-4 asked.
        constexpr int kPanels = 8192;
        double mass = 0.0;
        for (int i = 0; i <= kPanels; ++i) {
            const double weight = (i == 0 || i == kPanels) ? 1.0 : ((i % 2) != 0 ? 4.0 : 2.0);
            mass += weight * pathtracer::scene::henyeyGreenstein(-1.0F + (2.0F * static_cast<float>(i) / kPanels), g);
        }
        mass *= 2.0 * kPi * (2.0 / kPanels) / 3.0;
        const glm::vec3 dir = glm::normalize(glm::vec3(0.3F, -0.5F, 0.8F));
        std::array<int, kBins> counts{};
        tools::stats::Welford meanCos;
        const auto seed = static_cast<std::uint32_t>(ctx.subSeed(std::to_string(g)));
        for (int i = 0; i < kTrials; ++i) {
            Sampler sampler(0, 0, i, kTrials, seed);
            const glm::vec3 wi = pathtracer::scene::sampleHenyeyGreenstein(dir, g, sampler.next2D());
            const float cosTheta = glm::dot(dir, wi);
            meanCos.add(cosTheta);
            ++counts[static_cast<std::size_t>(std::clamp(static_cast<int>((cosTheta + 1.0F) * 0.5F * kBins), 0, kBins - 1))];
        }
        // Each bin's mass is the closed-form CDF difference: P(cos < x) = (1 - g^2)/(2g) (1/sqrt(1 + g^2 - 2gx) - 1/(1 + g)), or (x+1)/2.
        const auto cdf = [g](double x) {
            if (g == 0.0F) {
                return 0.5 * (x + 1.0);
            }
            const double gd = g;
            return ((1.0 - (gd * gd)) / (2.0 * gd)) * ((1.0 / std::sqrt(1.0 + (gd * gd) - (2.0 * gd * x))) - (1.0 / (1.0 + gd)));
        };
        double chi2 = 0.0;
        int dof = -1;
        for (int b = 0; b < kBins; ++b) {
            const double expected = kTrials * (cdf(-1.0 + (2.0 * (b + 1) / kBins)) - cdf(-1.0 + (2.0 * b / kBins)));
            if (expected >= 5.0) {
                chi2 += (counts[static_cast<std::size_t>(b)] - expected) * (counts[static_cast<std::size_t>(b)] - expected) / expected;
                ++dof;
            }
        }
        const double t = tools::stats::studentTTwoSided(ctx.alpha(), static_cast<double>(kTrials - 1));
        const std::string label = "g " + std::to_string(g);
        PT_EXPECT(ctx, std::abs(mass - 1.0) < 1e-4, label + ": pdf mass " + std::to_string(mass));
        PT_EXPECT(ctx, std::abs(meanCos.mean() - g) <= t * meanCos.standardError(), label + ": E[cos] " + std::to_string(meanCos.mean()));
        PT_EXPECT(ctx, tools::stats::chiSquareUpperTail(chi2, dof) > ctx.alpha(), label + ": chi2 " + std::to_string(chi2));
    }
}

// A ray between two blobs, inside their joint support, crosses only empty tiles: T and the flight weight are exactly 1, nothing drawn.
PT_CHECK(empty_space_draws_nothing, Fast, Exact) {
    const Scratch scratch(ctx);
    openvdb::FloatGrid::Ptr grid = makeGrid(1.0);
    grid->tree().fill(openvdb::CoordBBox(openvdb::Coord(0), openvdb::Coord(15)), 1.0F, true);
    grid->tree().fill(openvdb::CoordBBox(openvdb::Coord(0, 0, 200), openvdb::Coord(15, 15, 215)), 1.0F, true);
    const VolumeSet set =
        loadOrDie({volumeConfig(scratch.writeGrids("blobs", {grid}), scratch.writeMaterial("medium", glm::vec3(1.0F), glm::vec3(1.0F), 0.0F))},
                  scratch.root());
    // From well past the first blob's far face to well short of the second's near face.
    const Ray ray{glm::vec3(8.0F, 8.0F, 40.0F), glm::vec3(0.0F, 0.0F, 1.0F), 0.0F, 140.0F};
    Sampler used(0, 0, 0, 1, 7U);
    const SampledWavelengths& lambda = tools::fixtures::pinnedWavelengths();
    const SampledSpectrum transmittance = set.transmittance(ray, 0.0F, 140.0F, lambda);
    const pathtracer::scene::FreeFlight flight = set.sampleFreeFlight(ray, 0.0F, 140.0F, SampledSpectrum(1.0F), lambda, used);
    Sampler fresh(0, 0, 0, 1, 7U);
    ctx.plan(3);
    PT_EXPECT(ctx, transmittance == SampledSpectrum(1.0F), "transmittance through empty cells left 1");
    PT_EXPECT(ctx, flight.event == FreeFlightEvent::Escaped && flight.weight == SampledSpectrum(1.0F), "the flight did not escape at weight 1");
    PT_EXPECT(ctx, used.next2D() == fresh.next2D(), "empty space consumed sampler dimensions");
}

// Every authoring fault is refused at load with a reason, never rendered: each row names the fault it plants.
PT_CHECK(volume_load_rejects_invalid_inputs, Fast, Exact) {
    const Scratch scratch(ctx);
    const std::string material = scratch.writeMaterial("medium", glm::vec3(0.1F), glm::vec3(0.1F), 0.0F);
    const auto fog = [] { return makeBox(8, 1.0); };
    openvdb::Vec3SGrid::Ptr vector = openvdb::Vec3SGrid::create();
    vector->setName("density");
    openvdb::FloatGrid::Ptr levelSet = fog();
    levelSet->setGridClass(openvdb::GRID_LEVEL_SET);
    openvdb::FloatGrid::Ptr negative = fog();
    negative->getAccessor().setValueOff(openvdb::Coord(20), -1.0F);
    openvdb::FloatGrid::Ptr notANumber = fog();
    notANumber->getAccessor().setValue(openvdb::Coord(3), std::numeric_limits<float>::quiet_NaN());
    openvdb::FloatGrid::Ptr background = openvdb::FloatGrid::create(0.5F);
    background->setName("density");
    background->tree().fill(openvdb::CoordBBox(openvdb::Coord(0), openvdb::Coord(7)), 1.0F, true);
    openvdb::FloatGrid::Ptr frustum = fog();
    frustum->setTransform(openvdb::math::Transform::createFrustumTransform(
        openvdb::BBoxd(openvdb::Vec3d(0.0), openvdb::Vec3d(7.0)), 0.5, 1.0, 1.0));
    openvdb::FloatGrid::Ptr empty = makeGrid(1.0);

    struct Row {
        std::string fault;
        VolumeConfig config;
    };
    const auto row = [&](const std::string& fault, const std::string& vdb, const std::string& materialPath) {
        return Row{fault, volumeConfig(vdb, materialPath)};
    };
    const std::string good = scratch.writeGrids("good", {fog()});
    Row missingGrid = row("missing grid", good, material);
    missingGrid.config.grid = "smoke";
    const std::vector<Row> rows{
        row("missing file", "absent.vdb", material),
        missingGrid,
        row("vector grid", scratch.writeGrids("vector", {vector}), material),
        row("level set", scratch.writeGrids("levelset", {levelSet}), material),
        row("negative inactive value", scratch.writeGrids("negative", {negative}), material),
        row("NaN value", scratch.writeGrids("nan", {notANumber}), material),
        row("non-zero background", scratch.writeGrids("background", {background}), material),
        row("frustum transform", scratch.writeGrids("frustum", {frustum}), material),
        row("no density", scratch.writeGrids("empty", {empty}), material),
        row("missing material", good, "absent.json"),
        row("anisotropy 1", good, scratch.writeMaterial("forward", glm::vec3(0.1F), glm::vec3(0.1F), 1.0F)),
        row("negative scattering", good, scratch.writeMaterial("negative", glm::vec3(0.1F), glm::vec3(-0.1F, 0.1F, 0.1F), 0.0F)),
        row("negative density", good, scratch.writeText("thin.json", R"({"absorption": [0, 0, 0], "scattering": [1, 1, 1], "anisotropy": 0, "density": -1})")),
        row("unknown key", good, scratch.writeText("typo.json", R"({"absorption": [0, 0, 0], "scatering": [1, 1, 1], "anisotropy": 0})")),
    };
    ctx.plan(static_cast<int>(rows.size()) + 1);
    for (const Row& r : rows) {
        std::string error;
        PT_EXPECT(ctx, !VolumeSet::load({r.config}, scratch.root(), error).has_value() && !error.empty(), r.fault + " loaded");
    }
    std::string error;
    PT_EXPECT(ctx, VolumeSet::load({volumeConfig(good, material)}, scratch.root(), error).has_value(), "the valid control failed: " + error);
}

// --- The integrator through media: renderPathTraced over volumes and, where a check needs one, a quad ----------------------------

using tools::fixtures::sharedPool;

struct Surfaces {
    std::vector<Triangle> world;
    pathtracer::scene::SceneTriangles shading;
    std::vector<MeshInstance> instances;
};

// A 2 * extent square at height z facing +Z, wound so geometricNormalOf gives +Z, as one instance of `material`.
void addFloor(Surfaces& surfaces, float z, float extent, const pathtracer::scene::Material& material) {
    const auto vertex = [&](float x, float y) {
        return ShadingVertex{glm::vec3(x, y, z), glm::vec3(0.0F, 0.0F, 1.0F), glm::vec2(0.5F), glm::vec4(1.0F, 0.0F, 0.0F, 1.0F)};
    };
    const ShadingVertex v0 = vertex(-extent, -extent);
    const ShadingVertex v1 = vertex(extent, -extent);
    const ShadingVertex v2 = vertex(extent, extent);
    const ShadingVertex v3 = vertex(-extent, extent);
    const int instance = static_cast<int>(surfaces.instances.size());
    surfaces.world.push_back(Triangle{v0.position, v1.position, v2.position});
    surfaces.world.push_back(Triangle{v0.position, v2.position, v3.position});
    surfaces.shading.world.push_back(ShadingTriangle{v0, v1, v2, instance});
    surfaces.shading.world.push_back(ShadingTriangle{v0, v2, v3, instance});
    surfaces.instances.push_back(MeshInstance{material, glm::mat4(1.0F), ""});
}

constexpr int kImage = 8;

// Looking down -Z from `position` through a 2000 mm lens on a 36 mm gate: every ray within 0.6 degrees of the axis.
Camera downCamera(const glm::vec3& position) {
    return Camera(position, glm::vec3(0.0F), Camera::FilmBack{36.0F, 24.0F}, 2000.0F, 0.01F, 1.0e4F, 2.8F, 1.0F / 125.0F, 100.0F);
}

pathtracer::scene::PathTraceSettings settingsOf(int maxBounces, int samples) {
    pathtracer::scene::PathTraceSettings settings{};
    settings.samplesPerPass = samples;
    settings.maxBounces = maxBounces;
    settings.russianRouletteStartBounce = 3;
    settings.denoiseFeatures = true;
    return settings;
}

// One pass lit by the uniform unit environment and what glows, if drawn by NEE too, reading and then training guide where settings guide.
PathTraceResult render(const Surfaces& surfaces, const VolumeSet& volumes, const Camera& camera, const pathtracer::scene::PathTraceSettings& settings,
                       bool showSky, const tools::check::Context& ctx, std::uint32_t seed, pathtracer::scene::PathGuide& guide,
                       bool drawn = true) {
    const std::optional<EmbreeAccel> accel = EmbreeAccel::build(surfaces.world);
    if (!accel) {
        std::fprintf(stderr, "volume_validate: Embree build failed\n");
        std::abort();
    }
    const pathtracer::scene::EnvironmentMap env = tools::fixtures::makeUniformEnvironment();
    const std::vector<pathtracer::scene::AreaLight> noLights;
    const std::vector<int> instanceLightIndex(surfaces.instances.size(), -1);
    const tools::fixtures::SceneLights lights(&env, noLights, surfaces.shading, surfaces.instances, instanceLightIndex, drawn);
    const std::atomic<std::uint64_t> generation{1};
    pathtracer::debug::PassStats stats;
    PathTraceResult result = pathtracer::scene::makePathTraceResult(kImage, kImage, settings.replicates);
    pathtracer::scene::renderPathTraced(camera, *accel, surfaces.shading, surfaces.instances, instanceLightIndex, lights.set, volumes, guide,
                                        kImage, kImage, pathtracer::scene::allTexels(kImage, kImage), showSky, settings, seed, 0,
                                        settings.samplesPerPass, generation, 1U, sharedPool(ctx.threads()), stats, result);
    return result;
}

// One pass with a guide of its own, so nothing it learns outlives it.
PathTraceResult render(const Surfaces& surfaces, const VolumeSet& volumes, const Camera& camera, const pathtracer::scene::PathTraceSettings& settings,
                       bool showSky, const tools::check::Context& ctx, std::uint32_t seed = 7U) {
    pathtracer::scene::PathGuide guide;
    return render(surfaces, volumes, camera, settings, showSky, ctx, seed, guide);
}

// Per-channel Welford over the image's pixels: each pixel mean estimates the same value, so their spread is the band's error.
std::array<tools::stats::Welford, 3> pixelMeans(const pathtracer::gfx::HdrImage& image) {
    std::array<tools::stats::Welford, 3> means;
    for (std::size_t i = 0; i < image.texels.size(); ++i) {
        means[i % 3].add(image.texels[i]);
    }
    return means;
}

// Density 1 over voxels x, y in [0, 512) and z in [0, 8): box-reconstructed, 1 over z in [-1/2, 15/2), optical depth 8 along z.
openvdb::FloatGrid::Ptr makeSlab() {
    openvdb::FloatGrid::Ptr grid = makeGrid(1.0);
    grid->tree().fill(openvdb::CoordBBox(openvdb::Coord(0), openvdb::Coord(511, 511, 7)), 1.0F, true);
    return grid;
}

// The slab's optical depth below z at density 1, and its density at z: the box profile's integral and value, closed at both faces.
double slabDepthBelow(double z) { return std::clamp(z + 0.5, 0.0, 8.0); }

double slabDensity(double z) { return z >= -0.5 && z <= 7.5 ? 1.0 : 0.0; }

// White furnace: albedo 1 in every channel, chromatic extinction, a uniform unit sky and an absent plane inside: every pixel reads 1.
PT_CHECK(white_furnace_with_chromatic_extinction, Slow, Statistical) {
    const Scratch scratch(ctx);
    const VolumeSet set = loadOrDie(
        {volumeConfig(scratch.writeGrids("box", {makeBox(32, 1.0)}), scratch.writeMaterial("white", glm::vec3(0.0F), glm::vec3(0.2F, 0.1F, 0.05F), 0.5F))},
        scratch.root());
    // Opacity 0 everywhere: each crossing restarts the flight at the plane, which memorylessness makes exact.
    Surfaces surfaces;
    pathtracer::scene::Material absent = tools::fixtures::makeMaterial(1.0F);
    absent.geometryOpacity = 0.0F;
    addFloor(surfaces, 10.0F, 15.5F, absent);
    // Deep enough that a path still scattering at the cap carries far below the band: the box's optical depth is at most 6.4.
    const PathTraceResult result = render(surfaces, set, downCamera(glm::vec3(15.5F, 15.5F, 15.5F)), settingsOf(512, 256), true, ctx);
    const std::array<tools::stats::Welford, 3> means = pixelMeans(result.beauty);
    ctx.plan(3);
    const double t = tools::stats::studentTTwoSided(ctx.alpha(), kImage * kImage - 1);
    for (int c = 0; c < 3; ++c) {
        PT_EXPECT(ctx, std::abs(means[c].mean() - 1.0) <= t * means[c].standardError(),
                  "channel " + std::to_string(c) + ": " + std::to_string(means[c].mean()) + " +- " + std::to_string(means[c].standardError()));
    }
}

// The furnace through a trained guide: only volume vertices scatter, so the phase function's mixture with the guide alone is weighed.
PT_CHECK(guided_white_furnace, Slow, Statistical) {
    constexpr int kWarmupPasses = 4;
    const Scratch scratch(ctx);
    const std::string white = scratch.writeMaterial("white", glm::vec3(0.0F), glm::vec3(0.2F, 0.1F, 0.05F), 0.5F);
    const VolumeSet set = loadOrDie({volumeConfig(scratch.writeGrids("box", {makeBox(32, 1.0)}), white)}, scratch.root());
    Surfaces surfaces;
    pathtracer::scene::Material absent = tools::fixtures::makeMaterial(1.0F);
    absent.geometryOpacity = 0.0F;
    addFloor(surfaces, 10.0F, 15.5F, absent);
    const Camera camera = downCamera(glm::vec3(15.5F, 15.5F, 15.5F));
    const pathtracer::scene::PathTraceSettings unguided = settingsOf(512, 256);
    pathtracer::scene::PathTraceSettings guided = unguided;
    guided.guideProbability = 0.5F;
    pathtracer::scene::PathGuide guide;
    for (int w = 0; w < kWarmupPasses; ++w) {
        static_cast<void>(render(surfaces, set, camera, guided, true, ctx, static_cast<std::uint32_t>(ctx.subSeed("warmup") + w), guide));
    }
    const auto seed = static_cast<std::uint32_t>(ctx.subSeed("guided"));
    const PathTraceResult result = render(surfaces, set, camera, guided, true, ctx, seed, guide);
    const std::array<tools::stats::Welford, 3> means = pixelMeans(result.beauty);
    ctx.plan(4);
    PT_EXPECT(ctx, result.beauty.texels != render(surfaces, set, camera, unguided, true, ctx, seed).beauty.texels,
              "the trained guide drew no direction in the medium");
    const double t = tools::stats::studentTTwoSided(ctx.alpha(), kImage * kImage - 1);
    for (int c = 0; c < 3; ++c) {
        PT_EXPECT(ctx, std::abs(means[c].mean() - 1.0) <= t * means[c].standardError(),
                  "channel " + std::to_string(c) + ": " + std::to_string(means[c].mean()) + " +- " + std::to_string(means[c].standardError()));
    }
}

// A glowing floor in a scattering medium, NEE drawing it from volume points, against the bounces that find it alone: one image.
PT_CHECK(glowing_surface_lights_a_medium, Slow, Statistical) {
    const Scratch scratch(ctx);
    const VolumeSet set = loadOrDie(
        {volumeConfig(scratch.writeGrids("box", {makeBox(32, 1.0)}), scratch.writeMaterial("fog", glm::vec3(0.02F), glm::vec3(0.1F), 0.3F))},
        scratch.root());
    Surfaces surfaces;
    pathtracer::scene::Material glowing = tools::fixtures::makeMaterial(1.0F);
    glowing.emissionLuminance = 5.0F;
    addFloor(surfaces, 10.0F, 4.0F, glowing);
    // Beside the floor, looking down past its edge: the glow reaches the view by scattering alone.
    const Camera camera = downCamera(glm::vec3(5.0F, 0.0F, 15.5F));
    const auto meanOf = [&](bool drawn, std::uint64_t seed, int lightCandidates = 1) {
        pathtracer::scene::PathGuide guide;
        pathtracer::scene::PathTraceSettings settings = settingsOf(8, 64);
        settings.lightCandidates = lightCandidates;
        const PathTraceResult result =
            render(surfaces, set, camera, settings, true, ctx, static_cast<std::uint32_t>(seed), guide, drawn);
        const std::array<tools::stats::Welford, 3> means = pixelMeans(result.beauty);
        return pathtracer::scene::luminance(Rgb(glm::vec3(means[0].mean(), means[1].mean(), means[2].mean())));
    };
    tools::stats::Welford drawn;
    tools::stats::Welford resampled;
    tools::stats::Welford found;
    for (std::uint64_t r = 0; r < tools::stats::kReplicates; ++r) {
        drawn.add(meanOf(true, ctx.subSeed("drawn") + r));
        resampled.add(meanOf(true, ctx.subSeed("resampled") + r, 4));
        found.add(meanOf(false, ctx.subSeed("found") + r));
    }
    ctx.plan(4);
    const tools::stats::Band resampledBand = tools::stats::differenceBand(resampled, drawn, ctx.alpha());
    char resampledDetail[192];
    std::snprintf(resampledDetail, sizeof(resampledDetail), "glow in a medium: one of 4 lights %.5f (SE %.1e), one of 1 %.5f (SE %.1e), band +/-%.1e",
                  resampled.mean(), resampled.standardError(), drawn.mean(), drawn.standardError(), resampledBand.halfWidth());
    std::cout << "  " << resampledDetail << '\n';
    PT_EXPECT(ctx, resampledBand.contains(resampled.mean() - drawn.mean()), resampledDetail);
    PT_EXPECT(ctx, resampled.mean() != drawn.mean(), "four candidates drew what one does, so nothing was resampled");
    const tools::stats::Band band = tools::stats::differenceBand(drawn, found, ctx.alpha());
    char detail[192];
    std::snprintf(detail, sizeof(detail), "glow in a medium: drawn %.5f (SE %.1e), by bounces alone %.5f (SE %.1e), band +/-%.1e", drawn.mean(),
                  drawn.standardError(), found.mean(), found.standardError(), band.halfWidth());
    std::cout << "  " << detail << '\n';
    PT_EXPECT(ctx, band.contains(drawn.mean() - found.mean()), detail);
    PT_EXPECT(ctx, drawn.standardError() < found.standardError(), "drawing the glow is no better than finding it, so NEE never drew it");
}

// Scene RGB of a per-wavelength quantity under the unit white sky, CIE 015:2018's 1 nm summation of the sensor the renderer samples.
glm::dvec3 underWhiteSky(const std::function<double(double nm)>& quantity) {
    namespace cie = pathtracer::scene::cie;
    glm::dvec3 xyz(0.0);
    double whiteY = 0.0;
    for (int i = 0; i < cie::kSampleCount; ++i) {
        const cie::TableRow row = cie::tableRow(i);
        xyz += quantity(cie::wavelengthNm(i)) * row.d65 * row.colourMatching;
        whiteY += row.d65 * row.colourMatching.y;
    }
    return cie::xyzToScene() * (xyz / whiteY);
}

// A volume coefficient's fitted spectrum at nm, as the renderer upsamples the material's RGB.
double coefficientAt(const glm::vec3& rgb, double nm) {
    const pathtracer::scene::UnboundedSpectrum spectrum = pathtracer::scene::fitUnbounded(Rgb(rgb));
    return static_cast<double>(spectrum.scale * spectrum.shape(static_cast<float>(nm)));
}

// Direct light through a slab at maxBounces 0: the sky seen through it plus single scattering, against a quadrature over depth and angle.
PT_CHECK(single_scattering_matches_slab_quadrature, Slow, Statistical) {
    const Scratch scratch(ctx);
    const std::string vdb = scratch.writeGrids("slab", {makeSlab()});
    const glm::vec3 absorption(0.02F, 0.05F, 0.1F);
    const glm::vec3 scattering(0.1F, 0.08F, 0.05F);
    const std::array<float, 3> gs{-0.5F, 0.0F, 0.7F};
    ctx.plan(static_cast<int>(gs.size()) * 3);
    for (const float g : gs) {
        const VolumeSet set = loadOrDie({volumeConfig(vdb, scratch.writeMaterial("slab" + std::to_string(g), absorption, scattering, g))},
                                        scratch.root());
        const PathTraceResult result =
            render(Surfaces{}, set, downCamera(glm::vec3(255.5F, 255.5F, 40.0F)), settingsOf(0, 4096), true, ctx,
                   static_cast<std::uint32_t>(ctx.subSeed(std::to_string(g))));
        const std::array<tools::stats::Welford, 3> means = pixelMeans(result.beauty);
        const double t = tools::stats::studentTTwoSided(ctx.alpha(), kImage * kImage - 1);
        // One wavelength's closed form at its own fitted coefficients; smooth in lambda, so 5 nm knots interpolated serve the 1 nm sum.
        const auto atWavelength = [&](double nm) {
            const double sigmaS = coefficientAt(scattering, nm);
            const double sigmaT = coefficientAt(absorption, nm) + sigmaS;
            // Turning by mu = cos from the camera's -z: forward leaves through the depth below z, backward through the depth above it.
            const auto exitTransmittance = [&](double z, double mu) {
                const double depth = mu > 0.0 ? slabDepthBelow(z) : 8.0 - slabDepthBelow(z);
                return mu == 0.0 ? 0.0 : std::exp(-sigmaT * depth / std::abs(mu));
            };
            const auto inScatter = [&](double z) {
                const auto phase = [&](double mu) {
                    return 2.0 * kPi * pathtracer::scene::henyeyGreenstein(static_cast<float>(mu), g) * exitTransmittance(z, mu);
                };
                const double sky = tools::stats::simpson(-1.0, 0.0, 4096, phase) + tools::stats::simpson(0.0, 1.0, 4096, phase);
                return std::exp(-sigmaT * (8.0 - slabDepthBelow(z))) * sigmaS * slabDensity(z) * sky;
            };
            double reference = std::exp(-sigmaT * 8.0);
            // The integrand is smooth across the slab's one span of constant density, where Simpson converges at fourth order.
            reference += tools::stats::simpson(-0.5, 7.5, 256, inScatter);
            return reference;
        };
        namespace cie = pathtracer::scene::cie;
        std::vector<double> knots;
        for (int nm = cie::kLambdaMinNm; nm <= cie::kLambdaMaxNm; nm += cie::kDaylightIntervalNm) {
            knots.push_back(atWavelength(nm));
        }
        const glm::dvec3 reference = underWhiteSky([&](double nm) {
            const double position = (nm - cie::kLambdaMinNm) / cie::kDaylightIntervalNm;
            const auto knot = std::min(static_cast<std::size_t>(position), knots.size() - 2);
            return std::lerp(knots[knot], knots[knot + 1], position - static_cast<double>(knot));
        });
        for (int c = 0; c < 3; ++c) {
            PT_EXPECT(ctx, std::abs(means[c].mean() - reference[c]) <= t * means[c].standardError(),
                      "g " + std::to_string(g) + " channel " + std::to_string(c) + ": " + std::to_string(means[c].mean()) + " vs " +
                          std::to_string(reference[c]));
        }
    }
}

// An absorbing slab over a hidden sky: no light reaches the camera, and alpha is 1 - mean T; a shown sky reads env * T at alpha 1.
PT_CHECK(absorbing_slab_alpha_and_beauty, Slow, Statistical) {
    const Scratch scratch(ctx);
    const glm::vec3 absorption(0.05F, 0.1F, 0.2F);
    const VolumeSet set =
        loadOrDie({volumeConfig(scratch.writeGrids("slab", {makeSlab()}), scratch.writeMaterial("ink", absorption, glm::vec3(0.0F), 0.0F))},
                  scratch.root());
    const Camera camera = downCamera(glm::vec3(255.5F, 255.5F, 40.0F));
    const PathTraceResult hidden = render(Surfaces{}, set, camera, settingsOf(4, 1024), false, ctx);
    const PathTraceResult shown = render(Surfaces{}, set, camera, settingsOf(4, 1024), true, ctx);
    // Each wavelength's exp(-8 sigma_a(lambda)) at the fitted coefficient, projected under the shown white sky.
    const glm::dvec3 transmittance = underWhiteSky([&](double nm) { return std::exp(-8.0 * coefficientAt(absorption, nm)); });
    tools::stats::Welford alpha;
    bool hiddenBlack = true;
    bool shownOpaque = true;
    for (std::size_t i = 0; i < hidden.alpha.texels.size(); ++i) {
        alpha.add(hidden.alpha.texels[i]);
        shownOpaque = shownOpaque && shown.alpha.texels[i] == 1.0F;
    }
    for (const float v : hidden.beauty.texels) {
        hiddenBlack = hiddenBlack && v == 0.0F;
    }
    const std::array<tools::stats::Welford, 3> means = pixelMeans(shown.beauty);
    ctx.plan(6);
    const double t = tools::stats::studentTTwoSided(ctx.alpha(), kImage * kImage - 1);
    const double expectedAlpha = 1.0 - ((transmittance.x + transmittance.y + transmittance.z) / 3.0);
    PT_EXPECT(ctx, hiddenBlack, "a hidden sky behind an absorber lit a pixel");
    PT_EXPECT(ctx, shownOpaque, "a shown sky left alpha below 1");
    PT_EXPECT(ctx, std::abs(alpha.mean() - expectedAlpha) <= t * alpha.standardError(),
              "alpha " + std::to_string(alpha.mean()) + " vs " + std::to_string(expectedAlpha));
    for (int c = 0; c < 3; ++c) {
        PT_EXPECT(ctx, std::abs(means[c].mean() - transmittance[c]) <= t * means[c].standardError(),
                  "channel " + std::to_string(c) + ": " + std::to_string(means[c].mean()) + " vs " + std::to_string(transmittance[c]));
    }
}

// A scattering slab over a diffuse floor, sky hidden: the seven buckets sum to Beauty, the volume pair and the diffuse pair both lit.
PT_CHECK(transport_buckets_partition_beauty_with_volumes, Slow, Exact) {
    const Scratch scratch(ctx);
    const VolumeSet set = loadOrDie({volumeConfig(scratch.writeGrids("slab", {makeSlab()}),
                                                  scratch.writeMaterial("haze", glm::vec3(0.02F), glm::vec3(0.1F, 0.08F, 0.05F), 0.3F))},
                                    scratch.root());
    Surfaces surfaces;
    addFloor(surfaces, -20.0F, 2000.0F, tools::fixtures::makeMaterial(1.0F));
    const PathTraceResult result = render(surfaces, set, downCamera(glm::vec3(255.5F, 255.5F, 40.0F)), settingsOf(6, 256), false, ctx);
    // Relative to Beauty: float error over the samples' accumulation sits orders below this.
    constexpr float kTolerance = 1e-4F;
    float worstGap = 0.0F;
    double volumeEnergy = 0.0;
    double surfaceEnergy = 0.0;
    for (std::size_t i = 0; i < result.beauty.texels.size(); ++i) {
        const float volume = result.directVolume.texels[i] + result.indirectVolume.texels[i];
        const float surface = result.directDiffuse.texels[i] + result.indirectDiffuse.texels[i] + result.directSpecular.texels[i] +
                              result.indirectSpecular.texels[i] + result.refraction.texels[i];
        worstGap = std::max(worstGap, std::abs(result.beauty.texels[i] - volume - surface) / std::max(result.beauty.texels[i], 1e-3F));
        volumeEnergy += volume;
        surfaceEnergy += surface;
    }
    ctx.plan(3);
    PT_EXPECT(ctx, worstGap <= kTolerance, "worst relative gap " + std::to_string(worstGap));
    PT_EXPECT(ctx, volumeEnergy > 0.0, "the volume buckets stayed dark");
    PT_EXPECT(ctx, surfaceEnergy > 0.0, "the surface buckets stayed dark");
}

// A volume no ray can reach, under an opaque floor, leaves every lane bit-identical: tracking draws from its own stream, and none.
PT_CHECK(unreached_volume_leaves_lanes_bit_identical, Fast, Exact) {
    const Scratch scratch(ctx);
    openvdb::FloatGrid::Ptr buried = makeBox(16, 1.0);
    buried->setTransform(openvdb::math::Transform::createLinearTransform(1.0));
    VolumeConfig config = volumeConfig(scratch.writeGrids("buried", {buried}), scratch.writeMaterial("fog", glm::vec3(0.1F), glm::vec3(0.5F), 0.0F));
    config.position = glm::vec3(-8.0F, -8.0F, -100.0F);
    const VolumeSet set = loadOrDie({config}, scratch.root());
    Surfaces surfaces;
    addFloor(surfaces, 0.0F, 1000.0F, tools::fixtures::makeMaterial(0.4F));
    const Camera camera = downCamera(glm::vec3(0.0F, 0.0F, 5.0F));
    const PathTraceResult without = render(surfaces, VolumeSet{}, camera, settingsOf(4, 16), true, ctx);
    const PathTraceResult with = render(surfaces, set, camera, settingsOf(4, 16), true, ctx);
    ctx.plan(1);
    bool identical = true;
    for (const pathtracer::debug::PathTracedLane lane : pathtracer::debug::pathTracedLanes()) {
        identical = identical && (without.*lane).texels == (with.*lane).texels;
    }
    PT_EXPECT(ctx, identical, "an unreachable volume changed a lane");
}

// scenes/cloud.json places the fetched WDAS grid's density-weighted centroid at the origin, where its camera and light aim.
PT_CHECK(shipped_cloud_is_centred_on_its_centroid, Fast, Exact) {
    ctx.plan(1);
    const std::string assets = ASSET_ROOT_DIR;
    const std::optional<pathtracer::config::SceneConfig> scene = pathtracer::config::loadSceneConfig(assets + "/scenes/cloud.json", assets);
    const bool placed = scene && scene->volumes.size() == 1 && scene->volumes[0].rotation == glm::vec3(0.0F) && scene->volumes[0].scale == 1.0F;
    if (!placed) {
        PT_EXPECT(ctx, placed, "cloud.json is not one unrotated volume at unit scale");
        return;
    }
    const VolumeConfig& volume = scene->volumes[0];
    const std::string path = assets + "/" + volume.vdbPath;
    if (!std::filesystem::exists(path)) {
        ctx.skip("built without PATHTRACER_FETCH_ASSETS");
        return;
    }
    openvdb::initialize();
    openvdb::io::File file(path);
    file.open();
    const auto grid = openvdb::gridConstPtrCast<openvdb::FloatGrid>(file.readGrid(volume.grid));
    openvdb::Vec3d moment(0.0);
    double mass = 0.0;
    for (auto voxel = grid->cbeginValueOn(); voxel; ++voxel) {
        const double density = static_cast<double>(*voxel) * static_cast<double>(voxel.getVoxelCount());
        moment += density * voxel.getBoundingBox().getCenter();
        mass += density;
    }
    const openvdb::Vec3d centroid = grid->indexToWorld(moment / mass);
    const openvdb::Vec3d offset = centroid + openvdb::Vec3d(volume.position.x, volume.position.y, volume.position.z);
    constexpr double kAuthoredPrecision = 1.0e-4;  // cloud.json states its position to four decimals
    PT_EXPECT(ctx, offset.length() <= kAuthoredPrecision, "the cloud's centroid is " + std::to_string(offset.length()) + " units off the origin");
}

}  // namespace

PT_CHECK_MAIN("volume_validate")
