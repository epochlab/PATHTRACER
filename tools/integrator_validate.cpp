// Correctness check for path_tracer.cpp's integrator (renderPathTraced/tracePath).

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numbers>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include "pathtracer/config/scene_config.h"
#include "pathtracer/debug/aov_filters.h"
#include "pathtracer/gfx/hdr_image.h"
#include "check.h"
#include "fixtures.h"
#include "stats.h"
#include "pathtracer/scene/bsdf.h"
#include "pathtracer/scene/gbuffer_shading.h"
#include "pathtracer/scene/camera.h"
#include "pathtracer/scene/embree_accel.h"
#include "pathtracer/scene/fresnel_dielectric.h"
#include "pathtracer/scene/environment_map.h"
#include "pathtracer/scene/gbuffer.h"
#include "pathtracer/scene/gltf_loader.h"
#include "pathtracer/scene/light.h"
#include "pathtracer/scene/material_binding.h"
#include "pathtracer/scene/path_tracer.h"
#include "pathtracer/scene/rotation.h"
#include "pathtracer/scene/shading_scene.h"
#include "pathtracer/scene/thread_pool.h"

namespace {

using pathtracer::scene::Rgb;
using pathtracer::scene::Camera;
using pathtracer::scene::EmbreeAccel;
using pathtracer::scene::Constant;
using pathtracer::scene::EnvironmentMap;
using pathtracer::scene::forEachInput;
using pathtracer::scene::InputSpec;
using pathtracer::scene::lobeSpread;
using pathtracer::scene::Material;
using pathtracer::scene::OpenPbrInputs;
using pathtracer::scene::MeshInstance;
using pathtracer::scene::PathTraceSettings;
using pathtracer::scene::scatteredSpread;
using pathtracer::scene::SceneTriangles;
using pathtracer::scene::ShadingTriangle;
using pathtracer::scene::ShadingVertex;
using pathtracer::scene::TextureHandle;
using pathtracer::scene::Triangle;

using tools::fixtures::kPi;
using tools::fixtures::makeMaterial;
using tools::fixtures::makeUniformEnvironment;
using tools::fixtures::referenceLo;

using tools::check::finish;
using tools::fixtures::sharedPool;

// Quad half-extent: large enough that every primary ray in the narrow test FOV lands on it, so no pixel sees the environment directly.
constexpr float kQuadExtent = 1000.0F;
// Sphere geometry shared by its two checks so tessellations cannot drift: checkBeerLambert's transmittance depends on this exact mesh.
constexpr float kSphereRadius = 1.0F;
// 64x32: 0.098 edges whose vertex normals turn 5.6 degrees, so the terminator lift and grazing neighbour facets are live.
constexpr int kSphereSlices = 64;
constexpr int kSphereStacks = 32;
// Narrow FOV (200mm on a 36x24 gate, ~6.9 degrees vertical) so every pixel direction is within a fraction of a degree of the quad normal.
constexpr float kFocalLengthMm = 200.0F;
constexpr int kImageSize = 16;
constexpr int kSamplesPerPixel = 512;

struct TestScene {
    std::vector<Triangle> worldTriangles;
    SceneTriangles triangles;
    std::vector<MeshInstance> instances;
};

// One quad of half-extent `extent` in the z=0 plane facing +Z, wound counter-clockwise as seen from +Z so geometricNormalOf gives (0,0,1).
TestScene makeQuadScene(float roughness, float extent = kQuadExtent) {
    const glm::vec3 normal(0.0F, 0.0F, 1.0F);
    const glm::vec4 tangent(1.0F, 0.0F, 0.0F, 1.0F);
    const auto vertex = [&](float x, float y) {
        return ShadingVertex{glm::vec3(x, y, 0.0F), normal, glm::vec2(0.5F, 0.5F), tangent};
    };
    const ShadingVertex v0 = vertex(-extent, -extent);
    const ShadingVertex v1 = vertex(extent, -extent);
    const ShadingVertex v2 = vertex(extent, extent);
    const ShadingVertex v3 = vertex(-extent, extent);

    TestScene scene;
    scene.worldTriangles = {Triangle{v0.position, v1.position, v2.position},
                             Triangle{v0.position, v2.position, v3.position}};
    scene.triangles.world = {ShadingTriangle{v0, v1, v2, 0}, ShadingTriangle{v0, v2, v3, 0}};
    scene.instances = {MeshInstance{makeMaterial(roughness), glm::mat4(1.0F), ""}};
    return scene;
}

// Two parallel quads with opposing geometric normals, front at z = top and back at z = bottom, as one more instance of the scene.
void appendSlab(TestScene& scene, float top, float bottom, const Material& material) {
    const glm::vec4 tangent(1.0F, 0.0F, 0.0F, 1.0F);
    const auto vertex = [&](float x, float y, float z, float nz) {
        return ShadingVertex{glm::vec3(x, y, z), glm::vec3(0.0F, 0.0F, nz), glm::vec2(0.5F, 0.5F),
                              tangent};
    };
    // Front wound counter-clockwise as seen from +Z, back clockwise, so geometricNormalOf gives +Z and -Z.
    const ShadingVertex fv0 = vertex(-kQuadExtent, -kQuadExtent, top, 1.0F);
    const ShadingVertex fv1 = vertex(kQuadExtent, -kQuadExtent, top, 1.0F);
    const ShadingVertex fv2 = vertex(kQuadExtent, kQuadExtent, top, 1.0F);
    const ShadingVertex fv3 = vertex(-kQuadExtent, kQuadExtent, top, 1.0F);
    const ShadingVertex bv0 = vertex(-kQuadExtent, -kQuadExtent, bottom, -1.0F);
    const ShadingVertex bv1 = vertex(-kQuadExtent, kQuadExtent, bottom, -1.0F);
    const ShadingVertex bv2 = vertex(kQuadExtent, kQuadExtent, bottom, -1.0F);
    const ShadingVertex bv3 = vertex(kQuadExtent, -kQuadExtent, bottom, -1.0F);

    const int instance = static_cast<int>(scene.instances.size());
    scene.worldTriangles.insert(scene.worldTriangles.end(), {Triangle{fv0.position, fv1.position, fv2.position},
                                                             Triangle{fv0.position, fv2.position, fv3.position},
                                                             Triangle{bv0.position, bv1.position, bv2.position},
                                                             Triangle{bv0.position, bv2.position, bv3.position}});
    scene.triangles.world.insert(scene.triangles.world.end(), {ShadingTriangle{fv0, fv1, fv2, instance}, ShadingTriangle{fv0, fv2, fv3, instance},
                                                                 ShadingTriangle{bv0, bv1, bv2, instance}, ShadingTriangle{bv0, bv2, bv3, instance}});
    scene.instances.push_back(MeshInstance{material, glm::mat4(1.0F), ""});
}

// One slab, front at z = 0 facing +Z and back at -thickness, so a camera ray enters the front and exits the back.
TestScene makeSlabScene(float roughness, float thickness) {
    TestScene scene;
    appendSlab(scene, 0.0F, -thickness, makeMaterial(roughness));
    return scene;
}

// A closed cube of the slab's extent with its front at z = 0: three slabs, each turned to face the next axis.
TestScene makeCubeScene(float roughness) {
    const glm::vec3 centre(0.0F, 0.0F, -kQuadExtent);
    const TestScene slab = makeSlabScene(roughness, 2.0F * kQuadExtent);
    TestScene scene;
    scene.instances = slab.instances;
    for (int axis = 0; axis < 3; ++axis) {
        const auto turn = [axis](const glm::vec3& v) { return glm::vec3(v[axis], v[(axis + 1) % 3], v[(axis + 2) % 3]); };
        for (const ShadingTriangle& face : slab.triangles.world) {
            ShadingTriangle turned = face;
            for (ShadingVertex* v : {&turned.v0, &turned.v1, &turned.v2}) {
                *v = ShadingVertex{centre + turn(v->position - centre), turn(v->normal), v->uv,
                                   glm::vec4(turn(glm::vec3(v->tangent)), v->tangent.w)};
            }
            scene.worldTriangles.push_back(Triangle{turned.v0.position, turned.v1.position, turned.v2.position});
            scene.triangles.world.push_back(turned);
        }
    }
    return scene;
}

// The quad above plus an opaque wall at wallX facing -X, the only scene here where a non-transmissive path reaches a second surface.
TestScene makeCornerScene(float roughness, float wallX = 1.0F) {
    TestScene scene = makeQuadScene(roughness);
    const glm::vec3 wallNormal(-1.0F, 0.0F, 0.0F);
    const glm::vec4 wallTangent(0.0F, 1.0F, 0.0F, 1.0F);
    const auto vertex = [&](float y, float z) {
        return ShadingVertex{glm::vec3(wallX, y, z), wallNormal, glm::vec2(0.5F, 0.5F), wallTangent};
    };
    // Wound so geometricNormalOf gives -X, i.e. facing back across the floor rather than away from it.
    const ShadingVertex w0 = vertex(-kQuadExtent, 0.0F);
    const ShadingVertex w1 = vertex(kQuadExtent, 0.0F);
    const ShadingVertex w2 = vertex(kQuadExtent, kQuadExtent);
    const ShadingVertex w3 = vertex(-kQuadExtent, kQuadExtent);

    scene.worldTriangles.push_back(Triangle{w0.position, w3.position, w2.position});
    scene.worldTriangles.push_back(Triangle{w0.position, w2.position, w1.position});
    scene.triangles.world.push_back(ShadingTriangle{w0, w3, w2, 0});
    scene.triangles.world.push_back(ShadingTriangle{w0, w2, w1, 0});
    return scene;
}

// UV sphere, poles on Y so the camera reads the tessellated equator; curvature is the point, as flat quads carry no terminator lift.
TestScene makeSphereScene(float roughness, int slices = kSphereSlices, int stacks = kSphereStacks) {
    const auto vertexAt = [&](int stack, int slice) {
        const float phi = kPi * static_cast<float>(stack) / static_cast<float>(stacks);
        const float theta = 2.0F * kPi * static_cast<float>(slice) / static_cast<float>(slices);
        const glm::vec3 normal(std::sin(phi) * std::sin(theta), std::cos(phi),
                                std::sin(phi) * std::cos(theta));
        return ShadingVertex{normal * kSphereRadius, normal, glm::vec2(0.5F, 0.5F),
                              glm::vec4(std::cos(theta), 0.0F, -std::sin(theta), 1.0F)};
    };

    TestScene scene;
    for (int stack = 0; stack < stacks; ++stack) {
        for (int slice = 0; slice < slices; ++slice) {
            const ShadingVertex v00 = vertexAt(stack, slice);
            const ShadingVertex v10 = vertexAt(stack + 1, slice);
            const ShadingVertex v11 = vertexAt(stack + 1, slice + 1);
            const ShadingVertex v01 = vertexAt(stack, slice + 1);
            // Wound so geometricNormalOf points outward; each pole row contributes one triangle, the collapsed half-quad being degenerate.
            if (stack + 1 < stacks) {
                scene.worldTriangles.push_back(Triangle{v00.position, v10.position, v11.position});
                scene.triangles.world.push_back(ShadingTriangle{v00, v10, v11, 0});
            }
            if (stack > 0) {
                scene.worldTriangles.push_back(Triangle{v00.position, v11.position, v01.position});
                scene.triangles.world.push_back(ShadingTriangle{v00, v11, v01, 0});
            }
        }
    }
    scene.instances = {MeshInstance{makeMaterial(roughness), glm::mat4(1.0F), ""}};
    return scene;
}

// Two coplanar quads meeting at x=0, one MeshInstance each with identical Materials, which a check then edits apart.
TestScene makeTwoInstanceScene(float roughness) {
    const glm::vec3 normal(0.0F, 0.0F, 1.0F);
    const glm::vec4 tangent(1.0F, 0.0F, 0.0F, 1.0F);
    const auto vertex = [&](float x, float y) {
        return ShadingVertex{glm::vec3(x, y, 0.0F), normal, glm::vec2(0.5F, 0.5F), tangent};
    };
    // Wound counter-clockwise as seen from +Z so geometricNormalOf gives (0,0,1), matching makeQuadScene.
    const auto addQuad = [&](TestScene& scene, float xMin, float xMax, int instanceIndex) {
        const ShadingVertex v0 = vertex(xMin, -kQuadExtent);
        const ShadingVertex v1 = vertex(xMax, -kQuadExtent);
        const ShadingVertex v2 = vertex(xMax, kQuadExtent);
        const ShadingVertex v3 = vertex(xMin, kQuadExtent);
        scene.worldTriangles.push_back(Triangle{v0.position, v1.position, v2.position});
        scene.worldTriangles.push_back(Triangle{v0.position, v2.position, v3.position});
        scene.triangles.world.push_back(ShadingTriangle{v0, v1, v2, instanceIndex});
        scene.triangles.world.push_back(ShadingTriangle{v0, v2, v3, instanceIndex});
    };

    TestScene scene;
    addQuad(scene, -kQuadExtent, 0.0F, 0);
    addQuad(scene, 0.0F, kQuadExtent, 1);
    scene.instances = {MeshInstance{makeMaterial(roughness), glm::mat4(1.0F), ""},
                        MeshInstance{makeMaterial(roughness), glm::mat4(1.0F), ""}};
    return scene;
}

// The integrator's limits alone: a check's surface is its scene's per-instance materials, as a scene file's is.
PathTraceSettings makeSettings(int maxBounces, int rrStartBounce) {
    PathTraceSettings settings{};
    settings.samplesPerPass = kSamplesPerPixel;
    settings.maxBounces = maxBounces;
    settings.russianRouletteStartBounce = rrStartBounce;
    settings.denoiseFeatures = true;  // the shipped profile's default
    return settings;
}

// Every instance's material edited alike, on a copy: the geometry, and the accel built from it, stay shared with the source.
template <typename Edit>
TestScene withSurface(TestScene scene, Edit edit) {
    for (MeshInstance& instance : scene.instances) {
        edit(instance.material);
    }
    return scene;
}

// The surfaces the checks share: a metal of the scene's roughness, and a clear dielectric that transmits everything it does not reflect.
const auto metallic = [](float metalness) { return [metalness](Material& material) { material.baseMetalness = metalness; }; };
const auto transmissive = [](Material& material) { material.transmissionWeight = 1.0F; };

// Index-matched, so fresnelDielectric is exactly 0 and a non-metallic, non-transmissive surface is EON alone: f = base_color/pi at r = 0.
const auto indexMatched = [](Material& material) { material.specularIor = 1.0F; };

// A bulk subsurface: subsurface_weight 1 at the given multiple-scattering colour, mean free path radius * scale and asymmetry g.
const auto subsurface = [](const glm::vec3& colour, float radius, const glm::vec3& scale, float g) {
    return [=](Material& material) {
        material.subsurfaceWeight = 1.0F;
        material.subsurfaceColor = Rgb(colour);
        material.subsurfaceRadius = radius;
        material.subsurfaceRadiusScale = Rgb(scale);
        material.subsurfaceScatterAnisotropy = g;
    };
};

Camera makeCamera() {
    return Camera(glm::vec3(0.0F, 0.0F, 5.0F), glm::vec3(0.0F), Camera::FilmBack{36.0F, 24.0F},
                   kFocalLengthMm, 0.01F, 1000.0F, 2.8F, 1.0F / 125.0F, 100.0F);
}

// Mean radiance over the half-open pixel block [x0,x1) x [y0,y1).
glm::vec3 regionMean(const pathtracer::gfx::HdrImage& image, int x0, int y0, int x1, int y1) {
    glm::vec3 sum(0.0F);
    int count = 0;
    for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
            sum += image.rgb((static_cast<std::size_t>(y) * static_cast<std::size_t>(image.width)) +
                             static_cast<std::size_t>(x));
            ++count;
        }
    }
    return sum / static_cast<float>(count);
}

// Mean radiance over the centre 4x4 block: averaging tightens the estimate without widening the view-direction spread enough to matter.
glm::vec3 centreMean(const pathtracer::gfx::HdrImage& image) {
    return regionMean(image, (kImageSize / 2) - 2, (kImageSize / 2) - 2, (kImageSize / 2) + 2,
                       (kImageSize / 2) + 2);
}

// The sensor's exact mean of prod_i rho_i(lambda)^e_i, each rho_i a colour's upsampling: a transmittance under the unit white sky.
glm::dvec3 expectedTransmission(std::initializer_list<std::pair<glm::vec3, double>> factors) {
    return tools::fixtures::expectedSceneRgb(
        [&](const pathtracer::scene::SampledWavelengths& lambda) {
            pathtracer::scene::SampledSpectrum product(1.0F);
            for (const auto& [colour, exponent] : factors) {
                product *= pow(pathtracer::scene::reflectanceSpectrum(Rgb(colour), lambda),
                               pathtracer::scene::SampledSpectrum(static_cast<float>(exponent)));
            }
            return product;
        },
        true);
}

// One renderPathTraced pass over the scene's materials, at sampleBase of sampleCount (default the whole budget, so a guide trains).
pathtracer::scene::PathTraceResult renderGuidedPass(const TestScene& scene, const EnvironmentMap& env,
                                                    const PathTraceSettings& settings, EmbreeAccel& accel,
                                                    pathtracer::scene::ThreadPool& pool, pathtracer::scene::PathGuide& guide, bool showSky,
                                                    std::uint32_t scrambleSeed, const Camera& camera, int width, int height,
                                                    int sampleBase = 0, int sampleCount = 0) {
    const std::atomic<std::uint64_t> generation{1};
    pathtracer::scene::PathTraceResult result = pathtracer::scene::makePathTraceResult(width, height, settings.replicates);
    // No test scene here authors an emitter -- every instance is ordinary geometry.
    const std::vector<int> instanceLightIndex(scene.instances.size(), -1);
    const std::vector<pathtracer::scene::AreaLight> noLights;
    const tools::fixtures::SceneLights lights(&env, noLights, scene.triangles, scene.instances, instanceLightIndex);
    pathtracer::debug::PassStats stats;  // required by renderPathTraced; this tool checks radiance, not throughput
    pathtracer::scene::renderPathTraced(camera, accel, scene.triangles, scene.instances,
                                     instanceLightIndex, lights.set, pathtracer::scene::VolumeSet{}, guide, width, height,
                                     pathtracer::scene::allTexels(width, height), showSky,
                                     settings, scrambleSeed, sampleBase,
                                     sampleCount > 0 ? sampleCount : sampleBase + settings.samplesPerPass, generation,
                                     /*requestedGeneration=*/1U, pool, stats, result);
    return result;
}

// One pass with a guide of its own, so nothing it learns outlives it.
pathtracer::scene::PathTraceResult renderPass(const TestScene& scene, const EnvironmentMap& env, const PathTraceSettings& settings,
                                              EmbreeAccel& accel, pathtracer::scene::ThreadPool& pool, bool showSky,
                                              std::uint32_t scrambleSeed = 7U, const Camera& camera = makeCamera(),
                                              int width = kImageSize, int height = kImageSize) {
    pathtracer::scene::PathGuide guide;
    return renderGuidedPass(scene, env, settings, accel, pool, guide, showSky, scrambleSeed, camera, width, height);
}

// Welford over kReplicates estimates, the r-th scrambled from seed + r: independent scrambles make their means iid (Owen 1997b).
template <typename Estimate>
tools::stats::Welford replicatedScalar(std::uint64_t seed, Estimate estimate) {
    tools::stats::Welford welford;
    for (int r = 0; r < tools::stats::kReplicates; ++r) {
        welford.add(estimate(static_cast<std::uint32_t>(seed + static_cast<std::uint64_t>(r))));
    }
    return welford;
}

// The same per channel, for an estimate returning RGB.
template <typename Estimate>
std::array<tools::stats::Welford, 3> replicatedChannels(std::uint64_t seed, Estimate estimate) {
    std::array<tools::stats::Welford, 3> channels;
    for (int r = 0; r < tools::stats::kReplicates; ++r) {
        const glm::vec3 value = estimate(static_cast<std::uint32_t>(seed + static_cast<std::uint64_t>(r)));
        for (int c = 0; c < 3; ++c) {
            channels[static_cast<std::size_t>(c)].add(value[c]);
        }
    }
    return channels;
}

// Settings at one replicate's share of kSamplesPerPixel, so kReplicates passes keep the row's sample budget.
PathTraceSettings perReplicate(PathTraceSettings settings) {
    settings.samplesPerPass = kSamplesPerPixel / tools::stats::kReplicates;
    return settings;
}

// Centre-region luminance over replicate renders at this scramble's seed: linear, so unbiased where a sample's channels differ.
tools::stats::Welford renderCentre(const TestScene& scene, const EnvironmentMap& env, const PathTraceSettings& settings, EmbreeAccel& accel,
                                   pathtracer::scene::ThreadPool& pool, std::uint64_t seed) {
    return replicatedScalar(seed, [&](std::uint32_t scramble) {
        const glm::vec3 mean = centreMean(renderPass(scene, env, perReplicate(settings), accel, pool, true, scramble).beauty);
        return static_cast<double>(pathtracer::scene::luminance(Rgb(mean)));
    });
}

struct Case {
    const char* name;
    float roughness;
    float metallic;
};

PT_CHECK(depth_and_russian_roulette_invariance, Slow, Statistical) {
    // Roughness restricted to values where the uniform-hemisphere reference converges, the same limitation nee_validate documents.
    const std::array<Case, 4> cases{{
        {"diffuse (metallic 0, rough 1.0)", 1.0F, 0.0F},
        {"glossy dielectric (rough 0.35)", 0.35F, 0.0F},
        {"rough metal (rough 0.5)", 0.5F, 1.0F},
        {"rough metal (rough 0.25)", 0.25F, 1.0F},
    }};
    constexpr int kReferenceSamples = 400000;

    const EnvironmentMap env = makeUniformEnvironment();
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    // Three differences per case, each of two independently seeded estimators: depth 0 vs 1, RR on vs off, render vs reference.
    ctx.plan(static_cast<int>(cases.size()) * 3);
    const double alpha = ctx.alpha();
    std::cout << "integrator_validate: quad under uniform L0=1 environment, wo = surface normal\n";
    for (const Case& testCase : cases) {
        const TestScene scene = withSurface(makeQuadScene(testCase.roughness), metallic(testCase.metallic));
        std::optional<EmbreeAccel> accel = EmbreeAccel::build(scene.worldTriangles);
        if (!accel.has_value()) {
            ctx.recordFailure("EmbreeAccel::build", testCase.name, __FILE__, __LINE__);
            return;
        }
        const std::string name = testCase.name;
        // rrStartBounce far above maxBounces disables Russian roulette for the first two renders, so depth invariance sheds that variance.
        const tools::stats::Welford depth0 = renderCentre(scene, env, makeSettings(0, 999), *accel, pool, ctx.subSeed(name + " depth 0"));
        const tools::stats::Welford depth1 = renderCentre(scene, env, makeSettings(1, 999), *accel, pool, ctx.subSeed(name + " depth 1"));
        // RR from bounce 0, same scene: reweighting by 1/p must leave the expectation unchanged.
        const tools::stats::Welford roulette = renderCentre(scene, env, makeSettings(1, 0), *accel, pool, ctx.subSeed(name + " roulette"));

        OpenPbrInputs<Constant> inputs;
        inputs.baseColor = Rgb(1.0F);
        inputs.baseMetalness = testCase.metallic;
        inputs.specularRoughness = testCase.roughness;
        std::mt19937 referenceRng(static_cast<std::mt19937::result_type>(ctx.subSeed(name + " reference")));
        tools::stats::Welford reference;
        for (int r = 0; r < tools::stats::kReplicates; ++r) {
            reference.add(referenceLo(inputs, glm::vec3(0.0F, 0.0F, 1.0F), kReferenceSamples / tools::stats::kReplicates, referenceRng));
        }

        // Depth 0 and 1 agree with no indirect light; a gap means the terminal BSDF ray is untraced, so NEE's MIS is never complemented.
        const std::array<std::tuple<const char*, const tools::stats::Welford*, const tools::stats::Welford*>, 3> pairs = {{
            {"maxBounces 1 - 0", &depth1, &depth0},
            {"RR on - off", &roulette, &depth1},
            {"render - uniform-MC reference", &depth1, &reference},
        }};
        for (const auto& [what, a, b] : pairs) {
            const double difference = a->mean() - b->mean();
            const tools::stats::Band band = tools::stats::differenceBand(*a, *b, alpha);
            char detail[256];
            std::snprintf(detail, sizeof(detail), "%s %s: %.5f - %.5f = %+.2e vs +/- %.2e", testCase.name, what, a->mean(), b->mean(), difference,
                          band.halfWidth());
            std::cout << "  " << detail << '\n';
            PT_EXPECT(ctx, band.contains(difference), detail);
        }
    }
}

// A white non-absorbing dielectric slab is invisible under a uniform environment, the only case reaching a transmissive exiting vertex.
PT_CHECK(transmissive_slab_energy, Slow, Statistical) {
    // Rough slabs trap light past this depth; the walk stops at the same vertex count, so both estimate one truncated expectation.
    constexpr int kSlabBounces = 12;
    constexpr float kThickness = 0.5F;
    constexpr int kWalkPaths = 1 << 16;
    // 0 is the smooth interface, the delta transmission path; the rest take the Walter lobe.
    const std::array<float, 5> roughnesses = {0.0F, 0.05F, 0.4F, 0.7F, 1.0F};

    ctx.plan(static_cast<int>(2 * roughnesses.size()));
    const EnvironmentMap env = makeUniformEnvironment();
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    const PathTraceSettings settings = perReplicate(makeSettings(kSlabBounces, 999));

    std::cout << "integrator_validate: white non-absorbing slab, uniform L0=1, Embree render vs BSDF-only walk\n";
    for (float roughness : roughnesses) {
        char label[64];
        std::snprintf(label, sizeof(label), "slab r=%g", static_cast<double>(roughness));
        const std::uint64_t rowSeed = ctx.subSeed(label);
        const TestScene scene = withSurface(makeSlabScene(roughness, kThickness), transmissive);
        std::optional<EmbreeAccel> accel = EmbreeAccel::build(scene.worldTriangles);
        PT_EXPECT(ctx, accel.has_value(), "failed to build the Embree slab scene");
        if (!accel.has_value()) {
            continue;
        }
        // The inputs the integrator resolves for this material, through the same resolution.
        const OpenPbrInputs<Constant> inputs = resolveInputs(scene.instances[0].material, glm::vec2(0.5F), {}, Rgb(1.0F));
        tools::stats::Welford render;
        tools::stats::Welford walk;
        for (int r = 0; r < tools::stats::kReplicates; ++r) {
            const auto seed = static_cast<std::uint32_t>(rowSeed + r);
            const glm::vec3 mean =
                regionMean(renderPass(scene, env, settings, *accel, pool, true, seed).beauty, 0, 0, kImageSize, kImageSize);
            render.add(pathtracer::scene::luminance(Rgb(mean)));
            // Disjoint seeds keep them independent; the render scatters at bounces 0..maxBounces, its extra one only collects a miss.
            walk.add(tools::fixtures::slabWalkLo(inputs, kWalkPaths, seed + tools::stats::kReplicates, settings.maxBounces + 1).mean);
        }
        const double difference = render.mean() - walk.mean();
        // The render's float32 film resolves its mean to one ulp: a smooth slab's exact-Fresnel vertices leave no variance above that.
        const double filmUlp = std::numeric_limits<float>::epsilon() * render.mean();
        const tools::stats::Band statistical = tools::stats::differenceBand(walk, render, ctx.alpha());
        const tools::stats::Band band{statistical.lo - filmUlp, statistical.hi + filmUlp};
        char detail[320];
        std::snprintf(detail, sizeof(detail),
                      "%s: render %.5f, walk %.5f, difference %+.3e vs +/-%.3e -- above means NEE and the BSDF-sampled "
                      "miss double-count the transmission lobe, below means a transmissive vertex loses energy",
                      label, render.mean(), walk.mean(), difference, band.halfWidth());
        std::cout << "  " << detail << '\n';
        PT_EXPECT(ctx, band.contains(difference), detail);
    }
}

// Rim light scattered past the 41.8 degree critical angle escapes by a slow facet walk: 16 bounces read 0.910 at b 0.95-0.98, r 0.2.
constexpr int kSphereBounces = 65536;  // measured past b 0.98: 4096 leaves r 0.02 at 0.9994, 16384 at 0.9999; TIR trapping, not loss

// The curved counterpart on the same invariant: a sphere traps far more light, internal hits past the critical angle reflecting totally.
PT_CHECK(transmissive_sphere_energy, Slow, Statistical) {
    // 0 is the smooth interface and takes the delta path; the rest take the Walter lobe with far-side NEE.
    const std::array<float, 4> roughnesses = {0.0F, 0.2F, 0.4F, 0.7F};
    // The same invariant with a dispersive index, gating the one-sample channel estimator.
    struct DispersiveGlass {
        const char* name;
        float ior;
        float abbe;
    };
    const std::array<DispersiveGlass, 2> dispersive{{
        {"Schott N-BK7", 1.5168F, 64.17F},
        {"Schott SF10", 1.72825F, 28.53F},
    }};

    const EnvironmentMap env = makeUniformEnvironment();
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    const PathTraceSettings settings = perReplicate(makeSettings(kSphereBounces, 999));
    ctx.plan(static_cast<int>(roughnesses.size() + (3 * dispersive.size())));
    const double t = tools::stats::studentTTwoSided(ctx.alpha(), tools::stats::kReplicates - 1);
    // Against 1 at t SE; the film's float32 mean resolves to one ulp, all the variance a smooth sphere's delta paths leave.
    const auto expectInvisible = [&](const std::string& label, const tools::stats::Welford& lo) {
        const double half = (t * lo.standardError()) + (std::numeric_limits<float>::epsilon() * lo.mean());
        char detail[256];
        std::snprintf(detail, sizeof(detail), "%s: Lo %.5f vs 1 +/- %.2e", label.c_str(), lo.mean(), half);
        std::cout << "  " << detail << '\n';
        PT_EXPECT(ctx, std::abs(lo.mean() - 1.0) <= half, detail);
    };

    std::cout << "integrator_validate: white non-absorbing glass sphere, uniform L0=1 (1.0 = invisible)\n";
    for (const float roughness : roughnesses) {
        const std::string label = "roughness " + std::to_string(roughness);
        const TestScene scene = withSurface(makeSphereScene(roughness), transmissive);
        std::optional<EmbreeAccel> accel = EmbreeAccel::build(scene.worldTriangles);
        if (!accel.has_value()) {
            ctx.recordFailure("EmbreeAccel::build", label, __FILE__, __LINE__);
            return;
        }
        expectInvisible(label, replicatedScalar(ctx.subSeed(label), [&](std::uint32_t scramble) {
                            const glm::vec3 mean = centreMean(renderPass(scene, env, settings, *accel, pool, true, scramble).beauty);
                            return static_cast<double>(pathtracer::scene::luminance(Rgb(mean)));
                        }));
    }
    // Energy conservation does not depend on wavelength, so a failing channel is the estimator losing or gaining energy, not the optics.
    for (const DispersiveGlass& glass : dispersive) {
        const TestScene scene = withSurface(makeSphereScene(0.0F), [&](Material& material) {
            transmissive(material);
            material.specularIor = glass.ior;
            material.transmissionDispersionAbbeNumber = glass.abbe;
            material.transmissionDispersionScale = 1.0F;
        });
        std::optional<EmbreeAccel> accel = EmbreeAccel::build(scene.worldTriangles);
        if (!accel.has_value()) {
            ctx.recordFailure("EmbreeAccel::build", glass.name, __FILE__, __LINE__);
            return;
        }
        const std::array<tools::stats::Welford, 3> lo = replicatedChannels(ctx.subSeed(glass.name), [&](std::uint32_t scramble) {
            return centreMean(renderPass(scene, env, settings, *accel, pool, true, scramble).beauty);
        });
        for (int c = 0; c < 3; ++c) {
            expectInvisible(std::string(glass.name) + " channel " + std::to_string(c), lo[static_cast<std::size_t>(c)]);
        }
    }
}

// Whole disc in frame: 50 mm on the 24 mm gate puts the silhouette, 11.5 degrees off axis from z = 5, at 0.85 of the half-height.
constexpr int kDiscWidth = 256;
constexpr int kDiscHeight = 128;
constexpr float kDiscFocalLengthMm = 50.0F;
// Impact-parameter edges b/R, dense at the rim where the entry cosine sqrt(1 - b^2) falls fastest; past 1 is sky, also 1.
constexpr std::array<double, 8> kRimEdges = {0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 1.0};
constexpr std::size_t kRimBins = kRimEdges.size() - 1;
using RimEnergy = std::array<tools::stats::Welford, kRimBins>;

Camera makeDiscCamera() {
    const Camera base = makeCamera();
    return Camera(base.position(), base.rotationDegrees(), base.filmBack(), kDiscFocalLengthMm, base.nearClip(), base.farClip(),
                  base.aperture(), base.shutterSeconds(), base.iso());
}

// Each pixel's rim bin by its centre ray's impact parameter |o x d| about the sphere's centre, the origin; -1 where it misses.
std::vector<int> rimBinOf(const Camera& camera) {
    const glm::vec2 frame = pathtracer::gfx::frameExtent(camera.pixelLattice(), kDiscWidth, kDiscHeight);
    std::vector<int> bins(static_cast<std::size_t>(kDiscWidth) * kDiscHeight, -1);
    const Camera::ViewBasis basis = camera.viewBasis(frame.x / frame.y);
    for (int y = 0; y < kDiscHeight; ++y) {
        for (int x = 0; x < kDiscWidth; ++x) {
            const glm::vec2 centre = pathtracer::gfx::pixelCentre(camera.pixelLattice(), x, y);
            const glm::vec2 ndc = pathtracer::gfx::filmToNdc(centre, frame);
            const std::optional<pathtracer::scene::Ray> ray = camera.primaryRay(basis, ndc.x, ndc.y);
            const double b = glm::length(glm::cross(ray->origin, glm::normalize(ray->dir))) / kSphereRadius;
            const auto upper = std::upper_bound(kRimEdges.begin(), kRimEdges.end(), b);
            if (upper != kRimEdges.end()) {
                bins[(static_cast<std::size_t>(y) * kDiscWidth) + x] = static_cast<int>(upper - kRimEdges.begin()) - 1;
            }
        }
    }
    return bins;
}

// Per-bin mean of kReplicates independent scrambles at settings.samplesPerPass each, so each bin's band has kReplicates - 1 dof.
RimEnergy rimEnergy(const TestScene& scene, const EnvironmentMap& env, const PathTraceSettings& settings, EmbreeAccel& accel,
                    pathtracer::scene::ThreadPool& pool, std::uint64_t rowSeed) {
    const Camera camera = makeDiscCamera();
    const std::vector<int> binOf = rimBinOf(camera);
    RimEnergy energy;
    for (int r = 0; r < tools::stats::kReplicates; ++r) {
        const pathtracer::gfx::HdrImage beauty =
            renderPass(scene, env, settings, accel, pool, true, static_cast<std::uint32_t>(rowSeed + r), camera, kDiscWidth, kDiscHeight)
                .beauty;
        std::array<double, kRimBins> sum{};
        std::array<int, kRimBins> count{};
        for (std::size_t p = 0; p < binOf.size(); ++p) {
            if (binOf[p] >= 0) {
                const glm::vec3 rgb = beauty.rgb(p);
                sum[binOf[p]] += pathtracer::scene::luminance(Rgb(rgb));
                ++count[binOf[p]];
            }
        }
        for (std::size_t b = 0; b < kRimBins; ++b) {
            energy[b].add(sum[b] / count[b]);
        }
    }
    return energy;
}

void printRim(const char* label, const RimEnergy& energy) {
    std::printf("  %-9s", label);
    for (const tools::stats::Welford& bin : energy) {
        std::printf(" %.4f(%.4f)", bin.mean(), bin.standardError());
    }
    std::printf("\n");
}

// The whole disc, not the centre: entry at impact parameter b has cosine sqrt(1 - b^2), and the rim is where it reaches grazing.
PT_CHECK(transmissive_sphere_energy_radial, Slow, Statistical) {
    // The interpolated-normal residual (Schussler 2017 Fig. 18) scales with facet angle: past b 0.98, 0.9993 at 256x128, 1.0000 here.
    constexpr int kRimSlices = 1024;
    constexpr int kRimStacks = 512;
    const std::array<float, 8> roughnesses = {0.0F, 0.02F, 0.1F, 0.2F, 0.3F, 0.4F, 0.7F, 1.0F};

    ctx.plan(static_cast<int>(roughnesses.size() * (kRimBins + 1)));
    const EnvironmentMap env = makeUniformEnvironment();
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    PathTraceSettings settings = makeSettings(kSphereBounces, 999);
    settings.samplesPerPass = 1;  // kReplicates scrambles of one sample: 256x128 at 64 samples per pixel in all
    const double t = tools::stats::studentTTwoSided(ctx.alpha(), tools::stats::kReplicates - 1);
    std::printf("integrator_validate: white non-absorbing glass sphere, uniform L0=1, mean(SE) per b/R bin (1.0 = invisible)\n  b/R      ");
    for (std::size_t b = 0; b < kRimBins; ++b) {
        std::printf("  [%.2f,%.2f)    ", kRimEdges[b], kRimEdges[b + 1]);
    }
    std::printf("\n");
    for (float roughness : roughnesses) {
        char label[64];
        std::snprintf(label, sizeof(label), "r=%g", static_cast<double>(roughness));
        const TestScene scene = withSurface(makeSphereScene(roughness, kRimSlices, kRimStacks), transmissive);
        std::optional<EmbreeAccel> accel = EmbreeAccel::build(scene.worldTriangles);
        PT_EXPECT(ctx, accel.has_value(), "failed to build the Embree sphere scene");
        if (!accel.has_value()) {
            continue;
        }
        const RimEnergy energy = rimEnergy(scene, env, settings, *accel, pool, ctx.subSeed(label));
        printRim(label, energy);
        for (std::size_t b = 0; b < kRimBins; ++b) {
            // The film's float32 mean resolves to one ulp: a smooth sphere's interior bins carry no variance above it.
            const double half = (t * energy[b].standardError()) + (std::numeric_limits<float>::epsilon() * energy[b].mean());
            char detail[256];
            std::snprintf(detail, sizeof(detail),
                          "%s b/R [%.2f,%.2f): Lo %.5f vs 1 +/- %.5f -- below means a transmissive vertex or the rim's paths lose energy",
                          label, kRimEdges[b], kRimEdges[b + 1], energy[b].mean(), half);
            PT_EXPECT(ctx, std::abs(energy[b].mean() - 1.0) <= half, detail);
        }
    }
}

// How far the centre block's rays stray from the -Z axis: their least cosine, and their greatest distance from the origin's axis line.
struct CentreReach {
    double cosine = 1.0;
    double impact = 0.0;
};

// centreMean's block widened by the filter's support: no primary ray of it starts further off the axis than these corners.
CentreReach centreReach(const Camera& camera) {
    const glm::vec2 frame = pathtracer::gfx::frameExtent(camera.pixelLattice(), kImageSize, kImageSize);
    const float reach = 2.0F + pathtracer::scene::kFilterRadius;
    CentreReach result;
    for (const glm::vec2 corner : {glm::vec2(-1.0F, -1.0F), glm::vec2(-1.0F, 1.0F), glm::vec2(1.0F, -1.0F), glm::vec2(1.0F, 1.0F)}) {
        const glm::vec2 film = (frame * 0.5F) + (corner * reach);
        const glm::vec2 ndc = pathtracer::gfx::filmToNdc(film, frame);
        const std::optional<pathtracer::scene::Ray> ray = camera.primaryRay(camera.viewBasis(frame.x / frame.y), ndc.x, ndc.y);
        const glm::dvec3 dir = glm::normalize(glm::dvec3(ray->dir));
        result.cosine = std::min(result.cosine, -dir.z);
        result.impact = std::max(result.impact, glm::length(glm::cross(glm::dvec3(ray->origin), dir)));
    }
    return result;
}

// Telephoto, so every ray of the centre block's filter footprint stays within 0.004 rad of the axis and each chord is bracketed tight.
Camera telephotoCamera() {
    constexpr float kTelephotoMm = 2000.0F;
    const Camera base = makeCamera();
    return Camera(base.position(), base.rotationDegrees(), base.filmBack(), kTelephotoMm, base.nearClip(), base.farClip(), base.aperture(),
                  base.shutterSeconds(), base.iso());
}

// Beer-Lambert: transmissionDepth is the distance at which transmittance reaches transmissionColor, so that identity is the specification.
PT_CHECK(beer_lambert_absorption, Slow, Statistical) {
    constexpr int kBounces = 8;
    constexpr float kSlabThickness = 0.5F;
    constexpr double kUnitRoundoff = std::numeric_limits<float>::epsilon() * 0.5;
    const auto gamma = [](int n) { return (n * kUnitRoundoff) / (1.0 - (n * kUnitRoundoff)); };
    const glm::vec3 colour(0.5F, 0.25F, 0.75F);

    struct AbsorptionCase {
        const char* name;
        bool sphere;
        float depth;
        float abbe;
    };
    // The dispersive row crosses the hero channel with a per-channel sigmaA, asserting the two do not interact.
    const std::array<AbsorptionCase, 4> cases{{
        {"flat slab, depth == thickness", false, kSlabThickness, 0.0F},
        {"flat slab, depth == half thickness", false, kSlabThickness * 0.5F, 0.0F},
        {"sphere, depth == diameter", true, 2.0F * kSphereRadius, 0.0F},
        {"flat slab, dispersive (abbe 64.17)", false, kSlabThickness, 64.17F},
    }};

    const Camera camera = telephotoCamera();
    const CentreReach centre = centreReach(camera);

    const EnvironmentMap env = makeUniformEnvironment();
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    const PathTraceSettings settings = perReplicate(makeSettings(kBounces, 999));
    ctx.plan(static_cast<int>(cases.size()) * 4);
    const double t = tools::stats::studentTTwoSided(ctx.alpha(), tools::stats::kReplicates - 1);

    std::cout << "integrator_validate: Beer-Lambert absorption through an index-matched medium, chords bracketed by the footprint\n";
    for (const AbsorptionCase& testCase : cases) {
        const TestScene scene = withSurface(testCase.sphere ? makeSphereScene(0.0F) : makeSlabScene(0.0F, kSlabThickness),
                                            [&](Material& material) {
                                                transmissive(material);
                                                indexMatched(material);
                                                material.transmissionColor = Rgb(colour);
                                                material.transmissionDepth = testCase.depth;
                                                material.transmissionDispersionAbbeNumber = testCase.abbe > 0.0F ? testCase.abbe : 20.0F;
                                                material.transmissionDispersionScale = testCase.abbe > 0.0F ? 1.0F : 0.0F;
                                            });
        std::optional<EmbreeAccel> accel = EmbreeAccel::build(scene.worldTriangles);
        PT_EXPECT(ctx, accel.has_value(), "failed to build the Embree absorption scene");
        if (!accel.has_value()) {
            continue;
        }
        // Inscribed in the sphere, the mesh's chords are at most 2R; it holds the ball of its inradius, so a ray rho off centre meets more.
        double inradius = std::numeric_limits<double>::max();
        // The entry origin stands off by spawnOrigin's bound, the sum's rounding and a round-away: the one length that shortens a chord.
        double standOff = 0.0;
        for (const ShadingTriangle& tri : scene.triangles.world) {
            const glm::dvec3 p0(tri.v0.position);
            const glm::dvec3 normal = glm::normalize(glm::cross(glm::dvec3(tri.v1.position) - p0, glm::dvec3(tri.v2.position) - p0));
            inradius = std::min(inradius, std::abs(glm::dot(normal, p0)));
            const glm::dvec3 sum = glm::abs(p0) + glm::abs(glm::dvec3(tri.v1.position)) + glm::abs(glm::dvec3(tri.v2.position));
            const double ulp = std::nextafter(static_cast<float>(std::max({sum.x, sum.y, sum.z})), std::numeric_limits<float>::infinity()) -
                               static_cast<float>(std::max({sum.x, sum.y, sum.z}));
            standOff = std::max(standOff, glm::dot(glm::abs(normal), (gamma(3) * sum) + (2.0 * gamma(1) * glm::abs(p0))) +
                                              (2.0 * std::sqrt(3.0) * ulp));
        }
        const double longest = testCase.sphere ? 2.0 * kSphereRadius : kSlabThickness / centre.cosine;
        const double shortest =
            (testCase.sphere ? 2.0 * std::sqrt((inradius * inradius) - (centre.impact * centre.impact)) : kSlabThickness) - standOff;

        const std::array<tools::stats::Welford, 3> readings = replicatedChannels(ctx.subSeed(testCase.name), [&](std::uint32_t scramble) {
            return centreMean(renderPass(scene, env, settings, *accel, pool, true, scramble, camera).beauty);
        });
        // Each lane's own transmittance over the chord, projected: the spectral product, not the RGB channel's power.
        const glm::dvec3 atLongest = expectedTransmission({{colour, longest / testCase.depth}});
        const glm::dvec3 atShortest = expectedTransmission({{colour, shortest / testCase.depth}});
        for (int c = 0; c < 3; ++c) {
            const double low = std::min(atLongest[c], atShortest[c]);
            const double high = std::max(atLongest[c], atShortest[c]);
            // The film's float32 mean resolves to one ulp, as in the radial check; the hero channel's draw is the only noise.
            const double half = (t * readings[c].standardError()) + (std::numeric_limits<float>::epsilon() * readings[c].mean());
            char detail[320];
            std::snprintf(detail, sizeof(detail),
                          "%s channel %d: %.6f vs chord bracket [%.6f, %.6f] +/- %.2e -- above means a spawn shortens the chord, "
                          "below means the medium outlives the surface",
                          testCase.name, c, readings[c].mean(), low, high, half);
            std::cout << "  " << detail << '\n';
            PT_EXPECT(ctx, readings[c].mean() >= low - half && readings[c].mean() <= high + half, detail);
        }
    }
}

// A white subsurface sphere under a uniform sky: a lossless interface over an albedo-1 medium returns all it receives, Lo = 1.
PT_CHECK(subsurface_white_furnace, Slow, Statistical) {
    struct FurnaceCase {
        const char* name;
        float roughness;
        float ior;
        float radius;
        glm::vec3 scale;
        float g;
    };
    // Chromatic MFPs exercise the spectral estimator; the smooth row draws delta exits; maxBounces 1 asserts a walk costs one bounce.
    const std::array<FurnaceCase, 4> cases{{
        {"index-matched, chromatic MFP", 0.3F, 1.0F, 0.3F, glm::vec3(1.0F, 0.5F, 0.25F), 0.0F},
        {"smooth, ior 1.5, chromatic MFP", 0.0F, 1.5F, 0.3F, glm::vec3(1.0F, 0.5F, 0.25F), 0.0F},
        {"rough, ior 1.5, forward g", 0.5F, 1.5F, 0.1F, glm::vec3(1.0F), 0.6F},
        {"rough, ior 1.33, dense, backward g", 0.3F, 1.33F, 0.05F, glm::vec3(1.0F, 0.5F, 0.25F), -0.5F},
    }};
    const EnvironmentMap env = makeUniformEnvironment();
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    const PathTraceSettings settings = perReplicate(makeSettings(/*maxBounces=*/1, 999));
    ctx.plan(static_cast<int>(cases.size()) * 3);
    const double t = tools::stats::studentTTwoSided(ctx.alpha(), tools::stats::kReplicates - 1);
    std::cout << "integrator_validate: white subsurface sphere, uniform L0 = 1 (1.0 = energy conserved)\n";
    for (const FurnaceCase& testCase : cases) {
        const TestScene scene = withSurface(makeSphereScene(testCase.roughness), [&](Material& material) {
            subsurface(glm::vec3(1.0F), testCase.radius, testCase.scale, testCase.g)(material);
            material.specularIor = testCase.ior;
        });
        std::optional<EmbreeAccel> accel = EmbreeAccel::build(scene.worldTriangles);
        std::array<tools::stats::Welford, 3> readings;
        for (int r = 0; accel && r < tools::stats::kReplicates; ++r) {
            const glm::vec3 mean = centreMean(
                renderPass(scene, env, settings, *accel, pool, true, static_cast<std::uint32_t>(ctx.subSeed(testCase.name) + r)).beauty);
            for (int c = 0; c < 3; ++c) {
                readings[c].add(mean[c]);
            }
        }
        for (int c = 0; c < 3; ++c) {
            const double half = t * readings[c].standardError();
            char detail[256];
            std::snprintf(detail, sizeof(detail), "%s channel %d: Lo %.5f +/- %.2e, expected 1", testCase.name, c, readings[c].mean(), half);
            std::cout << "  " << detail << '\n';
            PT_EXPECT(ctx, std::abs(readings[c].mean() - 1.0) <= half, detail);
        }
    }
}

// Blanco and Fournier 2003: in a white body lit evenly from every side, scattering leaves the mean path inside at 4V/S, a chord's.
PT_CHECK(walk_length_is_the_mean_chord_in_mean_free_paths, Slow, Statistical) {
    constexpr float kMeanFreePath = 0.3F;
    // From this far the rays are parallel to (radius / distance)^2, and every parallel beam meets a sphere alike.
    constexpr float kDistance = 300.0F;
    const TestScene scene = withSurface(makeSphereScene(0.0F), [](Material& material) {
        indexMatched(material);
        subsurface(glm::vec3(1.0F), kMeanFreePath, glm::vec3(1.0F), 0.0F)(material);
    });
    double volume = 0.0;
    double surface = 0.0;
    double silhouette = 0.0;
    for (const Triangle& tri : scene.worldTriangles) {
        const glm::dvec3 area = 0.5 * glm::cross(glm::dvec3(tri.v1 - tri.v0), glm::dvec3(tri.v2 - tri.v0));
        volume += glm::dot(glm::dvec3(tri.v0), area) / 3.0;
        surface += glm::length(area);
        silhouette += std::max(area.z, 0.0);
    }
    const double expected = 4.0 * volume / surface / kMeanFreePath;
    // The facets' departure from a sphere, as the chord this one beam meets against the mean over all beams, and the beam's own spread.
    const double departure = std::abs((volume / silhouette / kMeanFreePath) - expected) +
                             (expected * std::pow(kSphereRadius / kDistance, 2.0));
    const Camera telephoto = telephotoCamera();
    const Camera camera(glm::vec3(0.0F, 0.0F, kDistance), telephoto.rotationDegrees(), telephoto.filmBack(), telephoto.focalLengthMm(),
                        telephoto.nearClip(), 2.0F * kDistance, telephoto.aperture(), telephoto.shutterSeconds(), telephoto.iso());
    std::optional<EmbreeAccel> accel = EmbreeAccel::build(scene.worldTriangles);
    const EnvironmentMap env = makeUniformEnvironment();
    const PathTraceSettings settings = perReplicate(makeSettings(/*maxBounces=*/1, 999));
    const tools::stats::Welford reading = replicatedScalar(ctx.seed(), [&](std::uint32_t scramble) {
        const auto result = renderPass(scene, env, settings, *accel, sharedPool(ctx.threads()), false, scramble, camera);
        // Over the silhouette alone: a miss walks nowhere and covers nothing.
        return std::accumulate(result.walkLength.texels.begin(), result.walkLength.texels.end(), 0.0) /
               std::accumulate(result.alpha.texels.begin(), result.alpha.texels.end(), 0.0);
    });
    ctx.plan(1);
    const double half = (tools::stats::studentTTwoSided(ctx.alpha(), tools::stats::kReplicates - 1) * reading.standardError()) + departure;
    char detail[160];
    std::snprintf(detail, sizeof(detail), "mean walk %.5f +/- %.2e scatterings, expected %.5f", reading.mean(), half, expected);
    std::cout << "  " << detail << '\n';
    PT_EXPECT(ctx, std::abs(reading.mean() - expected) <= half, detail);
}

// Chandrasekhar's H for isotropic scattering at albedo alpha: 1/H(mu) = sqrt(1 - alpha) + (alpha/2) int_0^1 mu' H(mu') / (mu + mu') dmu'.
double chandrasekharH(double albedo, double mu) {
    // Simpson's nodes on [0, 1]; the contraction is iterated until its largest step stops shrinking, which is its rounding floor.
    constexpr int kPanels = 2048;
    std::vector<double> h(kPanels + 1, 1.0);
    const auto integral = [&](double at) {
        return tools::stats::simpson(0.0, 1.0, kPanels, [&](double x) {
            const auto node = static_cast<std::size_t>(std::lround(x * kPanels));
            return x > 0.0 ? x * h[node] / (at + x) : 0.0;
        });
    };
    for (double previous = std::numeric_limits<double>::infinity();;) {
        std::vector<double> next(h.size());
        double step = 0.0;
        for (std::size_t i = 0; i < h.size(); ++i) {
            next[i] = 1.0 / (std::sqrt(1.0 - albedo) + (0.5 * albedo * integral(static_cast<double>(i) / kPanels)));
            step = std::max(step, std::abs(next[i] - h[i]));
        }
        h = std::move(next);
        if (!(step < previous)) {
            break;
        }
        previous = step;
    }
    return 1.0 / (std::sqrt(1.0 - albedo) + (0.5 * albedo * integral(mu)));
}

// An index-matched isotropic half-space under a uniform sky reflects 1 - sqrt(1 - alpha) H(mu) toward mu (Chandrasekhar 1960, ch. IV).
PT_CHECK(subsurface_half_space_albedo, Slow, Statistical) {
    // Per channel, alpha and MFP differ: the scale invariance of a half-space makes each channel's albedo independent of its MFP.
    const glm::dvec3 albedo(0.5, 0.9, 0.99);
    const glm::vec3 scale(1.0F, 0.5F, 0.25F);
    // van de Hulst's forward relation, which the renderer inverts: the colour whose single-scattering albedo is alpha at g = 0.
    glm::vec3 colour;
    for (int c = 0; c < 3; ++c) {
        const double s = std::sqrt(1.0 - albedo[c]);
        colour[c] = static_cast<float>((1.0 - s) * (1.0 - (0.139 * s)) / (1.0 + (1.17 * s)));
    }
    // A cube so many of the longest MFPs across stands in for the half-space: light from its other faces is lost in float resolution.
    constexpr float kMeanFreePaths = 50.0F;
    const TestScene scene = withSurface(makeCubeScene(0.0F), [&](Material& material) {
        indexMatched(material);
        subsurface(colour, 2.0F * kQuadExtent / kMeanFreePaths, scale, 0.0F)(material);
    });
    std::optional<EmbreeAccel> accel = EmbreeAccel::build(scene.worldTriangles);
    const Camera camera = telephotoCamera();
    const double cosine = centreReach(camera).cosine;
    const EnvironmentMap env = makeUniformEnvironment();
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    const PathTraceSettings settings = perReplicate(makeSettings(/*maxBounces=*/1, 999));
    std::array<tools::stats::Welford, 3> readings;
    for (int r = 0; accel && r < tools::stats::kReplicates; ++r) {
        const glm::vec3 mean =
            centreMean(renderPass(scene, env, settings, *accel, pool, true, static_cast<std::uint32_t>(ctx.seed() + r), camera).beauty);
        for (int c = 0; c < 3; ++c) {
            readings[c].add(mean[c]);
        }
    }
    ctx.plan(3);
    const double t = tools::stats::studentTTwoSided(ctx.alpha(), tools::stats::kReplicates - 1);
    std::cout << "integrator_validate: index-matched half-space against Chandrasekhar's H\n";
    for (int c = 0; c < 3; ++c) {
        // H rises with mu, so A falls: the centre block's rays, within `cosine` of the normal, bracket it.
        const double high = 1.0 - (std::sqrt(1.0 - albedo[c]) * chandrasekharH(albedo[c], cosine));
        const double low = 1.0 - (std::sqrt(1.0 - albedo[c]) * chandrasekharH(albedo[c], 1.0));
        const double half = t * readings[c].standardError();
        char detail[256];
        std::snprintf(detail, sizeof(detail), "alpha %.2f: Lo %.5f +/- %.2e vs [%.5f, %.5f]", albedo[c], readings[c].mean(), half, low, high);
        std::cout << "  " << detail << '\n';
        PT_EXPECT(ctx, readings[c].mean() >= low - half && readings[c].mean() <= high + half, detail);
    }
}

// Index-matched slabs, one inside another: a ray leaving the inner returns to the outer's medium, so T = T_outer(2) T_inner(1).
PT_CHECK(nested_media_attenuate_in_turn, Slow, Statistical) {
    const glm::vec3 outerColour(0.5F, 0.7F, 0.9F);
    const glm::vec3 innerColour(0.8F, 0.4F, 0.6F);
    const auto absorbing = [](const glm::vec3& colour) {
        Material material = makeMaterial(0.0F);
        transmissive(material);
        indexMatched(material);
        material.transmissionColor = Rgb(colour);
        material.transmissionDepth = 1.0F;
        return material;
    };
    TestScene scene;
    appendSlab(scene, 0.0F, -3.0F, absorbing(outerColour));
    appendSlab(scene, -1.0F, -2.0F, absorbing(innerColour));
    std::optional<EmbreeAccel> accel = EmbreeAccel::build(scene.worldTriangles);
    const Camera camera = telephotoCamera();
    const double cosine = centreReach(camera).cosine;
    const EnvironmentMap env = makeUniformEnvironment();
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    const PathTraceSettings settings = perReplicate(makeSettings(/*maxBounces=*/8, 999));
    std::array<tools::stats::Welford, 3> readings;
    for (int r = 0; accel && r < tools::stats::kReplicates; ++r) {
        const glm::vec3 mean =
            centreMean(renderPass(scene, env, settings, *accel, pool, true, static_cast<std::uint32_t>(ctx.seed() + r), camera).beauty);
        for (int c = 0; c < 3; ++c) {
            readings[c].add(mean[c]);
        }
    }
    ctx.plan(3);
    const double t = tools::stats::studentTTwoSided(ctx.alpha(), tools::stats::kReplicates - 1);
    std::cout << "integrator_validate: nested index-matched absorbers\n";
    const glm::dvec3 oblique = expectedTransmission({{outerColour, 2.0 / cosine}, {innerColour, 1.0 / cosine}});
    const glm::dvec3 axial = expectedTransmission({{outerColour, 2.0}, {innerColour, 1.0}});
    for (int c = 0; c < 3; ++c) {
        const auto through = [&](double length) { return length == 1.0 ? axial[c] : oblique[c]; };
        // Planes are exact, so only the off-axis rays lengthen a chord; the film's float mean resolves to one ulp.
        const double half = (t * readings[c].standardError()) + (std::numeric_limits<float>::epsilon() * readings[c].mean());
        char detail[256];
        std::snprintf(detail, sizeof(detail), "channel %d: %.6f vs [%.6f, %.6f] +/- %.2e", c, readings[c].mean(), through(1.0 / cosine),
                      through(1.0), half);
        std::cout << "  " << detail << '\n';
        PT_EXPECT(ctx, readings[c].mean() >= through(1.0 / cosine) - half && readings[c].mean() <= through(1.0) + half, detail);
    }
}

// Index-matched absorbers with faces missing: light is absorbed only from a face met from outside to the next met from inside.
PT_CHECK(open_mesh_is_inside_only_between_its_faces, Slow, Statistical) {
    const glm::vec3 colour(0.5F, 0.7F, 0.9F);
    Material absorber = makeMaterial(0.0F);
    transmissive(absorber);
    indexMatched(absorber);
    absorber.transmissionColor = Rgb(colour);
    absorber.transmissionDepth = 1.0F;
    // Of a slab's four triangles the first two are its front.
    const auto faces = [&](std::initializer_list<std::tuple<float, float, bool>> slabs) {
        TestScene scene;
        for (const auto& [top, bottom, front] : slabs) {
            TestScene slab;
            appendSlab(slab, top, bottom, absorber);
            const std::ptrdiff_t first = front ? 0 : 2;
            scene.worldTriangles.insert(scene.worldTriangles.end(), slab.worldTriangles.begin() + first,
                                        slab.worldTriangles.begin() + first + 2);
            scene.triangles.world.insert(scene.triangles.world.end(), slab.triangles.world.begin() + first,
                                         slab.triangles.world.begin() + first + 2);
            scene.instances = slab.instances;
        }
        return scene;
    };
    struct Case {
        const char* name;
        TestScene scene;
        double length;  // of interior along the axis
    };
    const std::array<Case, 3> cases{{
        {"no back: out through the hole", faces({{0.0F, -1.0F, true}}), 0.0},
        {"no front: in through the hole", faces({{0.0F, -1.0F, false}}), 0.0},
        {"front, front, back: out and in again", faces({{0.0F, -3.0F, true}, {-1.0F, -2.0F, true}, {0.0F, -3.0F, false}}), 2.0},
    }};
    const Camera camera = telephotoCamera();
    const double cosine = centreReach(camera).cosine;
    const EnvironmentMap env = makeUniformEnvironment();
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    const PathTraceSettings settings = perReplicate(makeSettings(/*maxBounces=*/8, 999));
    ctx.plan(static_cast<int>(cases.size()) * 3);
    const double t = tools::stats::studentTTwoSided(ctx.alpha(), tools::stats::kReplicates - 1);
    for (const Case& testCase : cases) {
        std::optional<EmbreeAccel> accel = EmbreeAccel::build(testCase.scene.worldTriangles);
        const std::array<tools::stats::Welford, 3> readings = replicatedChannels(ctx.subSeed(testCase.name), [&](std::uint32_t scramble) {
            return centreMean(renderPass(testCase.scene, env, settings, *accel, pool, true, scramble, camera).beauty);
        });
        const glm::dvec3 axial = expectedTransmission({{colour, testCase.length}});
        const glm::dvec3 oblique = expectedTransmission({{colour, testCase.length / cosine}});
        for (int c = 0; c < 3; ++c) {
            const double half = (t * readings[c].standardError()) + (2.0 * std::numeric_limits<float>::epsilon() * readings[c].mean());
            char detail[256];
            std::snprintf(detail, sizeof(detail), "%s, channel %d: %.6f vs [%.6f, %.6f] +/- %.2e", testCase.name, c, readings[c].mean(),
                          oblique[c], axial[c], half);
            std::cout << "  " << detail << '\n';
            PT_EXPECT(ctx, readings[c].mean() >= oblique[c] - half && readings[c].mean() <= axial[c] + half, detail);
        }
    }
}

// Index-matched white wax open at the back, under a uniform sky: nothing absorbs, so it reads 1, and every path that leaks out ends.
PT_CHECK(open_subsurface_shell_conserves_energy, Slow, Statistical) {
    // The sphere without the cap past half its radius from the camera: paths enter by its faces and by the hole alike.
    TestScene scene = withSurface(makeSphereScene(0.0F), [](Material& material) {
        indexMatched(material);
        subsurface(glm::vec3(1.0F), 0.3F, glm::vec3(1.0F, 0.5F, 0.25F), 0.0F)(material);
    });
    const auto behind = [](const glm::vec3& a, const glm::vec3& b, const glm::vec3& c) { return a.z + b.z + c.z < -1.5F * kSphereRadius; };
    std::erase_if(scene.worldTriangles, [&](const Triangle& tri) { return behind(tri.v0, tri.v1, tri.v2); });
    std::erase_if(scene.triangles.world,
                  [&](const ShadingTriangle& tri) { return behind(tri.v0.position, tri.v1.position, tri.v2.position); });
    std::optional<EmbreeAccel> accel = EmbreeAccel::build(scene.worldTriangles);
    const EnvironmentMap env = makeUniformEnvironment();
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    const PathTraceSettings settings = perReplicate(makeSettings(/*maxBounces=*/64, 999));
    const std::array<tools::stats::Welford, 3> readings = replicatedChannels(ctx.seed(), [&](std::uint32_t scramble) {
        return centreMean(renderPass(scene, env, settings, *accel, pool, true, scramble).beauty);
    });
    ctx.plan(3);
    const double t = tools::stats::studentTTwoSided(ctx.alpha(), tools::stats::kReplicates - 1);
    for (int c = 0; c < 3; ++c) {
        const double half = t * readings[c].standardError();
        char detail[160];
        std::snprintf(detail, sizeof(detail), "channel %d: Lo %.5f +/- %.2e, expected 1", c, readings[c].mean(), half);
        std::cout << "  " << detail << '\n';
        PT_EXPECT(ctx, std::abs(readings[c].mean() - 1.0) <= half, detail);
    }
}

// A glass slab embedded in glass of its own index is invisible: its faces see a ratio of 1, not the 1.5 they would see against air.
PT_CHECK(embedded_object_of_its_ambient_index_is_invisible, Slow, Statistical) {
    // A sky lit on the +Z half (u = 0.5 at +Z) and dark on the -Z half, so the slabs' reflectance is all the camera sees.
    constexpr int kWidth = 64;
    constexpr int kHeight = 32;
    std::vector<float> halfSky;
    for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            const float lit = x >= kWidth / 4 && x < 3 * kWidth / 4 ? 1.0F : 0.0F;
            halfSky.insert(halfSky.end(), {lit, lit, lit});
        }
    }
    const EnvironmentMap env = tools::fixtures::makeEnvironment(kWidth, kHeight, std::move(halfSky));
    const auto glass = [](float ior) {
        Material material = makeMaterial(0.0F);
        transmissive(material);
        material.specularIor = ior;
        return material;
    };
    TestScene alone;
    appendSlab(alone, 0.0F, -3.0F, glass(1.5F));
    TestScene embedded = alone;
    appendSlab(embedded, -1.0F, -2.0F, glass(1.5F));
    // The control is what ignoring the ambient would render: inner faces at glass-to-air's ratio, 2.25 / 1.5.
    TestScene control = alone;
    appendSlab(control, -1.0F, -2.0F, glass(2.25F));

    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    const PathTraceSettings settings = perReplicate(makeSettings(/*maxBounces=*/16, 999));
    const auto replicates = [&](const TestScene& scene, const char* name) {
        std::optional<EmbreeAccel> accel = EmbreeAccel::build(scene.worldTriangles);
        std::array<tools::stats::Welford, 3> readings;
        for (int r = 0; accel && r < tools::stats::kReplicates; ++r) {
            const glm::vec3 mean =
                centreMean(renderPass(scene, env, settings, *accel, pool, true, static_cast<std::uint32_t>(ctx.subSeed(name) + r)).beauty);
            for (int c = 0; c < 3; ++c) {
                readings[c].add(mean[c]);
            }
        }
        return readings;
    };
    const std::array<tools::stats::Welford, 3> base = replicates(alone, "alone");
    const std::array<tools::stats::Welford, 3> same = replicates(embedded, "embedded");
    const std::array<tools::stats::Welford, 3> other = replicates(control, "control");
    ctx.plan(2);
    const double alpha = ctx.alpha();
    // Grey sky and glass, so one channel speaks for all three.
    const double invisible = same[0].mean() - base[0].mean();
    const double visible = other[0].mean() - base[0].mean();
    char detail[256];
    std::snprintf(detail, sizeof(detail), "alone %.5f: embedded - alone %.2e within +/- %.2e; control - alone %.2e", base[0].mean(),
                  invisible, tools::stats::differenceBand(same[0], base[0], alpha).halfWidth(), visible);
    std::cout << "integrator_validate: " << detail << '\n';
    PT_EXPECT(ctx, tools::stats::differenceBand(same[0], base[0], alpha).contains(invisible), detail);
    PT_EXPECT(ctx, !tools::stats::differenceBand(other[0], base[0], alpha).contains(visible), detail);
}

// The other half of the convention: transmissionDepth == 0 is a tint applied once per crossing, so distance must not matter at all.
PT_CHECK(on_surface_transmission_tint, Slow, Statistical) {
    constexpr int kBounces = 8;
    constexpr float kSlabThickness = 0.5F;
    const glm::vec3 colour(0.5F, 0.25F, 0.75F);
    // Two interfaces crossed, one factor each: the spectral square, projected.
    const glm::dvec3 expected = expectedTransmission({{colour, 2.0}});

    struct TintCase {
        const char* name;
        bool sphere;
    };
    const std::array<TintCase, 2> cases{{{"flat slab, depth 0", false}, {"sphere, depth 0", true}}};

    const EnvironmentMap env = makeUniformEnvironment();
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    const PathTraceSettings settings = perReplicate(makeSettings(kBounces, 999));
    ctx.plan(static_cast<int>(cases.size()) * 3);
    const double t = tools::stats::studentTTwoSided(ctx.alpha(), tools::stats::kReplicates - 1);
    std::cout << "integrator_validate: on-surface transmission tint at transmissionDepth 0\n";
    for (const TintCase& testCase : cases) {
        const TestScene scene = withSurface(testCase.sphere ? makeSphereScene(0.0F) : makeSlabScene(0.0F, kSlabThickness),
                                            [&](Material& material) {
                                                transmissive(material);
                                                indexMatched(material);
                                                material.transmissionColor = Rgb(colour);
                                            });
        std::optional<EmbreeAccel> accel = EmbreeAccel::build(scene.worldTriangles);
        if (!accel.has_value()) {
            ctx.recordFailure("EmbreeAccel::build", testCase.name, __FILE__, __LINE__);
            return;
        }
        const std::array<tools::stats::Welford, 3> lo = replicatedChannels(ctx.subSeed(testCase.name), [&](std::uint32_t scramble) {
            return centreMean(renderPass(scene, env, settings, *accel, pool, true, scramble).beauty);
        });
        // No medium and no refraction leave delta paths only: the film's float32 ulp is all the spread the mean can carry.
        for (int c = 0; c < 3; ++c) {
            const tools::stats::Welford& channel = lo[static_cast<std::size_t>(c)];
            const double half = (t * channel.standardError()) + (std::numeric_limits<float>::epsilon() * channel.mean());
            char detail[256];
            std::snprintf(detail, sizeof(detail), "%s channel %d: %.6f vs colour^2 %.6f +/- %.2e", testCase.name, c, channel.mean(),
                          static_cast<double>(expected[c]), half);
            std::cout << "  " << detail << '\n';
            PT_EXPECT(ctx, std::abs(channel.mean() - expected[c]) <= half, detail);
        }
    }
}

// Per-instance material binding, integrator side: two coplanar quads distinguished only by each instance's base_color.
PT_CHECK(per_instance_materials, Slow, Statistical) {
    constexpr float kRoughness = 1.0F;
    const glm::vec3 red(1.0F, 0.0F, 0.0F);
    const glm::vec3 blue(0.0F, 0.0F, 1.0F);

    const TestScene scene = makeTwoInstanceScene(kRoughness);
    std::optional<EmbreeAccel> accel = EmbreeAccel::build(scene.worldTriangles);
    if (!accel.has_value()) {
        ctx.recordFailure("EmbreeAccel::build", "two-instance scene", __FILE__, __LINE__);
        return;
    }
    const EnvironmentMap env = makeUniformEnvironment();
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    const PathTraceSettings settings = perReplicate(makeSettings(1, 999));
    // One block of one assignment, replicated: the left block is instance 0's, the right instance 1's.
    const auto block = [&](const glm::vec3& left, const glm::vec3& right, bool leftBlock) {
        TestScene coloured = scene;
        coloured.instances[0].material.baseColor = Rgb(left);
        coloured.instances[1].material.baseColor = Rgb(right);
        char label[64];
        std::snprintf(label, sizeof(label), "left %g%g%g right %g%g%g %s", static_cast<double>(left.x), static_cast<double>(left.y),
                      static_cast<double>(left.z), static_cast<double>(right.x), static_cast<double>(right.y), static_cast<double>(right.z),
                      leftBlock ? "left" : "right");
        return replicatedChannels(ctx.subSeed(label), [&](std::uint32_t scramble) {
            const pathtracer::gfx::HdrImage beauty = renderPass(coloured, env, settings, *accel, pool, /*showSky=*/true, scramble).beauty;
            return leftBlock ? regionMean(beauty, 2, 6, 6, 10) : regionMean(beauty, 10, 6, 14, 10);
        });
    };
    // Each block of each assignment against the same block with that colour on both instances: a swap or a constant index moves one.
    struct Comparison {
        const char* name;
        glm::vec3 left;
        glm::vec3 right;
        bool leftBlock;
        glm::vec3 uniform;
    };
    const std::array<Comparison, 4> comparisons{{
        {"instance 0 red", red, blue, true, red},
        {"instance 1 blue", red, blue, false, blue},
        {"instance 0 blue", blue, red, true, blue},
        {"instance 1 red", blue, red, false, red},
    }};
    ctx.plan(static_cast<int>(comparisons.size()) * 3);
    const double alpha = ctx.alpha();
    std::cout << "integrator_validate: per-instance material binding (two instances, one material each)\n";
    for (const Comparison& comparison : comparisons) {
        const std::array<tools::stats::Welford, 3> mixed = block(comparison.left, comparison.right, comparison.leftBlock);
        const std::array<tools::stats::Welford, 3> uniform = block(comparison.uniform, comparison.uniform, comparison.leftBlock);
        for (std::size_t c = 0; c < 3; ++c) {
            const double difference = mixed[c].mean() - uniform[c].mean();
            const tools::stats::Band band = tools::stats::differenceBand(mixed[c], uniform[c], alpha);
            char detail[192];
            std::snprintf(detail, sizeof(detail), "%s channel %zu: %.5f vs uniform %.5f, difference %+.2e vs +/- %.2e", comparison.name, c,
                          mixed[c].mean(), uniform[c].mean(), difference, band.halfWidth());
            std::cout << "  " << detail << '\n';
            PT_EXPECT(ctx, band.contains(difference), detail);
        }
    }
}

// An emission-only surface returns emission_luminance x emission_color to a camera ray whatever lights the scene: the authored value.
PT_CHECK(emission_returns_luminance_times_colour, Slow, Statistical) {
    constexpr int kEnvWidth = 64;
    constexpr int kEnvHeight = 32;
    const glm::vec3 colour(0.2F, 0.5F, 0.8F);
    constexpr float kLuminance = 2.5F;
    // The emitter's exact mean read: luminance times its colour's D65 upsampling, through the sensor.
    const glm::dvec3 expected = tools::fixtures::expectedSceneRgb(
        [&](const pathtracer::scene::SampledWavelengths& lambda) { return kLuminance * pathtracer::scene::illuminantSpectrum(Rgb(colour), lambda); },
        false);

    TestScene scene = makeTwoInstanceScene(1.0F);
    Material& emitter = scene.instances[0].material;
    emitter.baseWeight = 0.0F;
    emitter.specularWeight = 0.0F;
    emitter.emissionLuminance = kLuminance;
    emitter.emissionColor = Rgb(colour);
    std::optional<EmbreeAccel> accel = EmbreeAccel::build(scene.worldTriangles);
    if (!accel.has_value()) {
        finish(ctx, false, "failed to build the Embree two-instance scene");
        return;
    }
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    const PathTraceSettings settings = perReplicate(makeSettings(1, 999));
    const EnvironmentMap black = tools::fixtures::makeEnvironment(
        kEnvWidth, kEnvHeight, std::vector<float>(static_cast<std::size_t>(kEnvWidth) * kEnvHeight * pathtracer::gfx::kRgbChannels, 0.0F));
    const EnvironmentMap uniform = makeUniformEnvironment();
    ctx.plan(5);
    const double t = tools::stats::studentTTwoSided(ctx.alpha(), tools::stats::kReplicates - 1);
    const auto blockAt = [&](const TestScene& variant, const EnvironmentMap& env, std::uint32_t scramble) {
        return glm::dvec3(regionMean(renderPass(variant, env, settings, *accel, pool, true, scramble).beauty, 2, 6, 6, 10));
    };

    // A clear coat absorbs nothing and withholds its reflection, 1 - F(mu_o) when smooth; a tinted one also absorbs, never adds light.
    TestScene clear = scene;
    clear.instances[0].material.coatWeight = 1.0F;
    TestScene tinted = scene;
    tinted.instances[0].material.coatWeight = 0.5F;
    tinted.instances[0].material.coatColor = Rgb(0.25F, 0.5F, 0.81F);
    TestScene fuzzy = scene;
    fuzzy.instances[0].material.fuzzWeight = 1.0F;
    // Paired at one scramble per replicate: each pair draws the same wavelengths, so its ratio isolates the layer's factor.
    tools::stats::Welford clearRatio;
    tools::stats::Welford clearTint;
    tools::stats::Welford fuzzTint;
    bool tintDims = true;
    bool fuzzDims = true;
    const std::uint64_t seed = ctx.subSeed("layers");
    for (int r = 0; r < tools::stats::kReplicates; ++r) {
        const auto scramble = static_cast<std::uint32_t>(seed + static_cast<std::uint64_t>(r));
        const glm::dvec3 open = blockAt(scene, black, scramble);
        const glm::dvec3 coated = blockAt(clear, black, scramble) / open;
        const glm::dvec3 tint = blockAt(tinted, black, scramble) / open;
        const glm::dvec3 fuzz = blockAt(fuzzy, black, scramble) / open;
        clearRatio.add(coated.x);
        clearTint.add(coated.x - coated.z);
        fuzzTint.add(fuzz.x - fuzz.z);
        tintDims = tintDims && glm::all(glm::lessThan(tint, glm::dvec3(1.0))) && glm::all(glm::greaterThan(tint, glm::dvec3(0.5)));
        fuzzDims = fuzzDims && glm::all(glm::lessThan(fuzz, glm::dvec3(1.0))) && glm::all(glm::greaterThan(fuzz, glm::dvec3(0.0)));
    }
    // One untinted factor between 1 - F at normal incidence and 1 - F at the 36x24 mm film corner's obliquity, which bounds every pixel.
    const float cornerMu = kFocalLengthMm / std::sqrt((kFocalLengthMm * kFocalLengthMm) + (18.0F * 18.0F) + (12.0F * 12.0F));
    const pathtracer::scene::OpenPbrInputs<pathtracer::scene::Constant> defaults{};
    const float coatIor = defaults.coatIor;  // the clear coat keeps the default
    const double ratioHalf = t * clearRatio.standardError();
    PT_EXPECT(ctx, std::abs(clearTint.mean()) <= t * clearTint.standardError() &&
                       clearRatio.mean() <= 1.0 - pathtracer::scene::fresnelDielectric(1.0F, 1.0F, coatIor) + ratioHalf &&
                       clearRatio.mean() >= 1.0 - pathtracer::scene::fresnelDielectric(cornerMu, 1.0F, coatIor) - ratioHalf,
              "a clear coat must dim emission by its own untinted reflection alone, 1 - F(mu_o)");
    PT_EXPECT(ctx, tintDims, "a half-weight tinted coat must dim emission, by at most its weight: (1-C) + C*T with 0 < T < 1");
    // The fuzz withholds what it reflects, 1 - F E_fuzz, untinted: a white fuzz dims emission evenly and never to black.
    PT_EXPECT(ctx, fuzzDims && std::abs(fuzzTint.mean()) <= t * fuzzTint.standardError(),
              "a white fuzz must dim emission by one untinted factor, 1 - F E_fuzz");
    for (const auto& [name, env] : {std::pair{"black", &black}, std::pair{"uniform L0=1", &uniform}}) {
        const std::array<tools::stats::Welford, 3> read = replicatedChannels(ctx.subSeed(name), [&](std::uint32_t scramble) {
            return glm::vec3(blockAt(scene, *env, scramble));
        });
        bool within = true;
        for (std::size_t c = 0; c < 3; ++c) {
            within = within && std::abs(read[c].mean() - expected[c]) <= t * read[c].standardError();
        }
        char detail[288];
        std::snprintf(detail, sizeof(detail),
                      "%s environment: emitter read (%.5f, %.5f, %.5f), expected luminance x colour (%.5f, %.5f, %.5f) "
                      "-- lighting reached a surface with no BSDF",
                      name, read[0].mean(), read[1].mean(), read[2].mean(), expected.x, expected.y, expected.z);
        std::cout << "  " << detail << '\n';
        PT_EXPECT(ctx, within, detail);
    }
}

// Furnace equivalence: a floor under an emitting ceiling of radiance L0 and a uniform-L0 sky sees L0 everywhere, as under the sky alone.
PT_CHECK(emission_reaches_indirect, Slow, Statistical) {
    // Above the camera's z=5, so primary rays reach the floor; the floor then sees the ceiling over all but its grazing horizon.
    constexpr float kCeilingHeight = 10.0F;
    TestScene enclosed = makeQuadScene(1.0F);
    const glm::vec3 down(0.0F, 0.0F, -1.0F);
    const glm::vec4 tangent(1.0F, 0.0F, 0.0F, 1.0F);
    const auto vertex = [&](float x, float y) {
        return ShadingVertex{glm::vec3(x, y, kCeilingHeight), down, glm::vec2(0.5F, 0.5F), tangent};
    };
    // Wound clockwise as seen from +Z so geometricNormalOf gives (0,0,-1), facing the floor.
    const ShadingVertex c0 = vertex(-kQuadExtent, -kQuadExtent);
    const ShadingVertex c1 = vertex(kQuadExtent, -kQuadExtent);
    const ShadingVertex c2 = vertex(kQuadExtent, kQuadExtent);
    const ShadingVertex c3 = vertex(-kQuadExtent, kQuadExtent);
    enclosed.worldTriangles.push_back(Triangle{c0.position, c3.position, c2.position});
    enclosed.worldTriangles.push_back(Triangle{c0.position, c2.position, c1.position});
    enclosed.triangles.world.push_back(ShadingTriangle{c0, c3, c2, 1});
    enclosed.triangles.world.push_back(ShadingTriangle{c0, c2, c1, 1});
    // Emission alone, white at luminance 1, matching the sky's L0 = 1.
    Material ceiling;
    ceiling.baseWeight = 0.0F;
    ceiling.specularWeight = 0.0F;
    ceiling.emissionLuminance = 1.0F;
    enclosed.instances.push_back(MeshInstance{ceiling, glm::mat4(1.0F), ""});
    const TestScene open = makeQuadScene(1.0F);

    std::optional<EmbreeAccel> enclosedAccel = EmbreeAccel::build(enclosed.worldTriangles);
    std::optional<EmbreeAccel> openAccel = EmbreeAccel::build(open.worldTriangles);
    if (!enclosedAccel.has_value() || !openAccel.has_value()) {
        finish(ctx, false, "failed to build the Embree furnace scenes");
        return;
    }
    const EnvironmentMap env = makeUniformEnvironment();
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    const PathTraceSettings settings = perReplicate(makeSettings(1, 999));

    const std::uint64_t rowSeed = ctx.subSeed("emitting ceiling");
    tools::stats::Welford enclosedMean;
    tools::stats::Welford openMean;
    for (int r = 0; r < tools::stats::kReplicates; ++r) {
        // Disjoint seeds keep the two estimators independent, as differenceBand assumes.
        const auto seed = static_cast<std::uint32_t>(rowSeed + r);
        const glm::vec3 a = regionMean(
            renderPass(enclosed, env, settings, *enclosedAccel, pool, true, seed).beauty, 0, 0,
            kImageSize, kImageSize);
        const glm::vec3 b = regionMean(renderPass(open, env, settings, *openAccel, pool, true,
                                                  seed + tools::stats::kReplicates).beauty,
                                       0, 0, kImageSize, kImageSize);
        enclosedMean.add(pathtracer::scene::luminance(Rgb(a)));
        openMean.add(pathtracer::scene::luminance(Rgb(b)));
    }
    const double difference = enclosedMean.mean() - openMean.mean();
    ctx.plan(1);
    const tools::stats::Band band = tools::stats::differenceBand(enclosedMean, openMean, ctx.alpha());
    char detail[320];
    std::snprintf(detail, sizeof(detail),
                  "emitting ceiling %.5f, open sky %.5f, difference %+.3e vs +/-%.3e -- below means indirect rays miss the "
                  "surface emission, above means NEE double-counts it",
                  enclosedMean.mean(), openMean.mean(), difference, band.halfWidth());
    std::cout << "integrator_validate: " << detail << '\n';
    PT_EXPECT(ctx, band.contains(difference), detail);
}

// Every OpenPBR input of two materials equal, compared bitwise as the binding copies them.
bool sameMaterial(const Material& a, const Material& b) {
    bool same = true;
    forEachInput([&](const InputSpec&, const auto& x, const auto& y) { same = same && x == y; }, a, b);
    return same;
}

// Material binding: applySceneMaterials gives every instance materialPath's constants and a named node its override, atomically.
PT_CHECK(material_binding_resolution, Fast, Exact) {
    const std::string assetRoot = ASSET_ROOT_DIR;
    const std::optional<pathtracer::config::MaterialConfig> clay = pathtracer::config::loadMaterialConfig(assetRoot + "/materials/clay.json", assetRoot);
    const std::optional<pathtracer::config::MaterialConfig> glass = pathtracer::config::loadMaterialConfig(assetRoot + "/materials/glass.json", assetRoot);
    ctx.plan(9);
    PT_EXPECT(ctx, clay.has_value() && glass.has_value(), "materials/clay.json or materials/glass.json failed to load");
    if (!clay.has_value() || !glass.has_value()) {
        return;
    }
    const Material clayMaterial = pathtracer::scene::materialOf(*clay, clay->randomCheckers, clay->measuredData);
    const Material glassMaterial = pathtracer::scene::materialOf(*glass, glass->randomCheckers, glass->measuredData);
    // Non-vacuity: two shipped materials that resolved alike would let a dropped override pass unseen.
    PT_EXPECT(ctx, !sameMaterial(clayMaterial, glassMaterial), "clay.json and glass.json resolve to the same inputs");

    const auto makeInstances = [] {
        return std::vector<MeshInstance>{MeshInstance{makeMaterial(1.0F), glm::mat4(1.0F), "alpha"},
                                         MeshInstance{makeMaterial(1.0F), glm::mat4(1.0F), "beta"},
                                         MeshInstance{makeMaterial(1.0F), glm::mat4(1.0F), "gamma"}};
    };
    std::vector<MeshInstance> instances = makeInstances();
    const bool applied =
        pathtracer::scene::applySceneMaterials(instances, "materials/clay.json", {{"beta", "materials/glass.json"}}, assetRoot);
    PT_EXPECT(ctx, applied && sameMaterial(instances[1].material, glassMaterial), "the override keyed on 'beta' did not reach instance 1");
    PT_EXPECT(ctx, applied && sameMaterial(instances[0].material, clayMaterial) && sameMaterial(instances[2].material, clayMaterial),
              "an instance not named by the override lost materialPath's constants");
    // An inline material binds to its node beside a path override, as its own constants rather than any file's.
    std::vector<MeshInstance> mixed = makeInstances();
    const bool mixedApplied =
        pathtracer::scene::applySceneMaterials(mixed, "materials/clay.json", {{"beta", "materials/glass.json"}, {"gamma", *glass}}, assetRoot);
    PT_EXPECT(ctx, mixedApplied && sameMaterial(mixed[1].material, glassMaterial) && sameMaterial(mixed[2].material, glassMaterial) &&
                       sameMaterial(mixed[0].material, clayMaterial),
              "an inline override did not bind its own constants beside a path override");

    // Every rejection path, each leaving the instances untouched: a scene that renders the wrong material is worse than one that refuses.
    std::cout << "  the stderr diagnostics below are expected: they are the function under test refusing a bad scene\n";
    std::vector<MeshInstance> untouched = makeInstances();
    PT_EXPECT(ctx, !pathtracer::scene::applySceneMaterials(untouched, "materials/clay.json", {{"delta", "materials/glass.json"}}, assetRoot),
              "an override key matching no instance name was accepted");
    PT_EXPECT(ctx, !pathtracer::scene::applySceneMaterials(untouched, "materials/clay.json", {{"beta", "materials/does_not_exist.json"}},
                                                           assetRoot),
              "an override naming an unloadable material file was accepted");
    PT_EXPECT(ctx,
              !pathtracer::scene::applySceneMaterials(untouched, "materials/does_not_exist.json", {}, assetRoot) &&
                  sameMaterial(untouched[0].material, makeMaterial(1.0F)),
              "an unloadable materialPath was accepted, or a rejected scene still changed an instance");
    // A measured input is its data at every uv: a texture would change its RGB and leave its spectrum, so binding one is refused.
    std::vector<MeshInstance> measured = makeInstances();
    const bool goldApplied = pathtracer::scene::applySceneMaterials(measured, "materials/gold.json", {}, assetRoot);
    PT_EXPECT(ctx,
              goldApplied && !pathtracer::scene::bindSceneTextures(measured, {{"alpha", {{"base_color", {.path = "textures/macbeth.exr"}}}}},
                                                                   assetRoot),
              "a texture over gold's measured base_color was accepted");
}

// markCasters marks the named smooth all-delta nodes; it refuses, touching nothing, an unknown name or a surface no chain bends through.
PT_CHECK(caster_marking, Fast, Exact) {
    const std::string assetRoot = ASSET_ROOT_DIR;
    const auto makeInstances = [&] {
        std::vector<MeshInstance> instances{MeshInstance{makeMaterial(1.0F), glm::mat4(1.0F), "alpha"},
                                            MeshInstance{makeMaterial(1.0F), glm::mat4(1.0F), "beta"},
                                            MeshInstance{makeMaterial(1.0F), glm::mat4(1.0F), "gamma"}};
        static_cast<void>(pathtracer::scene::applySceneMaterials(instances, "materials/clay.json",
                                                                 {{"beta", "materials/glass.json"}, {"gamma", "materials/chrome.json"}}, assetRoot));
        return instances;
    };
    const auto marked = [](const std::vector<MeshInstance>& instances) {
        return std::count_if(instances.begin(), instances.end(), [](const MeshInstance& instance) { return instance.caster; });
    };
    ctx.plan(6);
    std::vector<MeshInstance> instances = makeInstances();
    PT_EXPECT(ctx, pathtracer::scene::markCasters(instances, {"beta"}) && instances[1].caster && marked(instances) == 1,
              "glass.json, smooth BK7, was not marked a caster alone");
    std::cout << "  the stderr diagnostics below are expected: they are the function under test refusing a bad scene\n";
    std::vector<MeshInstance> untouched = makeInstances();
    PT_EXPECT(ctx, !pathtracer::scene::markCasters(untouched, {"beta", "delta"}) && marked(untouched) == 0,
              "a caster name matching no instance was accepted, or the refusal still marked one");
    PT_EXPECT(ctx, !pathtracer::scene::markCasters(untouched, {"alpha"}), "clay, a diffuse base, was accepted as a caster");
    PT_EXPECT(ctx, !pathtracer::scene::markCasters(untouched, {"gamma"}), "chrome at roughness 0.05 was accepted as a caster");
    untouched[1].material.specularIor = pathtracer::scene::RandomChecker{1.0F, 0U};
    PT_EXPECT(ctx, !pathtracer::scene::markCasters(untouched, {"beta"}), "glass with a textured specular_ior was accepted as a caster");
    PT_EXPECT(ctx, marked(untouched) == 0, "a refused scene still marked an instance");
}

// buildLights places a centred quad emitting local -Z by sceneTransform * T * Rz * Ry * Rx, its edges w and h, perpendicular.
PT_CHECK(quad_light_placement, Fast, Exact) {
    struct Case {
        const char* name;
        pathtracer::config::LightConfig light;
        glm::mat4 sceneTransform;
        glm::vec3 expectedNormal;
    };
    const auto light = [](glm::vec3 position, glm::vec3 rotation, glm::vec2 size) {
        return pathtracer::config::LightConfig{position, rotation, pathtracer::config::QuadShape{size}, pathtracer::scene::rgbEmission(Rgb(1.0F)), pathtracer::config::Luminance{1.0F}};
    };
    const glm::mat4 identity(1.0F);
    const glm::mat4 sceneMoved = glm::translate(identity, glm::vec3(1.0F, 2.0F, 3.0F)) *
                                 glm::rotate(identity, glm::radians(90.0F), glm::vec3(0.0F, 1.0F, 0.0F));
    const std::vector<Case> cases = {
        {"rest pose", light({0.1F, 0.2F, 0.3F}, {0.0F, 0.0F, 0.0F}, {0.4F, 0.2F}), identity, {0.0F, 0.0F, -1.0F}},
        {"ceiling, Rx(-90)", light({0.0F, 0.49F, 0.0F}, {-90.0F, 0.0F, 0.0F}, {0.3F, 0.3F}), identity, {0.0F, -1.0F, 0.0F}},
        // X before Y gives +Y; Y before X would give -X, so this row pins the Euler order.
        {"Rx(90) then Ry(90)", light({0.0F, 0.0F, 0.0F}, {90.0F, 90.0F, 0.0F}, {0.5F, 0.25F}), identity, {0.0F, 1.0F, 0.0F}},
        // Ry(90) takes -Z to -X, then Rz(90) to -Y; Z before Y would give -X, so this row pins Y's and Z's sense and their order.
        {"Ry(90) then Rz(90)", light({0.0F, 0.0F, 0.0F}, {0.0F, 90.0F, 90.0F}, {0.5F, 0.25F}), identity, {0.0F, -1.0F, 0.0F}},
        {"under a moved scene root", light({0.0F, 0.0F, 0.0F}, {0.0F, 0.0F, 0.0F}, {0.3F, 0.6F}), sceneMoved, {-1.0F, 0.0F, 0.0F}},
    };
    // Higham's gamma_n, n = 8 chained 4-term products, at coordinate magnitude <= 4; eps, not u = eps/2, also covers sin/cos's ulp.
    constexpr float kTolerance = 8.0F * 4.0F * std::numeric_limits<float>::epsilon() * 4.0F;
    const auto placeQuad = [](const pathtracer::config::LightConfig& config, const glm::mat4& sceneTransform) {
        return std::get<pathtracer::scene::QuadLight>(pathtracer::scene::buildLights({config}, sceneTransform, "")->front());
    };

    ctx.plan(static_cast<int>(cases.size()) + 1);
    for (const Case& testCase : cases) {
        const pathtracer::scene::QuadLight quad = placeQuad(testCase.light, testCase.sceneTransform);
        const glm::vec2 size = std::get<pathtracer::config::QuadShape>(testCase.light.shape).size;
        const glm::vec3 centre = quad.origin + (0.5F * quad.edge0) + (0.5F * quad.edge1);
        const glm::vec3 expectedCentre = glm::vec3(testCase.sceneTransform * glm::vec4(testCase.light.position, 1.0F));
        const float centreError = glm::length(centre - expectedCentre);
        const float normalError = glm::length(quad.normal - testCase.expectedNormal);
        const float widthError = std::fabs(glm::length(quad.edge0) - size.x);
        const float heightError = std::fabs(glm::length(quad.edge1) - size.y);
        const float skew = std::fabs(glm::dot(quad.edge0, quad.edge1));
        const float maxError = std::max({centreError, normalError, widthError, heightError, skew});
        char detail[288];
        std::snprintf(detail, sizeof(detail),
                      "%s: centre error %.3e, normal (%.6f, %.6f, %.6f) error %.3e, width/height error %.3e/%.3e, edge dot %.3e "
                      "vs %.3e",
                      testCase.name, centreError, quad.normal.x, quad.normal.y, quad.normal.z, normalError, widthError,
                      heightError, skew, kTolerance);
        std::cout << "  " << detail << '\n';
        PT_EXPECT(ctx, maxError <= kTolerance, detail);
    }

    // The shipped cornell light must reproduce the retired corner-authored quad it replaced, corner and both edges.
    const pathtracer::scene::QuadLight ceiling = placeQuad(cases[1].light, identity);
    const float migrationError = std::max({glm::length(ceiling.origin - glm::vec3(-0.15F, 0.49F, -0.15F)),
                                           glm::length(ceiling.edge0 - glm::vec3(0.3F, 0.0F, 0.0F)),
                                           glm::length(ceiling.edge1 - glm::vec3(0.0F, 0.0F, 0.3F))});
    char detail[160];
    std::snprintf(detail, sizeof(detail), "ceiling light vs the retired corner (-0.15, 0.49, -0.15) + edges: max error %.3e vs %.3e",
                  migrationError, kTolerance);
    std::cout << "  " << detail << '\n';
    PT_EXPECT(ctx, migrationError <= kTolerance, detail);
}

// Lumens resolve per side over the placed area, L = Phi / (pi A sides): a quad's edges, pi r^2, 4 pi r^2, or a mesh's summed triangles.
PT_CHECK(lumens_resolve_over_the_placed_area, Fast, Exact) {
    constexpr float kLumens = 800.0F;
    // A rigid placement leaves areas as authored, so only the cross product's and radius' roundings stand between the two sides.
    constexpr double kTolerance = 8.0 * std::numeric_limits<float>::epsilon();
    const glm::mat4 sceneMoved = glm::translate(glm::mat4(1.0F), glm::vec3(1.0F, 2.0F, 3.0F)) *
                                 glm::rotate(glm::mat4(1.0F), glm::radians(37.0F), glm::vec3(0.0F, 1.0F, 0.0F));
    using Shape = std::variant<pathtracer::config::QuadShape, pathtracer::config::DiskShape, pathtracer::config::SphereShape,
                               pathtracer::config::MeshShape>;
    const auto config = [](Shape shape, std::variant<pathtracer::config::Luminance, pathtracer::config::LuminousFlux> emission,
                           bool twoSided) {
        return pathtracer::config::LightConfig{glm::vec3(0.5F, -0.25F, 2.0F), glm::vec3(-90.0F, 20.0F, 0.0F), shape, pathtracer::scene::rgbEmission(Rgb(1.0F)), emission,
                                               twoSided};
    };
    struct Row {
        const char* name;
        pathtracer::config::LightConfig light;
        double area;
        double sides;
    };
    const std::vector<Row> rows = {
        {"quad 2 x 0.5", config(pathtracer::config::QuadShape{{2.0F, 0.5F}}, pathtracer::config::LuminousFlux{kLumens}, false), 1.0, 1.0},
        {"two-sided quad 2 x 0.5", config(pathtracer::config::QuadShape{{2.0F, 0.5F}}, pathtracer::config::LuminousFlux{kLumens}, true), 1.0,
         2.0},
        {"disk r 0.25", config(pathtracer::config::DiskShape{0.25F}, pathtracer::config::LuminousFlux{kLumens}, false),
         std::numbers::pi / 16.0, 1.0},
        {"sphere r 0.5", config(pathtracer::config::SphereShape{0.5F}, pathtracer::config::LuminousFlux{kLumens}, false), std::numbers::pi, 1.0},
    };
    ctx.plan(static_cast<int>(rows.size()) + 2);
    for (const Row& row : rows) {
        const std::optional<std::vector<pathtracer::scene::AreaLight>> placed = pathtracer::scene::buildLights({row.light}, sceneMoved, "");
        const float luminance = placed ? std::visit([](const auto& light) { return light.radiance.luminance(); }, placed->front()) : 0.0F;
        const double expected = kLumens / (std::numbers::pi * row.area * row.sides);
        PT_EXPECT(ctx, std::abs(luminance - expected) <= kTolerance * expected,
                  std::string(row.name) + ": " + std::to_string(luminance) + " cd/m^2 from 800 lm, expected " + std::to_string(expected));
    }
    // A mesh's area is MeshLight's own sum: two triangles tiling a 2 x 3 rectangle.
    const std::vector<Triangle> rectangle{{glm::vec3(0.0F), glm::vec3(2.0F, 0.0F, 0.0F), glm::vec3(2.0F, 3.0F, 0.0F)},
                                          {glm::vec3(0.0F), glm::vec3(2.0F, 3.0F, 0.0F), glm::vec3(0.0F, 3.0F, 0.0F)}};
    const pathtracer::scene::MeshLight mesh(rectangle, tools::fixtures::greyEmission(1.0F), false);
    const float meshLuminance = pathtracer::scene::emittedLuminance(
        config(pathtracer::config::MeshShape{"m.gltf"}, pathtracer::config::LuminousFlux{kLumens}, false), mesh);
    const double meshExpected = kLumens / (std::numbers::pi * 6.0);
    PT_EXPECT(ctx, std::abs(meshLuminance - meshExpected) <= kTolerance * meshExpected,
              "a 6 m^2 mesh at 800 lm resolved to " + std::to_string(meshLuminance) + " cd/m^2, expected " + std::to_string(meshExpected));
    // A luminance passes through exactly, whatever the area.
    const std::optional<std::vector<pathtracer::scene::AreaLight>> direct = pathtracer::scene::buildLights(
        {config(pathtracer::config::QuadShape{{2.0F, 0.5F}}, pathtracer::config::Luminance{5.0F}, true)}, sceneMoved, "");
    PT_EXPECT(ctx, direct && std::abs(std::get<pathtracer::scene::QuadLight>(direct->front()).radiance.luminance() - 5.0F) <= kTolerance * 5.0F,
              "a 5 cd/m^2 light did not emit 5 cd/m^2");
}

// Disk and sphere centre on sceneTransform * position with the quad's frame: the disk emits along local -Z, its tangents +X and -Y.
PT_CHECK(disk_and_sphere_light_placement, Fast, Exact) {
    const glm::mat4 sceneMoved = glm::translate(glm::mat4(1.0F), glm::vec3(1.0F, 2.0F, 3.0F)) *
                                 glm::rotate(glm::mat4(1.0F), glm::radians(90.0F), glm::vec3(0.0F, 1.0F, 0.0F));
    const glm::vec3 position(0.25F, -0.5F, 0.75F);
    const glm::vec3 rotation(-90.0F, 30.0F, 0.0F);
    const std::vector<pathtracer::config::LightConfig> configs = {
        {position, rotation, pathtracer::config::DiskShape{0.4F}, pathtracer::scene::rgbEmission(Rgb(1.0F)), pathtracer::config::Luminance{2.0F}, true},
        {position, rotation, pathtracer::config::SphereShape{0.3F}, pathtracer::scene::rgbEmission(Rgb(1.0F)), pathtracer::config::Luminance{2.0F}},
    };
    const std::optional<std::vector<pathtracer::scene::AreaLight>> lights = pathtracer::scene::buildLights(configs, sceneMoved, "");
    const glm::mat4 lightToWorld = sceneMoved * glm::translate(glm::mat4(1.0F), position) * glm::mat4(pathtracer::scene::rotationXyz(rotation));
    const glm::vec3 centre(lightToWorld * glm::vec4(0.0F, 0.0F, 0.0F, 1.0F));
    const glm::mat3 frame(glm::vec3(lightToWorld * glm::vec4(1.0F, 0.0F, 0.0F, 0.0F)), glm::vec3(lightToWorld * glm::vec4(0.0F, -1.0F, 0.0F, 0.0F)),
                          glm::vec3(lightToWorld * glm::vec4(0.0F, 0.0F, -1.0F, 0.0F)));
    // The same products in the same order: the placement is exact against them, so the bound is zero.
    ctx.plan(2);
    const auto* disk = lights ? std::get_if<pathtracer::scene::DiskLight>(&(*lights)[0]) : nullptr;
    const auto* sphere = lights ? std::get_if<pathtracer::scene::SphereLight>(&(*lights)[1]) : nullptr;
    PT_EXPECT(ctx, disk && disk->centre == centre && disk->frame == frame && disk->radius == 0.4F && disk->twoSided &&
                       std::abs(disk->radiance.luminance() - 2.0F) <= 1e-5F * 2.0F,
              "the disk is not centred on its placed origin with frame (+X, -Y, -Z), its radius, side and radiance authored");
    PT_EXPECT(ctx, sphere && sphere->centre == centre && sphere->radius == 0.3F && std::abs(sphere->radiance.luminance() - 2.0F) <= 1e-5F * 2.0F,
              "the sphere is not centred on its placed origin with its authored radius and radiance");
}

// Texture binding: bindSceneTextures fills exactly the named nodes' named inputs, atomically, and rejects every bad entry.
PT_CHECK(texture_binding_resolution, Fast, Exact) {
    const std::filesystem::path root = std::filesystem::temp_directory_path();
    const std::string exr = "engine_integrator_scene_texture.exr";
    const glm::vec3 texel(0.25F, 0.5F, 0.75F);
    const bool written = pathtracer::gfx::writeExr((root / exr).string(),
                                                   {1, 1, pathtracer::gfx::kRgbChannels, {texel.x, texel.y, texel.z}},
                                                   pathtracer::gfx::ImageRole::Colour);
    // "beta" owns two primitives, as a multi-primitive glTF node does: an override must reach both.
    const auto makeInstances = [] {
        return std::vector<MeshInstance>{MeshInstance{makeMaterial(1.0F), glm::mat4(1.0F), "alpha"},
                                         MeshInstance{makeMaterial(1.0F), glm::mat4(1.0F), "beta"},
                                         MeshInstance{makeMaterial(1.0F), glm::mat4(1.0F), "beta"}};
    };
    using pathtracer::config::TextureConfig;
    using pathtracer::scene::bindSceneTextures;
    const std::string assetRoot = root.string();
    const TextureConfig file{exr, std::nullopt, 0, std::nullopt};
    const auto texelOf = [](const TextureHandle* handle) { return pathtracer::gfx::sampleTexture(**handle, glm::vec2(0.5F)); };
    const auto channelsOf = [](const TextureHandle* handle) { return pathtracer::gfx::readTexels(**handle).value().channels; };
    const glm::vec3 rgb = texel;
    // The scalar input holds R alone: had the cache handed it the RGB lookup, its texel would read (0.25, 0.5, 0.75).
    const glm::vec3 red(texel.r, 0.0F, 0.0F);
    // A packed glTF metallic-roughness map binds a scalar input to G: the channel offset reaches the lookup as R.
    const glm::vec3 green(texel.g, 0.0F, 0.0F);

    ctx.plan(27);
    PT_EXPECT(ctx, written, "could not write the override EXR");
    std::vector<MeshInstance> instances = makeInstances();
    const TextureConfig packed{exr, std::nullopt, 1, std::nullopt};
    PT_EXPECT(ctx, bindSceneTextures(instances, {{"beta", {{"base_color", file}, {"specular_roughness", file}, {"base_metalness", packed}}}}, assetRoot),
              "a valid override was rejected");
    const TextureHandle* baseColor1 = std::get_if<TextureHandle>(&instances[1].material.baseColor);
    const TextureHandle* baseColor2 = std::get_if<TextureHandle>(&instances[2].material.baseColor);
    const TextureHandle* roughness1 = std::get_if<TextureHandle>(&instances[1].material.specularRoughness);
    const TextureHandle* roughness2 = std::get_if<TextureHandle>(&instances[2].material.specularRoughness);
    const TextureHandle* metalness1 = std::get_if<TextureHandle>(&instances[1].material.baseMetalness);
    PT_EXPECT(ctx, baseColor1 && baseColor2 && texelOf(baseColor1) == rgb && texelOf(baseColor2) == rgb,
              "base_color did not reach both of beta's primitives");
    PT_EXPECT(ctx, roughness1 && roughness2 && texelOf(roughness1) == red && texelOf(roughness2) == red,
              "specular_roughness did not reach both of beta's primitives as R alone");
    PT_EXPECT(ctx, metalness1 && texelOf(metalness1) == green, "base_metalness bound to channel g did not read G");
    // One file in an RGB and a scalar slot: each must hold its own channel count, not whichever open the cache kept first.
    PT_EXPECT(ctx, baseColor1 && roughness1 && channelsOf(baseColor1) == pathtracer::gfx::kRgbChannels &&
                       channelsOf(roughness1) == pathtracer::gfx::kScalarChannels,
              "a file shared by an RGB and a scalar input was stored at one channel count for both");
    // One open per (file, channel count, role): beta's two primitives must share one texture, not open a 4K file each.
    PT_EXPECT(ctx, baseColor1 && baseColor2 && roughness1 && roughness2 && *baseColor1 == *baseColor2 &&
                       *roughness1 == *roughness2,
              "beta's primitives hold separate copies of one decoded texture");
    // An unbound input stays its constant, not a texture: shading then filters nothing for it.
    PT_EXPECT(ctx, instances[1].material.specularIor == makeMaterial(1.0F).specularIor && !instances[1].material.geometryNormal.map,
              "an unnamed input on an overridden node changed");
    PT_EXPECT(ctx, instances[0].material.baseColor == makeMaterial(1.0F).baseColor, "the override leaked onto alpha, which it does not name");
    // geometry_coat_normal is the coat's own normal input: a bump on it reaches the coat's sources and leaves the base's alone.
    std::vector<MeshInstance> coatBumped = makeInstances();
    PT_EXPECT(ctx, bindSceneTextures(coatBumped, {{"alpha", {{"geometry_coat_normal", TextureConfig{std::nullopt, std::nullopt, 0, pathtracer::config::BumpConfig{exr, 0.01F}}}}}}, assetRoot),
              "a bump on geometry_coat_normal was rejected");
    PT_EXPECT(ctx, coatBumped[0].material.geometryCoatNormal.height && coatBumped[0].material.geometryCoatNormal.heightMetres == 0.01F &&
                       !coatBumped[0].material.geometryNormal.height,
              "geometry_coat_normal's bump did not reach the coat's normal input alone");
    // A frame's normal and tangent inputs bind field by field: neither replaces the other, and the coat's tangent stays the coat's.
    std::vector<MeshInstance> oriented = makeInstances();
    PT_EXPECT(ctx, bindSceneTextures(oriented, {{"alpha", {{"geometry_tangent", file}, {"geometry_normal", file}, {"geometry_coat_tangent", file}}}}, assetRoot),
              "tangent maps beside a normal map were rejected");
    PT_EXPECT(ctx, oriented[0].material.geometryNormal.tangent && oriented[0].material.geometryNormal.map &&
                       oriented[0].material.geometryCoatNormal.tangent && !oriented[0].material.geometryCoatNormal.map,
              "a tangent map displaced its frame's normal map, or the coat's tangent reached the base");

    std::cout << "  the stderr diagnostics below are expected: they are the function under test refusing a bad scene\n";
    std::vector<MeshInstance> untouched = makeInstances();
    PT_EXPECT(ctx, !bindSceneTextures(untouched, {{"delta", {{"base_color", file}}}}, assetRoot), "a key naming no node was accepted");
    // A pre-OpenPBR slot name binds nothing: rejected rather than loading a map no input reads.
    PT_EXPECT(ctx, !bindSceneTextures(untouched, {{"beta", {{"baseColorTexture", file}}}}, assetRoot), "a retired slot name was accepted");
    PT_EXPECT(ctx, !bindSceneTextures(untouched, {{"beta", {{"base_color", TextureConfig{"does_not_exist.exr", std::nullopt, 0, std::nullopt}}}}}, assetRoot),
              "a missing texture file was accepted");
    // A normal map is data: naming a colour space for it asks for a conversion that would corrupt every direction it encodes.
    PT_EXPECT(ctx, !bindSceneTextures(untouched, {{"beta", {{"geometry_normal", TextureConfig{exr, "ACEScg", 0, std::nullopt}}}}}, assetRoot),
              "a colour space on a data input was accepted");
    // A channel picks one of a scalar input's R, G, B; a colour input reads all three, and only a normal input takes a bump.
    PT_EXPECT(ctx, !bindSceneTextures(untouched, {{"beta", {{"base_color", TextureConfig{exr, std::nullopt, 1, std::nullopt}}}}}, assetRoot),
              "a channel on a colour input was accepted");
    PT_EXPECT(ctx, !bindSceneTextures(untouched, {{"beta", {{"base_weight", TextureConfig{exr, std::nullopt, 0, pathtracer::config::BumpConfig{exr, 1.0F}}}}}}, assetRoot),
              "a bump on an input other than a normal input was accepted");
    // A bulk's subsurface is a medium resolved where a path enters it, so a texture on its weight binds as a thin wall's does.
    std::vector<MeshInstance> bulk = makeInstances();
    PT_EXPECT(ctx, bindSceneTextures(bulk, {{"beta", {{"subsurface_weight", file}, {"subsurface_radius", file}}}}, assetRoot) &&
                       std::holds_alternative<TextureHandle>(bulk[1].material.subsurfaceWeight) &&
                       std::holds_alternative<TextureHandle>(bulk[1].material.subsurfaceRadius),
              "a bulk material's subsurface_weight or subsurface_radius texture did not bind");
    // A thin wall has no interior: its subsurface is a sheet the surface shades, and its weight binds the same way.
    std::vector<MeshInstance> sheets = makeInstances();
    for (MeshInstance& instance : sheets) {
        instance.material.geometryThinWalled = true;
    }
    PT_EXPECT(ctx, bindSceneTextures(sheets, {{"beta", {{"subsurface_weight", file}, {"geometry_opacity", file}}}}, assetRoot),
              "subsurface_weight and geometry_opacity textures on a thin wall were rejected");
    PT_EXPECT(ctx, std::holds_alternative<TextureHandle>(sheets[1].material.subsurfaceWeight) &&
                       std::holds_alternative<TextureHandle>(sheets[1].material.geometryOpacity),
              "a thin wall's subsurface_weight or geometry_opacity texture did not bind");
    // MaterialX declares geometry_thin_walled uniform: a texture on it is refused, not read as a constant.
    PT_EXPECT(ctx, !bindSceneTextures(sheets, {{"beta", {{"geometry_thin_walled", file}}}}, assetRoot), "a texture on the uniform geometry_thin_walled was accepted");
    // alpha is valid and sorts first, so a non-atomic implementation would have bound it before beta's missing file failed.
    PT_EXPECT(ctx, !bindSceneTextures(untouched, {{"alpha", {{"base_color", file}}}, {"beta", {{"base_color", TextureConfig{"missing.exr", std::nullopt, 0, std::nullopt}}}}}, assetRoot),
              "a scene with one bad entry was accepted");
    PT_EXPECT(ctx, untouched[0].material.baseColor == makeMaterial(1.0F).baseColor,
              "a rejected scene still rebound alpha: validation must finish before any instance changes");

    // A texel past base_color's [0, 1] is an encoding excursion: bound with a warning, then clamped into the range at every lookup.
    const std::string excursion = "engine_integrator_scene_excursion.exr";
    const std::string nonFinite = "engine_integrator_scene_nonfinite.exr";
    const bool excursionWritten =
        pathtracer::gfx::writeExr((root / excursion).string(), {1, 1, pathtracer::gfx::kRgbChannels, {1.5F, -0.25F, 0.5F}},
                                  pathtracer::gfx::ImageRole::Colour);
    const bool nonFiniteWritten = pathtracer::gfx::writeExr(
        (root / nonFinite).string(), {1, 1, pathtracer::gfx::kRgbChannels, {std::numeric_limits<float>::infinity(), 0.0F, 0.0F}},
        pathtracer::gfx::ImageRole::Colour);
    std::vector<MeshInstance> clamped = makeInstances();
    const bool excursionBound =
        excursionWritten && bindSceneTextures(clamped, {{"alpha", {{"base_color", TextureConfig{excursion, std::nullopt, 0, std::nullopt}}}}}, assetRoot);
    const glm::vec3 resolved = resolveInputs(clamped[0].material, glm::vec2(0.5F), {}, Rgb(1.0F)).baseColor.vec3();
    PT_EXPECT(ctx, excursionBound && resolved == glm::vec3(1.0F, 0.0F, 0.5F), "an out-of-range base_color texel was not clamped into [0, 1]");
    PT_EXPECT(ctx, nonFiniteWritten && !bindSceneTextures(untouched, {{"alpha", {{"base_color", TextureConfig{nonFinite, std::nullopt, 0, std::nullopt}}}}}, assetRoot),
              "a texture with a non-finite texel was bound");
    std::filesystem::remove(root / excursion);
    std::filesystem::remove(root / nonFinite);
    std::filesystem::remove(root / exr);
}

// The five transport buckets are a partition of beauty, not related-looking images: their sum must equal Beauty at every pixel.
PT_CHECK(transport_aov_partition, Slow, Exact) {
    // Relative to beauty, since the absolute scale differs by case; float error over kSamplesPerPixel accumulations sits orders below this.
    constexpr float kTolerance = 1e-4F;

    enum class Geometry { Quad, Corner, Slab };
    struct PartitionCase {
        const char* name;
        Geometry geometry;
        float roughness;
        float metallic;
        float transmission;
        int maxBounces;
        float abbe;  // 0: no dispersion
        bool thinWalled = false;
        float opacity = 1.0F;
        float subsurface = 0.0F;
    };
    // The dispersive row is here because the hero channel is the one mechanism writing different values into channels of one throughput.
    const std::array<PartitionCase, 10> cases{{
        {"quad diffuse (rough 1.0)", Geometry::Quad, 1.0F, 0.0F, 0.0F, 1, 0.0F},
        {"quad glossy dielectric (rough 0.35)", Geometry::Quad, 0.35F, 0.0F, 0.0F, 1, 0.0F},
        {"quad rough metal (rough 0.5)", Geometry::Quad, 0.5F, 1.0F, 0.0F, 2, 0.0F},
        {"corner diffuse (rough 1.0)", Geometry::Corner, 1.0F, 0.0F, 0.0F, 4, 0.0F},
        {"slab smooth glass (rough 0)", Geometry::Slab, 0.0F, 0.0F, 1.0F, 8, 0.0F},
        {"slab rough glass (rough 0.4)", Geometry::Slab, 0.4F, 0.0F, 1.0F, 8, 0.0F},
        {"slab dispersive glass (rough 0.4)", Geometry::Slab, 0.4F, 0.0F, 1.0F, 8, 64.17F},
        // A window's pass-through at bounce 0 is a transmission vertex: what lies behind it sticks to the refraction bucket.
        {"slab of smooth thin windows", Geometry::Slab, 0.0F, 0.0F, 1.0F, 8, 0.0F, true},
        {"half-present quad diffuse (rough 1.0)", Geometry::Quad, 1.0F, 0.0F, 0.0F, 1, 0.0F, false, 0.5F},
        // A walk's boundary NEE and its exit's sky hit are direct Subsurface: a lone slab has nothing for a later bounce to meet.
        {"slab subsurface (rough 0.4)", Geometry::Slab, 0.4F, 0.0F, 0.0F, 4, 0.0F, false, 1.0F, 1.0F},
    }};

    const EnvironmentMap env = makeUniformEnvironment();
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    bool ok = true;

    std::cout << "integrator_validate: transport buckets partition beauty (showSky off)\n";
    for (const PartitionCase& testCase : cases) {
        const TestScene geometry = testCase.geometry == Geometry::Slab     ? makeSlabScene(testCase.roughness, 0.5F)
                                   : testCase.geometry == Geometry::Corner ? makeCornerScene(testCase.roughness)
                                                                           : makeQuadScene(testCase.roughness);
        const TestScene scene = withSurface(geometry, [&](Material& material) {
            material.baseMetalness = testCase.metallic;
            material.transmissionWeight = testCase.transmission;
            material.transmissionDispersionScale = testCase.abbe > 0.0F ? 1.0F : 0.0F;
            material.transmissionDispersionAbbeNumber = testCase.abbe > 0.0F ? testCase.abbe : 20.0F;
            material.geometryThinWalled = testCase.thinWalled;
            material.geometryOpacity = testCase.opacity;
            material.subsurfaceWeight = testCase.subsurface;
            material.subsurfaceRadius = 0.1F;
        });
        std::optional<EmbreeAccel> accel = EmbreeAccel::build(scene.worldTriangles);
        if (!accel.has_value()) {
            std::cerr << "integrator_validate: FAILED to build Embree scene for " << testCase.name << '\n';
            finish(ctx, false, "transport_aov_partition failed; see the rows above");
            return;
        }
        const pathtracer::scene::PathTraceResult result =
            renderPass(scene, env, makeSettings(testCase.maxBounces, 999), *accel, pool, /*showSky=*/false);

        float worstGap = 0.0F;
        float worstBeauty = 0.0F;
        float maxIndirect = 0.0F;
        float maxDirectSubsurface = 0.0F;
        // Every lane is RGB, so one index walks every channel of every texel in step.
        for (std::size_t i = 0; i < result.beauty.texels.size(); ++i) {
            const float beauty = result.beauty.texels[i];
            const float sum = result.directDiffuse.texels[i] + result.indirectDiffuse.texels[i] +
                               result.directSpecular.texels[i] + result.indirectSpecular.texels[i] +
                               result.refraction.texels[i] + result.directVolume.texels[i] + result.indirectVolume.texels[i] +
                               result.directSubsurface.texels[i] + result.indirectSubsurface.texels[i];
            maxDirectSubsurface = std::max(maxDirectSubsurface, result.directSubsurface.texels[i]);
            const float gap = std::fabs(beauty - sum) / std::max(std::fabs(beauty), 1e-3F);
            if (gap > worstGap) {
                worstGap = gap;
                worstBeauty = beauty;
            }
            maxIndirect = std::max({maxIndirect, result.indirectDiffuse.texels[i], result.indirectSpecular.texels[i]});
        }

        std::cout << "  " << testCase.name;
        for (std::size_t pad = std::string(testCase.name).size(); pad < 38; ++pad) {
            std::cout << ' ';
        }
        std::cout << "worst relative gap " << worstGap << "   max indirect " << maxIndirect << '\n';
        // Without the corner a flat quad escapes at bounce 1 and the slab's paths stay transmission-sticky, so both Indirect buckets are 0.
        if (testCase.geometry == Geometry::Corner && maxIndirect <= 0.0F) {
            std::cerr << "integrator_validate: FAILED transport partition coverage -- the corner scene "
                         "produced no Indirect bucket energy, so the identity below is not testing "
                         "them. Check that the wall is being hit by bounce rays.\n";
            ok = false;
        }
        if (testCase.subsurface > 0.0F && !(maxDirectSubsurface > 0.0F)) {
            std::cerr << "integrator_validate: FAILED transport partition coverage -- the subsurface slab produced no Direct "
                         "Subsurface energy, so the identity below is not testing that lane.\n";
            ok = false;
        }
        if (worstGap > kTolerance) {
            std::cerr << "integrator_validate: FAILED transport partition at " << testCase.name
                      << " -- worst pixel is off by " << (worstGap * 100.0F) << "% of its beauty value "
                      << worstBeauty
                      << ". The five buckets must sum to beauty exactly once the background term is "
                         "zeroed; a gap means a contribution is unbucketed, double-bucketed or "
                         "rescaled.\n";
            ok = false;
        }
    }
    finish(ctx, ok, "transport_aov_partition failed; see the rows above");
}

// Appends a QuadLight's two emitting triangles as appendLightGeometry does, so these checks meet a real scene's self-occlusion regime.
void appendQuadEmitter(TestScene& scene, const pathtracer::scene::QuadLight& light, int quadIndex,
                          std::vector<int>& instanceLightIndex) {
    const glm::vec3& normal = light.normal;
    const glm::vec4 tangent(glm::normalize(light.edge0), 1.0F);
    const auto vertex = [&](const glm::vec3& position, glm::vec2 uv) {
        return ShadingVertex{position, normal, uv, tangent};
    };
    const ShadingVertex p00 = vertex(light.origin, glm::vec2(0.0F, 0.0F));
    const ShadingVertex p10 = vertex(light.origin + light.edge0, glm::vec2(1.0F, 0.0F));
    const ShadingVertex p01 = vertex(light.origin + light.edge1, glm::vec2(0.0F, 1.0F));
    const ShadingVertex p11 = vertex(light.origin + light.edge0 + light.edge1, glm::vec2(1.0F, 1.0F));
    const int instanceIndex = static_cast<int>(scene.instances.size());
    scene.worldTriangles.push_back(Triangle{p00.position, p10.position, p11.position});
    scene.worldTriangles.push_back(Triangle{p00.position, p11.position, p01.position});
    scene.triangles.world.push_back(ShadingTriangle{p00, p10, p11, instanceIndex});
    scene.triangles.world.push_back(ShadingTriangle{p00, p11, p01, instanceIndex});
    scene.instances.push_back(
        MeshInstance{makeMaterial(1.0F), glm::mat4(1.0F), "light"});
    instanceLightIndex.push_back(quadIndex);
}

// Like renderPass, for scenes carrying real light-set state: an explicit environment pointer and emitters, drawn by NEE or not.
pathtracer::scene::PathTraceResult renderPassWithLights(const TestScene& scene,
                                                     const std::vector<int>& instanceLightIndex,
                                                     const std::vector<pathtracer::scene::AreaLight>& quads,
                                                     const EnvironmentMap* env,
                                                     const PathTraceSettings& settings,
                                                     EmbreeAccel& accel, pathtracer::scene::ThreadPool& pool,
                                                     bool showSky, std::uint32_t scrambleSeed = 7U, const Camera& camera = makeCamera(),
                                                     int width = kImageSize, int height = kImageSize,
                                                     pathtracer::scene::PathGuide* sharedGuide = nullptr, bool drawn = true) {
    const std::atomic<std::uint64_t> generation{1};
    pathtracer::scene::PathTraceResult result = pathtracer::scene::makePathTraceResult(width, height, settings.replicates);
    const tools::fixtures::SceneLights lights(env, quads, scene.triangles, scene.instances, instanceLightIndex, drawn);
    pathtracer::debug::PassStats stats;  // required by renderPathTraced; this tool checks radiance, not throughput
    // A guide of its own unless one is shared, which then trains on this pass and draws from what earlier ones taught it.
    pathtracer::scene::PathGuide ownGuide;
    pathtracer::scene::renderPathTraced(camera, accel, scene.triangles, scene.instances,
                                     instanceLightIndex, lights.set, pathtracer::scene::VolumeSet{},
                                     sharedGuide != nullptr ? *sharedGuide : ownGuide, width, height,
                                     pathtracer::scene::allTexels(width, height), showSky,
                                     settings, scrambleSeed, /*sampleBase=*/0,
                                     /*sampleCount=*/settings.samplesPerPass, generation,
                                     /*requestedGeneration=*/1U, pool, stats, result);
    return result;
}

// The plane through a triangle's float vertices in double: products of floats are exact there, so only the final sums round, at 2^-53.
double signedDistance(const ShadingTriangle& tri, const glm::dvec3& point) {
    const glm::dvec3 p0(tri.v0.position);
    const glm::dvec3 normal = glm::normalize(glm::cross(glm::dvec3(tri.v1.position) - p0, glm::dvec3(tri.v2.position) - p0));
    return glm::dot(normal, point - p0);
}

// Every spawned origin clears its own face on the side asked for, at any scale or offset from the origin, by no more than its bound.
PT_CHECK(spawn_origin_clears_its_plane, Fast, Exact) {
    constexpr double kUnitRoundoff = std::numeric_limits<float>::epsilon() * 0.5;
    const auto gamma = [](int n) { return (n * kUnitRoundoff) / (1.0 - (n * kUnitRoundoff)); };
    constexpr int kSamplesPerTriangle = 8;

    std::vector<ShadingTriangle> unitTriangles = makeSphereScene(0.0F).triangles.world;
    const std::vector<ShadingTriangle> coarse = makeSphereScene(0.0F, 32, 16).triangles.world;
    unitTriangles.insert(unitTriangles.end(), coarse.begin(), coarse.end());
    // A sliver 1e4 times longer than high, its vertex normals tilted 17 degrees apart so the terminator lift is live on either side.
    const glm::vec4 tangent(1.0F, 0.0F, 0.0F, 1.0F);
    const auto vertexAt = [&](glm::vec3 position, glm::vec3 normal) {
        return ShadingVertex{position, glm::normalize(normal), glm::vec2(0.0F), tangent};
    };
    unitTriangles.push_back(ShadingTriangle{vertexAt({0.0F, 0.0F, 0.0F}, {-0.3F, 0.0F, 1.0F}),
                                            vertexAt({1.0F, 0.0F, 0.0F}, {0.3F, 0.0F, 1.0F}),
                                            vertexAt({0.5F, 1e-4F, 0.0F}, {0.0F, 0.3F, 1.0F}), 0});
    // Scan folds: vertex normals behind the face and in its plane, which sank the old lift's origin and slid it under neighbours.
    unitTriangles.push_back(ShadingTriangle{vertexAt({0.0F, 0.0F, 0.0F}, {0.3F, 0.0F, -1.0F}),
                                            vertexAt({1.0F, 0.0F, 0.0F}, {-1.0F, 0.0F, 0.0F}),
                                            vertexAt({0.3F, 1.0F, 0.0F}, {0.0F, -1.0F, 0.2F}), 0});
    std::mt19937_64 rng(ctx.subSeed("barycentrics"));
    std::uniform_real_distribution<float> unit(0.0F, 1.0F);
    std::normal_distribution<float> gauss;
    // Random triangles with vertex normals uniform over the sphere: every relation of n_i to the face, folded ones half the time.
    const auto sphereDirection = [&] { return glm::vec3(gauss(rng), gauss(rng), gauss(rng)); };
    for (int t = 0; t < 64; ++t) {
        const ShadingVertex a = vertexAt(sphereDirection(), sphereDirection());
        const ShadingVertex b = vertexAt(sphereDirection(), sphereDirection());
        unitTriangles.push_back(ShadingTriangle{a, b, vertexAt(sphereDirection(), sphereDirection()), 0});
    }

    // Powers of two scale exactly; the translations are not representable sums, so every vertex rounds.
    const std::array<int, 5> exponents = {-20, -10, 0, 10, 20};
    const std::array<glm::vec3, 2> translations = {glm::vec3(0.0F), glm::vec3(1000.37F, -73.1F, 4.9e3F)};

    std::uint64_t spawned = 0;
    std::uint64_t wrongSide = 0;
    std::uint64_t overshoot = 0;
    std::uint64_t offPrism = 0;
    double worstRatio = 0.0;
    for (int exponent : exponents) {
        const float scale = std::ldexp(1.0F, exponent);
        for (const glm::vec3& translation : translations) {
            for (const ShadingTriangle& unitTriangle : unitTriangles) {
                ShadingTriangle tri = unitTriangle;
                for (ShadingVertex* vertex : {&tri.v0, &tri.v1, &tri.v2}) {
                    vertex->position = (vertex->position * scale) + (translation * scale);
                }
                const glm::vec3 geoNormal = pathtracer::scene::geometricNormalOf(tri);
                const glm::dvec3 normalD = glm::normalize(glm::dvec3(geoNormal));
                for (int s = 0; s < kSamplesPerTriangle; ++s) {
                    // The vertices and an edge midpoint, then uniform over the triangle by the square-root map.
                    const std::array<glm::vec2, 4> corners = {glm::vec2(0.0F), glm::vec2(1.0F, 0.0F), glm::vec2(0.0F, 1.0F),
                                                              glm::vec2(0.5F, 0.5F)};
                    glm::vec2 uv = s < 4 ? corners[s] : glm::vec2(0.0F);
                    if (s >= 4) {
                        const float root = std::sqrt(unit(rng));
                        const float t = unit(rng);
                        uv = glm::vec2(root * (1.0F - t), root * t);
                    }
                    const double u = uv.x;
                    const double v = uv.y;
                    const double w = 1.0 - u - v;
                    const glm::dvec3 flat = (w * glm::dvec3(tri.v0.position)) + (u * glm::dvec3(tri.v1.position)) +
                                            (v * glm::dvec3(tri.v2.position));
                    // The bound spawnOrigin offsets by, in double: what the float hit point and w can be off by, projected on the normal.
                    const glm::dvec3 error = (gamma(3) * ((std::abs(w) * glm::abs(glm::dvec3(tri.v0.position))) +
                                                          (u * glm::abs(glm::dvec3(tri.v1.position))) +
                                                          (v * glm::abs(glm::dvec3(tri.v2.position))))) +
                                             (gamma(1) * (std::abs(1.0 - u) + std::abs(w)) * glm::abs(glm::dvec3(tri.v0.position)));
                    const double bound = glm::dot(glm::abs(glm::dvec3(geoNormal)), error);
                    for (bool normalSide : {true, false}) {
                        const double side = normalSide ? 1.0 : -1.0;
                        // The lift spawnOrigin adds along side: vertex i's tangent plane over a hit below it, by n_i . Ng, clamped at 0.
                        const auto heightOf = [&](const ShadingVertex& vertex) {
                            const glm::dvec3 normal(vertex.normal);
                            return std::max(-side * glm::dot(flat - glm::dvec3(vertex.position), normal), 0.0) *
                                   glm::dot(normal, glm::dvec3(geoNormal));
                        };
                        // Its float error: subtract, two 3-term dots, product, weight and 3-term sum, gamma_11; and the hit's error in d_i.
                        const auto heightErrorOf = [&](const ShadingVertex& vertex) {
                            const glm::dvec3 normal = glm::abs(glm::dvec3(vertex.normal));
                            const double facing = std::abs(glm::dot(glm::dvec3(vertex.normal), glm::dvec3(geoNormal)));
                            const double rounding = gamma(11) * glm::dot(glm::abs(flat - glm::dvec3(vertex.position)), normal);
                            return (rounding + glm::dot(error, normal)) * facing;
                        };
                        const double height = std::max((w * heightOf(tri.v0)) + (u * heightOf(tri.v1)) + (v * heightOf(tri.v2)), 0.0);
                        const double heightError =
                            (std::abs(w) * heightErrorOf(tri.v0)) + (u * heightErrorOf(tri.v1)) + (v * heightErrorOf(tri.v2));
                        const glm::vec3 origin = pathtracer::scene::spawnOrigin({tri}, uv.x, uv.y, geoNormal, normalSide);
                        const double clearance = side * signedDistance(tri, glm::dvec3(origin));
                        glm::dvec3 ulp(0.0);
                        for (int i = 0; i < 3; ++i) {
                            ulp[i] = std::nextafter(std::abs(origin[i]), std::numeric_limits<float>::infinity()) - std::abs(origin[i]);
                        }
                        // Offset, the float hit's own error, the lift and its error, the sum's half ulp and the round-away's whole one.
                        const double cap = height + (2.0 * bound) + heightError + (2.0 * glm::dot(glm::abs(glm::dvec3(geoNormal)), ulp));
                        // Off the normal through the hit only by the hit's error, offset * side's rounding (u per component) and 1.5 ulp.
                        const glm::dvec3 moved = glm::dvec3(origin) - flat;
                        const double drift = glm::length(moved - (glm::dot(moved, normalD) * normalD));
                        const double driftCap =
                            glm::length(error) + (kUnitRoundoff * (bound + height + heightError)) + (1.5 * glm::length(ulp));
                        ++spawned;
                        wrongSide += clearance > 0.0 ? 0 : 1;
                        overshoot += clearance <= cap ? 0 : 1;
                        offPrism += drift <= driftCap ? 0 : 1;
                        worstRatio = std::max(worstRatio, clearance / cap);
                    }
                }
            }
        }
    }
    std::printf("integrator_validate: %llu spawns, %llu on the wrong side, %llu past the bound, %llu off the normal, worst clearance %.3f "
                "of the cap\n",
                static_cast<unsigned long long>(spawned), static_cast<unsigned long long>(wrongSide),
                static_cast<unsigned long long>(overshoot), static_cast<unsigned long long>(offPrism), worstRatio);
    ctx.plan(3);
    PT_EXPECT(ctx, wrongSide == 0, "a spawned origin sits on or behind its own face: a ray from it can re-hit the triangle it left");
    PT_EXPECT(ctx, overshoot == 0, "a spawned origin clears its face by more than its rounding bound: an absolute or curvature term");
    PT_EXPECT(ctx, offPrism == 0, "a spawned origin slid along its face: a lift off the face normal can carry it under a neighbour");
}

// The view adaptation leaves a face's own normal bit-exact, and any other ends with wo above it, on wo's side, its mirror on the face.
PT_CHECK(view_adapted_normal_is_identity_where_valid_and_bends_onto_the_horizon, Fast, Exact) {
    constexpr double kUnitRoundoff = std::numeric_limits<float>::epsilon() * 0.5;
    const auto gamma = [](int n) { return (n * kUnitRoundoff) / (1.0 - (n * kUnitRoundoff)); };
    constexpr int kCases = 1 << 16;
    std::mt19937_64 rng(ctx.subSeed("view adaptation"));
    std::normal_distribution<float> gauss;
    std::uniform_int_distribution<int> decades(-20, 20);
    const auto direction = [&] { return glm::normalize(glm::vec3(gauss(rng), gauss(rng), gauss(rng))); };
    std::uint64_t faceMoved = 0;
    std::uint64_t below = 0;
    std::uint64_t crossed = 0;
    std::uint64_t offHorizon = 0;
    std::uint64_t bent = 0;
    double worstHorizon = 0.0;
    for (int i = 0; i < kCases; ++i) {
        const glm::vec3 geoNormal = direction();
        const glm::vec3 normal = direction();
        // wo at any length: the adaptation reads its direction alone.
        const glm::vec3 wo = std::ldexp(1.0F, decades(rng)) * direction();
        faceMoved += pathtracer::scene::viewAdaptedNormal(geoNormal, geoNormal, wo) == geoNormal ? 0 : 1;
        const glm::vec3 adapted = pathtracer::scene::viewAdaptedNormal(normal, geoNormal, wo);
        const double sign = glm::dot(wo, geoNormal) < 0.0F ? -1.0 : 1.0;
        const glm::dvec3 up = sign * glm::dvec3(geoNormal);
        const glm::dvec3 view = glm::normalize(glm::dvec3(wo));
        const glm::dvec3 n(adapted);
        below += sign * glm::dot(view, n) > 0.0 ? 0 : 1;
        crossed += glm::dot(glm::dvec3(geoNormal), n) > 0.0 ? 0 : 1;
        if (adapted != normal) {
            ++bent;
            // The bend normalises the mirror's horizontal part, then view + horizon: each short one amplifies the float error by 1/|it|.
            const glm::dvec3 shading = sign * glm::dvec3(normal);
            const glm::dvec3 mirror = (2.0 * glm::dot(view, shading) * shading) - view;
            const glm::dvec3 horizontal = mirror - (glm::dot(mirror, up) * up);
            const double bisector = glm::length(view + glm::normalize(horizontal));
            // The float bend carries gamma_48 per unit through its 12 chained steps; |d(r . up)/dn| <= 4 maps it onto the mirror.
            const glm::dvec3 shaded = sign * n;
            const glm::dvec3 reflected = (2.0 * glm::dot(view, shaded) * shaded) - view;
            const double tolerance = 4.0 * gamma(48) * (1.0 + (1.0 / glm::length(horizontal))) / bisector;
            const double ratio = std::abs(glm::dot(reflected, up)) / tolerance;
            worstHorizon = std::max(worstHorizon, ratio);
            offHorizon += ratio <= 1.0 ? 0 : 1;
        }
    }
    std::printf("integrator_validate: %d adaptations, %llu bent, %llu faces moved, %llu with wo below, %llu across the face, %llu off the "
                "horizon (worst %.3f of its bound)\n",
                kCases, static_cast<unsigned long long>(bent), static_cast<unsigned long long>(faceMoved),
                static_cast<unsigned long long>(below), static_cast<unsigned long long>(crossed),
                static_cast<unsigned long long>(offHorizon), worstHorizon);
    ctx.plan(4);
    PT_EXPECT(ctx, faceMoved == 0, "a face's own normal changed: flat geometry would no longer render bit-identically");
    PT_EXPECT(ctx, below == 0, "an adapted normal leaves wo below it: the BSDF sees the viewer from inside and returns black");
    PT_EXPECT(ctx, crossed == 0, "an adapted normal crossed to the face's far side: a dielectric would read the wrong medium");
    PT_EXPECT(ctx, offHorizon == 0, "a bent normal's mirror of wo missed the face's horizon: not Keller's minimal bend");
}

// Rough glass sphere over a diffuse floor, both scaled by `scale`; the light is the last instance, its quad returned beside it.
std::pair<TestScene, pathtracer::scene::QuadLight> makeGlassStage(float scale, std::vector<int>& instanceLightIndex) {
    constexpr float kFloorHeight = -1.2F;  // clear of the south pole vertex, so no contact seam
    constexpr float kFloorExtent = 10.0F;
    TestScene scene = withSurface(makeSphereScene(0.3F), transmissive);
    const glm::vec4 tangent(1.0F, 0.0F, 0.0F, 1.0F);
    const auto vertex = [&](float x, float z) {
        return ShadingVertex{glm::vec3(x, kFloorHeight, z), glm::vec3(0.0F, 1.0F, 0.0F), glm::vec2(0.5F, 0.5F), tangent};
    };
    // Wound so geometricNormalOf gives +Y.
    const ShadingVertex f0 = vertex(-kFloorExtent, kFloorExtent);
    const ShadingVertex f1 = vertex(kFloorExtent, kFloorExtent);
    const ShadingVertex f2 = vertex(kFloorExtent, -kFloorExtent);
    const ShadingVertex f3 = vertex(-kFloorExtent, -kFloorExtent);
    scene.worldTriangles.push_back(Triangle{f0.position, f1.position, f2.position});
    scene.worldTriangles.push_back(Triangle{f0.position, f2.position, f3.position});
    scene.triangles.world.push_back(ShadingTriangle{f0, f1, f2, 1});
    scene.triangles.world.push_back(ShadingTriangle{f0, f2, f3, 1});
    scene.instances.push_back(MeshInstance{makeMaterial(1.0F), glm::mat4(1.0F), "floor"});
    instanceLightIndex.assign(scene.instances.size(), -1);
    for (ShadingTriangle& tri : scene.triangles.world) {
        for (ShadingVertex* v : {&tri.v0, &tri.v1, &tri.v2}) {
            v->position *= scale;
        }
    }
    for (Triangle& tri : scene.worldTriangles) {
        tri = Triangle{tri.v0 * scale, tri.v1 * scale, tri.v2 * scale};
    }
    // Above and behind the sphere, facing down, out of frame: refracted paths' exit vertices see it across the glass, NEE's far side.
    const pathtracer::scene::QuadLight light{glm::vec3(-1.5F, 2.5F, -3.0F) * scale, glm::vec3(3.0F, 0.0F, 0.0F) * scale,
                                              glm::vec3(0.0F, 0.0F, 2.0F) * scale, tools::fixtures::greyEmission(4.0F), false};
    appendQuadEmitter(scene, light, /*quadIndex=*/0, instanceLightIndex);
    return {scene, light};
}

// The disc camera with its position and clip planes scaled: the frame then sees exactly the scaled scene.
Camera scaledDiscCamera(float scale) {
    const Camera base = makeDiscCamera();
    return Camera(base.position() * scale, base.rotationDegrees(), base.filmBack(), base.focalLengthMm(), base.nearClip() * scale,
                  base.farClip() * scale, base.aperture(), base.shutterSeconds(), base.iso());
}

// Power-of-two scaling is exact in float, so one seed renders the same bits at every scale unless a fixed length sets an origin or tMin.
PT_CHECK(curved_glass_scale_invariance, Slow, Exact) {
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    // Eight bounces carry a path through the sphere twice and onto the floor; 256x128 at 16 samples per pixel.
    PathTraceSettings settings = makeSettings(8, 999);
    settings.samplesPerPass = 16;
    const auto seed = static_cast<std::uint32_t>(ctx.subSeed("glass stage scales"));
    const auto render = [&](float scale) -> std::optional<pathtracer::gfx::HdrImage> {
        std::vector<int> lightIndex;
        const auto [scene, light] = makeGlassStage(scale, lightIndex);
        std::optional<EmbreeAccel> accel = EmbreeAccel::build(scene.worldTriangles);
        if (!accel.has_value()) {
            return std::nullopt;
        }
        return renderPassWithLights(scene, lightIndex, {light}, /*env=*/nullptr, settings, *accel, pool, /*showSky=*/false, seed,
                                    scaledDiscCamera(scale), kDiscWidth, kDiscHeight)
            .beauty;
    };
    // 2^+-16 puts the unit sphere's 0.1 edges at 1.5e-6 and its coordinates' ulp at 7.8e-3: any fixed length is past one or the other.
    const std::array<int, 2> exponents = {-16, 16};
    const std::optional<pathtracer::gfx::HdrImage> unitScale = render(1.0F);
    ctx.plan(static_cast<int>(exponents.size()) + 1);
    PT_EXPECT(ctx, unitScale.has_value(), "failed to build the Embree glass stage");
    if (!unitScale.has_value()) {
        return;
    }
    for (int exponent : exponents) {
        const std::optional<pathtracer::gfx::HdrImage> scaled = render(std::ldexp(1.0F, exponent));
        const std::size_t total = unitScale->texels.size();
        std::size_t differing = total;
        if (scaled.has_value()) {
            differing = 0;
            for (std::size_t i = 0; i < total; ++i) {
                differing += scaled->texels[i] == unitScale->texels[i] ? 0 : 1;
            }
        }
        char detail[256];
        std::snprintf(detail, sizeof(detail), "2^%d vs 1: %zu of %zu floats differ -- a ray origin or tMin carries a fixed length",
                      exponent, differing, total);
        std::printf("integrator_validate: rough glass over a floor, %s\n", detail);
        PT_EXPECT(ctx, differing == 0, detail);
    }
}

// The rough lobe's half of the transmissionDepth 0 convention: Lo is exactly linear in transmissionColor.
PT_CHECK(rough_transmission_tint, Slow, Exact) {
    constexpr int kBounces = 4;
    // Numerical, not physical: the paths are identical, so the only slack is fl(t*x) summed vs fl(t * sum(x)); measured worst 1.37e-06.
    constexpr float kUlpBand = 1e-5F;
    // Grey, so its upsampling is exactly flat and paired renders share every path and wavelength: linear in the tint to the ulp.
    const glm::vec3 tint(0.5F);
    // Both far-hemisphere strategies at their split's ends: msTransmit takes 2.6e-5 of the selection mass at roughness 0.15, 0.0263 at 0.6.
    const std::array<float, 2> roughnesses = {0.15F, 0.6F};
    // Behind the interface, emitting face pointing back at it, so the only way to the camera is through; the quad hides it from the camera.
    const pathtracer::scene::QuadLight light{glm::vec3(-0.5F, -0.5F, -1.5F), glm::vec3(1.0F, 0.0F, 0.0F),
                                          glm::vec3(0.0F, 1.0F, 0.0F), tools::fixtures::greyEmission(3.0F)};
    const std::vector<pathtracer::scene::AreaLight> quads{light};

    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    bool ok = true;
    float worstRelative = 0.0F;

    std::cout << "integrator_validate: rough transmission tint at transmissionDepth 0 (ior 1.5, one interface)\n";
    for (float roughness : roughnesses) {
        TestScene scene = withSurface(makeQuadScene(roughness), transmissive);
        std::vector<int> instanceLightIndex(scene.instances.size(), -1);
        appendQuadEmitter(scene, light, /*quadIndex=*/0, instanceLightIndex);
        std::optional<EmbreeAccel> accel = EmbreeAccel::build(scene.worldTriangles);
        if (!accel.has_value()) {
            std::cerr << "integrator_validate: FAILED to build Embree scene at roughness " << roughness
                      << '\n';
            finish(ctx, false, "rough_transmission_tint failed; see the rows above");
            return;
        }
        const auto render = [&](const glm::vec3& colour) {
            TestScene tinted = scene;
            tinted.instances[0].material.transmissionColor = Rgb(colour);
            return centreMean(renderPassWithLights(tinted, instanceLightIndex, quads, /*env=*/nullptr, makeSettings(kBounces, 999), *accel,
                                                    pool, /*showSky=*/false)
                                   .beauty);
        };
        const glm::vec3 opaqueTint = render(glm::vec3(0.0F));
        const glm::vec3 white = render(glm::vec3(1.0F));
        const glm::vec3 tinted = render(tint);

        // Raw triples rather than a ratio: the ratio's denominator is what the guard below allows to be zero, so it would print nan.
        std::cout << "  roughness " << roughness << "   Lo(1) [" << white.x << ", " << white.y << ", "
                  << white.z << "]   Lo(tint) [" << tinted.x << ", " << tinted.y << ", " << tinted.z
                  << "]   Lo(0) [" << opaqueTint.x << ", " << opaqueTint.y << ", " << opaqueTint.z
                  << "]\n";
        for (int c = 0; c < 3; ++c) {
            // Anti-vacuity, per channel: a change that stopped the interface transmitting would send every row to 0 and satisfy both.
            if (!(white[c] > 0.0F)) {
                std::cerr << "integrator_validate: FAILED rough transmission tint at roughness="
                          << roughness << " channel " << c
                          << " -- an untinted interface transmitted nothing, so the rows below assert "
                             "about nothing\n";
                ok = false;
                continue;
            }
            if (opaqueTint[c] != 0.0F) {
                std::cerr << "integrator_validate: FAILED rough transmission tint at roughness="
                          << roughness << " channel " << c << " -- transmissionColor 0 read "
                          << opaqueTint[c]
                          << ", expected exactly 0. The only light in this scene is behind the "
                             "interface, so anything arriving that a black tint does not extinguish is "
                             "transmitted energy the tint never reached.\n";
                ok = false;
            }
            const float expected = tint[c] * white[c];
            worstRelative = std::max(worstRelative, std::fabs(tinted[c] - expected) / expected);
            if (std::fabs(tinted[c] - expected) > kUlpBand * expected) {
                std::cerr << "integrator_validate: FAILED rough transmission tint linearity at roughness="
                          << roughness << " channel " << c << " -- measured " << tinted[c]
                          << ", expected " << expected
                          << ". Every path here crosses exactly one interface, so transmissionColor "
                             "multiplies the reading once and the rough lobe must be exactly linear in "
                             "it.\n";
                ok = false;
            }
        }
    }
    std::cout << "  worst relative departure from linearity " << worstRelative << '\n';
    finish(ctx, ok, "rough_transmission_tint failed; see the rows above");
}

// Lambert (1760) / Baum, Rushmeier & Winget 1989 polygon form factor, summing over EDGES rather than Girard's internal angles.
double lambertPolygonIrradiance(const std::array<glm::vec3, 4>& vertices, const glm::vec3& p, const glm::vec3& n, float radiance) {
    double sum = 0.0;
    for (std::size_t i = 0; i < vertices.size(); ++i) {
        const glm::dvec3 r0 = glm::normalize(glm::dvec3(vertices[i] - p));
        const glm::dvec3 r1 = glm::normalize(glm::dvec3(vertices[(i + 1) % vertices.size()] - p));
        // cross(r1, r0), not (r0, r1): the sign convention matching Baum/Rushmeier/Winget's vertex ordering, fixed against the renderer.
        const glm::dvec3 axis = glm::cross(r1, r0);
        const double axisLen = glm::length(axis);
        // atan2 of sine and cosine, in double: acos near 1 loses half its digits, 3e-4 of a small far light's edge angle in float.
        if (axisLen > 0.0) {
            sum += std::atan2(axisLen, glm::dot(r0, r1)) * glm::dot(axis / axisLen, glm::dvec3(n));
        }
    }
    return radiance * 0.5 * sum;
}

// Furthest a filtered primary ray of the kImageSize frame lands from the origin on z = 0: the frame's corners widened by the filter.
float floorReach(const Camera& camera) {
    const glm::vec2 frame = pathtracer::gfx::frameExtent(camera.pixelLattice(), kImageSize, kImageSize);
    float reach = 0.0F;
    for (const glm::vec2 corner : {glm::vec2(-1.0F, -1.0F), glm::vec2(-1.0F, 1.0F), glm::vec2(1.0F, -1.0F), glm::vec2(1.0F, 1.0F)}) {
        const glm::vec2 film = (frame * 0.5F) + (corner * ((frame * 0.5F) + pathtracer::scene::kFilterRadius));
        const glm::vec2 ndc = pathtracer::gfx::filmToNdc(film, frame);
        const std::optional<pathtracer::scene::Ray> ray = camera.primaryRay(camera.viewBasis(frame.x / frame.y), ndc.x, ndc.y);
        const glm::vec3 hit = ray->origin - ((ray->origin.z / ray->dir.z) * ray->dir);
        reach = std::max({reach, std::abs(hit.x), std::abs(hit.y)});
    }
    return reach;
}

// Sized to the default camera's frame: barycentric hits err ~2^-24 of the triangle, 6e-6 m at kQuadExtent, a 6e-6 bias at 1/m gradient.
TestScene makeLambertianFloor() { return withSurface(makeQuadScene(/*roughness=*/1.0F, floorReach(makeCamera())), indexMatched); }

// A one-sided quad light facing -Z at the receiver, offset in x so its non-emitting back face stays out of the camera's view cone.
pathtracer::scene::QuadLight makeOverheadLight(bool twoSided = false) {
    return pathtracer::scene::QuadLight{glm::vec3(0.5F, -0.5F, 1.5F), glm::vec3(0.0F, 1.0F, 0.0F),
                                     glm::vec3(1.0F, 0.0F, 0.0F), tools::fixtures::greyEmission(3.0F), twoSided};
}

// A wall at z = 1 sized to makeOverheadLight's projected footprint, not kQuadExtent, which would swallow the camera sightline.
void appendWall(TestScene& scene, const Material& material, std::vector<int>& instanceLightIndex) {
    const glm::vec3 wallNormal(0.0F, 0.0F, 1.0F);
    const glm::vec4 wallTangent(1.0F, 0.0F, 0.0F, 1.0F);
    const auto wallVertex = [&](float x, float y) {
        return ShadingVertex{glm::vec3(x, y, 1.0F), wallNormal, glm::vec2(0.5F, 0.5F), wallTangent};
    };
    const ShadingVertex w0 = wallVertex(0.15F, -0.5F);
    const ShadingVertex w1 = wallVertex(1.25F, -0.5F);
    const ShadingVertex w2 = wallVertex(1.25F, 0.5F);
    const ShadingVertex w3 = wallVertex(0.15F, 0.5F);
    const int wallInstance = static_cast<int>(scene.instances.size());
    scene.worldTriangles.push_back(Triangle{w0.position, w1.position, w2.position});
    scene.worldTriangles.push_back(Triangle{w0.position, w2.position, w3.position});
    scene.triangles.world.push_back(ShadingTriangle{w0, w1, w2, wallInstance});
    scene.triangles.world.push_back(ShadingTriangle{w0, w2, w3, wallInstance});
    scene.instances.push_back(MeshInstance{material, glm::mat4(1.0F), "wall"});
    instanceLightIndex.push_back(-1);
}

// The references are point values at the origin; a pixel block averages a footprint whose curvature biases at second order, so 1/64th.
Camera makePointCamera() {
    return Camera(glm::vec3(0.0F, 0.0F, 5.0F), glm::vec3(0.0F), Camera::FilmBack{36.0F, 24.0F}, 64.0F * kFocalLengthMm, 0.01F, 1000.0F, 2.8F,
                  1.0F / 125.0F, 100.0F);
}

// The centre block's red channel over replicate passes of a lit scene through the point camera, sky off: the irradiance reading.
tools::stats::Welford renderLitCentre(const TestScene& scene, const std::vector<int>& instanceLightIndex,
                                      const std::vector<pathtracer::scene::AreaLight>& lights, const PathTraceSettings& settings,
                                      EmbreeAccel& accel, pathtracer::scene::ThreadPool& pool, std::uint64_t seed) {
    const Camera camera = makePointCamera();
    return replicatedScalar(seed, [&](std::uint32_t scramble) {
        return static_cast<double>(centreMean(renderPassWithLights(scene, instanceLightIndex, lights, nullptr, perReplicate(settings), accel, pool,
                                                                   /*showSky=*/false, scramble, camera)
                                                  .beauty)
                                       .x);
    });
}

// Pass form against a closed form: |mean - reference| within t SE plus a deterministic floor, NaN failing.
bool matchesReference(const tools::stats::Welford& reading, double reference, double alpha, double floor) {
    const double half = (tools::stats::studentTTwoSided(alpha, tools::stats::kReplicates - 1) * reading.standardError()) + floor;
    return std::abs(reading.mean() - reference) <= half;
}

// Irradiance against the closed form, a one-sided face reading 0 and an occluded light 0.
PT_CHECK(quad_light_irradiance_and_occlusion, Slow, Statistical) {
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    struct LightCase {
        const char* name;
        pathtracer::scene::QuadLight light;
    };
    const std::array<LightCase, 3> cases{{
        {"close, off to one side, unit quad", makeOverheadLight()},
        {"off-axis, unit quad",
         pathtracer::scene::QuadLight{glm::vec3(0.3F, 0.2F, 3.0F), glm::vec3(0.0F, 0.8F, 0.0F),
                                   glm::vec3(0.8F, 0.0F, 0.0F), tools::fixtures::greyEmission(5.0F), false}},
        // Offset in x for the same camera-sightline reason, far enough that its near edge (x=0.5) clears the view cone at this depth.
        {"large, grazing", pathtracer::scene::QuadLight{glm::vec3(0.5F, -3.0F, 1.2F),
                                                      glm::vec3(0.0F, 6.0F, 0.0F),
                                                      glm::vec3(6.0F, 0.0F, 0.0F), tools::fixtures::greyEmission(2.0F), false}},
    }};
    // Each lit row against Lambert's polygon form factor; the back face and the occluded light are exactly 0, no sample reaching light.
    ctx.plan(static_cast<int>(cases.size()) + 2);
    const double alpha = ctx.alpha();
    std::cout << "integrator_validate: quad light irradiance vs Lambert's closed-form polygon form factor\n";
    for (const LightCase& testCase : cases) {
        TestScene scene = makeLambertianFloor();
        std::vector<int> instanceLightIndex(scene.instances.size(), -1);
        appendQuadEmitter(scene, testCase.light, /*quadIndex=*/0, instanceLightIndex);
        std::optional<EmbreeAccel> accel = EmbreeAccel::build(scene.worldTriangles);
        if (!accel.has_value()) {
            ctx.recordFailure("EmbreeAccel::build", testCase.name, __FILE__, __LINE__);
            return;
        }
        const std::array<glm::vec3, 4> corners{testCase.light.origin, testCase.light.origin + testCase.light.edge0,
                                               testCase.light.origin + testCase.light.edge0 + testCase.light.edge1,
                                               testCase.light.origin + testCase.light.edge1};
        const double reference =
            lambertPolygonIrradiance(corners, glm::vec3(0.0F), glm::vec3(0.0F, 0.0F, 1.0F), testCase.light.radiance.luminance()) / std::numbers::pi;
        const tools::stats::Welford lo =
            renderLitCentre(scene, instanceLightIndex, {testCase.light}, makeSettings(0, 999), *accel, pool, ctx.subSeed(testCase.name));
        char detail[192];
        std::snprintf(detail, sizeof(detail), "%s: rendered %.6f (SE %.1e), Lambert polygon reference %.6f", testCase.name, lo.mean(),
                      lo.standardError(), reference);
        std::cout << "  " << detail << '\n';
        PT_EXPECT(ctx, matchesReference(lo, reference, alpha, 0.0), detail);
    }

    // The same position with edge0/edge1 swapped, so only radianceToward's front/back-face test stands between this and nonzero.
    const pathtracer::scene::QuadLight backFacing{glm::vec3(0.5F, -0.5F, 1.5F), glm::vec3(1.0F, 0.0F, 0.0F), glm::vec3(0.0F, 1.0F, 0.0F),
                                                  tools::fixtures::greyEmission(3.0F), false};
    // The first case's light plus a wall over its footprint: an opaque blocker must stop NEE, kShadowDistanceEpsilon's back-off included.
    const std::array<std::tuple<const char*, pathtracer::scene::QuadLight, bool>, 2> dark{{
        {"one-sided light facing away", backFacing, false},
        {"opaque wall between light and receiver", makeOverheadLight(), true},
    }};
    for (const auto& [name, light, walled] : dark) {
        TestScene scene = makeLambertianFloor();
        std::vector<int> instanceLightIndex(scene.instances.size(), -1);
        appendQuadEmitter(scene, light, /*quadIndex=*/0, instanceLightIndex);
        if (walled) {
            appendWall(scene, makeLambertianFloor().instances[0].material, instanceLightIndex);
        }
        std::optional<EmbreeAccel> accel = EmbreeAccel::build(scene.worldTriangles);
        if (!accel.has_value()) {
            ctx.recordFailure("EmbreeAccel::build", name, __FILE__, __LINE__);
            return;
        }
        const tools::stats::Welford lo = renderLitCentre(scene, instanceLightIndex, {light}, makeSettings(0, 999), *accel, pool, ctx.subSeed(name));
        const std::string detail = std::string(name) + ": rendered " + std::to_string(lo.mean()) + " with spread " +
                                   std::to_string(lo.standardError()) + ", expected exactly 0";
        std::cout << "  " << detail << '\n';
        PT_EXPECT(ctx, lo.mean() == 0.0 && lo.standardError() == 0.0, detail);
    }
}

// OpenPBR's presence and a smooth thin wall between the overhead light and the floor: NEE's shadow walk and the BSDF ray agree.
PT_CHECK(presence_and_window_transmission, Slow, Statistical) {
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    const pathtracer::scene::QuadLight light = makeOverheadLight();
    const std::array<glm::vec3, 4> corners{light.origin, light.origin + light.edge0, light.origin + light.edge0 + light.edge1,
                                           light.origin + light.edge1};
    const double open = lambertPolygonIrradiance(corners, glm::vec3(0.0F), glm::vec3(0.0F, 0.0F, 1.0F), light.radiance.luminance()) / std::numbers::pi;
    Material window = makeLambertianFloor().instances[0].material;
    window.geometryThinWalled = true;
    window.transmissionWeight = 1.0F;
    window.specularRoughness = 0.0F;
    window.specularIor = 1.5F;
    // Through the window each direction keeps T'(mu): the light faces -z over a parallel floor, so both cosines are mu = dz/r.
    pathtracer::scene::OpenPbrInputs<pathtracer::scene::Constant> sheet;
    sheet.geometryThinWalled = true;
    sheet.transmissionWeight = 1.0F;
    sheet.specularRoughness = 0.0F;
    const double area = glm::length(glm::cross(light.edge0, light.edge1));
    const auto radiance = light.radiance.luminance();
    // Midpoint rule over the light in double; its error is measured as the distance to the rule at twice the nodes per axis.
    const auto throughWindowAt = [&](int nodes) {
        double irradiance = 0.0;
        for (int i = 0; i < nodes; ++i) {
            for (int j = 0; j < nodes; ++j) {
                const glm::dvec3 point = glm::dvec3(light.origin) + (((i + 0.5) / nodes) * glm::dvec3(light.edge0)) +
                                         (((j + 0.5) / nodes) * glm::dvec3(light.edge1));
                const double r = glm::length(point);
                const double mu = point.z / r;
                const glm::vec3 wo(static_cast<float>(std::sqrt(1.0 - (mu * mu))), 0.0F, static_cast<float>(mu));
                const double through = tools::fixtures::closureOf(sheet, wo).sheet.transmit[0];
                irradiance += radiance * through * mu * mu / (r * r);
            }
        }
        return irradiance * area / (static_cast<double>(nodes) * nodes) / std::numbers::pi;
    };
    constexpr int kNodes = 256;
    const double throughWindow = throughWindowAt(kNodes);
    const double quadratureError = std::abs(throughWindowAt(2 * kNodes) - throughWindow);

    struct Case {
        const char* name;
        float opacity;
        bool window;
        int maxBounces;
        double expected;
        double floor;
    };
    const std::array<Case, 5> cases{{
        {"absent wall, opacity 0", 0.0F, false, 0, open, 0.0},
        {"half-present wall, opacity 0.5", 0.5F, false, 0, 0.5 * open, 0.0},
        {"smooth window, final ray past the depth cap", 1.0F, true, 0, throughWindow, quadratureError},
        {"smooth window, sampled pass-through", 1.0F, true, 1, throughWindow, quadratureError},
        {"half-present window", 0.5F, true, 1, 0.5 * (open + throughWindow), 0.5 * quadratureError},
    }};
    ctx.plan(static_cast<int>(cases.size()));
    const double alpha = ctx.alpha();
    for (const Case& c : cases) {
        TestScene scene = makeLambertianFloor();
        std::vector<int> instanceLightIndex(scene.instances.size(), -1);
        appendQuadEmitter(scene, light, /*quadIndex=*/0, instanceLightIndex);
        Material wall = c.window ? window : makeLambertianFloor().instances[0].material;
        wall.geometryOpacity = c.opacity;
        appendWall(scene, wall, instanceLightIndex);
        std::optional<EmbreeAccel> accel = EmbreeAccel::build(scene.worldTriangles);
        if (!accel.has_value()) {
            ctx.recordFailure("EmbreeAccel::build", c.name, __FILE__, __LINE__);
            return;
        }
        const tools::stats::Welford lo = renderLitCentre(scene, instanceLightIndex, {light}, makeSettings(c.maxBounces, 999), *accel, pool,
                                                         ctx.subSeed(c.name));
        char detail[192];
        std::snprintf(detail, sizeof(detail), "%s: rendered %.6f (SE %.1e), reference %.6f (quadrature %.1e)", c.name, lo.mean(), lo.standardError(),
                      c.expected, c.floor);
        std::cout << "  " << detail << '\n';
        PT_EXPECT(ctx, matchesReference(lo, c.expected, alpha, c.floor), detail);
    }
}

// A normal-mapped white Lambertian plane under a uniform sky returns the sky: the microsurface loses nothing at all orders, nor blackens.
PT_CHECK(normal_mapped_furnace, Slow, Statistical) {
    constexpr float kTilt = 0.6F;
    constexpr float kCameraPitch = 70.0F;
    const std::filesystem::path map = std::filesystem::temp_directory_path() / "engine_integrator_normal_map.exr";
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    const EnvironmentMap sky = makeUniformEnvironment();
    // Pitched about X, the camera looks along (0, sin, -cos) from the -y side: wo leans toward -y at mu = cos(pitch).
    const float pitch = glm::radians(kCameraPitch);
    const Camera camera(glm::vec3(0.0F, -5.0F * std::sin(pitch), 5.0F * std::cos(pitch)), glm::vec3(kCameraPitch, 0.0F, 0.0F),
                        Camera::FilmBack{36.0F, 24.0F}, kFocalLengthMm, 0.01F, 1000.0F, 2.8F, 1.0F / 125.0F, 100.0F);
    struct Facet {
        const char* label;
        glm::vec3 normal;
    };
    // Toward +y faces away from the camera, the classic black-fringe case; below its plane is a bake error, shaded unperturbed.
    const std::array<Facet, 3> facets{{{"facet toward +y", glm::vec3(0.0F, std::sin(kTilt), std::cos(kTilt))},
                                       {"facet toward -y", glm::vec3(0.0F, -std::sin(kTilt), std::cos(kTilt))},
                                       {"texel below its plane", glm::vec3(0.0F, std::sin(kTilt), -std::cos(kTilt))}}};
    // Per facet: the centre against the sky, and no texel black in any replicate, an exact assertion.
    ctx.plan(2 * static_cast<int>(facets.size()));
    const double alpha = ctx.alpha();
    for (const Facet& facet : facets) {
        const glm::vec3 texel = 0.5F * (facet.normal + 1.0F);
        if (!pathtracer::gfx::writeExr(map.string(), {1, 1, pathtracer::gfx::kRgbChannels, {texel.x, texel.y, texel.z}},
                                       pathtracer::gfx::ImageRole::Data)) {
            ctx.recordFailure("writeExr", map.string(), __FILE__, __LINE__);
            return;
        }
        TestScene scene = withSurface(makeQuadScene(1.0F), indexMatched);
        scene.instances[0].material.geometryNormal.map = pathtracer::gfx::openTexture(
            map.string(), pathtracer::gfx::kRgbChannels, pathtracer::gfx::ImageRole::Data, pathtracer::gfx::TextureWrap::Repeat, std::nullopt, 0);
        std::optional<EmbreeAccel> accel = EmbreeAccel::build(scene.worldTriangles);
        if (!accel.has_value() || !scene.instances[0].material.geometryNormal.map) {
            ctx.recordFailure("EmbreeAccel::build", "normal-mapped plane", __FILE__, __LINE__);
            return;
        }
        const std::string label = facet.label;
        float darkest = std::numeric_limits<float>::infinity();
        const tools::stats::Welford lo = replicatedScalar(ctx.subSeed(label), [&](std::uint32_t scramble) {
            const pathtracer::scene::PathTraceResult result =
                renderPass(scene, sky, perReplicate(makeSettings(4, 999)), *accel, pool, true, scramble, camera);
            darkest = std::min(darkest, *std::min_element(result.beauty.texels.begin(), result.beauty.texels.end()));
            return static_cast<double>(centreMean(result.beauty).x);
        });
        char detail[160];
        std::snprintf(detail, sizeof(detail), "%s: rendered %.5f (SE %.1e) against the sky's 1", label.c_str(), lo.mean(), lo.standardError());
        std::cout << "  " << detail << ", darkest texel " << darkest << '\n';
        PT_EXPECT(ctx, matchesReference(lo, 1.0, alpha, 0.0), detail);
        PT_EXPECT(ctx, darkest > 0.0F, label + ": a texel went black, the microsurface's fringe");
    }
    std::filesystem::remove(map);
}

// Guiding changes only which directions are drawn: guided and unguided Beauty and lobe buckets agree at every vertex kind it guides.
PT_CHECK(path_guiding_is_unbiased, Slow, Statistical) {
    // Passes the guide trains on before any estimate, so its field has regions wherever the estimates' vertices fall.
    constexpr int kWarmupPasses = 4;
    constexpr float kTilt = 0.6F;
    const std::filesystem::path map = std::filesystem::temp_directory_path() / "engine_integrator_guided_normal_map.exr";
    const glm::vec3 texel = 0.5F * (glm::vec3(0.0F, std::sin(kTilt), std::cos(kTilt)) + 1.0F);
    if (!pathtracer::gfx::writeExr(map.string(), {1, 1, pathtracer::gfx::kRgbChannels, {texel.x, texel.y, texel.z}},
                                   pathtracer::gfx::ImageRole::Data)) {
        ctx.recordFailure("writeExr", map.string(), __FILE__, __LINE__);
        return;
    }
    TestScene normalMapped = withSurface(makeCornerScene(1.0F), indexMatched);
    normalMapped.instances[0].material.geometryNormal.map = pathtracer::gfx::openTexture(
        map.string(), pathtracer::gfx::kRgbChannels, pathtracer::gfx::ImageRole::Data, pathtracer::gfx::TextureWrap::Repeat, std::nullopt,
        0);
    const auto smoothCoat = [](Material& material) {
        material.coatWeight = 1.0F;
        material.coatRoughness = 0.0F;
    };
    // A rough thin wall transmits by a closed-form lobe, so guided draws cross the surface as well as reflect.
    const auto roughSheet = [](Material& material) {
        material.transmissionWeight = 1.0F;
        material.geometryThinWalled = true;
    };
    struct GuidedCase {
        const char* name;
        TestScene scene;
        bool guided;  // has closed-form techniques: false is a Smith walk alone, whose draws must be the BSDF's bit for bit
    };
    // Corners, so the guide has light through the wall to learn: diffuse by a walked specular, VNDF, delta over lobes, microsurface.
    const std::array<GuidedCase, 7> cases{{
        {"glossy dielectric corner (rough 0.35)", makeCornerScene(0.35F), true},
        {"rough metal corner (rough 0.3)", withSurface(makeCornerScene(0.3F), metallic(1.0F)), true},
        {"smooth coat over diffuse corner", withSurface(makeCornerScene(1.0F), smoothCoat), true},
        {"normal-mapped diffuse corner", normalMapped, true},
        {"diffuse corner", makeCornerScene(1.0F), true},
        {"rough thin-walled sheet corner (rough 0.4)", withSurface(makeCornerScene(0.4F), roughSheet), true},
        {"rough glass sphere (rough 0.4)", withSurface(makeSphereScene(0.4F), transmissive), false},
    }};
    const EnvironmentMap env = makeUniformEnvironment();
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    const PathTraceSettings unguided = perReplicate(makeSettings(8, 999));
    PathTraceSettings guidedSettings = unguided;
    guidedSettings.guideProbability = 0.5F;
    const Camera camera = makeCamera();
    // Per case: Beauty and the diffuse and specular buckets guided against unguided, and whether the trained guide drew at all.
    constexpr std::array<const char*, 3> kLanes{"beauty", "diffuse", "specular"};
    ctx.plan(4 * static_cast<int>(cases.size()));
    const double alpha = ctx.alpha();
    std::cout << "integrator_validate: guided - unguided centre luminance, uniform L0 = 1, guide probability 0.5\n";
    for (const GuidedCase& testCase : cases) {
        std::optional<EmbreeAccel> accel = EmbreeAccel::build(testCase.scene.worldTriangles);
        if (!accel.has_value()) {
            ctx.recordFailure("EmbreeAccel::build", testCase.name, __FILE__, __LINE__);
            return;
        }
        const std::string name = testCase.name;
        // A guided direction's bucket must be named as BSDF sampling names it (Herholz et al. 2025 eq. 24), or the split drifts.
        const auto centre = [](const pathtracer::scene::PathTraceResult& result) {
            const auto lum = [](const pathtracer::gfx::HdrImage& image) { return pathtracer::scene::luminance(Rgb(centreMean(image))); };
            return glm::vec3(lum(result.beauty), lum(result.directDiffuse) + lum(result.indirectDiffuse),
                             lum(result.directSpecular) + lum(result.indirectSpecular));
        };
        const std::array<tools::stats::Welford, 3> plain = replicatedChannels(ctx.subSeed(name + " unguided"), [&](std::uint32_t scramble) {
            return centre(renderPass(testCase.scene, env, unguided, *accel, pool, true, scramble));
        });
        pathtracer::scene::PathGuide guide;
        const auto guidedPass = [&](std::uint32_t scramble) {
            return renderGuidedPass(testCase.scene, env, guidedSettings, *accel, pool, guide, true, scramble, camera, kImageSize,
                                    kImageSize);
        };
        const std::uint64_t warmup = ctx.subSeed(name + " warmup");
        for (int w = 0; w < kWarmupPasses; ++w) {
            static_cast<void>(guidedPass(static_cast<std::uint32_t>(warmup + static_cast<std::uint64_t>(w))));
        }
        const auto probe = static_cast<std::uint32_t>(warmup + kWarmupPasses);
        const bool differs =
            guidedPass(probe).beauty.texels != renderPass(testCase.scene, env, unguided, *accel, pool, true, probe).beauty.texels;
        PT_EXPECT(ctx, differs == testCase.guided,
                  name + (testCase.guided ? ": the trained guide drew no direction" : ": a walk was guided"));
        const std::array<tools::stats::Welford, 3> guided =
            replicatedChannels(ctx.subSeed(name + " guided"), [&](std::uint32_t scramble) { return centre(guidedPass(scramble)); });
        for (std::size_t lane = 0; lane < kLanes.size(); ++lane) {
            const double difference = guided[lane].mean() - plain[lane].mean();
            const tools::stats::Band band = tools::stats::differenceBand(guided[lane], plain[lane], alpha);
            char detail[256];
            std::snprintf(detail, sizeof(detail), "%s %s: %.5f - %.5f = %+.2e vs +/- %.2e (SE ratio %.2f)", testCase.name, kLanes[lane],
                          guided[lane].mean(), plain[lane].mean(), difference, band.halfWidth(),
                          guided[lane].standardError() / plain[lane].standardError());
            std::cout << "  " << detail << '\n';
            PT_EXPECT(ctx, band.contains(difference), detail);
        }
    }
    std::filesystem::remove(map);
}

// Inside a closed Lambertian emitter every draw weighs the albedo, so corrected roulette ends guided paths at unguided depths.
PT_CHECK(guided_roulette_matches_unguided, Slow, Statistical) {
    constexpr int kWarmupPasses = 4;
    constexpr float kAlbedo = 0.8F;
    constexpr int kMaxBounces = 64;  // 0.8^64: truncation far below either band
    // The sphere turned inside out with flat normals: no direction a draw can take crosses its face, guided or not.
    TestScene scene = makeSphereScene(1.0F);
    for (std::size_t t = 0; t < scene.triangles.world.size(); ++t) {
        ShadingTriangle& shading = scene.triangles.world[t];
        std::swap(shading.v1, shading.v2);
        std::swap(scene.worldTriangles[t].v1, scene.worldTriangles[t].v2);
        const glm::vec3 inward = glm::normalize(glm::cross(shading.v1.position - shading.v0.position, shading.v2.position - shading.v0.position));
        shading.v0.normal = shading.v1.normal = shading.v2.normal = inward;
    }
    Material& wall = scene.instances[0].material;
    indexMatched(wall);
    wall.baseColor = Rgb(kAlbedo);
    wall.emissionLuminance = 1.0F;
    std::optional<EmbreeAccel> accel = EmbreeAccel::build(scene.worldTriangles);
    if (!accel.has_value()) {
        finish(ctx, false, "failed to build the Embree inside-out sphere");
        return;
    }
    const EnvironmentMap env = makeUniformEnvironment();
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    const PathTraceSettings unguided = perReplicate(makeSettings(kMaxBounces, 1));
    PathTraceSettings guidedSettings = unguided;
    guidedSettings.guideProbability = 0.5F;
    const Camera camera(glm::vec3(0.0F), glm::vec3(0.0F, 0.0F, 1.0F), Camera::FilmBack{36.0F, 24.0F}, kFocalLengthMm, 0.01F, 1000.0F, 2.8F,
                        1.0F / 125.0F, 100.0F);
    // Centre luminance and the mean depth paths end at: roulette alone sets the depth here, as every draw hits the wall.
    const auto centre = [](const pathtracer::scene::PathTraceResult& result) {
        return glm::vec3(pathtracer::scene::luminance(Rgb(centreMean(result.beauty))), centreMean(result.bounceHeatmap).x, 0.0F);
    };
    const std::array<tools::stats::Welford, 3> plain = replicatedChannels(ctx.subSeed("unguided"), [&](std::uint32_t scramble) {
        return centre(renderPass(scene, env, unguided, *accel, pool, true, scramble, camera));
    });
    pathtracer::scene::PathGuide guide;
    const auto guidedPass = [&](std::uint32_t scramble) {
        return renderGuidedPass(scene, env, guidedSettings, *accel, pool, guide, true, scramble, camera, kImageSize, kImageSize);
    };
    const std::uint64_t warmup = ctx.subSeed("warmup");
    for (int w = 0; w < kWarmupPasses; ++w) {
        static_cast<void>(guidedPass(static_cast<std::uint32_t>(warmup + static_cast<std::uint64_t>(w))));
    }
    const std::array<tools::stats::Welford, 3> guided =
        replicatedChannels(ctx.subSeed("guided"), [&](std::uint32_t scramble) { return centre(guidedPass(scramble)); });
    ctx.plan(2);
    const double alpha = ctx.alpha();
    for (std::size_t lane = 0; lane < 2; ++lane) {
        const double difference = guided[lane].mean() - plain[lane].mean();
        const tools::stats::Band band = tools::stats::differenceBand(guided[lane], plain[lane], alpha);
        char detail[256];
        std::snprintf(detail, sizeof(detail), "%s: guided %.5f - unguided %.5f = %+.2e vs +/- %.2e", lane == 0 ? "radiance" : "end depth",
                      guided[lane].mean(), plain[lane].mean(), difference, band.halfWidth());
        std::cout << "integrator_validate: " << detail << '\n';
        PT_EXPECT(ctx, band.contains(difference), detail);
    }
}

// Inside clear glass every draw weighs the interface's energy times (etaI/etaT)^2: roulette on basic radiance keeps every path.
PT_CHECK(roulette_reads_basic_radiance, Slow, Statistical) {
    constexpr int kMaxBounces = 16;
    const TestScene scene = withSurface(makeSphereScene(0.0F), transmissive);
    std::optional<EmbreeAccel> accel = EmbreeAccel::build(scene.worldTriangles);
    if (!accel.has_value()) {
        finish(ctx, false, "failed to build the Embree glass sphere");
        return;
    }
    const EnvironmentMap env = makeUniformEnvironment();
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    // Radiance and the mean depth paths end at, roulette from bounce 0 against none: equal only if no refracted path is cut short.
    const auto centre = [&](const PathTraceSettings& settings, std::uint32_t scramble) {
        const pathtracer::scene::PathTraceResult result = renderPass(scene, env, perReplicate(settings), *accel, pool, true, scramble);
        return glm::vec3(pathtracer::scene::luminance(Rgb(centreMean(result.beauty))), centreMean(result.bounceHeatmap).x, 0.0F);
    };
    const std::array<tools::stats::Welford, 3> rouletted =
        replicatedChannels(ctx.subSeed("roulette"), [&](std::uint32_t scramble) { return centre(makeSettings(kMaxBounces, 0), scramble); });
    const std::array<tools::stats::Welford, 3> whole =
        replicatedChannels(ctx.subSeed("no roulette"), [&](std::uint32_t scramble) { return centre(makeSettings(kMaxBounces, 999), scramble); });
    ctx.plan(2);
    const double alpha = ctx.alpha();
    for (std::size_t lane = 0; lane < 2; ++lane) {
        const double difference = rouletted[lane].mean() - whole[lane].mean();
        const tools::stats::Band band = tools::stats::differenceBand(rouletted[lane], whole[lane], alpha);
        char detail[256];
        std::snprintf(detail, sizeof(detail), "%s: roulette %.5f - none %.5f = %+.2e vs +/- %.2e", lane == 0 ? "radiance" : "end depth",
                      rouletted[lane].mean(), whole[lane].mean(), difference, band.halfWidth());
        std::cout << "integrator_validate: " << detail << '\n';
        PT_EXPECT(ctx, band.contains(difference), detail);
    }
}

// Muller et al. 2017's schedule: the field learns from the budget's first half, then the rest draws from it unchanged.
PT_CHECK(guide_trains_on_the_first_half_of_the_budget, Slow, Exact) {
    constexpr int kPasses = 8;
    const TestScene scene = makeCornerScene(1.0F);
    std::optional<EmbreeAccel> accel = EmbreeAccel::build(scene.worldTriangles);
    if (!accel.has_value()) {
        finish(ctx, false, "failed to build the Embree corner scene");
        return;
    }
    const EnvironmentMap env = makeUniformEnvironment();
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    PathTraceSettings settings = perReplicate(makeSettings(8, 999));
    settings.guideProbability = 0.5F;
    const int budget = kPasses * settings.samplesPerPass;
    pathtracer::scene::PathGuide guide;
    // A pass rendered twice at one scramble: the same image unless the field changed between the two, that is unless the first trained.
    const auto trainsAt = [&](int pass) {
        const auto render = [&] {
            return renderGuidedPass(scene, env, settings, *accel, pool, guide, true, 7U, makeCamera(), kImageSize, kImageSize,
                                    pass * settings.samplesPerPass, budget).beauty.texels;
        };
        return render() != render();
    };
    ctx.plan(kPasses);
    for (int pass = 0; pass < kPasses; ++pass) {
        const bool expected = 2 * pass < kPasses;
        PT_EXPECT(ctx, trainsAt(pass) == expected,
                  "pass " + std::to_string(pass) + (expected ? " of the first half did not train" : " of the second half trained"));
    }
}

// Folded vertex normals facing away from wo shade with Keller's bend: an open white plane gives the clipped cosine (1 + n' . Ng) / 2.
PT_CHECK(folded_shading_normal_is_lit, Slow, Statistical) {
    constexpr float kFold = 1.2F;  // toward +y, away from the camera: wo . n < 0 while wo . Ng > 0, a scan fold
    constexpr float kCameraPitch = 70.0F;
    constexpr float kRegionNdc = 0.25F;  // centreMean's 4x4 of the 16x16 frame spans NDC [-0.25, 0.25] on both axes
    constexpr int kQuadrature = 32;
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    const EnvironmentMap sky = makeUniformEnvironment();
    const float pitch = glm::radians(kCameraPitch);
    const Camera camera(glm::vec3(0.0F, -5.0F * std::sin(pitch), 5.0F * std::cos(pitch)), glm::vec3(kCameraPitch, 0.0F, 0.0F),
                        Camera::FilmBack{36.0F, 24.0F}, kFocalLengthMm, 0.01F, 1000.0F, 2.8F, 1.0F / 125.0F, 100.0F);
    TestScene scene = withSurface(makeQuadScene(1.0F), indexMatched);
    const glm::vec3 fold(0.0F, std::sin(kFold), std::cos(kFold));
    for (ShadingTriangle& tri : scene.triangles.world) {
        for (ShadingVertex* vertex : {&tri.v0, &tri.v1, &tri.v2}) {
            vertex->normal = fold;
        }
    }
    std::optional<EmbreeAccel> accel = EmbreeAccel::build(scene.worldTriangles);
    if (!accel.has_value()) {
        ctx.recordFailure("EmbreeAccel::build", "folded plane", __FILE__, __LINE__);
        return;
    }
    // Every ray off the open plane escapes to the sky, so a pixel is one bounce: Lambert's lobe about n' clipped to the face's hemisphere.
    const glm::vec3 geoNormal = pathtracer::scene::geometricNormalOf(scene.triangles.world[0]);
    double reference = 0.0;
    const Camera::ViewBasis basis = camera.viewBasis(1.0F);
    for (int j = 0; j < kQuadrature; ++j) {
        for (int i = 0; i < kQuadrature; ++i) {
            const float ndcX = kRegionNdc * ((2.0F * (static_cast<float>(i) + 0.5F) / kQuadrature) - 1.0F);
            const float ndcY = kRegionNdc * ((2.0F * (static_cast<float>(j) + 0.5F) / kQuadrature) - 1.0F);
            const glm::vec3 adapted = pathtracer::scene::viewAdaptedNormal(fold, geoNormal, -camera.primaryRay(basis, ndcX, ndcY)->dir);
            reference += 0.5 * (1.0 + static_cast<double>(glm::dot(adapted, geoNormal)));
        }
    }
    reference /= kQuadrature * kQuadrature;
    const tools::stats::Welford lo = replicatedScalar(ctx.subSeed("folded"), [&](std::uint32_t scramble) {
        return static_cast<double>(
            centreMean(renderPass(scene, sky, perReplicate(makeSettings(4, 999)), *accel, pool, true, scramble, camera).beauty).x);
    });
    char detail[160];
    std::snprintf(detail, sizeof(detail), "folded plane: rendered %.5f (SE %.1e) against the clipped cosine's %.5f", lo.mean(),
                  lo.standardError(), reference);
    std::cout << "  " << detail << '\n';
    ctx.plan(1);
    PT_EXPECT(ctx, matchesReference(lo, reference, ctx.alpha(), 0.0), detail);
}

// A bulk surface emits from its front alone; a thin wall, with no interior, emits from both faces alike.
PT_CHECK(emission_sidedness, Fast, Exact) {
    constexpr int kEnvWidth = 64;
    constexpr int kEnvHeight = 32;
    TestScene facing = makeTwoInstanceScene(1.0F);
    Material& emitter = facing.instances[0].material;
    emitter.baseWeight = 0.0F;
    emitter.specularWeight = 0.0F;
    emitter.emissionLuminance = 2.0F;
    emitter.geometryThinWalled = true;
    // Instance 0 turned away from the camera: its geometric normal is -Z, its interpolated normals untouched.
    TestScene scene = facing;
    scene.instances[0].material.geometryThinWalled = false;
    for (std::size_t t = 0; t < 2; ++t) {
        std::swap(scene.triangles.world[t].v1, scene.triangles.world[t].v2);
        std::swap(scene.worldTriangles[t].v1, scene.worldTriangles[t].v2);
    }
    std::optional<EmbreeAccel> accel = EmbreeAccel::build(scene.worldTriangles);
    std::optional<EmbreeAccel> facingAccel = EmbreeAccel::build(facing.worldTriangles);
    if (!accel.has_value() || !facingAccel.has_value()) {
        finish(ctx, false, "failed to build the Embree two-instance scene");
        return;
    }
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    PathTraceSettings settings = makeSettings(1, 999);
    settings.samplesPerPass = 16;
    const EnvironmentMap black = tools::fixtures::makeEnvironment(
        kEnvWidth, kEnvHeight, std::vector<float>(static_cast<std::size_t>(kEnvWidth) * kEnvHeight * pathtracer::gfx::kRgbChannels, 0.0F));
    TestScene thin = scene;
    thin.instances[0].material.geometryThinWalled = true;
    const glm::vec3 bulk = regionMean(renderPass(scene, black, settings, *accel, pool, true).beauty, 2, 6, 6, 10);
    const glm::vec3 both = regionMean(renderPass(thin, black, settings, *accel, pool, true).beauty, 2, 6, 6, 10);
    // The same seed draws the same wavelengths, so the back face must read what the front face does, sample for sample.
    const glm::vec3 front = regionMean(renderPass(facing, black, settings, *facingAccel, pool, true).beauty, 2, 6, 6, 10);
    std::cout << "  back face: bulk " << bulk.x << ", thin-walled " << both.x << ", front face " << front.x << '\n';
    ctx.plan(2);
    PT_EXPECT(ctx, bulk == glm::vec3(0.0F), "a bulk emitter's back face must emit nothing");
    PT_EXPECT(ctx, both == front, "a thin-walled emitter's back face must emit what its front face does");
}

// `lights` added to `scene` by the library's own appendLightGeometry, so a check traces the surfaces, shapes and instances a scene does.
struct LitScene {
    TestScene scene;
    std::vector<pathtracer::scene::AnalyticShape> shapes;
    std::vector<int> instanceLightIndex;
};

LitScene withLights(TestScene scene, const std::vector<pathtracer::scene::AreaLight>& lights) {
    pathtracer::scene::LoadedModel model{std::move(scene.instances), std::move(scene.worldTriangles), std::move(scene.triangles), {}};
    std::vector<int> instanceLightIndex(model.instances.size(), -1);
    pathtracer::scene::appendLightGeometry(model, lights, instanceLightIndex);
    return LitScene{TestScene{std::move(model.worldTriangles), std::move(model.triangles), std::move(model.instances)},
                    std::move(model.shapes), std::move(instanceLightIndex)};
}

// A disk of radius r about centre emitting along unit `normal`, any tangent: a disk's emission and hit are independent of its tangent.
pathtracer::scene::DiskLight makeDiskLight(const glm::vec3& centre, const glm::vec3& normal, float radius, bool twoSided) {
    const glm::vec3 tangent = glm::normalize(glm::cross(std::abs(normal.x) < 0.9F ? glm::vec3(1.0F, 0.0F, 0.0F) : glm::vec3(0.0F, 1.0F, 0.0F), normal));
    return pathtracer::scene::DiskLight{centre, glm::mat3(tangent, glm::cross(normal, tangent), normal), radius, tools::fixtures::greyEmission(3.0F), twoSided};
}

// Two triangles spanning [-h, h]^2 at height z facing `normalZ` (+1 or -1) along z, wound so cross(e1, e2) is that normal.
pathtracer::scene::MeshLight makeSquareMeshLight(float h, float z, float normalZ, bool twoSided) {
    const glm::vec3 a(-h, -h, z);
    const glm::vec3 b(h, -h, z);
    const glm::vec3 c(h, h, z);
    const glm::vec3 d(-h, h, z);
    std::vector<Triangle> faces = normalZ > 0.0F ? std::vector<Triangle>{{a, b, c}, {a, c, d}} : std::vector<Triangle>{{a, c, b}, {a, d, c}};
    return pathtracer::scene::MeshLight(std::move(faces), tools::fixtures::greyEmission(3.0F), twoSided);
}

// A camera ray reaching a light returns its Le whole, delta-sampled so MIS-free; a one-sided back face returns 0, a two-sided one Le.
PT_CHECK(area_lights_show_le_to_the_camera, Fast, Statistical) {
    const glm::vec3 towardCamera(0.0F, 0.0F, 1.0F);
    struct Row {
        const char* name;
        pathtracer::scene::AreaLight light;
        float expected;
    };
    const std::vector<Row> rows = {
        {"disk front", makeDiskLight(glm::vec3(0.0F, 0.0F, 2.0F), towardCamera, 0.5F, false), 3.0F},
        {"disk back", makeDiskLight(glm::vec3(0.0F, 0.0F, 2.0F), -towardCamera, 0.5F, false), 0.0F},
        {"disk back, two-sided", makeDiskLight(glm::vec3(0.0F, 0.0F, 2.0F), -towardCamera, 0.5F, true), 3.0F},
        {"sphere", pathtracer::scene::SphereLight{glm::vec3(0.0F, 0.0F, 2.0F), glm::mat3(1.0F), 0.5F, tools::fixtures::greyEmission(3.0F)}, 3.0F},
        {"mesh front", makeSquareMeshLight(0.5F, 2.0F, 1.0F, false), 3.0F},
        {"mesh back", makeSquareMeshLight(0.5F, 2.0F, -1.0F, false), 0.0F},
        {"mesh back, two-sided", makeSquareMeshLight(0.5F, 2.0F, -1.0F, true), 3.0F},
    };
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    PathTraceSettings settings = makeSettings(0, 999);
    settings.samplesPerPass = 4;
    ctx.plan(static_cast<int>(rows.size()));
    // One seed draws the same wavelengths in every row, so every emitting face must read the first one's block exactly.
    std::optional<glm::vec3> reference;
    for (const Row& row : rows) {
        const std::vector<pathtracer::scene::AreaLight> lights{row.light};
        const LitScene lit = withLights(TestScene{}, lights);
        std::optional<EmbreeAccel> accel = EmbreeAccel::build(lit.scene.worldTriangles, lit.shapes);
        if (!accel) {
            PT_EXPECT(ctx, false, std::string(row.name) + ": failed to build the light");
            continue;
        }
        const pathtracer::gfx::HdrImage beauty =
            renderPassWithLights(lit.scene, lit.instanceLightIndex, lights, nullptr, settings, *accel, pool, /*showSky=*/false).beauty;
        const glm::vec3 seen = centreMean(beauty);
        if (row.expected == 0.0F) {
            PT_EXPECT(ctx, seen == glm::vec3(0.0F), std::string(row.name) + ": camera saw " + std::to_string(seen.x) + " from a dark face");
        } else if (!reference) {
            reference = seen;
            // The first emitting face's luminance against its nits, banded by its own texels' spread.
            tools::stats::Welford texels;
            for (int y = (kImageSize / 2) - 2; y < (kImageSize / 2) + 2; ++y) {
                for (int x = (kImageSize / 2) - 2; x < (kImageSize / 2) + 2; ++x) {
                    texels.add(pathtracer::scene::luminance(Rgb(beauty.rgb((static_cast<std::size_t>(y) * kImageSize) + static_cast<std::size_t>(x)))));
                }
            }
            const double half = tools::stats::studentTTwoSided(ctx.alpha(), static_cast<double>(texels.count() - 1)) * texels.standardError();
            PT_EXPECT(ctx, std::abs(texels.mean() - row.expected) <= half,
                      std::string(row.name) + ": camera saw luminance " + std::to_string(texels.mean()) + " +/- " + std::to_string(half));
        } else {
            PT_EXPECT(ctx, seen == *reference, std::string(row.name) + ": camera saw a different radiance from the same emitter");
        }
    }
}

// Direct light on a white Lambertian floor from each shape against its closed-form irradiance, banded over iid scrambles.
PT_CHECK(area_light_irradiance, Slow, Statistical) {
    const glm::vec3 floorNormal(0.0F, 0.0F, 1.0F);
    const glm::vec3 centre(1.0F, 0.0F, 1.5F);  // clear of the camera's view of the floor's centre, as makeOverheadLight
    constexpr float kRadius = 0.4F;
    constexpr float kRadiance = 3.0F;
    // A parallel disk off its axis by rho at height h (Howell's catalogue, B-12): F = (1 - (h^2 + rho^2 - r^2) / sqrt(...)) / 2.
    const float h2 = centre.z * centre.z;
    const float rho2 = centre.x * centre.x;
    const float r2 = kRadius * kRadius;
    const float diskFactor = 0.5F * (1.0F - ((h2 + rho2 - r2) / std::sqrt(((h2 + rho2 + r2) * (h2 + rho2 + r2)) - (4.0F * rho2 * r2))));
    // A sphere wholly above the receiver's horizon: E = pi L (r/d)^2 cos(theta) to its centre, exact.
    const float d2 = glm::dot(centre, centre);
    const float sphereFactor = (r2 / d2) * (centre.z / std::sqrt(d2));
    // A closed tetrahedron, faces wound outward: the faces turned to the receiver are the polygons Lambert's formula sums.
    const std::array<glm::vec3, 4> v = {centre + glm::vec3(0.0F, 0.0F, -0.35F), centre + glm::vec3(0.35F, 0.0F, 0.2F),
                                        centre + glm::vec3(-0.18F, 0.3F, 0.2F), centre + glm::vec3(-0.18F, -0.3F, 0.2F)};
    std::vector<Triangle> faces;
    float meshIrradiance = 0.0F;
    for (const auto& [a, b, c] : {std::tuple{0, 1, 2}, std::tuple{0, 2, 3}, std::tuple{0, 3, 1}, std::tuple{1, 3, 2}}) {
        Triangle face{v[static_cast<std::size_t>(a)], v[static_cast<std::size_t>(b)], v[static_cast<std::size_t>(c)]};
        if (glm::dot(glm::cross(face.v1 - face.v0, face.v2 - face.v0), face.v0 - centre) < 0.0F) {
            std::swap(face.v1, face.v2);
        }
        if (glm::dot(glm::cross(face.v1 - face.v0, face.v2 - face.v0), -face.v0) > 0.0F) {
            meshIrradiance += std::abs(lambertPolygonIrradiance({face.v0, face.v1, face.v2, face.v2}, glm::vec3(0.0F), floorNormal, kRadiance));
        }
        faces.push_back(face);
    }
    struct Row {
        const char* name;
        pathtracer::scene::AreaLight light;
        float reference;  // Lo = E / pi off the white Lambertian floor
    };
    // A scene.json light of 100 lm, placed by buildLights: Lambertian, so L = Phi / (pi A sides), here over a disk or a sphere of kRadius.
    constexpr float kLumens = 100.0F;
    const auto fromLumens = [&](std::variant<pathtracer::config::QuadShape, pathtracer::config::DiskShape, pathtracer::config::SphereShape,
                                             pathtracer::config::MeshShape> shape, bool twoSided) {
        const std::vector<pathtracer::config::LightConfig> config{
            {centre, glm::vec3(0.0F), shape, pathtracer::scene::rgbEmission(Rgb(1.0F)), pathtracer::config::LuminousFlux{kLumens}, twoSided}};
        return pathtracer::scene::buildLights(config, glm::mat4(1.0F), "").value().front();
    };
    const float diskLumensLuminance = kLumens / (kPi * kPi * r2);
    const std::vector<Row> rows = {
        {"disk", makeDiskLight(centre, -floorNormal, kRadius, false), kRadiance * diskFactor},
        {"sphere", pathtracer::scene::SphereLight{centre, glm::mat3(1.0F), kRadius, tools::fixtures::greyEmission(kRadiance)}, kRadiance * sphereFactor},
        {"mesh", pathtracer::scene::MeshLight(faces, tools::fixtures::greyEmission(kRadiance), false), meshIrradiance / kPi},
        {"disk at 100 lm", fromLumens(pathtracer::config::DiskShape{kRadius}, false), diskLumensLuminance * diskFactor},
        {"two-sided disk at 100 lm", fromLumens(pathtracer::config::DiskShape{kRadius}, true), 0.5F * diskLumensLuminance * diskFactor},
        {"sphere at 100 lm", fromLumens(pathtracer::config::SphereShape{kRadius}, false), kLumens / (4.0F * kPi * kPi * r2) * sphereFactor},
    };
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    const Camera camera = makePointCamera();
    ctx.plan(static_cast<int>(rows.size()));
    for (const Row& row : rows) {
        const std::vector<pathtracer::scene::AreaLight> lights{row.light};
        const LitScene lit = withLights(makeLambertianFloor(), lights);
        std::optional<EmbreeAccel> accel = EmbreeAccel::build(lit.scene.worldTriangles, lit.shapes);
        tools::stats::Welford replicates;
        const std::uint64_t seed = ctx.subSeed(row.name);
        for (int r = 0; accel && r < tools::stats::kReplicates; ++r) {
            const auto scramble = static_cast<std::uint32_t>(seed + static_cast<std::uint64_t>(r));
            replicates.add(centreMean(renderPassWithLights(lit.scene, lit.instanceLightIndex, lights, nullptr, makeSettings(0, 999), *accel, pool,
                                                           /*showSky=*/false, scramble, camera)
                                          .beauty)
                               .x);
        }
        const double half = tools::stats::studentTTwoSided(ctx.alpha(), static_cast<double>(replicates.count() - 1)) * replicates.standardError();
        char detail[192];
        std::snprintf(detail, sizeof(detail), "%s: rendered %.6f +/- %.2e, closed form %.6f", row.name, replicates.mean(), half,
                      static_cast<double>(row.reference));
        std::cout << "  " << detail << '\n';
        PT_EXPECT(ctx, accel && std::abs(replicates.mean() - static_cast<double>(row.reference)) <= half, detail);
    }
}

// An unoccluded sky calibrated to E lux lights an upward white Lambertian floor at Lo = E / pi, whatever the map's own scale.
PT_CHECK(calibrated_environment_lights_the_floor_at_its_illuminance, Slow, Statistical) {
    constexpr float kLux = 400.0F;
    constexpr int kWidth = 64;
    constexpr int kHeight = 32;
    ctx.plan(1);
    // Arbitrary stored scale: the calibration, not the texels, must set the floor's level. Uniform, so bilinear is piecewise-constant.
    const EnvironmentMap env = tools::fixtures::makeEnvironment(
        kWidth, kHeight, std::vector<float>(static_cast<std::size_t>(kWidth) * kHeight * pathtracer::gfx::kRgbChannels, 0.37F), kLux);
    const LitScene lit = withLights(makeLambertianFloor(), {});
    std::optional<EmbreeAccel> accel = EmbreeAccel::build(lit.scene.worldTriangles, lit.shapes);
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    tools::stats::Welford replicates;
    const std::uint64_t seed = ctx.subSeed("calibrated sky");
    for (int r = 0; accel && r < tools::stats::kReplicates; ++r) {
        const auto scramble = static_cast<std::uint32_t>(seed + static_cast<std::uint64_t>(r));
        replicates.add(centreMean(renderPassWithLights(lit.scene, lit.instanceLightIndex, {}, &env, makeSettings(0, 999), *accel, pool,
                                                       /*showSky=*/false, scramble)
                                      .beauty)
                           .x);
    }
    const double reference = kLux / std::numbers::pi;
    const double half = tools::stats::studentTTwoSided(ctx.alpha(), static_cast<double>(replicates.count() - 1)) * replicates.standardError();
    char detail[160];
    std::snprintf(detail, sizeof(detail), "floor under a %.0f lx sky: rendered %.6f +/- %.2e cd/m^2, E / pi %.6f", kLux, replicates.mean(), half,
                  reference);
    std::cout << "  " << detail << '\n';
    PT_EXPECT(ctx, accel && std::abs(replicates.mean() - reference) <= half, detail);
}

// A convex receiver cannot occlude itself from a light it faces, so Shadow is exactly 0 however coarsely the sphere is tessellated.
PT_CHECK(quad_light_visibility_on_curved_receiver, Slow, Exact) {
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    bool ok = true;

    // At z=3, offset in x: clear of the view cone (half-width 0.18 there), yet every visible fragment keeps geoCos > 0.44 -- no terminator.
    const pathtracer::scene::QuadLight light{glm::vec3(0.5F, -0.5F, 3.0F), glm::vec3(0.0F, 1.0F, 0.0F),
                                              glm::vec3(1.0F, 0.0F, 0.0F), tools::fixtures::greyEmission(3.0F), false};

    // Chiang's origin offset is a tangent-plane distance, ~e^2/2R, so refining the mesh shrinks it: both rows must read 0 regardless.
    struct Row {
        const char* name;
        int slices;
        int stacks;
    };
    const std::array<Row, 2> rows{{{"fine   (64x32, equator edge 0.098)", kSphereSlices, kSphereStacks},
                                    {"coarse (32x16, equator edge 0.196)", 32, 16}}};

    for (const Row& row : rows) {
        TestScene scene = withSurface(makeSphereScene(/*roughness=*/1.0F, row.slices, row.stacks), indexMatched);
        std::vector<int> instanceLightIndex(scene.instances.size(), -1);
        appendQuadEmitter(scene, light, /*quadIndex=*/0, instanceLightIndex);

        std::optional<EmbreeAccel> accel = EmbreeAccel::build(scene.worldTriangles);
        if (!accel.has_value()) {
            std::cerr << "integrator_validate: FAILED to build Embree scene for curved-receiver check\n";
            finish(ctx, false, "quad_light_visibility_on_curved_receiver failed; see the rows above");
            return;
        }
        const std::vector<pathtracer::scene::AreaLight> quads{light};
        // Whole frame, not centreMean: (0,0,1) is a vertex, where the terminator offset vanishes and the failure is weakest.
        const pathtracer::scene::PathTraceResult result = renderPassWithLights(
            scene, instanceLightIndex, quads, /*env=*/nullptr, makeSettings(0, 999), *accel, pool,
            /*showSky=*/false);
        const float shadow = regionMean(result.shadowLost, 0, 0, kImageSize, kImageSize).x;
        std::cout << "  " << row.name << "   shadow " << shadow << "\n";
        if (shadow != 0.0F) {
            std::cerr << "integrator_validate: FAILED curved-receiver visibility -- " << row.name
                      << " reads shadow " << shadow
                      << ", expected exactly 0. Nothing lies between a convex receiver and a light it "
                         "faces, so a non-zero reading means the shadow ray is stopped by the light's "
                         "own front face: tMax measured at shading.position while the ray leaves from "
                         "the Chiang-offset origin.\n";
            ok = false;
        }
    }
    finish(ctx, ok, "quad_light_visibility_on_curved_receiver failed; see the rows above");
}

// Shadow is 1 - direct / unoccluded direct luminance: 0 where no direct light can arrive, never the fully-shadowed 1.
PT_CHECK(shadow_matte, Slow, Statistical) {
    // One verdict over every row, planned first: the tinted window's band reads the harness's alpha.
    ctx.plan(1);
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    const pathtracer::scene::QuadLight overhead = makeOverheadLight();
    // makeOverheadLight's edges swapped and mirrored below the floor: it faces the floor's back, across an opaque surface.
    const pathtracer::scene::QuadLight below{glm::vec3(0.5F, -0.5F, -1.5F), glm::vec3(1.0F, 0.0F, 0.0F),
                                             glm::vec3(0.0F, 1.0F, 0.0F), tools::fixtures::greyEmission(3.0F), false};
    const Material opaque = makeLambertianFloor().instances[0].material;
    // A smooth thin window tinted `tint`: its pass-through is nonlinear in the tint, each lane depending on its own tint alone.
    const auto window = [&opaque](const glm::vec3& tint) {
        Material material = opaque;
        material.geometryThinWalled = true;
        material.transmissionWeight = 1.0F;
        material.specularRoughness = 0.0F;
        material.specularIor = 1.5F;
        material.transmissionColor = Rgb(tint);
        return material;
    };
    Material halfPresent = opaque;
    halfPresent.geometryOpacity = 0.5F;  // the shadow ray keeps (1 - alpha) + alpha * 0 = 0.5 exactly

    // The centre block's Shadow, unoccluded direct luminance and Beauty luminance, one render of a floor under `quads` and a wall.
    struct Reading {
        float shadow;
        float unoccluded;
        float beauty;
    };
    const auto read = [&](const TestScene& floor, const std::vector<pathtracer::scene::QuadLight>& quads, const Material* wall,
                          std::uint32_t scramble = 7U, int lightCandidates = 1) -> std::optional<Reading> {
        PathTraceSettings settings = makeSettings(0, 999);
        settings.lightCandidates = lightCandidates;
        TestScene scene = floor;
        std::vector<int> instanceLightIndex(scene.instances.size(), -1);
        for (std::size_t i = 0; i < quads.size(); ++i) {
            appendQuadEmitter(scene, quads[i], static_cast<int>(i), instanceLightIndex);
        }
        if (wall != nullptr) {
            appendWall(scene, *wall, instanceLightIndex);
        }
        std::optional<EmbreeAccel> accel = EmbreeAccel::build(scene.worldTriangles);
        if (!accel.has_value()) {
            return std::nullopt;
        }
        const pathtracer::scene::PathTraceResult result =
            renderPassWithLights(scene, instanceLightIndex, std::vector<pathtracer::scene::AreaLight>(quads.begin(), quads.end()),
                                 /*env=*/nullptr, settings, *accel, pool, false, scramble);
        pathtracer::debug::FilterInput input{result.beauty};
        input.shadowLost = &result.shadowLost;
        input.shadowUnoccluded = &result.shadowUnoccluded;
        const pathtracer::gfx::HdrImage shadow = pathtracer::debug::evaluateFilterAov(pathtracer::debug::AovId::Shadow, input, pool);
        return Reading{centreMean(shadow).x, centreMean(result.shadowUnoccluded).x, pathtracer::scene::luminance(Rgb(centreMean(result.beauty)))};
    };

    const TestScene lambert = makeLambertianFloor();
    const TestScene mirror = withSurface(makeQuadScene(/*roughness=*/0.0F), metallic(1.0F));
    const std::vector<pathtracer::scene::QuadLight> above{overhead};
    struct Row {
        const char* name;
        const TestScene* floor;
        std::vector<pathtracer::scene::QuadLight> quads;
        const Material* wall;
        float shadow;
        bool lit;  // whether any direct light reaches the floor, so the unoccluded mean must be positive rather than exactly 0
    };
    const std::array<Row, 6> rows{{
        {"open light", &lambert, above, nullptr, 0.0F, true},
        {"opaque wall", &lambert, above, &opaque, 1.0F, true},
        {"half-present wall", &lambert, above, &halfPresent, 0.5F, true},
        {"smooth mirror", &mirror, above, nullptr, 0.0F, false},
        {"light behind the floor", &lambert, {below}, nullptr, 0.0F, false},
        {"no light", &lambert, {}, nullptr, 0.0F, false},
    }};
    bool ok = true;
    for (const Row& row : rows) {
        // The lanes share the kept candidate's scale, so their ratio is as exact resampled as drawn alone.
        for (const int lightCandidates : {1, 4}) {
            const std::optional<Reading> reading = read(*row.floor, row.quads, row.wall, 7U, lightCandidates);
            if (!reading.has_value()) {
                PT_EXPECT(ctx, false, "failed to build the Embree shadow scene");
                return;
            }
            std::cout << "  " << row.name << ", of " << lightCandidates << "   shadow " << reading->shadow << "   unoccluded " << reading->unoccluded << '\n';
            const bool shadowOk = reading->shadow == row.shadow;
            const bool unoccludedOk = row.lit ? reading->unoccluded > 0.0F : reading->unoccluded == 0.0F;
            if (!shadowOk || !unoccludedOk) {
                std::cerr << "integrator_validate: FAILED shadow matte, " << row.name << ", of " << lightCandidates << " -- shadow "
                          << reading->shadow << ", unoccluded " << reading->unoccluded << '\n';
                ok = false;
            }
        }
    }

    // A (lo, hi, lo) window's lit share, luminance-weighted, as Beauty's luminance ratio through and without it estimates independently.
    const Material tinted = window(glm::vec3(0.1F, 0.9F, 0.1F));
    tools::stats::Welford share;
    tools::stats::Welford ratio;
    const std::uint64_t seed = ctx.subSeed("tinted window");
    for (int r = 0; r < tools::stats::kReplicates; ++r) {
        const auto scramble = static_cast<std::uint32_t>(seed + (3 * static_cast<std::uint64_t>(r)));
        const std::optional<Reading> matte = read(lambert, above, &tinted, scramble);
        const std::optional<Reading> through = read(lambert, above, &tinted, scramble + 1);
        const std::optional<Reading> open = read(lambert, above, nullptr, scramble + 1);
        if (!matte || !through || !open) {
            PT_EXPECT(ctx, false, "failed to build the Embree window scene");
            return;
        }
        share.add(1.0 - matte->shadow);
        // Paired at one scramble, so the ratio's spread is the window's alone.
        ratio.add(through->beauty / open->beauty);
    }
    const double difference = share.mean() - ratio.mean();
    std::cout << "  tinted window   lit share " << share.mean() << "   Beauty through over open " << ratio.mean() << '\n';
    if (!tools::stats::differenceBand(share, ratio, ctx.alpha()).contains(difference)) {
        std::cerr << "integrator_validate: FAILED shadow matte, tinted window -- lit share " << share.mean() << ", Beauty's luminance ratio "
                  << ratio.mean() << '\n';
        ok = false;
    }
    PT_EXPECT(ctx, ok, "shadow_matte failed; see the rows above");
}

// A blocker hiding a light's near part: the penumbra reads 1 - E(visible part) / E(whole light) by the Lambert polygon form factor.
PT_CHECK(shadow_matte_penumbra, Slow, Statistical) {
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    // A blocker below the light, its near edge outside the view cone and past the light's in y, so only its far edge casts the penumbra.
    struct Row {
        const char* name;
        pathtracer::scene::QuadLight light;
        float blockerHeight;
        float blockerNear;
        float blockerFar;
        int lightCandidates;
    };
    // A small far light and a large near one: the ratio holds whatever solid angle the light subtends.
    const pathtracer::scene::QuadLight nearLight{glm::vec3(0.4F, -1.5F, 0.5F), glm::vec3(0.0F, 3.0F, 0.0F), glm::vec3(3.0F, 0.0F, 0.0F),
                                                 tools::fixtures::greyEmission(3.0F)};
    const std::array<Row, 4> rows{{
        {"small far light", makeOverheadLight(), 1.45F, 0.4F, 1.0F, 1},
        {"small far light, of 4", makeOverheadLight(), 1.45F, 0.4F, 1.0F, 4},
        {"large near light", nearLight, 0.45F, 0.35F, 1.4F, 1},
        {"large near light, of 4", nearLight, 0.45F, 0.35F, 1.4F, 4},
    }};
    const glm::vec3 normal(0.0F, 0.0F, 1.0F);
    const glm::vec4 tangent(1.0F, 0.0F, 0.0F, 1.0F);
    ctx.plan(static_cast<int>(rows.size()));
    const double t = tools::stats::studentTTwoSided(ctx.alpha(), tools::stats::kReplicates - 1);
    const Camera camera = makePointCamera();
    PathTraceSettings settings = perReplicate(makeSettings(0, 999));
    for (const Row& row : rows) {
        settings.lightCandidates = row.lightCandidates;
        const pathtracer::scene::QuadLight& light = row.light;
        TestScene scene = makeLambertianFloor();
        std::vector<int> instanceLightIndex(scene.instances.size(), -1);
        appendQuadEmitter(scene, light, /*quadIndex=*/0, instanceLightIndex);
        const float reach = glm::length(light.edge0);  // past the light's own y extent on both sides
        const auto vertex = [&](float x, float y) {
            return ShadingVertex{glm::vec3(x, y, row.blockerHeight), normal, glm::vec2(0.5F, 0.5F), tangent};
        };
        const ShadingVertex b0 = vertex(row.blockerNear, -reach);
        const ShadingVertex b1 = vertex(row.blockerFar, -reach);
        const ShadingVertex b2 = vertex(row.blockerFar, reach);
        const ShadingVertex b3 = vertex(row.blockerNear, reach);
        const int blocker = static_cast<int>(scene.instances.size());
        scene.worldTriangles.push_back(Triangle{b0.position, b1.position, b2.position});
        scene.worldTriangles.push_back(Triangle{b0.position, b2.position, b3.position});
        scene.triangles.world.push_back(ShadingTriangle{b0, b1, b2, blocker});
        scene.triangles.world.push_back(ShadingTriangle{b0, b2, b3, blocker});
        scene.instances.push_back(MeshInstance{makeLambertianFloor().instances[0].material, glm::mat4(1.0F), "blocker"});
        instanceLightIndex.push_back(-1);
        std::optional<EmbreeAccel> accel = EmbreeAccel::build(scene.worldTriangles);
        if (!accel.has_value()) {
            PT_EXPECT(ctx, false, "failed to build the Embree penumbra scene");
            return;
        }
        // Replicate passes summed into one 512-sample pair of shadow lanes, which the AOV divides as a render does.
        const std::vector<pathtracer::scene::AreaLight> quads{light};
        pathtracer::scene::PathTraceResult summed;
        tools::stats::Welford lost;
        tools::stats::Welford unoccluded;
        std::array<double, tools::stats::kReplicates> lostReadings{};
        std::array<double, tools::stats::kReplicates> unoccludedReadings{};
        const std::uint64_t seed = ctx.subSeed(row.name);
        for (int r = 0; r < tools::stats::kReplicates; ++r) {
            const pathtracer::scene::PathTraceResult result =
                renderPassWithLights(scene, instanceLightIndex, quads, /*env=*/nullptr, settings, *accel, pool,
                                     /*showSky=*/false, static_cast<std::uint32_t>(seed + static_cast<std::uint64_t>(r)), camera);
            lostReadings[static_cast<std::size_t>(r)] = centreMean(result.shadowLost).x;
            unoccludedReadings[static_cast<std::size_t>(r)] = centreMean(result.shadowUnoccluded).x;
            lost.add(lostReadings[static_cast<std::size_t>(r)]);
            unoccluded.add(unoccludedReadings[static_cast<std::size_t>(r)]);
            if (r == 0) {
                summed = result;
                continue;
            }
            for (std::size_t i = 0; i < result.shadowLost.texels.size(); ++i) {
                summed.shadowLost.texels[i] += result.shadowLost.texels[i];
                summed.shadowUnoccluded.texels[i] += result.shadowUnoccluded.texels[i];
            }
        }
        pathtracer::debug::FilterInput input{summed.beauty};
        input.shadowLost = &summed.shadowLost;
        input.shadowUnoccluded = &summed.shadowUnoccluded;
        const double shadow = centreMean(pathtracer::debug::evaluateFilterAov(pathtracer::debug::AovId::Shadow, input, pool)).x;
        // Ratio estimator lost / unoccluded (Cochran 1977 6.3): SE from the residuals l - R u, its bias at most CV(u) of that SE.
        const double ratio = lost.mean() / unoccluded.mean();
        tools::stats::Welford residuals;
        for (int r = 0; r < tools::stats::kReplicates; ++r) {
            residuals.add(lostReadings[static_cast<std::size_t>(r)] - (ratio * unoccludedReadings[static_cast<std::size_t>(r)]));
        }
        const double standardError = residuals.standardError() / unoccluded.mean();
        const double half = (t + (unoccluded.standardError() / unoccluded.mean())) * standardError;

        // From the origin the blocker's far edge projects onto the light plane at x = edge * z_light / z_blocker; the light past it shows.
        const float lightZ = light.origin.z;
        const float visibleFrom = row.blockerFar * lightZ / row.blockerHeight;
        const float far = light.origin.x + glm::length(light.edge1);
        const float nearY = light.origin.y;
        const float farY = light.origin.y + glm::length(light.edge0);
        const std::array<glm::vec3, 4> whole{light.origin, light.origin + light.edge0, light.origin + light.edge0 + light.edge1,
                                             light.origin + light.edge1};
        const std::array<glm::vec3, 4> visible{glm::vec3(visibleFrom, nearY, lightZ), glm::vec3(visibleFrom, farY, lightZ),
                                               glm::vec3(far, farY, lightZ), glm::vec3(far, nearY, lightZ)};
        const double expected = 1.0 - (lambertPolygonIrradiance(visible, glm::vec3(0.0F), normal, light.radiance.luminance()) /
                                       lambertPolygonIrradiance(whole, glm::vec3(0.0F), normal, light.radiance.luminance()));
        char detail[192];
        std::snprintf(detail, sizeof(detail), "%s: Shadow %.5f +/- %.1e vs 1 - E(visible) / E(whole) %.5f", row.name, shadow, half, expected);
        std::cout << "  " << detail << '\n';
        PT_EXPECT(ctx, std::abs(shadow - expected) <= half, detail);
    }
}

// Quadratic falloff is implicit: NEE divides by selectionPdf/solidAngle, and nothing asserted the point-source limit until this.
PT_CHECK(quad_light_inverse_square, Slow, Statistical) {
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    // Small square light offset in x to clear the view cone, held FIXED across the sweep, so the true distance is sqrt(kOffsetX^2 + z^2).
    constexpr float kOffsetX = 0.5F;
    constexpr float kSide = 0.2F;
    constexpr float kRadiance = 4.0F;
    const auto makeLight = [](float centreX, float z, float side, float radiance) {
        return pathtracer::scene::QuadLight{glm::vec3(centreX - (side * 0.5F), -side * 0.5F, z),
                                         glm::vec3(0.0F, side, 0.0F), glm::vec3(side, 0.0F, 0.0F),
                                         tools::fixtures::greyEmission(radiance), false};
    };
    struct Row {
        const char* name;
        pathtracer::scene::QuadLight light;
        bool nearField;  // the conditioning guard: the point model must fall outside the rendered band
    };
    const std::array<Row, 5> rows{{
        {"z=0.5  small", makeLight(kOffsetX, 0.5F, kSide, kRadiance), false},
        {"z=1.0  small", makeLight(kOffsetX, 1.0F, kSide, kRadiance), false},
        {"z=2.0  small", makeLight(kOffsetX, 2.0F, kSide, kRadiance), false},
        {"z=4.0  small", makeLight(kOffsetX, 4.0F, kSide, kRadiance), false},
        // Near field: a light 30x wider at half the nearest distance, subtending nearly the whole hemisphere, where irradiance flattens.
        {"z=0.5  large (near field)", makeLight(3.5F, 0.5F, 6.0F, 1.0F), true},
    }};
    // Every row against the exact polygon irradiance; the near-field row must resolve the point model's error; the small rows approach it.
    ctx.plan(static_cast<int>(rows.size()) + 2);
    const double alpha = ctx.alpha();
    const double t = tools::stats::studentTTwoSided(alpha, tools::stats::kReplicates - 1);
    std::cout << "integrator_validate: quad light inverse-square limit (E*d^2 / (L*A*cos_r*cos_l))\n";
    double previousPointError = std::numeric_limits<double>::infinity();
    bool converging = true;
    for (const Row& row : rows) {
        TestScene scene = makeLambertianFloor();
        std::vector<int> instanceLightIndex(scene.instances.size(), -1);
        appendQuadEmitter(scene, row.light, /*quadIndex=*/0, instanceLightIndex);
        std::optional<EmbreeAccel> accel = EmbreeAccel::build(scene.worldTriangles);
        if (!accel.has_value()) {
            ctx.recordFailure("EmbreeAccel::build", row.name, __FILE__, __LINE__);
            return;
        }
        const tools::stats::Welford lo = renderLitCentre(scene, instanceLightIndex, {row.light}, makeSettings(0, 999), *accel, pool, ctx.subSeed(row.name));
        const std::array<glm::vec3, 4> corners{row.light.origin, row.light.origin + row.light.edge0,
                                               row.light.origin + row.light.edge0 + row.light.edge1, row.light.origin + row.light.edge1};
        const glm::vec3 receiverNormal(0.0F, 0.0F, 1.0F);
        const double exact = lambertPolygonIrradiance(corners, glm::vec3(0.0F), receiverNormal, row.light.radiance.luminance()) / std::numbers::pi;
        // Point-source limit: E = L * A * cos(theta_r) * cos(theta_l) / d^2, evaluated at the light's centre.
        const glm::vec3 centre = row.light.origin + (row.light.edge0 * 0.5F) + (row.light.edge1 * 0.5F);
        const float distance = glm::length(centre);
        const glm::vec3 toLight = centre / distance;
        const float area = glm::length(row.light.edge0) * glm::length(row.light.edge1);
        const double point = row.light.radiance.luminance() * area * glm::dot(toLight, receiverNormal) * glm::dot(-toLight, row.light.normal) /
                             (distance * distance) / std::numbers::pi;
        char detail[192];
        std::snprintf(detail, sizeof(detail), "%s: d %.3f, rendered %.9f (SE %.1e), exact %.9f, point model %.6f", row.name,
                      static_cast<double>(distance), lo.mean(), lo.standardError(), exact, point);
        std::cout << "  " << detail << '\n';
        PT_EXPECT(ctx, matchesReference(lo, exact, alpha, 0.0), detail);
        if (row.nearField) {
            // Keeps the far rows honest: a render whose band also held the point model would prove nothing about the near field.
            PT_EXPECT(ctx, std::abs(lo.mean() - point) > t * lo.standardError(), std::string(detail) + ": the point model is not resolved");
            continue;
        }
        // The exact form must approach the point model monotonically, so a renderer that tracks it reaches the inverse-square limit.
        const double pointError = std::abs((exact / point) - 1.0);
        converging = converging && pointError < previousPointError;
        previousPointError = pointError;
    }
    PT_EXPECT(ctx, converging, "|E_exact / E_point - 1| did not fall monotonically with distance over the small rows");
}

// --- Ray-traced ambient occlusion (path_tracer.cpp's AO lane) ---------------------------------------

// Wall distance for the AO checks, 10x makeCornerScene's default: holds AO(c) curvature bias to 3.3e-5 and keeps c > 1 at every pixel.
constexpr float kAoWallDistance = 10.0F;
// The frame's spread of c about its nominal value at kAoWallDistance biases the frame mean by at most this against AO(c).
constexpr double kAoCurvatureBias = 3.3e-5;
// One rho draw per sample, so error falls as 1/sqrt(N): the row's budget, split over kReplicates passes.
constexpr int kAoSamplesPerPixel = 1024;

// Closed-form cosine-weighted obscurance for the corner scene, in double: three O(1) terms whose sum vanishes as (1-c)^(7/2).
float analyticAmbientOcclusion(float c) {
    if (c >= 1.0F) {
        return 1.0F;
    }
    const double x = static_cast<double>(c);
    const double s = std::sqrt(1.0 - (x * x));
    const double deficit =
        ((1.0 - (2.0 * x * x)) * std::acos(x)) + (5.0 * x * s) - (4.0 * x * std::log((1.0 + s) / x));
    return static_cast<float>(1.0 - (deficit / std::numbers::pi));
}

// One AO row over the whole frame at maxBounces=0, AO ignoring view direction; c >= 1 leaves nothing in range, so every ray reads 1.
void expectAoRow(tools::check::Context& ctx, double t, const char* label, const TestScene& scene, const EnvironmentMap& env, float c,
                 EmbreeAccel& accel, pathtracer::scene::ThreadPool& pool) {
    PathTraceSettings settings = makeSettings(/*maxBounces=*/0, 999);
    settings.samplesPerPass = kAoSamplesPerPixel / tools::stats::kReplicates;
    settings.aoMaxDistance = kAoWallDistance / c;
    const tools::stats::Welford ao = replicatedScalar(ctx.subSeed(label), [&](std::uint32_t scramble) {
        return static_cast<double>(regionMean(renderPass(scene, env, settings, accel, pool, true, scramble).ao, 0, 0, kImageSize, kImageSize).x);
    });
    const double expected = analyticAmbientOcclusion(c);
    const double half = c >= 1.0F ? 0.0 : (t * ao.standardError()) + kAoCurvatureBias;
    char detail[192];
    std::snprintf(detail, sizeof(detail), "%s: measured %.6f vs analytic %.6f +/- %.2e", label, ao.mean(), expected, half);
    std::cout << "  " << detail << '\n';
    PT_EXPECT(ctx, std::abs(ao.mean() - expected) <= half, detail);
}

struct AoCase {
    const char* name;
    float c;  // d / aoMaxDistance
};

// Ray-traced AO against its closed form: an unoccluded plane, then a sweep over c excluding three wrong integrators
PT_CHECK(ambient_occlusion_analytic, Slow, Statistical) {
    std::cout << "integrator_validate: ambient occlusion vs analytic cosine-weighted visibility\n";
    const EnvironmentMap env = makeUniformEnvironment();
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    const TestScene openScene = makeQuadScene(1.0F);
    const TestScene corner = makeCornerScene(1.0F, kAoWallDistance);
    std::optional<EmbreeAccel> openAccel = EmbreeAccel::build(openScene.worldTriangles);
    std::optional<EmbreeAccel> cornerAccel = EmbreeAccel::build(corner.worldTriangles);
    if (!openAccel.has_value() || !cornerAccel.has_value()) {
        ctx.recordFailure("EmbreeAccel::build", "AO plane or corner", __FILE__, __LINE__);
        return;
    }
    const std::array<AoCase, 4> sweep{{{"corner c=0.05 (half-space limit)", 0.05F},
                                        {"corner c=0.15", 0.15F},
                                        {"corner c=0.25", 0.25F},
                                        {"corner c=0.50", 0.5F}}};
    ctx.plan(static_cast<int>(sweep.size()) + 1);
    const double t = tools::stats::studentTTwoSided(ctx.alpha(), tools::stats::kReplicates - 1);
    // Nothing to occlude: the plane's c is effectively infinite, so its lane reads exactly 1.
    expectAoRow(ctx, t, "unoccluded plane", openScene, env, 1.0F, *openAccel, pool);
    for (const AoCase& testCase : sweep) {
        expectAoRow(ctx, t, testCase.name, corner, env, testCase.c, *cornerAccel, pool);
    }
}

// aoMaxDistance bracketed on one geometry: inside, the wall darkens the lane; outside, every ray escapes and the lane reads exactly 1.0.
PT_CHECK(ambient_occlusion_distance_bound, Slow, Statistical) {
    std::cout << "integrator_validate: ambient occlusion respects aoMaxDistance\n";
    const EnvironmentMap env = makeUniformEnvironment();
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    const TestScene corner = makeCornerScene(1.0F, kAoWallDistance);
    std::optional<EmbreeAccel> accel = EmbreeAccel::build(corner.worldTriangles);
    if (!accel.has_value()) {
        ctx.recordFailure("EmbreeAccel::build", "AO corner", __FILE__, __LINE__);
        return;
    }
    const std::array<AoCase, 2> cases{{{"occluder inside range (c=0.50)", 0.5F},
                                        {"occluder just outside range (c=1.10)", 1.1F}}};
    ctx.plan(static_cast<int>(cases.size()));
    const double t = tools::stats::studentTTwoSided(ctx.alpha(), tools::stats::kReplicates - 1);
    for (const AoCase& testCase : cases) {
        expectAoRow(ctx, t, testCase.name, corner, env, testCase.c, *accel, pool);
    }
}

}  // namespace

// Alpha is filtered primary coverage: the half-plane x < 0 images onto columns left of the centre line, the frame's x = 8.
PT_CHECK(alpha_is_filtered_primary_coverage, Fast, Exact) {
    // A pixel's samples reach kFilterRadius = 1.5 px from its centre c + 0.5: columns 0-6 see only the plane, 9-15 only the sky.
    constexpr int kLastOpaque = 6;
    constexpr int kFirstClear = 9;
    TestScene scene = makeTwoInstanceScene(1.0F);
    scene.worldTriangles.resize(2);
    scene.triangles.world.resize(2);
    scene.instances.resize(1);
    std::optional<EmbreeAccel> accel = EmbreeAccel::build(scene.worldTriangles);
    const EnvironmentMap env = makeUniformEnvironment();
    PathTraceSettings settings = makeSettings(1, 1);
    // N shifted strata put a sample in any u-interval of length 2/N: 32 covers the 11.9% filter tail past an edge pixel's 0.5 px.
    settings.samplesPerPass = 32;
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    const pathtracer::scene::PathTraceResult hidden = renderPass(scene, env, settings, *accel, pool, /*showSky=*/false);
    const pathtracer::scene::PathTraceResult shown = renderPass(scene, env, settings, *accel, pool, /*showSky=*/true);
    // The lane is the mean of 0/1 samples, n/n exactly: an all-opaque pixel reads 1 with no rounding.
    const auto opaque = [](float alpha) { return alpha == 1.0F; };
    bool interior = true;
    bool edge = true;
    bool monotone = true;
    bool premultiplied = true;
    bool opaqueSky = true;
    for (int y = 0; y < kImageSize; ++y) {
        for (int x = 0; x < kImageSize; ++x) {
            const std::size_t pixel = (static_cast<std::size_t>(y) * kImageSize) + static_cast<std::size_t>(x);
            const float alpha = hidden.alpha.texels[pixel];
            interior = interior && (x > kLastOpaque || opaque(alpha)) && (x < kFirstClear || alpha == 0.0F);
            edge = edge && (x <= kLastOpaque || x >= kFirstClear || (alpha > 0.0F && !opaque(alpha)));
            monotone = monotone && (x == 0 || alpha <= hidden.alpha.texels[pixel - 1] || opaque(alpha));
            premultiplied = premultiplied && (alpha > 0.0F || hidden.beauty.rgb(pixel) == glm::vec3(0.0F));
            opaqueSky = opaqueSky && opaque(shown.alpha.texels[pixel]);
        }
    }
    ctx.plan(5);
    PT_EXPECT(ctx, interior, "a pixel whose whole filter support sees only plane or only sky is not exactly 1 or 0");
    PT_EXPECT(ctx, edge, "a pixel whose support straddles the edge is not strictly between 0 and 1");
    PT_EXPECT(ctx, monotone, "coverage rises moving off the half-plane");
    PT_EXPECT(ctx, premultiplied, "a transparent pixel carries radiance with the sky hidden");
    PT_EXPECT(ctx, opaqueSky, "a shown sky is not opaque");
}

// Film offsets are filter-distributed: the coverage of a pixel 0.5 px from a half-plane's edge is the filter's mass past that edge.
PT_CHECK(film_offsets_follow_the_filter_cdf, Fast, Exact) {
    // Blackman-Harris (Harris 1978) over t in [0, 1] spanning +/-1.5 px: offset < -0.5 px is t < 1/3, from the closed-form integral.
    constexpr double kTwoPi = 2.0 * std::numbers::pi;
    const auto integral = [](double t) {
        return (0.35875 * t) - (0.48829 * std::sin(kTwoPi * t) / kTwoPi) + (0.14128 * std::sin(2.0 * kTwoPi * t) / (2.0 * kTwoPi)) -
               (0.01168 * std::sin(3.0 * kTwoPi * t) / (3.0 * kTwoPi));
    };
    const double tail = integral(1.0 / 3.0) / integral(1.0);
    // Shifted strata hold one sample per 1/N cell, so an interval's count is within 2 of N times its length; 1024 separates a tent.
    constexpr int kSamples = 1024;
    constexpr double kBound = 2.0 / kSamples;
    constexpr int kOpaqueEdge = (kImageSize / 2) - 1;
    TestScene scene = makeTwoInstanceScene(1.0F);
    scene.worldTriangles.resize(2);
    scene.triangles.world.resize(2);
    scene.instances.resize(1);
    std::optional<EmbreeAccel> accel = EmbreeAccel::build(scene.worldTriangles);
    const EnvironmentMap env = makeUniformEnvironment();
    PathTraceSettings settings = makeSettings(0, 1);
    settings.samplesPerPass = kSamples;
    const pathtracer::scene::PathTraceResult traced =
        renderPass(scene, env, settings, *accel, sharedPool(ctx.threads()), /*showSky=*/false);
    double worst = 0.0;
    for (int y = 0; y < kImageSize; ++y) {
        const std::size_t row = static_cast<std::size_t>(y) * kImageSize;
        worst = std::max({worst, std::abs(traced.alpha.texels[row + kOpaqueEdge] - (1.0 - tail)),
                          std::abs(traced.alpha.texels[row + kOpaqueEdge + 1] - tail)});
    }
    ctx.plan(1);
    char detail[160];
    std::snprintf(detail, sizeof(detail), "edge coverage is %.4g from the filter's tail mass %.4g, over the stratified bound %.4g", worst,
                  tail, kBound);
    PT_EXPECT(ctx, worst <= kBound, detail);
}

namespace {

// Blackman-Harris (Harris 1978) at radius r of the renderer's 1.5 px window, w(t) at t = 1/2 + r/3: transcribed, not shared.
double radialWindow(double r) {
    constexpr double kTwoPi = 2.0 * std::numbers::pi;
    const double t = 0.5 + (r / 3.0);
    return 0.35875 - (0.48829 * std::cos(kTwoPi * t)) + (0.14128 * std::cos(2.0 * kTwoPi * t)) - (0.01168 * std::cos(3.0 * kTwoPi * t));
}

// The radial window's mass past a line d from its centre: composite Simpson, r = d + (R - d) s^2 removing acos(d/r)'s square-root edge.
double radialTailMass(double d) {
    constexpr double kRadius = 1.5;
    constexpr int kIntervals = 4096;
    const auto simpson = [](const auto& g) {
        double sum = g(0.0) + g(1.0);
        for (int i = 1; i < kIntervals; ++i) {
            sum += (i % 2 == 1 ? 4.0 : 2.0) * g(static_cast<double>(i) / kIntervals);
        }
        return sum / (3.0 * kIntervals);
    };
    const double past = simpson([d](double s) {
        const double r = d + ((kRadius - d) * s * s);
        return radialWindow(r) * r * 2.0 * std::acos(d / r) * 2.0 * (kRadius - d) * s;
    });
    const double total = 2.0 * std::numbers::pi * kRadius * simpson([](double u) { return radialWindow(kRadius * u) * kRadius * u; });
    return past / total;
}

// Mean over the pixels a half-plane edge cuts of each one's tail estimate minus the oracle's, per independent scramble.
tools::stats::Welford hexagonalTailResiduals(const TestScene& scene, EmbreeAccel& accel, const EnvironmentMap& env,
                                             const PathTraceSettings& settings, pathtracer::scene::ThreadPool& pool, const Camera& camera,
                                             bool horizontalEdge, std::uint64_t seed) {
    const pathtracer::gfx::PixelLattice lattice = camera.pixelLattice();
    const glm::vec2 edge = 0.5F * pathtracer::gfx::frameExtent(lattice, kImageSize, kImageSize);
    // Each cut pixel's index, signed distance and oracle, fixed across scrambles, so the Simpson rules run once per pixel.
    struct CutPixel {
        std::size_t pixel;
        double signedDistance;
        double oracle;
    };
    std::vector<CutPixel> cuts;
    for (int y = 0; y < kImageSize; ++y) {
        for (int x = 0; x < kImageSize; ++x) {
            const glm::vec2 centre = pathtracer::gfx::pixelCentre(lattice, x, y);
            // The plane is x < 0: left of the vertical edge, and above the horizontal one under the 90-degree roll.
            const double signedDistance = horizontalEdge ? edge.y - centre.y : edge.x - centre.x;
            if (std::abs(signedDistance) >= 1.5) {
                continue;
            }
            cuts.push_back({(static_cast<std::size_t>(y) * kImageSize) + static_cast<std::size_t>(x), signedDistance,
                            radialTailMass(std::abs(signedDistance))});
        }
    }
    const int cut = static_cast<int>(cuts.size());
    return replicatedScalar(seed, [&](std::uint32_t scramble) {
        const pathtracer::scene::PathTraceResult traced =
            renderPass(scene, env, settings, accel, pool, /*showSky=*/false, scramble, camera);
        double sum = 0.0;
        for (const CutPixel& c : cuts) {
            const double alpha = traced.alpha.texels[c.pixel];
            const double tail = c.signedDistance > 0.0 ? 1.0 - alpha : alpha;
            sum += tail - c.oracle;
        }
        return sum / cut;
    });
}

}  // namespace

// Hexagonal film offsets follow the radial window: an edge's coverage is its tail mass at both row parities and on both axes.
PT_CHECK(hexagonal_film_offsets_follow_the_radial_filter, Fast, Statistical) {
    TestScene scene = makeTwoInstanceScene(1.0F);
    scene.worldTriangles.resize(2);
    scene.triangles.world.resize(2);
    scene.instances.resize(1);
    std::optional<EmbreeAccel> accel = EmbreeAccel::build(scene.worldTriangles);
    const EnvironmentMap env = makeUniformEnvironment();
    PathTraceSettings settings = makeSettings(0, 1);
    settings.samplesPerPass = 64;
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    const Camera base = makeCamera();
    const auto hexagonal = [&base](glm::vec3 rotationDegrees) {
        return Camera(base.position(), rotationDegrees, base.filmBack(), base.focalLengthMm(), base.nearClip(), base.farClip(),
                      base.aperture(), base.shutterSeconds(), base.iso(), pathtracer::scene::Lens{},
                      pathtracer::gfx::PixelLattice::Hexagonal);
    };
    // Rolled 90 degrees, the camera's up is world -x, so the same plane's edge crosses the rows at d = sqrt(3)/4 instead of the columns.
    const std::array<std::pair<const char*, tools::stats::Welford>, 2> axes{{
        {"vertical edge",
         hexagonalTailResiduals(scene, *accel, env, settings, pool, hexagonal(glm::vec3(0.0F)), false, ctx.subSeed("vertical edge"))},
        {"horizontal edge", hexagonalTailResiduals(scene, *accel, env, settings, pool, hexagonal(glm::vec3(0.0F, 0.0F, 90.0F)), true,
                                                   ctx.subSeed("horizontal edge"))},
    }};
    ctx.plan(2);
    const double threshold = tools::stats::studentTTwoSided(ctx.alpha(), tools::stats::kReplicates - 1);
    for (const auto& [name, residuals] : axes) {
        char detail[192];
        std::snprintf(detail, sizeof(detail), "%s: mean tail residual %.3g over %d scrambles, %.3g standard errors against %.3g", name,
                      residuals.mean(), tools::stats::kReplicates, residuals.mean() / residuals.standardError(), threshold);
        PT_EXPECT(ctx, std::abs(residuals.mean()) <= threshold * residuals.standardError(), detail);
    }
}

namespace {

// The von Mises-Fisher lobe's mass past a plane through the eye, c = n . axis: Simpson over its CDF, the azimuth fraction per theta.
double lobeCoverage(double kappa, double c) {
    constexpr int kIntervals = 4096;
    const double mass = -std::expm1(-2.0 * kappa);
    const double s = std::sqrt(std::max(0.0, 1.0 - (c * c)));
    // At polar angle theta the covered azimuth is acos(-c cos(theta) / (s sin(theta))) / pi, s = sqrt(1 - c^2).
    const auto covered = [&](double probability) {
        const double v = std::min(2.0, -std::log1p(-probability * mass) / kappa);
        const double sinTheta = std::sqrt(v * (2.0 - v));
        if (sinTheta == 0.0) {
            return c > 0.0 ? 1.0 : 0.0;
        }
        return std::acos(std::clamp(-c * (1.0 - v) / (s * sinTheta), -1.0, 1.0)) / std::numbers::pi;
    };
    double sum = covered(0.0) + covered(1.0);
    for (int i = 1; i < kIntervals; ++i) {
        sum += (i % 2 == 1 ? 4.0 : 2.0) * covered(static_cast<double>(i) / kIntervals);
    }
    return sum / (3.0 * kIntervals);
}

}  // namespace

// A facet's lobe replaces the film filter: each pixel's coverage of a half-plane edge is the lobe's mass past it, on both lattices.
PT_CHECK(acceptance_coverage_follows_the_lobe, Fast, Statistical) {
    TestScene scene = makeTwoInstanceScene(1.0F);
    scene.worldTriangles.resize(2);
    scene.triangles.world.resize(2);
    scene.instances.resize(1);
    std::optional<EmbreeAccel> accel = EmbreeAccel::build(scene.worldTriangles);
    const EnvironmentMap env = makeUniformEnvironment();
    PathTraceSettings settings = makeSettings(0, 1);
    settings.samplesPerPass = 64;
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    const Camera base = makeCamera();
    struct Case {
        pathtracer::gfx::PixelLattice lattice;
        float acceptanceDegrees;
    };
    // A pixel spans 0.64 degrees here, so these facets reach about one and five pixels past the edge.
    constexpr std::array<Case, 4> kCases{{{pathtracer::gfx::PixelLattice::Square, 1.0F},
                                          {pathtracer::gfx::PixelLattice::Square, 3.0F},
                                          {pathtracer::gfx::PixelLattice::Hexagonal, 1.0F},
                                          {pathtracer::gfx::PixelLattice::Hexagonal, 3.0F}}};
    ctx.plan(static_cast<int>(kCases.size()));
    const double threshold = tools::stats::studentTTwoSided(ctx.alpha(), tools::stats::kReplicates - 1);
    // Only pixels the edge actually splits: elsewhere both the estimate and the oracle are 0 or 1 to within float.
    constexpr double kSplit = std::numeric_limits<float>::epsilon();
    for (const Case& testCase : kCases) {
        const Camera camera(base.position(), base.rotationDegrees(), base.filmBack(), base.focalLengthMm(), base.nearClip(), base.farClip(),
                            base.aperture(), base.shutterSeconds(), base.iso(), pathtracer::scene::Lens{}, testCase.lattice,
                            testCase.acceptanceDegrees);
        const double kappa = pathtracer::scene::acceptanceConcentration(testCase.acceptanceDegrees);
        const glm::vec2 frame = pathtracer::gfx::frameExtent(testCase.lattice, kImageSize, kImageSize);
        const Camera::ViewBasis basis = camera.viewBasis(frame.x / frame.y);
        // The plane x < 0 at z = 0 seen from (0, 0, 5): its edge plane x = 0 holds the eye, so coverage is the lobe's mass with x < 0.
        std::vector<double> oracle(static_cast<std::size_t>(kImageSize) * kImageSize);
        for (int y = 0; y < kImageSize; ++y) {
            for (int x = 0; x < kImageSize; ++x) {
                const glm::vec2 centre = pathtracer::gfx::pixelCentre(testCase.lattice, x, y);
                const std::optional<Camera::RayDifferential> axis =
                    camera.primaryRayDifferential(basis, ((centre.x / frame.x) * 2.0F) - 1.0F, 1.0F - ((centre.y / frame.y) * 2.0F));
                oracle[(static_cast<std::size_t>(y) * kImageSize) + static_cast<std::size_t>(x)] = lobeCoverage(kappa, -axis->ray.dir.x);
            }
        }
        char label[64];
        std::snprintf(label, sizeof(label), "%s %.1f degrees", pathtracer::gfx::kPixelLatticeNames[static_cast<int>(testCase.lattice)],
                      static_cast<double>(testCase.acceptanceDegrees));
        const tools::stats::Welford residuals = replicatedScalar(ctx.subSeed(label), [&](std::uint32_t scramble) {
            const pathtracer::scene::PathTraceResult traced =
                renderPass(scene, env, settings, *accel, pool, /*showSky=*/false, scramble, camera);
            double sum = 0.0;
            int cut = 0;
            for (std::size_t pixel = 0; pixel < oracle.size(); ++pixel) {
                if (oracle[pixel] > kSplit && oracle[pixel] < 1.0 - kSplit) {
                    // Folded to the minority side's mass, so a lobe too wide or narrow errs the same way on both sides of the edge.
                    const double alpha = traced.alpha.texels[pixel];
                    sum += oracle[pixel] < 0.5 ? alpha - oracle[pixel] : oracle[pixel] - alpha;
                    ++cut;
                }
            }
            return sum / cut;
        });
        char detail[192];
        std::snprintf(detail, sizeof(detail), "%s: mean coverage residual %.3g over %d scrambles, %.3g standard errors against %.3g", label,
                      residuals.mean(), tools::stats::kReplicates, residuals.mean() / residuals.standardError(), threshold);
        PT_EXPECT(ctx, std::abs(residuals.mean()) <= threshold * residuals.standardError(), detail);
    }
}

// A checker minified 64:1 reads its mean wherever bounce 0 filters: Beauty by each sample's stratum, the G-buffer's Albedo by its pixel.
PT_CHECK(primary_hits_filter_minified_textures, Fast, Exact) {
    constexpr int kChecker = 64;
    constexpr float kTexelsPerPixel = 64.0F;
    std::vector<float> checker;
    for (int y = 0; y < kChecker; ++y) {
        for (int x = 0; x < kChecker; ++x) {
            const auto texel = static_cast<float>((x + y) % 2);
            checker.insert(checker.end(), {texel, texel, texel});
        }
    }
    const Camera camera = makeCamera();
    const Camera::ViewBasis basis = camera.viewBasis(1.0F);
    // The z = 0 plane faces the camera along its axis: one pixel spans 2 z tan(half-angle) / kImageSize metres, the narrower axis set.
    const float pixelMetres = 2.0F * camera.position().z * std::min(basis.halfWidth, basis.halfHeight) / static_cast<float>(kImageSize);
    const float uvPerMetre = kTexelsPerPixel / (static_cast<float>(kChecker) * pixelMetres);
    const glm::vec3 normal(0.0F, 0.0F, 1.0F);
    const glm::vec4 tangent(1.0F, 0.0F, 0.0F, 1.0F);
    // Half a texel over, so a pixel centre, a whole number of texels plus a half from the axis, lands on a texel centre: 0 or 1 to a point.
    const glm::vec2 halfTexel(0.5F / static_cast<float>(kChecker));
    const auto vertex = [&](float x, float y) {
        return ShadingVertex{glm::vec3(x, y, 0.0F), normal, (glm::vec2(x, y) * uvPerMetre) + halfTexel, tangent};
    };
    // A metre each way covers the frame and every filter tap past it, so no pixel sees the sky.
    const ShadingVertex v0 = vertex(-1.0F, -1.0F);
    const ShadingVertex v1 = vertex(1.0F, -1.0F);
    const ShadingVertex v2 = vertex(1.0F, 1.0F);
    const ShadingVertex v3 = vertex(-1.0F, 1.0F);
    TestScene scene;
    scene.worldTriangles = {Triangle{v0.position, v1.position, v2.position}, Triangle{v0.position, v2.position, v3.position}};
    scene.triangles.world = {ShadingTriangle{v0, v1, v2, 0}, ShadingTriangle{v0, v2, v3, 0}};
    const TextureHandle checkerTexture = tools::fixtures::makeTexture(kChecker, kChecker, pathtracer::gfx::kRgbChannels, checker);
    // Emission alone, so Beauty is the filtered emission_color lookup itself, averaged; the G-buffer's Albedo reads base_color.
    Material material = makeMaterial(1.0F);
    material.baseWeight = 0.0F;
    material.specularWeight = 0.0F;
    material.emissionLuminance = 1.0F;
    material.emissionColor = checkerTexture;
    scene.instances = {MeshInstance{material, glm::mat4(1.0F), ""}};
    TestScene albedoScene = scene;
    albedoScene.instances[0].material = makeMaterial(1.0F);
    albedoScene.instances[0].material.baseColor = checkerTexture;
    // The same checker on a lobe-shaping input, which the classification point-samples: each pixel reads one texel, 0 or 1.
    std::vector<float> scalarChecker;
    for (std::size_t texel = 0; texel < checker.size(); texel += pathtracer::gfx::kRgbChannels) {
        scalarChecker.push_back(checker[texel]);
    }
    albedoScene.instances[0].material.specularRoughness =
        tools::fixtures::makeTexture(kChecker, kChecker, pathtracer::gfx::kScalarChannels, std::move(scalarChecker));
    std::optional<EmbreeAccel> accel = EmbreeAccel::build(scene.worldTriangles);
    const EnvironmentMap env = makeUniformEnvironment();
    PathTraceSettings settings = makeSettings(0, 1);
    settings.samplesPerPass = 16;
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    const pathtracer::scene::PathTraceResult traced = renderPass(scene, env, settings, *accel, pool, /*showSky=*/false);
    // The checker's mean as a constant, at the same seed and so wavelengths: what a filtered lookup must render, sample for sample.
    TestScene grey = scene;
    grey.instances[0].material.emissionColor = Rgb(0.5F);
    const pathtracer::scene::PathTraceResult flat = renderPass(grey, env, settings, *accel, pool, /*showSky=*/false);
    pathtracer::scene::GBuffer gbuffer;
    pathtracer::scene::renderGBuffer(camera, camera, *accel, albedoScene.triangles, albedoScene.instances,
                                     pathtracer::scene::computeInstanceBounds(scene.triangles, 1), kImageSize, kImageSize, pool,
                                     gbuffer);
    // 16 texels per stratum select levels 3-4, every one exactly 0.5; the blend rounds a few ulp, the 16-sample mean adds one.
    const float bound = 8.0F * std::numeric_limits<float>::epsilon();
    float worstBeauty = 0.0F;
    float worstAlbedo = 0.0F;
    int unfilteredRoughness = 0;
    for (std::size_t pixel = 0; pixel < static_cast<std::size_t>(kImageSize) * kImageSize; ++pixel) {
        const glm::vec3 beauty = traced.beauty.rgb(pixel) / flat.beauty.rgb(pixel);
        const glm::vec3 albedo = gbuffer.albedo.rgb(pixel);
        worstBeauty = std::max({worstBeauty, std::abs(beauty.r - 1.0F), std::abs(beauty.g - 1.0F), std::abs(beauty.b - 1.0F)});
        worstAlbedo = std::max({worstAlbedo, std::abs(albedo.r - 0.5F), std::abs(albedo.g - 0.5F), std::abs(albedo.b - 0.5F)});
        // A point lookup near a texel centre reads within a sliver of 0 or 1; the footprint's mean is 0.5.
        unfilteredRoughness += std::abs(gbuffer.roughness.texels[pixel] - 0.5F) > 0.25F ? 1 : 0;
    }
    ctx.plan(3);
    char detail[160];
    // Point lookups of a 0/1 checker would leave 16 samples' mean about 1/8 from 0.5: these bounds hold only if bounce 0 filtered.
    std::snprintf(detail, sizeof(detail), "Beauty is %.3g relative from a constant 0.5 emitter's, over %.3g", static_cast<double>(worstBeauty),
                  static_cast<double>(bound));
    PT_EXPECT(ctx, worstBeauty <= bound, detail);
    std::snprintf(detail, sizeof(detail), "Albedo is %.3g from the checker's mean 0.5, over %.3g", static_cast<double>(worstAlbedo),
                  static_cast<double>(0.5F * bound));
    PT_EXPECT(ctx, worstAlbedo <= 0.5F * bound, detail);
    std::snprintf(detail, sizeof(detail), "%d of %d pixels read specular_roughness as a single texel; a lobe-shaping input was filtered",
                  unfilteredRoughness, kImageSize * kImageSize);
    PT_EXPECT(ctx, unfilteredRoughness == kImageSize * kImageSize, detail);
}

PT_CHECK(bounced_hits_filter_minified_textures, Fast, Exact) {
    constexpr int kChecker = 64;
    constexpr float kTexelsPerPixel = 64.0F;
    constexpr float kEmitterZ = 15.0F;
    std::vector<float> checker;
    for (int y = 0; y < kChecker; ++y) {
        for (int x = 0; x < kChecker; ++x) {
            const auto texel = static_cast<float>((x + y) % 2);
            checker.insert(checker.end(), {texel, texel, texel});
        }
    }
    const Camera camera = makeCamera();
    const Camera::ViewBasis basis = camera.viewBasis(1.0F);
    const float cameraZ = camera.position().z;
    // A flat mirror at z = 0 images the plane at kEmitterZ from cameraZ + kEmitterZ away, so a pixel spans that distance's width.
    const float pixelMetres = 2.0F * (cameraZ + kEmitterZ) * std::min(basis.halfWidth, basis.halfHeight) / static_cast<float>(kImageSize);
    const float uvPerMetre = kTexelsPerPixel / (static_cast<float>(kChecker) * pixelMetres);
    const glm::vec3 normal(0.0F, 0.0F, 1.0F);
    const glm::vec4 tangent(1.0F, 0.0F, 0.0F, 1.0F);
    // Half a texel over, so a pixel centre's reflection lands on a texel centre: 0 or 1 to a point lookup.
    const glm::vec2 halfTexel(0.5F / static_cast<float>(kChecker));
    const auto vertex = [&](float x, float y, float z) {
        return ShadingVertex{glm::vec3(x, y, z), normal, (glm::vec2(x, y) * uvPerMetre) + halfTexel, tangent};
    };
    // The mirror covers the frame and its filter taps as the primary test's plane does; the emitter covers the mirror's image of it.
    const float emitterExtent = 1.0F + (kEmitterZ / cameraZ);
    TestScene scene;
    const auto addQuad = [&](float extent, float z, int instance) {
        const ShadingVertex v0 = vertex(-extent, -extent, z);
        const ShadingVertex v1 = vertex(extent, -extent, z);
        const ShadingVertex v2 = vertex(extent, extent, z);
        const ShadingVertex v3 = vertex(-extent, extent, z);
        scene.worldTriangles.insert(scene.worldTriangles.end(),
                                    {Triangle{v0.position, v1.position, v2.position}, Triangle{v0.position, v2.position, v3.position}});
        scene.triangles.world.insert(scene.triangles.world.end(), {ShadingTriangle{v0, v1, v2, instance}, ShadingTriangle{v0, v2, v3, instance}});
    };
    addQuad(1.0F, 0.0F, 0);
    addQuad(emitterExtent, kEmitterZ, 1);
    Material mirror = makeMaterial(0.0F);
    mirror.baseMetalness = 1.0F;
    // A thin wall emits from both faces, so the emitter needs no winding toward the mirror; it reflects nothing.
    Material emitter = makeMaterial(1.0F);
    emitter.baseWeight = 0.0F;
    emitter.specularWeight = 0.0F;
    emitter.geometryThinWalled = true;
    emitter.emissionLuminance = 1.0F;
    emitter.emissionColor = tools::fixtures::makeTexture(kChecker, kChecker, pathtracer::gfx::kRgbChannels, checker);
    scene.instances = {MeshInstance{mirror, glm::mat4(1.0F), ""}, MeshInstance{emitter, glm::mat4(1.0F), ""}};
    // The checker's mean as a constant: the mirror's Fresnel scales both alike, so only the lookup differs.
    TestScene meanScene = scene;
    meanScene.instances[1].material.emissionColor = Rgb(0.5F);
    std::optional<EmbreeAccel> accel = EmbreeAccel::build(scene.worldTriangles);
    const EnvironmentMap env = makeUniformEnvironment();
    PathTraceSettings settings = makeSettings(0, 1);
    settings.samplesPerPass = 16;
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    const pathtracer::scene::PathTraceResult traced = renderPass(scene, env, settings, *accel, pool, /*showSky=*/false);
    const pathtracer::scene::PathTraceResult mean = renderPass(meanScene, env, settings, *accel, pool, /*showSky=*/false);
    // The flat mirror keeps the cone, 16 texels per stratum at levels 3-4, every one exactly 0.5: a few ulp of blend and mean.
    const float bound = 8.0F * std::numeric_limits<float>::epsilon() * 0.5F;
    float worst = 0.0F;
    for (std::size_t pixel = 0; pixel < static_cast<std::size_t>(kImageSize) * kImageSize; ++pixel) {
        const glm::vec3 difference = glm::abs(traced.beauty.rgb(pixel) - mean.beauty.rgb(pixel));
        worst = std::max({worst, difference.r, difference.g, difference.b});
    }
    ctx.plan(1);
    char detail[160];
    // Point lookups after the bounce would leave 16 samples' mean about 1/8 from the constant's render.
    std::snprintf(detail, sizeof(detail), "the mirrored checker is %.3g from its mean's render, over %.3g", static_cast<double>(worst),
                  static_cast<double>(bound));
    PT_EXPECT(ctx, worst <= bound, detail);
}

PT_CHECK(ray_cone_transfer, Fast, Exact) {
    constexpr float kSpread = 1.0e-3F;
    constexpr float kWidth = 2.0e-2F;
    constexpr float kCurvature = 2.0F;
    constexpr float kEta = 1.0F / 1.5F;
    const glm::vec3 n(0.0F, 0.0F, 1.0F);
    const float incidence = glm::radians(35.0F);
    const glm::vec3 d(std::sin(incidence), 0.0F, -std::cos(incidence));
    const float cosI = -d.z;
    const glm::vec3 reflected = glm::reflect(d, n);
    const glm::vec3 refracted = glm::refract(d, n, kEta);
    // A dozen products, a quotient and two square roots: 16 u = 8 eps of relative rounding.
    const float relative = 8.0F * std::numeric_limits<float>::epsilon();
    // |dwi| per radian of normal tilt in and across the plane of incidence, central differences in double: their error is O(1e-12).
    const auto tiltRates = [&](bool refracts) {
        const glm::dvec3 dd(d);
        const auto leave = [&](const glm::dvec3& normal) {
            return refracts ? glm::refract(dd, normal, static_cast<double>(kEta)) : glm::reflect(dd, normal);
        };
        constexpr double kTilt = 1.0e-6;
        const double inPlane = glm::length(leave({std::sin(kTilt), 0.0, std::cos(kTilt)}) - leave({-std::sin(kTilt), 0.0, std::cos(kTilt)}));
        const double across = glm::length(leave({0.0, std::sin(kTilt), std::cos(kTilt)}) - leave({0.0, -std::sin(kTilt), std::cos(kTilt)}));
        return glm::dvec2(inPlane, across) / (2.0 * kTilt);
    };
    // The footprint spans width / cosI in the plane and width across it, the normal turning by curvature times each.
    const auto curvatureTerm = [&](bool refracts) {
        const glm::dvec2 rates = tiltRates(refracts);
        return std::sqrt(rates.x * rates.y) * kCurvature * kWidth / std::sqrt(static_cast<double>(cosI));
    };
    const auto within = [&](double got, double expected) { return std::abs(got - expected) <= relative * std::abs(expected); };
    ctx.plan(7);
    char detail[200];
    const float flat = scatteredSpread(kSpread, kWidth, d, reflected, n, 0.0F, 1.0F, 0.0F);
    std::snprintf(detail, sizeof(detail), "flat mirror: spread %.9g, expected %.9g kept", static_cast<double>(flat), static_cast<double>(kSpread));
    PT_EXPECT(ctx, within(flat, kSpread), detail);
    const float convex = scatteredSpread(0.0F, kWidth, d, reflected, n, kCurvature, 1.0F, 0.0F);
    std::snprintf(detail, sizeof(detail), "convex mirror: spread %.9g, Igehy's tilt %.9g, which is 2 h width", static_cast<double>(convex),
                  curvatureTerm(false));
    PT_EXPECT(ctx, within(convex, curvatureTerm(false)) && within(convex, 2.0 * kCurvature * kWidth), detail);
    const float lens = scatteredSpread(0.0F, kWidth, d, refracted, n, kCurvature, kEta, 0.0F);
    std::snprintf(detail, sizeof(detail), "convex surface into glass: spread %.9g, Igehy's tilt %.9g, converging", static_cast<double>(lens),
                  -curvatureTerm(true));
    PT_EXPECT(ctx, within(lens, -curvatureTerm(true)), detail);
    // Etendue n^2 cos dOmega is invariant across the interface: cosO spread_o^2 = eta^2 cosI spread_i^2.
    const float bent = scatteredSpread(kSpread, 0.0F, d, refracted, n, 0.0F, kEta, 0.0F);
    const double outgoing = static_cast<double>(-refracted.z) * bent * bent;
    const double incoming = static_cast<double>(kEta * kEta * cosI) * kSpread * kSpread;
    std::snprintf(detail, sizeof(detail), "refraction: cosO spread^2 %.9g against eta^2 cosI spread^2 %.9g", outgoing, incoming);
    PT_EXPECT(ctx, std::abs(outgoing - incoming) <= 2.0 * relative * incoming, detail);
    // A drawn lobe from a point cone: the spread is the sample's share alone, and an infinite share spans the sphere.
    constexpr float kShare = 3.0e-4F;
    const float drawn = scatteredSpread(0.0F, 0.0F, d, reflected, n, kCurvature, 1.0F, kShare);
    std::snprintf(detail, sizeof(detail), "drawn lobe: spread^2 %.9g, share %.9g", static_cast<double>(drawn * drawn), static_cast<double>(kShare));
    PT_EXPECT(ctx, within(drawn * drawn, kShare), detail);
    const float sphere = std::sqrt(4.0F * std::numbers::pi_v<float>);
    const float unbounded = scatteredSpread(kSpread, kWidth, d, reflected, n, 0.0F, 1.0F, std::numeric_limits<float>::infinity());
    std::snprintf(detail, sizeof(detail), "no density: spread %.9g, the sphere's %.9g", static_cast<double>(unbounded), static_cast<double>(sphere));
    PT_EXPECT(ctx, unbounded == sphere, detail);
    // Spreads add in quadrature, a lobe's convolution of the cone arriving.
    const float added = lobeSpread(kSpread, kShare);
    std::snprintf(detail, sizeof(detail), "quadrature: spread^2 %.9g, expected %.9g", static_cast<double>(added * added),
                  static_cast<double>((kSpread * kSpread) + kShare));
    PT_EXPECT(ctx, within(added * added, (kSpread * kSpread) + kShare), detail);
}

// Radiance only inside one end column, 1/8 px clear of its edges: the column across the seam is lit if, and only if, the filter wraps.
PT_CHECK(omnidirectional_film_filter_reaches_across_the_seam, Fast, Exact) {
    constexpr int kWidth = 16;
    constexpr int kHeight = 8;
    // Four env texels per image column: the band is the middle two, so its bilinear support is the column's interior 3/4.
    constexpr int kTexelsPerColumn = 4;
    constexpr int kEnvWidth = kTexelsPerColumn * kWidth;
    constexpr int kEnvHeight = 4;
    std::optional<EmbreeAccel> accel = EmbreeAccel::build({});
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    // Value-initialized: maxBounces 0 traces the primary ray alone, and no field is left indeterminate for the path loop to read.
    PathTraceSettings settings{};
    // N shifted strata put a sample in any u-interval of length 2/N: 32 covers the 6.8% of filter mass that reaches the band.
    settings.samplesPerPass = 32;
    // Yaw 180 faces +Z with -X on the right, the map's own frame, so the image's u is the map's u.
    const Camera camera(glm::vec3(0.0F), glm::vec3(0.0F, 180.0F, 0.0F), Camera::FilmBack{36.0F, 24.0F}, kFocalLengthMm, 0.01F, 1000.0F,
                        2.8F, 1.0F / 125.0F, 100.0F, pathtracer::scene::Lens{pathtracer::scene::LensProjection::Omnidirectional});
    ctx.plan(6);
    for (const int litColumn : {kWidth - 1, 0}) {
        std::vector<float> rgb(static_cast<std::size_t>(kEnvWidth) * kEnvHeight * pathtracer::gfx::kRgbChannels, 0.0F);
        for (int y = 0; y < kEnvHeight; ++y) {
            for (int x = (litColumn * kTexelsPerColumn) + 1; x < ((litColumn + 1) * kTexelsPerColumn) - 1; ++x) {
                const std::size_t texel = ((static_cast<std::size_t>(y) * kEnvWidth) + static_cast<std::size_t>(x)) * 3;
                rgb[texel] = rgb[texel + 1] = rgb[texel + 2] = 1.0F;
            }
        }
        const EnvironmentMap env = tools::fixtures::makeEnvironment(kEnvWidth, kEnvHeight, rgb);
        const std::atomic<std::uint64_t> generation{1};
        pathtracer::scene::PathTraceResult result = pathtracer::scene::makePathTraceResult(kWidth, kHeight, settings.replicates);
        const std::vector<pathtracer::scene::AreaLight> noLights;
        const TestScene nothing;
        const tools::fixtures::SceneLights lights(&env, noLights, nothing.triangles, nothing.instances, {});
        pathtracer::debug::PassStats stats;
        pathtracer::scene::PathGuide guide;
        pathtracer::scene::renderPathTraced(camera, *accel, nothing.triangles, nothing.instances, {}, lights.set,
                                            pathtracer::scene::VolumeSet{}, guide, kWidth, kHeight,
                                            pathtracer::scene::allTexels(kWidth, kHeight), /*showSky=*/true, settings, 7U,
                                            /*sampleBase=*/0, settings.samplesPerPass, generation,
                                            /*requestedGeneration=*/1U, pool, stats, result);
        // The column across the seam, within the filter's 1.5 px of the band, and the next one in, beyond it.
        const int seamSide = litColumn == 0 ? kWidth - 1 : 0;
        const int inward = litColumn == 0 ? kWidth - 2 : 1;
        bool lit = true;
        bool dark = true;
        for (int y = 0; y < kHeight; ++y) {
            // An end row's samples may pass the pole, which turns longitude by pi: only rows a 1.5 px reach keeps in frame must be lit.
            const bool inFrame = y > 0 && y < kHeight - 1;
            const std::size_t row = static_cast<std::size_t>(y) * kWidth;
            lit = lit && (!inFrame || result.beauty.rgb(row + static_cast<std::size_t>(seamSide)).x > 0.0F);
            dark = dark && result.beauty.rgb(row + static_cast<std::size_t>(inward)).x == 0.0F;
        }
        PT_EXPECT(ctx, lit, "column " + std::to_string(seamSide) + " got nothing across the seam from " + std::to_string(litColumn));
        PT_EXPECT(ctx, dark, "column " + std::to_string(inward) + ", past the filter's reach of the band, was lit");
        PT_EXPECT(ctx, result.wrapsHorizontally, "the result does not record that its lens wraps, so its filters and display would clamp");
    }
}

// A quad at origin spanned by edge0 then edge1, facing cross(edge0, edge1) by geometricNormalOf's winding, as one new instance.
void appendQuad(TestScene& scene, const glm::vec3& origin, const glm::vec3& edge0, const glm::vec3& edge1, const Material& material) {
    const glm::vec3 normal = glm::normalize(glm::cross(edge0, edge1));
    const glm::vec4 tangent(glm::normalize(edge0), 1.0F);
    const auto vertex = [&](const glm::vec3& position) { return ShadingVertex{position, normal, glm::vec2(0.5F, 0.5F), tangent}; };
    const ShadingVertex v0 = vertex(origin);
    const ShadingVertex v1 = vertex(origin + edge0);
    const ShadingVertex v2 = vertex(origin + edge0 + edge1);
    const ShadingVertex v3 = vertex(origin + edge1);
    const int instance = static_cast<int>(scene.instances.size());
    scene.worldTriangles.push_back(Triangle{v0.position, v1.position, v2.position});
    scene.worldTriangles.push_back(Triangle{v0.position, v2.position, v3.position});
    scene.triangles.world.push_back(ShadingTriangle{v0, v1, v2, instance});
    scene.triangles.world.push_back(ShadingTriangle{v0, v2, v3, instance});
    scene.instances.push_back(MeshInstance{material, glm::mat4(1.0F), ""});
}

// A smooth bulk dielectric of index ior, clear unless tinted: what a scene may mark a manifold NEE caster.
Material smoothDielectric(float ior) {
    Material material = makeMaterial(0.0F);
    material.transmissionWeight = 1.0F;
    material.specularIor = ior;
    return material;
}

// A floor at z = 0 seen through casters by the z = 5 camera, and a 1 x 1 quad light facing -Z beside the view, at height lightZ.
struct CausticStage {
    TestScene scene;
    std::vector<int> instanceLightIndex;
    std::vector<pathtracer::scene::AreaLight> lights;  // empty where the quad glows by its material instead
};

// A white surface that emits `luminance` cd/m^2 from its front.
Material glowing(float luminance) {
    Material material = makeMaterial(1.0F);
    material.emissionLuminance = luminance;
    return material;
}

// The same geometry and materials either way: marked, every instance casters adds is a caster; unmarked, plain NEE and BSDF sampling.
CausticStage causticStage(const std::function<void(TestScene&)>& casters, float lightX, float lightZ, bool marked, bool glows = false) {
    const pathtracer::scene::QuadLight light{glm::vec3(lightX, -0.5F, lightZ), glm::vec3(0.0F, 1.0F, 0.0F), glm::vec3(1.0F, 0.0F, 0.0F),
                                             tools::fixtures::greyEmission(4.0F), false};
    CausticStage stage{makeQuadScene(1.0F), {}, {}};
    const std::size_t floor = stage.scene.instances.size();
    casters(stage.scene);
    for (std::size_t i = floor; i < stage.scene.instances.size(); ++i) {
        stage.scene.instances[i].caster = marked;
    }
    stage.instanceLightIndex.assign(stage.scene.instances.size(), -1);
    appendQuadEmitter(stage.scene, light, glows ? -1 : 0, stage.instanceLightIndex);
    if (glows) {
        stage.scene.instances.back().material = glowing(4.0F);
    } else {
        stage.lights.emplace_back(light);
    }
    return stage;
}

// Manifold NEE and its partition against plain NEE and BSDF sampling on the same physics: two unbiased estimators of one image.
PT_CHECK(manifold_nee_agreement, Slow, Statistical) {
    constexpr int kWarmupPasses = 4;
    const auto sheet = [](const Material& material) {
        return [material](TestScene& scene) {
            appendQuad(scene, glm::vec3(-kQuadExtent, -kQuadExtent, 0.5F), glm::vec3(2.0F * kQuadExtent, 0.0F, 0.0F),
                       glm::vec3(0.0F, 2.0F * kQuadExtent, 0.0F), material);
        };
    };
    const auto sphere = [](const Material& material) {
        return [material](TestScene& scene) {
            const TestScene ball = makeSphereScene(0.0F, 32, 16);
            const int instance = static_cast<int>(scene.instances.size());
            for (ShadingTriangle tri : ball.triangles.world) {
                for (ShadingVertex* v : {&tri.v0, &tri.v1, &tri.v2}) {
                    v->position = (v->position * 0.3F) + glm::vec3(0.0F, 0.0F, 0.6F);
                }
                tri.instanceIndex = instance;
                scene.triangles.world.push_back(tri);
                scene.worldTriangles.push_back(Triangle{tri.v0.position, tri.v1.position, tri.v2.position});
            }
            scene.instances.push_back(MeshInstance{material, glm::mat4(1.0F), ""});
        };
    };
    const auto mirror = [](const Material& material) {
        return [material](TestScene& scene) {
            appendQuad(scene, glm::vec3(0.6F, -1.0F, 0.0F), glm::vec3(0.0F, 0.0F, 1.0F), glm::vec3(0.0F, 2.0F, 0.0F), material);
        };
    };
    const Material water = smoothDielectric(1.333F);
    Material tinted = smoothDielectric(1.5F);
    tinted.transmissionColor = Rgb(0.6F, 0.8F, 1.0F);
    tinted.transmissionDepth = 0.5F;
    Material dispersive = tinted;
    dispersive.transmissionDispersionScale = 1.0F;
    dispersive.transmissionDispersionAbbeNumber = 20.0F;
    Material chrome = makeMaterial(0.0F);
    chrome.baseMetalness = 1.0F;
    // A dim sky with a 16x16-texel sun at +Z (u, v = 1/2): filtered and point lookups weigh its edge differently, as they must not.
    constexpr int kSkyWidth = 256;
    constexpr int kSkyHeight = 128;
    std::vector<float> texels(static_cast<std::size_t>(kSkyWidth) * kSkyHeight * pathtracer::gfx::kRgbChannels, 0.05F);
    for (int y = (kSkyHeight / 2) - 8; y < (kSkyHeight / 2) + 8; ++y) {
        for (int x = (kSkyWidth / 2) - 8; x < (kSkyWidth / 2) + 8; ++x) {
            std::fill_n(texels.begin() + (static_cast<std::ptrdiff_t>((y * kSkyWidth) + x) * pathtracer::gfx::kRgbChannels),
                        pathtracer::gfx::kRgbChannels, 50.0F);
        }
    }
    const EnvironmentMap sky = tools::fixtures::makeEnvironment(kSkyWidth, kSkyHeight, std::move(texels));
    // 64 samples per replicate: the BSDF-only reference is noisy, and a bias of 1% must sit well outside the band.
    PathTraceSettings settings = makeSettings(4, 999);
    settings.samplesPerPass = 64;
    PathTraceSettings guided = settings;
    guided.guideProbability = 0.5F;
    PathTraceSettings roulette = settings;
    roulette.russianRouletteStartBounce = 0;  // every vertex fires its walk at odds below 1
    struct Row {
        const char* name;
        std::function<void(TestScene&)> caster;
        float lightX;
        float lightZ;
        const EnvironmentMap* env;
        const PathTraceSettings* settings;
        bool guide;
        bool glows = false;
    };
    const std::array<Row, 8> rows = {{
        {"water sheet seen through", sheet(water), 1.5F, 2.0F, nullptr, &settings, false},
        {"tinted glass sphere", sphere(tinted), -2.0F, 2.5F, nullptr, &settings, false},
        {"dispersive glass sphere", sphere(dispersive), -2.0F, 2.5F, nullptr, &settings, false},
        {"mirror", mirror(chrome), -2.0F, 2.0F, nullptr, &settings, false},
        {"dispersive glass sphere under a sun", sphere(dispersive), -2.0F, 2.5F, &sky, &settings, false},
        {"tinted glass sphere, guided", sphere(tinted), -2.0F, 2.5F, &sky, &guided, true},
        {"tinted glass sphere, roulette from bounce 0", sphere(tinted), -2.0F, 2.5F, nullptr, &roulette, false},
        {"tinted glass sphere under a glowing surface", sphere(tinted), -2.0F, 2.5F, &sky, &settings, false, true},
    }};
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    ctx.plan((2 * static_cast<int>(rows.size())) + 1);
    for (const Row& row : rows) {
        const std::uint64_t rowSeed = ctx.subSeed(row.name);
        const CausticStage walked = causticStage(row.caster, row.lightX, row.lightZ, true, row.glows);
        const CausticStage plain = causticStage(row.caster, row.lightX, row.lightZ, false, row.glows);
        std::optional<EmbreeAccel> walkedAccel = EmbreeAccel::build(walked.scene.worldTriangles);
        std::optional<EmbreeAccel> plainAccel = EmbreeAccel::build(plain.scene.worldTriangles);
        PT_EXPECT(ctx, walkedAccel.has_value() && plainAccel.has_value(), "failed to build the Embree caustic stage");
        if (!walkedAccel.has_value() || !plainAccel.has_value()) {
            continue;
        }
        // A guided row trains each side's own guide first, then keeps training it, as the renderer does over an accumulation.
        pathtracer::scene::PathGuide walkedGuide;
        pathtracer::scene::PathGuide plainGuide;
        const auto meanOf = [&](const CausticStage& stage, EmbreeAccel& accel, pathtracer::scene::PathGuide& guide, std::uint32_t seed) {
            const pathtracer::scene::PathTraceResult result =
                renderPassWithLights(stage.scene, stage.instanceLightIndex, stage.lights, row.env, *row.settings, accel, pool, false, seed,
                                     makeCamera(), kImageSize, kImageSize, row.guide ? &guide : nullptr);
            return pathtracer::scene::luminance(Rgb(regionMean(result.beauty, 0, 0, kImageSize, kImageSize)));
        };
        for (int w = 0; row.guide && w < kWarmupPasses; ++w) {
            static_cast<void>(meanOf(walked, *walkedAccel, walkedGuide, static_cast<std::uint32_t>(rowSeed - 1 - w)));
            static_cast<void>(meanOf(plain, *plainAccel, plainGuide, static_cast<std::uint32_t>(rowSeed - 1 - w)));
        }
        if (row.guide) {
            // Non-vacuity: the trained guide must change the walked image, or the row tests unguided MIS twice.
            const auto probe = static_cast<std::uint32_t>(rowSeed - 1 - kWarmupPasses);
            const auto beauty = [&](pathtracer::scene::PathGuide* guide) {
                return renderPassWithLights(walked.scene, walked.instanceLightIndex, walked.lights, row.env, *row.settings, *walkedAccel, pool,
                                            false, probe, makeCamera(), kImageSize, kImageSize, guide)
                    .beauty.texels;
            };
            PT_EXPECT(ctx, beauty(&walkedGuide) != beauty(nullptr), std::string(row.name) + ": the trained guide drew no direction");
        }
        tools::stats::Welford walkedMean;
        tools::stats::Welford plainMean;
        for (int r = 0; r < tools::stats::kReplicates; ++r) {
            // Disjoint seeds keep the two estimators independent, as differenceBand assumes.
            const auto seed = static_cast<std::uint32_t>(rowSeed + r);
            walkedMean.add(meanOf(walked, *walkedAccel, walkedGuide, seed));
            plainMean.add(meanOf(plain, *plainAccel, plainGuide, seed + tools::stats::kReplicates));
        }
        const double difference = walkedMean.mean() - plainMean.mean();
        const tools::stats::Band band = tools::stats::differenceBand(walkedMean, plainMean, ctx.alpha());
        char detail[320];
        std::snprintf(detail, sizeof(detail),
                      "%s: manifold NEE %.5f, plain %.5f, difference %+.3e vs +/-%.3e (SE ratio %.2f) -- off means a missed or double-counted chain",
                      row.name, walkedMean.mean(), plainMean.mean(), difference, band.halfWidth(),
                      walkedMean.standardError() / plainMean.standardError());
        std::cout << "integrator_validate: " << detail << '\n';
        PT_EXPECT(ctx, band.contains(difference), detail);
    }
}

// Three balls over the floor, turned, stretched and one mirrored, as copies of one mesh or, baked, as the same triangles written out.
void appendBalls(TestScene& scene, const Material& material, bool baked) {
    const TestScene ball = makeSphereScene(0.0F, 32, 16);
    std::vector<ShadingVertex> vertices;
    std::vector<glm::uvec3> corners;
    for (const ShadingTriangle& tri : ball.triangles.world) {
        const auto first = static_cast<unsigned int>(vertices.size());
        vertices.insert(vertices.end(), {tri.v0, tri.v1, tri.v2});
        corners.emplace_back(first, first + 1, first + 2);
    }
    SceneTriangles placed;
    placed.meshes = {std::make_shared<const pathtracer::scene::SharedMesh>(std::move(vertices), std::move(corners))};
    const glm::mat4 identity(1.0F);
    const glm::mat4 turn = glm::rotate(identity, 0.7F, glm::normalize(glm::vec3(1.0F, 2.0F, 0.5F)));
    for (const glm::mat4& matrix : {glm::translate(identity, {0.0F, 0.0F, 0.6F}) * turn * glm::scale(identity, glm::vec3(0.3F, 0.2F, 0.35F)),
                                    glm::translate(identity, {-0.5F, 0.3F, 1.2F}) * turn * glm::scale(identity, glm::vec3(-0.2F, 0.25F, 0.15F)),
                                    glm::translate(identity, {0.4F, -0.4F, 0.3F}) * glm::scale(identity, glm::vec3(0.2F))}) {
        placed.copies.push_back(pathtracer::scene::makeCopy(0, static_cast<int>(scene.instances.size()), matrix).value());
        scene.instances.push_back(MeshInstance{material, matrix, ""});
    }
    if (!baked) {
        scene.triangles.meshes = placed.meshes;
        scene.triangles.copies = placed.copies;
        return;
    }
    placed.forEach([](int) { return true; }, [&](auto, const ShadingTriangle& tri) {
        scene.triangles.world.push_back(tri);
        scene.worldTriangles.push_back(Triangle{tri.v0.position, tri.v1.position, tri.v2.position});
    });
}

// Copies render as their triangles written out, over every way a path reads one: BSDFs, media, cutouts, glow and manifold walks.
PT_CHECK(copies_render_as_their_triangles, Slow, Statistical) {
    Material tinted = smoothDielectric(1.5F);
    tinted.transmissionColor = Rgb(0.6F, 0.8F, 1.0F);
    tinted.transmissionDepth = 0.5F;
    Material metal = makeMaterial(0.3F);
    metal.baseMetalness = 1.0F;
    Material cutout = makeMaterial(1.0F);
    cutout.geometryOpacity = 0.4F;
    struct Row {
        const char* name;
        Material material;
        bool caster = false;
        bool drawnBaked = true;  // false leaves the baked side's lights to bounces alone, which a copy's own emitters must then match
    };
    const std::array<Row, 6> rows = {{{"rough metal", metal},
                                      {"tinted glass", tinted},
                                      {"tinted glass caster", tinted, true},
                                      {"cutout", cutout},
                                      {"glow", glowing(3.0F)},
                                      {"glow against bounces alone", glowing(3.0F), false, false}}};
    const EnvironmentMap sky = makeUniformEnvironment();
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    PathTraceSettings settings = makeSettings(4, 999);
    settings.samplesPerPass = 64;
    ctx.plan(2 * static_cast<int>(rows.size()));
    for (const Row& row : rows) {
        const auto stageOf = [&](bool baked) {
            return causticStage([&](TestScene& scene) { appendBalls(scene, row.material, baked); }, -2.0F, 2.5F, row.caster);
        };
        const CausticStage copies = stageOf(false);
        const CausticStage baked = stageOf(true);
        std::optional<EmbreeAccel> copiesAccel =
            EmbreeAccel::build(copies.scene.worldTriangles, {}, copies.scene.triangles.meshes, copies.scene.triangles.copies);
        std::optional<EmbreeAccel> bakedAccel = EmbreeAccel::build(baked.scene.worldTriangles);
        PT_EXPECT(ctx, copiesAccel && bakedAccel && copies.scene.triangles.placedCount() == baked.scene.triangles.placedCount(),
                  "the two stages did not build alike");
        if (!copiesAccel || !bakedAccel) {
            continue;
        }
        const auto read = [&](const CausticStage& stage, EmbreeAccel& accel, const char* label, bool drawn) {
            return replicatedScalar(ctx.subSeed(std::string(row.name) + label), [&](std::uint32_t scramble) {
                const pathtracer::scene::PathTraceResult result =
                    renderPassWithLights(stage.scene, stage.instanceLightIndex, stage.lights, &sky, settings, accel, pool, false, scramble, makeCamera(),
                                         kImageSize, kImageSize, nullptr, drawn);
                return static_cast<double>(pathtracer::scene::luminance(Rgb(regionMean(result.beauty, 0, 0, kImageSize, kImageSize))));
            });
        };
        const tools::stats::Welford ofCopies = read(copies, *copiesAccel, " copies", true);
        const tools::stats::Welford ofBaked = read(baked, *bakedAccel, " baked", row.drawnBaked);
        const tools::stats::Band band = tools::stats::differenceBand(ofCopies, ofBaked, ctx.alpha());
        char detail[200];
        std::snprintf(detail, sizeof(detail), "%s: copies %.5f, baked %.5f, band +/-%.1e", row.name, ofCopies.mean(), ofBaked.mean(), band.halfWidth());
        std::cout << "  " << detail << '\n';
        PT_EXPECT(ctx, band.contains(ofCopies.mean() - ofBaked.mean()), detail);
    }
}

// A quad over the floor that is no light: edit gives it the material it glows by.
template <typename Edit>
TestScene overFloor(const pathtracer::scene::QuadLight& quad, Edit edit, std::vector<int>& instanceLightIndex) {
    TestScene scene = makeLambertianFloor();
    instanceLightIndex.assign(scene.instances.size(), -1);
    appendQuadEmitter(scene, quad, -1, instanceLightIndex);
    edit(scene.instances.back().material);
    return scene;
}

// Two estimators of one image, as renderPassWithLights' `drawn`: NEE and bounces weighed together, and the bounces alone.
PT_CHECK(drawn_emitters_match_bounces_alone, Slow, Statistical) {
    const auto floorUnder = [](const std::vector<pathtracer::scene::AreaLight>& lights, const auto& edit) {
        return withLights(withSurface(makeLambertianFloor(), edit), lights);
    };
    const auto glow = [](const auto& edit, bool facingUp = false) {
        LitScene lit;
        // Facing down at the floor from beside the view, near enough for bounces to find it often.
        const glm::vec3 along(0.0F, 2.0F, 0.0F);
        const glm::vec3 across(2.0F, 0.0F, 0.0F);
        const pathtracer::scene::QuadLight quad{glm::vec3(0.3F, -1.0F, 1.0F), facingUp ? across : along, facingUp ? along : across,
                                                tools::fixtures::greyEmission(1.0F), false};
        lit.scene = overFloor(quad, [&](Material& material) { material = glowing(3.0F); edit(material); }, lit.instanceLightIndex);
        return lit;
    };
    const glm::vec3 down(0.0F, 0.0F, -1.0F);
    const std::vector<pathtracer::scene::AreaLight> mixed = {
        makeDiskLight(glm::vec3(1.0F, 0.0F, 1.0F), down, 0.5F, false), makeDiskLight(glm::vec3(-1.5F, 0.5F, 1.2F), -down, 0.6F, true),
        pathtracer::scene::SphereLight{glm::vec3(0.0F, 1.5F, 0.8F), glm::mat3(1.0F), 0.5F, tools::fixtures::greyEmission(6.0F)},
        pathtracer::scene::QuadLight{glm::vec3(-0.8F, -2.0F, 0.9F), glm::vec3(0.0F, 1.0F, 0.0F), glm::vec3(1.0F, 0.0F, 0.0F),
                                     tools::fixtures::greyEmission(2.0F), false},
        // One face down at the floor and one up, dark to it.
        pathtracer::scene::MeshLight({Triangle{glm::vec3(1.0F, 1.0F, 1.5F), glm::vec3(1.0F, 2.0F, 1.5F), glm::vec3(2.0F, 1.0F, 1.5F)},
                                      Triangle{glm::vec3(1.0F, -2.0F, 1.0F), glm::vec3(2.0F, -2.0F, 1.0F), glm::vec3(1.0F, -1.0F, 1.0F)}},
                                     tools::fixtures::greyEmission(5.0F), false)};
    const auto plain = [](Material&) {};
    const EnvironmentMap sky = makeUniformEnvironment();
    struct Row {
        const char* name;
        LitScene lit;
        std::vector<pathtracer::scene::AreaLight> lights;
        const EnvironmentMap* env;
    };
    const std::vector<Row> rows = {
        {"mixed lights", floorUnder(mixed, plain), mixed, nullptr},
        {"mixed lights and sky over metal", floorUnder(mixed, [](Material& m) { m.baseMetalness = 1.0F; m.specularRoughness = 0.3F; }), mixed, &sky},
        {"glowing quad", glow(plain), {}, nullptr},
        {"glowing quad and sky", glow(plain), {}, &sky},
        {"glow under a tinted coat", glow([](Material& m) { m.coatWeight = 1.0F; m.coatColor = Rgb(0.9F, 0.5F, 0.2F); }), {}, nullptr},
        {"glowing half-present cutout", glow([](Material& m) { m.geometryOpacity = 0.5F; }), {}, &sky},
        {"back of a glowing thin wall", glow([](Material& m) { m.geometryThinWalled = true; }, true), {}, nullptr},
    };
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    const Camera camera = makePointCamera();
    PathTraceSettings settings = makeSettings(1, 999);
    settings.samplesPerPass = 64;  // bounces alone are noisy: this holds each band under 3% of the reading
    ctx.plan(static_cast<int>(rows.size()) * 3);
    for (const Row& row : rows) {
        const LitScene& lit = row.lit;
        std::optional<EmbreeAccel> accel = EmbreeAccel::build(lit.scene.worldTriangles, lit.shapes);
        const auto read = [&](bool drawn, const char* label, int lightCandidates = 1) {
            settings.lightCandidates = lightCandidates;
            return replicatedScalar(ctx.subSeed(std::string(row.name) + label), [&](std::uint32_t scramble) {
                return static_cast<double>(pathtracer::scene::luminance(
                    Rgb(centreMean(renderPassWithLights(lit.scene, lit.instanceLightIndex, row.lights, row.env, settings, *accel, pool,
                                                        /*showSky=*/false, scramble, camera, kImageSize, kImageSize, nullptr, drawn)
                                       .beauty))));
            });
        };
        const tools::stats::Welford drawn = read(true, " drawn");
        const tools::stats::Welford resampled = read(true, " resampled", 4);
        const tools::stats::Welford found = read(false, " found");
        for (const auto& [label, reading] : {std::pair{"drawn", &drawn}, std::pair{"one of 4", &resampled}}) {
            const tools::stats::Band band = tools::stats::differenceBand(*reading, found, ctx.alpha());
            char detail[224];
            std::snprintf(detail, sizeof(detail), "%s: %s %.5f (SE %.1e), by bounces alone %.5f (SE %.1e), band +/-%.1e", row.name, label,
                          reading->mean(), reading->standardError(), found.mean(), found.standardError(), band.halfWidth());
            std::cout << "  " << detail << '\n';
            PT_EXPECT(ctx, band.contains(reading->mean() - found.mean()), detail);
        }
        PT_EXPECT(ctx, drawn.standardError() < found.standardError(), std::string(row.name) + ": drawing the emitters is no better than finding them");
    }
}

// Resampling changes which light a shadow ray tests, never the image: one of 8 candidates against one of 1, over every lobe.
PT_CHECK(resampled_lights_match_one_candidate, Slow, Statistical) {
    constexpr int kCandidates = 8;
    constexpr float kTilt = 0.6F;
    constexpr int kWarmupPasses = 4;
    const std::filesystem::path map = std::filesystem::temp_directory_path() / "engine_integrator_resampled_normal_map.exr";
    const glm::vec3 texel = 0.5F * (glm::vec3(0.0F, std::sin(kTilt), std::cos(kTilt)) + 1.0F);
    if (!pathtracer::gfx::writeExr(map.string(), {1, 1, pathtracer::gfx::kRgbChannels, {texel.x, texel.y, texel.z}},
                                   pathtracer::gfx::ImageRole::Data)) {
        ctx.recordFailure("writeExr", map.string(), __FILE__, __LINE__);
        return;
    }
    TestScene normalMapped = makeQuadScene(0.4F);
    normalMapped.instances[0].material.geometryNormal.map = pathtracer::gfx::openTexture(
        map.string(), pathtracer::gfx::kRgbChannels, pathtracer::gfx::ImageRole::Data, pathtracer::gfx::TextureWrap::Repeat, std::nullopt, 0);
    const auto coated = [](Material& material) { material.coatWeight = 1.0F; material.coatRoughness = 0.3F; };
    const auto roughSheet = [](Material& material) { material.transmissionWeight = 1.0F; material.geometryThinWalled = true; };
    // Above, beside and below, of unlike size and brightness: each vertex has dim, bright, near, far and hidden lights to pick among.
    const std::vector<pathtracer::scene::AreaLight> lights = {
        makeDiskLight(glm::vec3(1.5F, 0.0F, 2.0F), glm::vec3(0.0F, 0.0F, -1.0F), 0.2F, false),
        makeDiskLight(glm::vec3(-2.0F, 0.5F, 1.5F), glm::vec3(1.0F, 0.0F, 0.0F), 0.6F, true),
        pathtracer::scene::SphereLight{glm::vec3(0.0F, 2.0F, 1.2F), glm::mat3(1.0F), 0.3F, tools::fixtures::greyEmission(20.0F)},
        pathtracer::scene::SphereLight{glm::vec3(0.5F, -0.5F, -2.5F), glm::mat3(1.0F), 0.5F, tools::fixtures::greyEmission(6.0F)},
        // A mesh light's two faces, down at the floor and clear of the camera's axis.
        pathtracer::scene::MeshLight({Triangle{glm::vec3(-1.6F, -1.8F, 1.8F), glm::vec3(-1.6F, -1.0F, 1.8F), glm::vec3(-0.8F, -1.8F, 1.8F)},
                                      Triangle{glm::vec3(-0.8F, -1.0F, 1.8F), glm::vec3(-0.8F, -1.8F, 1.8F), glm::vec3(-1.6F, -1.0F, 1.8F)}},
                                     tools::fixtures::greyEmission(3.0F), false)};
    const EnvironmentMap sky = makeUniformEnvironment();
    struct Row {
        const char* name;
        TestScene scene;
        bool guided = false;
    };
    const std::vector<Row> rows = {
        {"matte floor", makeLambertianFloor()},
        {"rough metal", withSurface(makeQuadScene(0.3F), metallic(1.0F))},
        {"rough coat over a glossy base", withSurface(makeQuadScene(0.5F), coated)},
        {"rough glass sphere, lit through", withSurface(makeSphereScene(0.5F), transmissive)},
        {"rough thin sheet, lit from behind", withSurface(makeQuadScene(0.4F), roughSheet)},
        {"normal-mapped gloss", normalMapped},
        {"glossy corner, guided", makeCornerScene(0.35F), true},
    };
    constexpr std::array<const char*, 3> kLanes{"beauty", "unoccluded", "lost"};
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    ctx.plan((4 * static_cast<int>(rows.size())) + 1);
    for (const Row& row : rows) {
        const LitScene lit = withLights(row.scene, lights);
        std::optional<EmbreeAccel> accel = EmbreeAccel::build(lit.scene.worldTriangles, lit.shapes);
        if (!accel.has_value()) {
            ctx.recordFailure("EmbreeAccel::build", row.name, __FILE__, __LINE__);
            return;
        }
        const std::string name = row.name;
        const auto read = [&](int lightCandidates) {
            PathTraceSettings settings = perReplicate(makeSettings(3, 999));
            settings.lightCandidates = lightCandidates;
            settings.guideProbability = row.guided ? 0.5F : 0.0F;
            pathtracer::scene::PathGuide guide;
            const auto render = [&](std::uint32_t scramble) {
                return renderPassWithLights(lit.scene, lit.instanceLightIndex, lights, &sky, settings, *accel, pool,
                                            /*showSky=*/false, scramble, makeCamera(), kImageSize, kImageSize, &guide);
            };
            const std::uint64_t seed = ctx.subSeed(name + " of " + std::to_string(lightCandidates));
            for (int w = 0; row.guided && w < kWarmupPasses; ++w) {
                static_cast<void>(render(static_cast<std::uint32_t>(seed - 1 - static_cast<std::uint64_t>(w))));
            }
            return replicatedChannels(seed, [&](std::uint32_t scramble) {
                const pathtracer::scene::PathTraceResult result = render(scramble);
                return glm::vec3(pathtracer::scene::luminance(Rgb(centreMean(result.beauty))), centreMean(result.shadowUnoccluded).x,
                                 centreMean(result.shadowLost).x);
            });
        };
        const std::array<tools::stats::Welford, 3> one = read(1);
        const std::array<tools::stats::Welford, 3> resampled = read(kCandidates);
        for (std::size_t lane = 0; lane < kLanes.size(); ++lane) {
            const double difference = resampled[lane].mean() - one[lane].mean();
            const tools::stats::Band band = tools::stats::differenceBand(resampled[lane], one[lane], ctx.alpha());
            char detail[256];
            std::snprintf(detail, sizeof(detail), "%s %s: %.5f - %.5f = %+.2e vs +/- %.2e (SE ratio %.2f)", row.name, kLanes[lane],
                          resampled[lane].mean(), one[lane].mean(), difference, band.halfWidth(),
                          resampled[lane].standardError() / one[lane].standardError());
            std::cout << "  " << detail << '\n';
            PT_EXPECT(ctx, band.contains(difference), detail);
        }
        PT_EXPECT(ctx, one[0].mean() > 0.0 && one[1].mean() > 0.0, name + ": nothing is lit, so the rows above compare zeros");
        // Five unlike lights and a sky over a matte floor: picking by the light each would bring must cut the noise, or it does nothing.
        if (&row == &rows.front()) {
            PT_EXPECT(ctx, resampled[0].standardError() < one[0].standardError(), "resampling a matte floor's lights is no better than one draw");
        }
    }
    std::filesystem::remove(map);
}

// Direct light from a quad glowing by a pattern, against the area integral of what the pattern holds at each point.
PT_CHECK(patterned_glow_matches_its_area_integral, Slow, Statistical) {
    const pathtracer::scene::QuadLight quad{glm::vec3(0.3F, -1.0F, 1.0F), glm::vec3(0.0F, 2.0F, 0.0F), glm::vec3(2.0F, 0.0F, 0.0F),
                                            tools::fixtures::greyEmission(1.0F), false};
    constexpr float kLuminance = 3.0F;
    const auto texture = tools::fixtures::makeTexture(4, 4, 1, {0.0F, 1.0F, 0.2F, 0.0F, 0.9F, 0.0F, 0.0F, 1.0F,
                                                               0.1F, 1.0F, 0.7F, 0.0F, 0.0F, 0.0F, 1.0F, 0.4F});
    const pathtracer::scene::RandomChecker checker{0.25F, 5U, 0.5F, 6.0F};
    struct Row {
        const char* name;
        std::function<void(Material&)> edit;
        std::function<float(glm::vec2)> luminanceAt;
    };
    const auto textured = [&](glm::vec2 uv) { return pathtracer::gfx::sampleTexture(*texture, uv).x; };
    const std::array<Row, 3> rows = {{
        {"textured luminance", [&](Material& m) { m.emissionLuminance = texture; }, textured},
        {"textured cutout", [&](Material& m) { m.emissionLuminance = kLuminance; m.geometryOpacity = texture; },
         [&](glm::vec2 uv) { return kLuminance * textured(uv); }},
        {"random checker", [&](Material& m) { m.emissionLuminance = checker; },
         [&](glm::vec2 uv) { return pathtracer::scene::randomCheckerAt(checker, uv); }},
    }};
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    PathTraceSettings settings = makeSettings(0, 999);
    settings.samplesPerPass = 128;
    ctx.plan(static_cast<int>(rows.size()));
    for (const Row& row : rows) {
        // Midpoints on a grid the texels' and cells' edges fall between: its error is second order, far below the band.
        constexpr int kQuadrature = 512;
        double reference = 0.0;
        for (int j = 0; j < kQuadrature; ++j) {
            for (int i = 0; i < kQuadrature; ++i) {
                const glm::vec2 uv = (glm::vec2(static_cast<float>(i), static_cast<float>(j)) + 0.5F) / static_cast<float>(kQuadrature);
                const glm::dvec3 point(quad.origin + (uv.x * quad.edge0) + (uv.y * quad.edge1));
                const double d2 = glm::dot(point, point);
                // Both planes are level, so both cosines are height over distance.
                reference += static_cast<double>(row.luminanceAt(uv)) * point.z * point.z / (d2 * d2);
            }
        }
        reference *= static_cast<double>(glm::length(quad.edge0) * glm::length(quad.edge1)) / (std::numbers::pi * kQuadrature * kQuadrature);
        std::vector<int> instanceLightIndex;
        const TestScene scene = overFloor(quad, [&](Material& material) { material = glowing(0.0F); row.edit(material); }, instanceLightIndex);
        std::optional<EmbreeAccel> accel = EmbreeAccel::build(scene.worldTriangles);
        const tools::stats::Welford lo = replicatedScalar(ctx.subSeed(row.name), [&](std::uint32_t scramble) {
            return static_cast<double>(pathtracer::scene::luminance(
                Rgb(centreMean(renderPassWithLights(scene, instanceLightIndex, {}, nullptr, settings, *accel, pool,
                                                    /*showSky=*/false, scramble, makePointCamera())
                                   .beauty))));
        });
        char detail[160];
        std::snprintf(detail, sizeof(detail), "%s: rendered %.5f (SE %.1e), area integral %.5f", row.name, lo.mean(), lo.standardError(), reference);
        std::cout << "  " << detail << '\n';
        PT_EXPECT(ctx, matchesReference(lo, reference, ctx.alpha(), 0.0), detail);
    }
}

// Whether every texel of an RGB image in the block is exactly `value`: a per-sample constant survives the plain mean bit for bit.
bool blockEquals(const pathtracer::gfx::HdrImage& image, const glm::vec3& value, int x0, int y0, int x1, int y1) {
    for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
            if (image.rgb((static_cast<std::size_t>(y) * static_cast<std::size_t>(image.width)) + static_cast<std::size_t>(x)) != value) {
                return false;
            }
        }
    }
    return true;
}

// An invisible light leaves every other pixel bit for bit as it was, and its own to whatever lies behind it.
PT_CHECK(invisible_light_still_lights, Slow, Exact) {
    const std::vector<pathtracer::scene::AreaLight> lights{
        makeDiskLight(glm::vec3(0.0F, 0.0F, 2.0F), glm::vec3(0.0F, 0.0F, -1.0F), 0.2F, false),
        pathtracer::scene::SphereLight{glm::vec3(1.0F, 0.0F, 1.5F), glm::mat3(1.0F), 0.3F, tools::fixtures::greyEmission(3.0F)}};
    LitScene lit = withLights(makeLambertianFloor(), lights);
    std::optional<EmbreeAccel> accel = EmbreeAccel::build(lit.scene.worldTriangles, lit.shapes);
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    PathTraceSettings settings = makeSettings(1, 999);
    settings.samplesPerPass = 16;
    const auto render = [&] {
        return renderPassWithLights(lit.scene, lit.instanceLightIndex, lights, nullptr, settings, *accel, pool, /*showSky=*/false).beauty;
    };
    const pathtracer::gfx::HdrImage seen = render();
    for (MeshInstance& instance : lit.scene.instances) {
        instance.visible = instance.name.empty();
    }
    const pathtracer::gfx::HdrImage hidden = render();
    ctx.plan(3);
    // The disk's dark back fills the centre; the floor behind it is lit by both.
    PT_EXPECT(ctx, centreMean(seen) == glm::vec3(0.0F), "the disk does not cover the centre, so nothing is hidden");
    PT_EXPECT(ctx, centreMean(hidden).x > 0.0F, "the camera did not see the floor past the invisible disk");
    PT_EXPECT(ctx, blockEquals(hidden, seen.rgb(0), 0, 0, 1, 1) && seen.rgb(0).x > 0.0F, "hiding the lights changed the light they give");
}

// A lossless water sheet over a white Lambertian floor under the unit sky holds L = n^2 inside and so reads exactly 1 through its top.
PT_CHECK(manifold_environment_furnace, Slow, Statistical) {
    TestScene scene = makeQuadScene(1.0F);
    Material& floor = scene.instances[0].material;
    floor.specularWeight = 0.0F;
    floor.baseDiffuseRoughness = 0.0F;
    appendQuad(scene, glm::vec3(-kQuadExtent, -kQuadExtent, 0.5F), glm::vec3(2.0F * kQuadExtent, 0.0F, 0.0F),
               glm::vec3(0.0F, 2.0F * kQuadExtent, 0.0F), smoothDielectric(1.333F));
    scene.instances.back().caster = true;
    std::optional<EmbreeAccel> accel = EmbreeAccel::build(scene.worldTriangles);
    ctx.plan(2);
    PT_EXPECT(ctx, accel.has_value(), "failed to build the Embree furnace");
    if (!accel.has_value()) {
        return;
    }
    const EnvironmentMap env = makeUniformEnvironment();
    pathtracer::scene::ThreadPool& pool = sharedPool(ctx.threads());
    // Trapped by total internal reflection, light leaves only after many bounces: roulette ends them without bias, no depth cap does.
    const PathTraceSettings settings = perReplicate(makeSettings(1 << 16, 3));
    const std::vector<int> noLights(scene.instances.size(), -1);
    const tools::stats::Welford furnace = replicatedScalar(ctx.subSeed("water furnace"), [&](std::uint32_t seed) {
        return static_cast<double>(pathtracer::scene::luminance(Rgb(regionMean(
            renderPassWithLights(scene, noLights, {}, &env, settings, *accel, pool, false, seed).beauty, 0, 0, kImageSize, kImageSize))));
    });
    const tools::stats::Band band = tools::stats::meanBand(furnace, ctx.alpha());
    char detail[200];
    std::snprintf(detail, sizeof(detail), "water furnace %.5f, band [%.5f, %.5f] -- below 1 means sky light through the sheet is lost",
                  furnace.mean(), band.lo, band.hi);
    std::cout << "integrator_validate: " << detail << '\n';
    PT_EXPECT(ctx, band.contains(1.0), detail);
}

// A Lambertian plane is rough at the first vertex: f cos / pdf = rho(lambda) per lane, so the albedo lane converges to rho's projection.
PT_CHECK(denoise_features_of_a_lambertian_plane, Slow, Statistical) {
    const glm::vec3 rho(0.8F, 0.5F, 0.2F);
    const TestScene scene = withSurface(makeQuadScene(1.0F), [&](Material& material) {
        indexMatched(material);
        material.baseColor = Rgb(rho);
    });
    std::optional<EmbreeAccel> accel = EmbreeAccel::build(scene.worldTriangles);
    ctx.plan(4);
    if (!accel.has_value()) {
        for (int i = 0; i < 4; ++i) {
            PT_EXPECT(ctx, false, "failed to build the plane");
        }
        return;
    }
    const EnvironmentMap env = makeUniformEnvironment();
    const PathTraceSettings settings = perReplicate(makeSettings(1, 999));
    bool normals = true;
    const std::array<tools::stats::Welford, 3> albedo = replicatedChannels(ctx.subSeed("plane"), [&](std::uint32_t scramble) {
        const pathtracer::scene::PathTraceResult result = renderPass(scene, env, settings, *accel, sharedPool(ctx.threads()), true, scramble);
        normals = normals && blockEquals(result.denoiseNormal, glm::vec3(0.0F, 0.0F, 1.0F), 0, 0, kImageSize, kImageSize);
        return regionMean(result.denoiseAlbedo, 0, 0, kImageSize, kImageSize);
    });
    // EON at zero diffuse roughness is Lambertian and cosine-sampled: each lane's weight is rho(lambda), its projection's mean exact.
    const glm::dvec3 expected = tools::fixtures::expectedSceneRgb(
        [&](const pathtracer::scene::SampledWavelengths& lambda) { return pathtracer::scene::reflectanceSpectrum(Rgb(rho), lambda); }, true);
    const double t = tools::stats::studentTTwoSided(ctx.alpha(), tools::stats::kReplicates - 1);
    for (std::size_t c = 0; c < 3; ++c) {
        char detail[160];
        std::snprintf(detail, sizeof(detail), "channel %zu: albedo lane %.5f vs rho's projection %.5f +/- %.2e", c, albedo[c].mean(), expected[c],
                      t * albedo[c].standardError());
        PT_EXPECT(ctx, std::abs(albedo[c].mean() - expected[c]) <= t * albedo[c].standardError(), detail);
    }
    PT_EXPECT(ctx, normals, "the normal lane of a plane facing +z is not (0, 0, 1) in every texel");
}

// A smooth mirror is followed to the wall it images: the albedo is the mirror's reflectance times the wall's rho, the normal the wall's.
PT_CHECK(denoise_features_follow_a_mirror_to_the_wall, Slow, Statistical) {
    constexpr float kCameraPitch = 70.0F;
    const glm::vec3 rho(0.3F, 0.5F, 0.7F);
    // F82 at F0 = 1 and a white specular_color is 1 at every angle, so specular_weight alone sets an angle-independent reflectance.
    TestScene scene = withSurface(makeQuadScene(0.0F), [](Material& material) {
        material.baseMetalness = 1.0F;
        material.specularWeight = 0.5F;
    });
    // At y = 1 facing -y: the floor's mirror ray from the centre pixels, (0, sin p, cos p), meets it at z = cot p.
    Material wall = makeLambertianFloor().instances[0].material;
    wall.baseColor = Rgb(rho);
    appendQuad(scene, glm::vec3(-kQuadExtent, 1.0F, 0.0F), glm::vec3(2.0F * kQuadExtent, 0.0F, 0.0F), glm::vec3(0.0F, 0.0F, kQuadExtent), wall);
    std::optional<EmbreeAccel> accel = EmbreeAccel::build(scene.worldTriangles);
    ctx.plan(3);
    if (!accel.has_value()) {
        for (int i = 0; i < 3; ++i) {
            PT_EXPECT(ctx, false, "failed to build the mirror and wall");
        }
        return;
    }
    const float pitch = glm::radians(kCameraPitch);
    const Camera camera(glm::vec3(0.0F, -5.0F * std::sin(pitch), 5.0F * std::cos(pitch)), glm::vec3(kCameraPitch, 0.0F, 0.0F),
                        Camera::FilmBack{36.0F, 24.0F}, kFocalLengthMm, 0.01F, 1000.0F, 2.8F, 1.0F / 125.0F, 100.0F);
    const EnvironmentMap env = makeUniformEnvironment();
    const int lo = (kImageSize / 2) - 2;
    const int hi = (kImageSize / 2) + 2;
    bool normals = true;
    const std::array<tools::stats::Welford, 3> albedo = replicatedChannels(ctx.subSeed("mirror"), [&](std::uint32_t scramble) {
        const pathtracer::scene::PathTraceResult result =
            renderPass(scene, env, perReplicate(makeSettings(2, 999)), *accel, sharedPool(ctx.threads()), true, scramble, camera);
        normals = normals && blockEquals(result.denoiseNormal, glm::vec3(0.0F, -1.0F, 0.0F), lo, lo, hi, hi);
        return regionMean(result.denoiseAlbedo, lo, lo, hi, hi);
    });
    // The mirror's weight from the closure the integrator draws, at the centre ray's wo: a delta, so one deterministic value.
    const OpenPbrInputs<Constant> inputs = resolveInputs(scene.instances[0].material, glm::vec2(0.5F), {}, Rgb(1.0F));
    pathtracer::scene::Sampler sampler(0, 0, 0, 1, 7U);
    const std::optional<pathtracer::scene::BsdfSample> mirror =
        tools::fixtures::sampleBsdf(inputs, glm::vec3(0.0F, -std::sin(pitch), std::cos(pitch)), sampler);
    PT_EXPECT(ctx, mirror.has_value() && mirror->delta && mirror->throughputWeight == pathtracer::scene::SampledSpectrum(0.5F),
              "the smooth metal at specular_weight 0.5 is not a 0.5 delta mirror");
    // The mirror's grey 0.5 times the wall's rho(lambda), whose projection is the albedo lane's exact mean.
    const glm::dvec3 expected = tools::fixtures::expectedSceneRgb(
        [&](const pathtracer::scene::SampledWavelengths& lambda) { return 0.5F * pathtracer::scene::reflectanceSpectrum(Rgb(rho), lambda); },
        true);
    const double t = tools::stats::studentTTwoSided(ctx.alpha(), tools::stats::kReplicates - 1);
    bool within = true;
    for (std::size_t c = 0; c < 3; ++c) {
        std::cout << "  albedo lane past the mirror, channel " << c << ": " << albedo[c].mean() << " vs " << expected[c] << '\n';
        within = within && std::abs(albedo[c].mean() - expected[c]) <= t * albedo[c].standardError();
    }
    PT_EXPECT(ctx, within, "the albedo lane past a mirror does not converge to its reflectance times the wall's rho");
    PT_EXPECT(ctx, normals, "the normal lane past a mirror is not the wall's");
}

// On the axis the VNDF draws at D(h)/4 and a GGX slope passes sqrt(k) alpha at odds 1/(1+k): 2 alpha sqrt(pi/Omega) are wider than a pixel.
PT_CHECK(denoise_features_follow_lobes_narrower_than_a_pixel, Slow, Statistical) {
    constexpr float kNearDeltaRoughness = 0.01F;  // alpha = 1e-4: far above kLeastAlpha, so drawn as a lobe and never as the mirror
    constexpr float kRoughRoughness = 0.5F;
    // Omega on the axis: viewBasis fits the 24 mm gate height, so pixels are square; the 4.9 degree half-diagonal moves the odds under 1%.
    const double pitch = 24.0 / kImageSize / kFocalLengthMm;
    const double omega = pitch * pitch;
    const double alpha = static_cast<double>(kNearDeltaRoughness) * kNearDeltaRoughness;
    const double predicted = 2.0 * alpha * std::sqrt(std::numbers::pi / omega);
    const EnvironmentMap env = makeUniformEnvironment();
    ctx.plan(3);
    const TestScene nearDelta = withSurface(makeQuadScene(kNearDeltaRoughness), metallic(1.0F));
    const TestScene rough = withSurface(makeQuadScene(kRoughRoughness), metallic(1.0F));
    std::optional<EmbreeAccel> nearDeltaAccel = EmbreeAccel::build(nearDelta.worldTriangles);
    std::optional<EmbreeAccel> roughAccel = EmbreeAccel::build(rough.worldTriangles);
    if (!nearDeltaAccel.has_value() || !roughAccel.has_value()) {
        ctx.recordFailure("EmbreeAccel::build", "metal plane", __FILE__, __LINE__);
        return;
    }
    const PathTraceSettings settings = perReplicate(makeSettings(1, 999));
    // A followed draw reflects into the sky and leaves the normal 0; a closed one leaves (0, 0, 1): the z lane's mean is the closed share.
    const tools::stats::Welford closed = replicatedScalar(ctx.subSeed("near delta"), [&](std::uint32_t scramble) {
        const pathtracer::scene::PathTraceResult result = renderPass(nearDelta, env, settings, *nearDeltaAccel, sharedPool(ctx.threads()), true, scramble);
        return static_cast<double>(regionMean(result.denoiseNormal, 0, 0, kImageSize, kImageSize).z);
    });
    const double half = tools::stats::studentTTwoSided(ctx.alpha(), tools::stats::kReplicates - 1) * closed.standardError();
    char detail[192];
    std::snprintf(detail, sizeof(detail), "alpha 1e-4: %.5f +/- %.1e of draws close at the floor, predicted %.5f", closed.mean(), half, predicted);
    std::cout << "  " << detail << '\n';
    PT_EXPECT(ctx, std::abs(closed.mean() - predicted) <= half, detail);
    // Exact in every replicate: each sample of a lobe wider than a pixel closes, and its albedo lane carries the metal's reflectance.
    bool roughCloses = true;
    bool roughAlbedo = true;
    const std::uint64_t roughSeed = ctx.subSeed("rough");
    for (int r = 0; r < tools::stats::kReplicates; ++r) {
        const auto scramble = static_cast<std::uint32_t>(roughSeed + static_cast<std::uint64_t>(r));
        const pathtracer::scene::PathTraceResult result = renderPass(rough, env, settings, *roughAccel, sharedPool(ctx.threads()), true, scramble);
        roughCloses = roughCloses && blockEquals(result.denoiseNormal, glm::vec3(0.0F, 0.0F, 1.0F), 0, 0, kImageSize, kImageSize);
        roughAlbedo = roughAlbedo && glm::all(glm::greaterThan(centreMean(result.denoiseAlbedo), glm::vec3(0.0F)));
    }
    PT_EXPECT(ctx, roughCloses, "a lobe wider than a pixel was followed past its own surface");
    PT_EXPECT(ctx, roughAlbedo, "a rough metal's albedo lane is zero");
}

// The one-lane draw keeps every lane's expectation: at V_d effectively infinite the optics are the clear slab's, so its albedo must match.
PT_CHECK(denoise_albedo_through_dispersive_glass, Slow, Statistical) {
    constexpr float kIor = 1.5F;
    const glm::vec3 rho(0.8F, 0.6F, 0.4F);
    Material floor = makeLambertianFloor().instances[0].material;
    floor.baseColor = Rgb(rho);
    // A smooth slab over a diffuse floor: the chain follows both deltas to the floor, the first rough vertex.
    const auto sceneWith = [&](float dispersionScale) {
        TestScene scene = withSurface(makeSlabScene(0.0F, 0.5F), [&](Material& material) {
            transmissive(material);
            material.specularIor = kIor;
            material.transmissionDispersionAbbeNumber = std::numeric_limits<float>::max();
            material.transmissionDispersionScale = dispersionScale;
        });
        appendQuad(scene, glm::vec3(-kQuadExtent, -kQuadExtent, -1.0F), glm::vec3(2.0F * kQuadExtent, 0.0F, 0.0F),
                   glm::vec3(0.0F, 2.0F * kQuadExtent, 0.0F), floor);
        return scene;
    };
    const EnvironmentMap env = makeUniformEnvironment();
    const PathTraceSettings settings = perReplicate(makeSettings(16, 999));
    ctx.plan(3);
    const TestScene dispersive = sceneWith(1.0F);
    const TestScene clear = sceneWith(0.0F);
    std::optional<EmbreeAccel> accel = EmbreeAccel::build(dispersive.worldTriangles);
    if (!accel.has_value()) {
        for (int i = 0; i < 3; ++i) {
            PT_EXPECT(ctx, false, "failed to build the slab over the floor");
        }
        return;
    }
    // Their own seeds, so the two estimates are independent as differenceBand assumes; the geometry, and so the accel, is shared.
    const auto albedo = [&](const TestScene& scene, const char* label) {
        return replicatedChannels(ctx.subSeed(label), [&](std::uint32_t scramble) {
            return regionMean(renderPass(scene, env, settings, *accel, sharedPool(ctx.threads()), true, scramble).denoiseAlbedo, 0, 0, kImageSize,
                              kImageSize);
        });
    };
    const std::array<tools::stats::Welford, 3> hero = albedo(dispersive, "dispersive");
    const std::array<tools::stats::Welford, 3> reference = albedo(clear, "reference");
    for (std::size_t c = 0; c < 3; ++c) {
        const double difference = hero[c].mean() - reference[c].mean();
        char detail[192];
        std::snprintf(detail, sizeof(detail), "channel %zu: one-lane draw %.5f, every lane %.5f", c, hero[c].mean(), reference[c].mean());
        std::cout << "  " << detail << '\n';
        PT_EXPECT(ctx, tools::stats::differenceBand(hero[c], reference[c], ctx.alpha()).contains(difference), detail);
    }
}

// Disabled, the chain never opens: both lanes read exactly 0, and Beauty is the enabled render's bit for bit.
PT_CHECK(denoise_features_off_leave_the_lanes_zero_and_beauty_unchanged, Fast, Exact) {
    const TestScene scene = withSurface(makeQuadScene(0.5F), metallic(0.5F));
    std::optional<EmbreeAccel> accel = EmbreeAccel::build(scene.worldTriangles);
    ctx.plan(2);
    if (!accel.has_value()) {
        PT_EXPECT(ctx, false, "failed to build the plane");
        PT_EXPECT(ctx, false, "failed to build the plane");
        return;
    }
    const EnvironmentMap env = makeUniformEnvironment();
    PathTraceSettings settings = makeSettings(4, 1);
    const pathtracer::scene::PathTraceResult on = renderPass(scene, env, settings, *accel, sharedPool(ctx.threads()), true);
    settings.denoiseFeatures = false;
    const pathtracer::scene::PathTraceResult off = renderPass(scene, env, settings, *accel, sharedPool(ctx.threads()), true);
    PT_EXPECT(ctx, blockEquals(off.denoiseAlbedo, glm::vec3(0.0F), 0, 0, kImageSize, kImageSize) &&
                       blockEquals(off.denoiseNormal, glm::vec3(0.0F), 0, 0, kImageSize, kImageSize),
              "a disabled feature chain wrote its lanes");
    PT_EXPECT(ctx, on.beauty.texels == off.beauty.texels, "the feature chain changed Beauty");
}

PT_CHECK_MAIN("integrator")
