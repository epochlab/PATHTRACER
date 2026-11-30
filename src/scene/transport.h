#pragma once

#include <cstdint>
#include <optional>
#include <variant>
#include <vector>

#include <glm/glm.hpp>

#include "pathtracer/debug/profiler.h"
#include "pathtracer/scene/bsdf.h"
#include "pathtracer/scene/embree_accel.h"
#include "pathtracer/scene/gbuffer_shading.h"
#include "pathtracer/scene/gltf_loader.h"
#include "pathtracer/scene/material.h"
#include "pathtracer/scene/volume.h"
#include "medium.h"

namespace pathtracer::scene {

// pbrt's ShadowEpsilon (PBR 6.8.6): a relative back-off on tMax, or a light's own front face occludes it. A no-op for the environment.
inline constexpr float kShadowDistanceEpsilon = 1e-3F;

// One interior the path is inside: its instance, its medium and the bulk index its boundary refracts against.
struct MediumEntry {
    int instance;
    HomogeneousMedium medium;
    BulkIndex index;
};

// The innermost interior other than instance's own: the medium beyond that instance's boundary; nullptr is vacuum.
[[nodiscard]] const MediumEntry* enclosingMedium(const std::vector<MediumEntry>& stack, int instance);

// A medium's index at the path's hero wavelength; vacuum's is 1.
[[nodiscard]] float indexOf(const MediumEntry* entry, std::optional<float> heroNm);

// The lane whose cumulative throughput passes u in [0, channelSum): drawn by its share, the one-sample spectral estimator's pick.
[[nodiscard]] int drawLane(const SampledSpectrum& throughput, float u);

// What a ray may cross without scattering: an instance whose opacity may fall below 1, or a thin wall that may transmit undeviated.
struct PassThroughScene {
    const EmbreeAccel& accel;
    const std::vector<ShadingTriangle>& shadingTriangles;
    const std::vector<MeshInstance>& instances;
    const std::vector<std::uint8_t>& mayPassThrough;  // per instance
    bool any;  // no instance may: every shadow ray is a plain occlusion query
    const VolumeSet& volumes;
};

template <typename T>
[[nodiscard]] bool isConstant(const MaterialInput<T>& input, T value) {
    const T* constant = std::get_if<T>(&input);
    return constant != nullptr && *constant == value;
}

[[nodiscard]] std::vector<std::uint8_t> passThroughInstances(const std::vector<MeshInstance>& instances);

// The vertex's BSDF toward woWorld in its frame, Schussler's microsurface where a map bends it; the coat follows its own input.
[[nodiscard]] NormalMappedBsdf closureAt(const Material& material, const ShadingTriangle& triangle, const ShadingVertex& shading,
                                         const OpenPbrInputs<Spectral>& inputs, const ShadingFrame& frame, const glm::vec3& woWorld,
                                         const SampledWavelengths& lambda, std::optional<int> heroLane, float ambientIor);

// The medium a shadow ray travels in, and its index for the thin walls it may cross: no bulk surface lets it reach another.
struct ShadowMedium {
    const HomogeneousMedium* medium;
    float ior;
};

// The share of light a shadow ray carries to its end: (1 - alpha) + alpha * passThrough at each crossable surface, 0 at any other.
[[nodiscard]] SampledSpectrum transmittanceAlong(Ray ray, const PassThroughScene& scene, const SampledWavelengths& lambda,
                                                 std::optional<int> heroLane, const ShadowMedium& in, std::uint64_t& shadowRays,
                                                 pathtracer::debug::ProfileTag* tag);

}  // namespace pathtracer::scene
