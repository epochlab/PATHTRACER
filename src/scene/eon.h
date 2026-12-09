#pragma once

#include <glm/glm.hpp>

#include "pathtracer/scene/bsdf.h"

// OpenPBR's diffuse slab: EON (Portsmouth, Kutz, Hill 2025, JCGT 14(1)), ported from the paper's GLSL, never hand-derived.
namespace pathtracer::scene {

// Rows of the frame turning w's azimuth onto +x about +z, where an LTC fit (EON's, the fuzz's) is expressed; any azimuth at w = +z.
[[nodiscard]] glm::mat3 toAzimuthFrame(const glm::vec3& w);

// The slab at wo for single-scattering albedo rho and base_diffuse_roughness r, sampling state and wo-only terms precomputed; wo.z >= 0.
[[nodiscard]] DiffuseSlab makeDiffuseSlab(const SampledSpectrum& rho, float r, const glm::vec3& wo);

// Cosine-weighted EON value at wi and its one-sample MIS density there, wo the slab's own; zero below the surface.
struct DiffuseEval {
    SampledSpectrum value;
    float pdf;
};
[[nodiscard]] DiffuseEval evaluateDiffuse(const DiffuseSlab& slab, const glm::vec3& wo, const glm::vec3& wi);

// One-sample MIS between the clipped LTC and the uniform hemisphere (paper Sec. 4). Direction only; evaluateDiffuse owns the density.
[[nodiscard]] glm::vec3 sampleDiffuse(const DiffuseSlab& slab, glm::vec2 u);

}  // namespace pathtracer::scene
