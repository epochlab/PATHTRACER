#pragma once

#include <glm/glm.hpp>

#include "pathtracer/scene/bsdf.h"
#include "pathtracer/scene/material.h"
#include "pathtracer/scene/path_tracer.h"
#include "pathtracer/scene/shading_scene.h"

namespace pathtracer::scene {

// Primary-hit G-buffer sampling shared by the path tracer (tracePath bounce 0) and renderGBuffer, so both resolve materials alike.

// near: p within thicknessPx of segment [a,b], clamped to its extent, not the infinite line. t: the closest point's [0,1] parameter.
struct LineProximity {
    bool near;
    float t;
};
[[nodiscard]] LineProximity nearLineSegmentPx(glm::vec2 p, glm::vec2 a, glm::vec2 b, float thicknessPx);

// The first hit the camera sees along ray: a light's surface with visible false is looked straight past.
[[nodiscard]] std::optional<Hit> intersectFromCamera(const EmbreeAccel& accel, const std::vector<ShadingTriangle>& triangles,
                                                     const std::vector<MeshInstance>& instances, Ray ray);

// A primary hit's st footprint (Igehy 1999): dirFootprint's direction offsets moved onto the hit plane, then into uv.
[[nodiscard]] pathtracer::gfx::TextureFootprint primaryHitFootprint(const ShadingTriangle& triangle, const Ray& ray, float t,
                                                                    const glm::mat2x3& dirFootprint);

// A ray cone's st footprint (Amanatides 1984): |width| across the ray each way, moved onto the hit plane like a primary hit's.
[[nodiscard]] pathtracer::gfx::TextureFootprint coneHitFootprint(const ShadingTriangle& triangle, const Ray& ray, float width);

// Mean curvature of the triangle's interpolated vertex normals, half their surface divergence: +1/R on a sphere seen from outside.
[[nodiscard]] float meanCurvature(const ShadingTriangle& triangle);

// The surface inputs at a shading point, filtered ones prefiltered over footprint; COLOR_0 tints base_color. Others keep defaults.
[[nodiscard]] OpenPbrInputs<Constant> resolveInputs(const Material& material, glm::vec2 uv,
                                                   const pathtracer::gfx::TextureFootprint& footprint, const Rgb& vertexColour);

// geometry_opacity at uv, prefiltered over footprint: the probability the surface is present (OpenPBR's mix with the ambient).
[[nodiscard]] float opacityAt(const Material& material, glm::vec2 uv, const pathtracer::gfx::TextureFootprint& footprint);

// A bulk base refracting into its interior where it or its ambient medium disperses: the path must commit to one wavelength there.
[[nodiscard]] bool isDispersive(const OpenPbrInputs<Constant>& inputs, bool ambientDisperses);

// emission_luminance * emission_color toward wo through the coat and fuzz above it, a bulk surface's front alone, at the lanes.
[[nodiscard]] SampledSpectrum emittedRadiance(const Material& material, const ShadingTriangle& triangle, const ShadingVertex& shading,
                                              const glm::vec3& wo, const pathtracer::gfx::TextureFootprint& footprint,
                                              const SampledWavelengths& lambda);

// emission_luminance times emission_color's luminance and the opacity, each its mean over the face: the light tree's estimate of its glow.
[[nodiscard]] float meanEmittedLuminance(const Material& material, const ShadingTriangle& triangle);

// Gram-Schmidt re-orthogonalized tangent frame: normal map, bump, then tangent map from one input; triangle's edges carry dP/duv.
[[nodiscard]] ShadingFrame buildShadingFrame(const ShadingTriangle& triangle, const ShadingVertex& shading, const NormalInput& geometryNormal);

[[nodiscard]] glm::vec3 geometricNormalOf(const ShadingTriangle& tri);

}  // namespace pathtracer::scene
