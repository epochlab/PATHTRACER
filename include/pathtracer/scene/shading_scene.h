#pragma once

#include <vector>

#include <glm/glm.hpp>

#include "pathtracer/scene/ray_types.h"
#include "pathtracer/scene/rgb.h"

namespace pathtracer::scene {

struct AabbBounds {
    glm::vec3 min;
    glm::vec3 max;
};

// World-space, baked from the glTF loader's per-vertex data -- the path tracer's only source of per-vertex shading data.
struct ShadingVertex {
    glm::vec3 position;
    glm::vec3 normal;
    glm::vec2 uv;
    glm::vec4 tangent;              // xyz = tangent, w = bitangent handedness (glTF convention)
    Rgb colour = Rgb(1.0F);              // COLOR_0, multiplies baseColor; white = no vertex tint
};

// Indexed identically to the world-space Triangle list (ray_types.h) -- Hit::triangleIndex resolves directly into this.
struct ShadingTriangle {
    ShadingVertex v0;
    ShadingVertex v1;
    ShadingVertex v2;
    int instanceIndex;  // indexes LoadedModel::instances, owner of this triangle's Material
};

// Barycentric interpolation (u/v = Hit's Moller-Trumbore convention, w=1-u-v on v0); normal/tangent renormalized after blending.
[[nodiscard]] ShadingVertex interpolateShading(const ShadingTriangle& tri, float u, float v);

// Ray origin past the hit's rounding-error bound along unit geoNormal (PBR 4e 6.8.6), then Hanika's terminator lift; tMin 0 suffices.
[[nodiscard]] glm::vec3 spawnOrigin(const ShadingTriangle& tri, float u, float v, const glm::vec3& geoNormal, bool normalSide);

// A float's own value: the branch tests below read values, so a first-order jet overloads this to drop its derivatives.
[[nodiscard]] inline float valueOf(float x) { return x; }

// normal kept where wo and its mirror lie above the face, else bent till the mirror meets it (Keller et al. 2017); jets differentiate it.
template <typename Vec>
[[nodiscard]] Vec viewAdaptedNormal(const Vec& normal, const glm::vec3& geoNormal, const Vec& wo) {
    using glm::dot;
    using glm::normalize;
    // On wo's side of the face: a back-face view keeps its normal opposing wo as the face's does, the side a dielectric reads.
    const float sign = valueOf(dot(wo, geoNormal)) < 0.0F ? -1.0F : 1.0F;
    const glm::vec3 up = sign * geoNormal;
    const Vec shading = sign * normal;
    const Vec view = normalize(wo);
    const auto cosView = dot(view, shading);
    const Vec mirror = (2.0F * cosView * shading) - view;
    if (valueOf(cosView) > 0.0F && valueOf(dot(mirror, up)) >= 0.0F) {
        return normal;
    }
    // Keller et al. 2017: the mirror dropped onto the face's horizon and the normal re-bisected, equal to n where the mirror meets it.
    const Vec horizon = normalize(mirror - (dot(mirror, up) * up));
    return sign * normalize(view + horizon);
}

// True for the inverted box computeInstanceBounds leaves on an instance with no triangles: a min/max identity, not a sentinel.
[[nodiscard]] bool isEmpty(const AabbBounds& box);

// World-space AABB per instance, indexed by instanceIndex, over its triangles and analytic shapes: one linear pass over each.
[[nodiscard]] std::vector<AabbBounds> computeInstanceBounds(const std::vector<ShadingTriangle>& triangles, int instanceCount,
                                                             const std::vector<AnalyticShape>& shapes = {});

// The shading record at `point` on a shape: sphere uv lat-long in its frame, disc uv its frame's planar [0,1]^2 as a quad's; colour white.
[[nodiscard]] ShadingVertex shadingAt(const AnalyticShape& shape, const glm::vec3& point);

}  // namespace pathtracer::scene
