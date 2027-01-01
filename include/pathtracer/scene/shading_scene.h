#pragma once

#include <cstddef>
#include <memory>
#include <optional>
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

// A world-space triangle and its corners' shading data; EmbreeAccel's Triangle list indexes identically.
struct ShadingTriangle {
    ShadingVertex v0;
    ShadingVertex v1;
    ShadingVertex v2;
    int instanceIndex;  // indexes LoadedModel::instances, owner of this triangle's Material
};

// A triangle as a hit reads it, in world space whether stored so or placed by a copy.
struct SurfaceTriangle : ShadingTriangle {
    glm::vec3 placementError{0.0F};  // per axis, how far its corners and a ray Embree carries into the copy's space may round; 0 unplaced
};

// An affine map of a mesh's corners to world: positions by matrix, normals by its inverse transpose, handedness by its sign.
struct Placement {
    explicit Placement(const glm::mat4& matrix);

    [[nodiscard]] bool mirrors() const { return handedness < 0.0F; }
    [[nodiscard]] ShadingVertex operator()(const ShadingVertex& vertex) const;

    glm::mat4 matrix;
    glm::mat3 normalMatrix;
    float handedness;  // sign of the determinant: -1 mirrors, so faces re-wind
};

// A mesh stored once in its own space, its buffers shared with Embree, for copies to place.
struct SharedMesh {
    SharedMesh(std::vector<ShadingVertex> vertices, std::vector<glm::uvec3> triangles);

    std::vector<ShadingVertex> vertices;
    std::vector<glm::uvec3> triangles;  // corners as indices into vertices, in the authored winding
    AabbBounds bounds;
};

// One of the mesh's triangles in world space, re-wound under a mirror so cross(e1, e2) keeps facing the normal (glTF 2.0 3.7.2.1).
[[nodiscard]] ShadingTriangle placedTriangle(const SharedMesh& mesh, std::size_t triangle, const Placement& placement, int instanceIndex);

// One placed copy of a shared mesh.
struct MeshCopy {
    int mesh;  // index into SceneTriangles::meshes
    int instanceIndex;  // the MeshInstance it is, as ShadingTriangle::instanceIndex
    Placement placement;
    glm::mat3 originError;  // times |p| + |translation|: the world error of carrying a ray origin p into the copy's space
};

// A copy of meshes[mesh] under matrix; nullopt where float arithmetic cannot tell the matrix from a singular one, so no ray enters it.
[[nodiscard]] std::optional<MeshCopy> makeCopy(int mesh, int instanceIndex, const glm::mat4& matrix);

// Every triangle of a scene: one of a mesh placed once is stored in world space, one of a repeated mesh once, placed when read.
struct SceneTriangles {
    std::vector<ShadingTriangle> world;
    std::vector<std::shared_ptr<const SharedMesh>> meshes;
    std::vector<MeshCopy> copies;

    [[nodiscard]] SurfaceTriangle at(TriangleRef ref) const;
    [[nodiscard]] int instanceOf(TriangleRef ref) const;
    [[nodiscard]] long long placedCount() const;  // as rendered: each copy counts its mesh's triangles again

    // visit(ref, triangle) over every triangle of the instances keep(instanceIndex) holds for; a copy it refuses costs one test.
    template <typename Keep, typename Visit>
    void forEach(Keep keep, Visit visit) const {
        for (std::size_t t = 0; t < world.size(); ++t) {
            if (keep(world[t].instanceIndex)) {
                visit(TriangleRef{static_cast<int>(t)}, SurfaceTriangle{world[t]});
            }
        }
        for (std::size_t c = 0; c < copies.size(); ++c) {
            if (keep(copies[c].instanceIndex)) {
                const std::size_t count = meshes[static_cast<std::size_t>(copies[c].mesh)]->triangles.size();
                for (std::size_t t = 0; t < count; ++t) {
                    const TriangleRef ref{static_cast<int>(t), static_cast<int>(c)};
                    visit(ref, at(ref));
                }
            }
        }
    }
};

// Barycentric interpolation (u/v = Hit's Moller-Trumbore convention, w=1-u-v on v0); normal/tangent renormalized after blending.
[[nodiscard]] ShadingVertex interpolateShading(const ShadingTriangle& tri, float u, float v);

// Ray origin past the hit's rounding-error bound along unit geoNormal (PBR 4e 6.8.6), then Hanika's terminator lift; tMin 0 suffices.
[[nodiscard]] glm::vec3 spawnOrigin(const SurfaceTriangle& tri, float u, float v, const glm::vec3& geoNormal, bool normalSide);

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

// World-space AABB per instance, by instanceIndex: exact over world triangles and shapes, a copy's its mesh's box carried over (Arvo 1990).
[[nodiscard]] std::vector<AabbBounds> computeInstanceBounds(const SceneTriangles& triangles, int instanceCount,
                                                             const std::vector<AnalyticShape>& shapes = {});

// The shading record at `point` on a shape: sphere uv lat-long in its frame, disc uv its frame's planar [0,1]^2 as a quad's; colour white.
[[nodiscard]] ShadingVertex shadingAt(const AnalyticShape& shape, const glm::vec3& point);

}  // namespace pathtracer::scene
