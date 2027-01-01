#include "pathtracer/scene/shading_scene.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>

#include <glm/gtc/matrix_inverse.hpp>

#include "pathtracer/scene/lat_long.h"

namespace pathtracer::scene {

namespace {

// Higham's gamma_n = n u / (1 - n u), u = eps/2: n chained float roundings move a value by at most this fraction (PBR 4e 6.8.1).
constexpr float gamma(int n) {
    constexpr float kUnitRoundoff = std::numeric_limits<float>::epsilon() * 0.5F;
    return (static_cast<float>(n) * kUnitRoundoff) / (1.0F - (static_cast<float>(n) * kUnitRoundoff));
}

// |M| with the absolute value of every entry.
template <typename Matrix>
Matrix absolute(Matrix m) {
    for (int c = 0; c < 3; ++c) {
        m[c] = glm::abs(m[c]);
    }
    return m;
}

// |M| |v| + |T|, per axis: what the roundings of M v + T are relative to.
glm::vec3 placedMagnitude(const glm::mat3& absLinear, const glm::vec3& absTranslation, const glm::vec3& absCorner) {
    return (absLinear * absCorner) + absTranslation;
}

// A bound on the error of Embree's world-to-object ray origins, as MeshCopy::originError; nullopt where the matrix has no float inverse.
std::optional<glm::mat3> originErrorOf(const glm::mat3& matrix) {
    const glm::dmat3 m(matrix);
    const glm::dmat3 a = absolute(m);
    // The sums of |products| an adjugate's entries and a determinant round against (Higham 3.1).
    const auto crossMagnitude = [](const glm::dvec3& x, const glm::dvec3& y) {
        return glm::dvec3((x.y * y.z) + (x.z * y.y), (x.z * y.x) + (x.x * y.z), (x.x * y.y) + (x.y * y.x));
    };
    const glm::dmat3 adjugate = glm::transpose(glm::dmat3(crossMagnitude(a[1], a[2]), crossMagnitude(a[2], a[0]), crossMagnitude(a[0], a[1])));
    const double determinant = std::abs(glm::determinant(m));
    // Embree's inverse is adjugate / determinant: a cross product and a dot round the determinant five deep, relative to condition.
    const double condition = glm::dot(a[0], crossMagnitude(a[1], a[2])) / determinant;
    const double determinantError = gamma(5) * condition;
    if (!(determinantError < 1.0)) {
        return std::nullopt;
    }
    const double relative = determinantError / (1.0 - determinantError);
    const glm::dmat3 magnitude = adjugate / determinant;
    // Each entry: two roundings in the cross product and one in the quotient, over the determinant's own error.
    const glm::dmat3 inverseError = magnitude * (relative + (gamma(3) * (1.0 + relative)));
    // The point's three fused steps and the inverse translation's three, both against |inverse| (|p| + |T|), then back to world by |M|.
    return glm::mat3(a * ((static_cast<double>(gamma(6)) * (magnitude + inverseError)) + inverseError));
}

}  // namespace

Placement::Placement(const glm::mat4& matrix)
    : matrix(matrix), normalMatrix(glm::inverseTranspose(glm::mat3(matrix))),
      handedness(glm::determinant(glm::mat3(matrix)) < 0.0F ? -1.0F : 1.0F) {}

ShadingVertex Placement::operator()(const ShadingVertex& vertex) const {
    return ShadingVertex{
        glm::vec3(matrix * glm::vec4(vertex.position, 1.0F)),
        glm::normalize(normalMatrix * vertex.normal),
        vertex.uv,
        // sign det[M^-T N, MT, MB] = sign(det M): cross(N',T') tracks M*B only once w takes the determinant's sign.
        glm::vec4(glm::normalize(glm::mat3(matrix) * glm::vec3(vertex.tangent)), vertex.tangent.w * handedness),
        vertex.colour,
    };
}

SharedMesh::SharedMesh(std::vector<ShadingVertex> meshVertices, std::vector<glm::uvec3> meshTriangles)
    : vertices(std::move(meshVertices)), triangles(std::move(meshTriangles)),
      bounds{glm::vec3(std::numeric_limits<float>::infinity()), glm::vec3(-std::numeric_limits<float>::infinity())} {
    for (const ShadingVertex& vertex : vertices) {
        bounds.min = glm::min(bounds.min, vertex.position);
        bounds.max = glm::max(bounds.max, vertex.position);
    }
}

std::optional<MeshCopy> makeCopy(int mesh, int instanceIndex, const glm::mat4& matrix) {
    const std::optional<glm::mat3> originError = originErrorOf(glm::mat3(matrix));
    return originError ? std::optional(MeshCopy{mesh, instanceIndex, Placement(matrix), *originError}) : std::nullopt;
}

ShadingTriangle placedTriangle(const SharedMesh& mesh, std::size_t triangle, const Placement& placement, int instanceIndex) {
    glm::uvec3 corners = mesh.triangles[triangle];
    if (placement.mirrors()) {
        std::swap(corners.y, corners.z);
    }
    return {placement(mesh.vertices[corners.x]), placement(mesh.vertices[corners.y]), placement(mesh.vertices[corners.z]), instanceIndex};
}

SurfaceTriangle SceneTriangles::at(TriangleRef ref) const {
    const auto triangle = static_cast<std::size_t>(ref.index);
    if (ref.copy < 0) {
        return SurfaceTriangle{world[triangle]};
    }
    const MeshCopy& copy = copies[static_cast<std::size_t>(ref.copy)];
    const SharedMesh& mesh = *meshes[static_cast<std::size_t>(copy.mesh)];
    // EmbreeAccel swaps a mirrored copy's u and v to match the re-wound corners.
    SurfaceTriangle placed{placedTriangle(mesh, triangle, copy.placement, copy.instanceIndex)};
    const glm::uvec3& corners = mesh.triangles[triangle];
    const auto largest = [](const glm::vec3& a, const glm::vec3& b, const glm::vec3& c) {
        return glm::max(glm::abs(a), glm::max(glm::abs(b), glm::abs(c)));
    };
    const glm::vec3 translation = glm::abs(glm::vec3(copy.placement.matrix[3]));
    // A corner is three products and the translation summed pairwise, three roundings deep.
    placed.placementError = (copy.originError * (largest(placed.v0.position, placed.v1.position, placed.v2.position) + translation)) +
                            (gamma(3) * placedMagnitude(absolute(glm::mat3(copy.placement.matrix)), translation,
                                                        largest(mesh.vertices[corners.x].position, mesh.vertices[corners.y].position,
                                                                mesh.vertices[corners.z].position)));
    return placed;
}

int SceneTriangles::instanceOf(TriangleRef ref) const {
    return ref.copy < 0 ? world[static_cast<std::size_t>(ref.index)].instanceIndex : copies[static_cast<std::size_t>(ref.copy)].instanceIndex;
}

long long SceneTriangles::placedCount() const {
    auto count = static_cast<long long>(world.size());
    for (const MeshCopy& copy : copies) {
        count += static_cast<long long>(meshes[static_cast<std::size_t>(copy.mesh)]->triangles.size());
    }
    return count;
}

bool isEmpty(const AabbBounds& box) {
    return box.min.x > box.max.x || box.min.y > box.max.y || box.min.z > box.max.z;
}

std::vector<AabbBounds> computeInstanceBounds(const SceneTriangles& triangles, int instanceCount,
                                               const std::vector<AnalyticShape>& shapes) {
    constexpr float kInf = std::numeric_limits<float>::infinity();
    std::vector<AabbBounds> bounds(static_cast<std::size_t>(instanceCount),
                                    AabbBounds{glm::vec3(kInf), glm::vec3(-kInf)});
    for (const ShadingTriangle& tri : triangles.world) {
        AabbBounds& box = bounds[static_cast<std::size_t>(tri.instanceIndex)];
        const auto expand = [&box](const glm::vec3& position) {
            box.min = glm::min(box.min, position);
            box.max = glm::max(box.max, position);
        };
        expand(tri.v0.position);
        expand(tri.v1.position);
        expand(tri.v2.position);
    }
    for (const MeshCopy& copy : triangles.copies) {
        const AabbBounds& local = triangles.meshes[static_cast<std::size_t>(copy.mesh)]->bounds;
        if (isEmpty(local)) {
            continue;
        }
        const glm::mat3 linear(copy.placement.matrix);
        const glm::vec3 translation(copy.placement.matrix[3]);
        AabbBounds box{translation, translation};
        for (int axis = 0; axis < 3; ++axis) {
            const glm::vec3 a = linear[axis] * local.min[axis];
            const glm::vec3 b = linear[axis] * local.max[axis];
            box.min += glm::min(a, b);
            box.max += glm::max(a, b);
        }
        // The box's running sums are four roundings deep and the corners it must hold three.
        const glm::vec3 slack =
            (gamma(4) + gamma(3)) * placedMagnitude(absolute(linear), glm::abs(translation), glm::max(glm::abs(local.min), glm::abs(local.max)));
        bounds[static_cast<std::size_t>(copy.instanceIndex)] = {box.min - slack, box.max + slack};
    }
    for (const AnalyticShape& shape : shapes) {
        AabbBounds& box = bounds[static_cast<std::size_t>(shape.instanceIndex)];
        // A disc of normal n spans r sqrt(1 - n_i^2) along each axis i, the exact extent of a circle; a sphere spans r.
        const glm::vec3 extent = shape.kind == AnalyticShape::Kind::Disc
                                     ? shape.radius * glm::sqrt(glm::max(glm::vec3(0.0F), 1.0F - (shape.frame[2] * shape.frame[2])))
                                     : glm::vec3(shape.radius);
        box.min = glm::min(box.min, shape.centre - extent);
        box.max = glm::max(box.max, shape.centre + extent);
    }
    return bounds;
}

ShadingVertex shadingAt(const AnalyticShape& shape, const glm::vec3& point) {
    const glm::vec3 offset = point - shape.centre;
    if (shape.kind == AnalyticShape::Kind::Disc) {
        const glm::vec2 uv = 0.5F + (0.5F * glm::vec2(glm::dot(offset, shape.frame[0]), glm::dot(offset, shape.frame[1])) / shape.radius);
        return ShadingVertex{point, shape.frame[2], uv, glm::vec4(shape.frame[0], 1.0F)};
    }
    const glm::vec3 normal = glm::normalize(offset);
    const glm::vec3 local = glm::transpose(shape.frame) * normal;
    // The tangent runs along increasing longitude, atan2(x, z): (z, 0, -x) in the frame, cross(n, t) toward its +y pole.
    const glm::vec3 tangent = shape.frame * glm::normalize(glm::vec3(local.z, 0.0F, -local.x));
    return ShadingVertex{point, normal, latLongUv(local), glm::vec4(tangent, 1.0F)};
}

ShadingVertex interpolateShading(const ShadingTriangle& tri, float u, float v) {
    const float w = 1.0F - u - v;
    ShadingVertex result{};
    result.position = (w * tri.v0.position) + (u * tri.v1.position) + (v * tri.v2.position);
    result.normal = glm::normalize((w * tri.v0.normal) + (u * tri.v1.normal) + (v * tri.v2.normal));
    result.uv = (w * tri.v0.uv) + (u * tri.v1.uv) + (v * tri.v2.uv);
    const glm::vec3 tangentXyz =
        glm::normalize((w * glm::vec3(tri.v0.tangent)) + (u * glm::vec3(tri.v1.tangent)) +
                        (v * glm::vec3(tri.v2.tangent)));
    result.tangent = glm::vec4(tangentXyz, tri.v0.tangent.w);  // handedness: +-1 constant, glTF requires it consistent per-triangle
    result.colour = (w * tri.v0.colour) + (u * tri.v1.colour) + (v * tri.v2.colour);
    return result;
}

namespace {

// pbrt's NextFloatUp (PBR 4e 6.8.2): positive floats order as their bit patterns, so one ulp is one integer step; -0 steps as +0.
float nextFloatUp(float v) {
    const auto bits = std::bit_cast<std::uint32_t>(v == 0.0F ? 0.0F : v);
    return std::bit_cast<float>(v >= 0.0F ? bits + 1U : bits - 1U);
}

// One float further along each component's sign in dir, so the rounded sum before it can never sit nearer the plane than the exact one.
glm::vec3 roundAway(glm::vec3 p, const glm::vec3& dir) {
    for (int i = 0; i < 3; ++i) {
        if (dir[i] > 0.0F) {
            p[i] = nextFloatUp(p[i]);
        } else if (dir[i] < 0.0F) {
            p[i] = -nextFloatUp(-p[i]);
        }
    }
    return p;
}

// Hanika 2021's lift projected on side: each vertex's tangent plane over a hit below it, by n_i . side; each term at most |p - p_i| / 2.
float terminatorHeight(const ShadingTriangle& tri, float w, float u, float v, const glm::vec3& flatPosition, float sign,
                       const glm::vec3& side) {
    const auto height = [&](const ShadingVertex& vertex) {
        const glm::vec3 normal = sign * vertex.normal;
        return std::max(-glm::dot(flatPosition - vertex.position, normal), 0.0F) * glm::dot(normal, side);
    };
    // A folded n_i (n_i . side < 0) weighs negative: the clamp keeps the lift off the rounding bound, so it only adds clearance.
    return std::max((w * height(tri.v0)) + (u * height(tri.v1)) + (v * height(tri.v2)), 0.0F);
}

}  // namespace

glm::vec3 spawnOrigin(const SurfaceTriangle& tri, float u, float v, const glm::vec3& geoNormal, bool normalSide) {
    const float w = 1.0F - u - v;
    const glm::vec3 flatPosition = (w * tri.v0.position) + (u * tri.v1.position) + (v * tri.v2.position);
    // A 3-term dot product's gamma_3 (Higham 3.1), plus w's two roundings |1-u| u + |w| u carried by p0 since w + u + v drifts off 1.
    const glm::vec3 error = (gamma(3) * (glm::abs(w * tri.v0.position) + glm::abs(u * tri.v1.position) + glm::abs(v * tri.v2.position))) +
                            (gamma(1) * (std::abs(1.0F - u) + std::abs(w)) * glm::abs(tri.v0.position)) + tri.placementError;
    const float sign = normalSide ? 1.0F : -1.0F;
    const glm::vec3 side = sign * geoNormal;
    // Bound and lift are both >= 0 along side, so the lift only adds clearance and the round-away seats the sum past the bound.
    const float offset = glm::dot(glm::abs(geoNormal), error) + terminatorHeight(tri, w, u, v, flatPosition, sign, side);
    return roundAway(flatPosition + (offset * side), side);
}

}  // namespace pathtracer::scene
