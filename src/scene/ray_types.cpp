#include "pathtracer/scene/ray_types.h"

#include <cmath>

namespace pathtracer::scene {

namespace {

// Moller-Trumbore ray-triangle intersection, no backface culling so det may be negative. A ray in the triangle plane reports no hit.
bool intersectTriangle(const Ray& ray, const Triangle& tri, float& outT, float& outU,
                        float& outV) {
    constexpr float kEpsilon = 1e-8F;
    const glm::vec3 edge1 = tri.v1 - tri.v0;
    const glm::vec3 edge2 = tri.v2 - tri.v0;
    const glm::vec3 pvec = glm::cross(ray.dir, edge2);
    const float det = glm::dot(edge1, pvec);
    if (std::fabs(det) < kEpsilon) {
        return false;
    }
    const float invDet = 1.0F / det;
    const glm::vec3 tvec = ray.origin - tri.v0;
    const float u = glm::dot(tvec, pvec) * invDet;
    if (u < 0.0F || u > 1.0F) {
        return false;
    }
    const glm::vec3 qvec = glm::cross(tvec, edge1);
    const float v = glm::dot(ray.dir, qvec) * invDet;
    if (v < 0.0F || u + v > 1.0F) {
        return false;
    }
    const float t = glm::dot(edge2, qvec) * invDet;
    if (t < ray.tMin || t > ray.tMax) {
        return false;
    }
    outT = t;
    outU = u;
    outV = v;
    return true;
}

}  // namespace

std::optional<Hit> bruteForceIntersect(const std::vector<Triangle>& triangles, const Ray& ray) {
    Ray localRay = ray;
    std::optional<Hit> best;
    for (int i = 0; i < static_cast<int>(triangles.size()); ++i) {
        float t = 0.0F;
        float u = 0.0F;
        float v = 0.0F;
        if (intersectTriangle(localRay, triangles[static_cast<std::size_t>(i)], t, u, v)) {
            localRay.tMax = t;
            const Triangle& tri = triangles[static_cast<std::size_t>(i)];
            best = Hit{.t = t, .triangleIndex = i, .u = u, .v = v,
                       .front = glm::dot(ray.dir, glm::cross(tri.v1 - tri.v0, tri.v2 - tri.v0)) < 0.0F};
        }
    }
    return best;
}

}  // namespace pathtracer::scene
