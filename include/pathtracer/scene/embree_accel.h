#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "pathtracer/scene/ray_types.h"
#include "pathtracer/scene/shading_scene.h"

using RTCDeviceTy = struct RTCDeviceTy;
using RTCSceneTy = struct RTCSceneTy;

namespace pathtracer::scene {

// Ray-scene intersection over Embree's SIMD BVH, built once at load: a world-space triangle soup, native spheres and discs, mesh copies.
class EmbreeAccel {
public:
    ~EmbreeAccel();

    EmbreeAccel(const EmbreeAccel&) = delete;
    EmbreeAccel& operator=(const EmbreeAccel&) = delete;
    EmbreeAccel(EmbreeAccel&& other) noexcept;
    EmbreeAccel& operator=(EmbreeAccel&& other) noexcept;

    // One BVH per mesh however many copies place it; nullopt, logged to stderr, if the Embree device or a scene fails to initialize.
    static std::optional<EmbreeAccel> build(std::vector<Triangle> triangles, std::vector<AnalyticShape> shapes = {},
                                            std::vector<std::shared_ptr<const SharedMesh>> meshes = {}, std::span<const MeshCopy> copies = {});

    [[nodiscard]] std::optional<Hit> intersect(const Ray& ray) const;

    // Any-hit query for shadow rays: true if anything blocks [tMin, tMax], without finding the closest -- all NEE needs, and cheaper.
    [[nodiscard]] bool occluded(const Ray& ray) const;

    // Indexed by Hit::shape.
    [[nodiscard]] const std::vector<AnalyticShape>& shapes() const { return shapes_; }

private:
    // What a hit inside one instance geometry reports: the copy, whether its mirror swaps the barycentrics, and its normals' transform.
    struct CopyHit {
        int copy = -1;
        bool mirrors = false;
        glm::mat3 normalMatrix{1.0F};
    };

    EmbreeAccel(RTCDeviceTy* device, RTCSceneTy* scene, std::vector<Triangle> triangles, std::vector<AnalyticShape> shapes,
                unsigned int triangleGeometry, std::vector<std::vector<int>> shapeOfPrimitive,
                std::vector<std::shared_ptr<const SharedMesh>> meshes, std::vector<CopyHit> copyOfGeometry);
    void release();

    RTCDeviceTy* device_ = nullptr;
    RTCSceneTy* scene_ = nullptr;
    std::vector<Triangle> triangles_;  // kept alive: the vertex buffer shares this memory with Embree
    std::vector<AnalyticShape> shapes_;
    unsigned int triangleGeometry_;  // the triangles' geomID, RTC_INVALID_GEOMETRY_ID when there are none
    std::vector<std::vector<int>> shapeOfPrimitive_;  // [geomID][primID] -> index into shapes_ for the point geometries
    std::vector<std::shared_ptr<const SharedMesh>> meshes_;  // kept alive: Embree reads their buffers
    std::vector<CopyHit> copyOfGeometry_;  // by instance geomID
};

// Bytes Embree has allocated for BVH and geometry, through its own device memory monitor rather than an estimate from triangle count.
[[nodiscard]] std::size_t embreeAllocatedBytes();

}  // namespace pathtracer::scene
