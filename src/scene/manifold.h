#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include <glm/glm.hpp>

#include "pathtracer/debug/profiler.h"
#include "pathtracer/debug/render_stats.h"
#include "pathtracer/scene/light.h"
#include "pathtracer/scene/sampler.h"
#include "pathtracer/scene/shading_scene.h"
#include "pathtracer/scene/spectrum.h"
#include "transport.h"

namespace pathtracer::scene {

// The scene's marked casters, their bend inputs, and an area CDF over their triangles where a walk seeds; with none, no vertex walks.
struct CasterSet {
    std::vector<std::uint8_t> isCaster;  // per instance
    std::vector<BulkIndex> index;        // per instance, read only at casters: the bulk index a chain refracts by
    std::vector<float> specularWeight;   // per instance: OpenPBR's modulation of that index
    std::vector<float> metalness;        // per instance: the share of the mirror no refraction accompanies
    std::vector<TriangleRef> triangles;  // every caster triangle, a copy's among them
    std::vector<float> areaCdf;          // triangles.size() + 1 knots from 0 to 1
    std::vector<AabbBounds> bounds;      // each caster instance's box: a segment missing them all meets no caster
    bool dispersive = false;             // a caster disperses, so a chain bends at one wavelength lane

    [[nodiscard]] bool empty() const { return triangles.empty(); }
};

// The instances SceneConfig::casters marked, already checked all-delta and smooth with untextured bend inputs by markCasters.
[[nodiscard]] CasterSet buildCasterSet(const SceneTriangles& triangles, const std::vector<MeshInstance>& instances);

// Where the walk starts: its point, and on a surface the triangle, barycentrics and geometric normal its rays spawn off.
struct ManifoldStart {
    glm::vec3 position;
    std::optional<SurfaceTriangle> triangle;  // nullopt in a volume; owned, as a chain reads its start bounces later
    float u;
    float v;
    glm::vec3 geoNormal;
    bool woAbove;                         // wo on geoNormal's side: a first segment across it crosses the start's own boundary
    std::optional<MediumEntry> crossing;  // a bulk start's interior, entered or left by a first segment across it
};

// Light reaching the start along direction through a specular chain: all but the start's own BSDF, the path's throughput and MIS.
struct ManifoldLight {
    glm::vec3 direction;       // unit, from the start toward the chain's first vertex
    SampledSpectrum radiance;  // chain deltas, transmittance, Le and the generalised geometric term over the light's density and p
    float density;             // the light's density over dw/dA times the seed's type odds: the walk's at the start, as MIS reads it
    float odds;                // the odds BSDF sampling draws the chain's delta sides, its density at the start times these
    bool refracts;             // a vertex refracts: the path tracer's Refraction bucket
};

// A walk's per-chunk buffers, reused across paths so no walk allocates once warm.
struct ManifoldScratch {
    std::vector<MediumEntry> media;
    struct Vertex {
        TriangleRef triangle;
        float u;
        float v;
        bool refract;
    };
    std::vector<Vertex> trial;
    std::vector<Vertex> step;
    std::vector<Vertex> solution;
    std::vector<MediumEntry> anchorMedia;  // the path's medium stack where its current chain began
    std::vector<Vertex> chain;             // the caster deltas a drawn continuation has met since
};

struct ManifoldContext {
    const PassThroughScene& scene;
    const CasterSet& casters;
    const LightSet& lights;
    const SampledWavelengths& lambda;
    pathtracer::debug::ProfileTag* tag;  // the worker's profiler tag, null unless the monitor samples
};

// The partition manifold NEE owns: pairs whose straight segment from the start first meets a caster, Hanika et al. 2015's seed test.
[[nodiscard]] bool throughCaster(const ManifoldContext& context, const ManifoldStart& start, const LightPoint& light,
                                 pathtracer::debug::RayCounts& rays);

// Manifold NEE (Hanika et al. 2015) over throughCaster's pairs, each solution by SMS's trial count (Zeltner et al. 2020); media at start.
[[nodiscard]] std::optional<ManifoldLight> sampleManifoldLight(const ManifoldContext& context, const ManifoldStart& start,
                                                               const std::vector<MediumEntry>& media, int maxVertices,
                                                               const SampledSpectrum& throughput, std::optional<int> heroLane,
                                                               Sampler& sampler, ManifoldScratch& scratch,
                                                               pathtracer::debug::RayCounts& rays);

// The walk's MIS density for a chain BSDF sampling drew from start along d0: light density over dw/dA times type odds, 0 if lost.
[[nodiscard]] float manifoldDensity(const ManifoldContext& context, const ManifoldStart& start, const std::vector<MediumEntry>& media,
                                    const std::vector<ManifoldScratch::Vertex>& chain, const glm::vec3& d0, const LightPoint& reached,
                                    std::optional<int> lane, ManifoldScratch& scratch, pathtracer::debug::RayCounts& rays);

}  // namespace pathtracer::scene
