#pragma once

#include <cstddef>
#include <optional>
#include <vector>

#include <glm/glm.hpp>

#include "pathtracer/scene/bsdf.h"
#include "pathtracer/scene/light_tree.h"
#include "pathtracer/scene/spectrum.h"

namespace pathtracer::scene {

// A path's transport bucket: set at bounce 0's lobe, then a transmission sample makes it Refraction unless it is Subsurface.
enum class PathBucket { Diffuse, SpecularReflection, Refraction, Volume, Subsurface };

// A scattering vertex: where the path turned, and the density its continuation was drawn with; a delta draw has none to weigh.
struct PathVertex {
    LightReceiver receiver;  // its position, and what NEE's pick there read: a light hit's density repeats the pick
    float pdf;      // the MIS density a light hit from here weighs against: RIS's representative one (Herholz et al. 2025 eq. 9)
    float drawPdf;  // the density the continuation's estimate divided by: RIS's effective one, else pdf; the guide trains on it
    bool delta;
    // A guided draw's walk orders in PathGraph::orders and their mixture: its light hit weighs each order, as NEE's does.
    std::size_t guidedBegin = 0;
    std::size_t guidedEnd = 0;
    ContinuationMix mix;
    bool crosses = false;  // the guided direction crosses the surface, so its transmission lobes carry it
    // Guide training, as Open PGL's path segment: both rays, the throughput leaving along wi (zero where none was traced), the normal.
    glm::vec3 wi{0.0F};
    glm::vec3 wo{0.0F};
    glm::vec3 normal{0.0F};
    SampledSpectrum throughput{0.0F};
    bool inVolume = false;
    float roughness = 1.0F;  // the drawn lobe's, 1 for diffuse, 1 - |g| for a phase function: rougher than 0.3 ends a parallax chain
    float eta = 1.0F;        // a refraction's index ratio, wi's side over wo's: the source's apparent distance across it
};

// The techniques that reach a light from a vertex (Fascione et al. 2018 sec. 3.3): each appends one node and weighs nothing itself.
enum class LightTechnique {
    BsdfHit,     // the continuation met a light, a glowing surface or the sky: weighed against its density from its parent
    SurfaceNee,  // a light sample at a surface, its walk orders each weighed against their exit densities
    VolumeNee,   // a light sample at a volume scattering, weighed against the phase function
    Manifold,    // light through a chain of casters (Hanika et al. 2015), weighed against the continuation's draw of the same chain
};

// Where a node's scene RGB goes besides Beauty: its path's bucket as of the node, or bounce 0's lobe, direct or through a chain.
enum class Route { Bucket, DirectVolume, DirectRefraction, DirectLobes, IndirectLobes };

// A light reached by one technique, with every quantity its MIS weight and contribution need, cached unweighted at construction.
struct LightNode {
    LightTechnique technique;
    int parent;  // the vertex it leaves: for BsdfHit the last whose continuation was drawn
    // Unweighted: throughput * Le, NEE's times visibility (a surface's over lightPdf), Manifold's the chain's light over its firing odds.
    SampledSpectrum radiance;
    float lightPdf;  // the light's solid-angle density toward it: NEE's draw, or a BsdfHit's light as NEE would have drawn it
    float phase;     // VolumeNee: the phase function toward the light, its value and the competing density
    bool farSide;    // SurfaceNee: the light is across the surface, so only transmission carries it
    std::size_t ordersBegin;  // SurfaceNee: its WalkOrders in PathGraph::orders; Manifold at a surface: its one unweighted evaluation
    std::size_t ordersEnd;
    Route route;
    std::optional<PathBucket> bucket;  // Route::Bucket: the path's bucket when the node was added; unset is unbucketed
    bool direct;                       // Route::Bucket: direct or indirect within it
    ContinuationMix mix;               // SurfaceNee and VolumeNee: the continuation they weigh against, guided or the BSDF's alone
    bool covered = false;              // BsdfHit: a caster chain manifold NEE also draws, its density in lightPdf
    float bsdfPdf = 0.0F;              // Manifold and a covered BsdfHit: the continuation's density of the chain times its delta odds
};

// One path's acyclic graph, reused across a chunk's paths so none allocates once warm: vertices, the lights they reach, NEE's orders.
struct PathGraph {
    std::vector<PathVertex> vertices;
    std::vector<LightNode> lights;
    std::vector<WalkOrder> orders;
    // Where the last traced ray met a light or emitter, for the guide's source distance; unset at a miss, the source at infinity.
    std::optional<glm::vec3> end;
    // Guide training per path segment, a vertex's or the end's: the weighted light hit arriving there, and NEE fired from there.
    std::vector<SampledSpectrum> direct;
    std::vector<SampledSpectrum> scattered;

    void clear() {
        vertices.clear();
        lights.clear();
        orders.clear();
        end.reset();
    }
};

}  // namespace pathtracer::scene
