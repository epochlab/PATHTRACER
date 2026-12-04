#pragma once

#include <cstdint>
#include <vector>

#include "pathtracer/gfx/hdr_image.h"
#include "pathtracer/scene/camera.h"
#include "pathtracer/scene/embree_accel.h"
#include "pathtracer/scene/gltf_loader.h"
#include "pathtracer/scene/path_tracer.h"
#include "pathtracer/scene/shading_scene.h"
#include "pathtracer/scene/thread_pool.h"

namespace pathtracer::scene {

// Primary-hit-only AOVs from one unjittered pixel-centre camera ray each: no lighting, BSDF sampling or recursion, just the first surface.
struct GBuffer {
    pathtracer::gfx::HdrImage iorAov;
    // Distance along the primary ray to the first hit, the one depth every projection defines, a fisheye's past 90 degrees included.
    pathtracer::gfx::HdrImage depth;
    pathtracer::gfx::HdrImage worldPos;
    pathtracer::gfx::HdrImage uv;
    // x_now - x_previous in column pitches of the point at the pixel centre, the short way round a lat-long; 0 where a view has no image.
    pathtracer::gfx::HdrImage motionVector;
    // Nested HEALPix cell of the pixel-centre ray at the lens's healpixOrder; -1 with no ray or when renderGBuffer's healpixCell is false.
    pathtracer::gfx::HdrImage healpixCell;
    pathtracer::gfx::HdrImage normal;
    pathtracer::gfx::HdrImage geomNormal;
    pathtracer::gfx::HdrImage albedo;
    pathtracer::gfx::HdrImage metallic;
    pathtracer::gfx::HdrImage roughness;
    pathtracer::gfx::HdrImage tangent;
    pathtracer::gfx::HdrImage objectId;
    // Colour-coded, not a 0/1 mask: white near a mesh triangle edge, the instance's falseColorForId hue near the instance boundary.
    pathtracer::gfx::HdrImage wireframe;
    // The largest `depth` texel of the last call, reduced in the pass so a display range needs no rescan; 0 where nothing was hit.
    float depthMax = 0.0F;
    // Bumped by every renderGBuffer call: the buffer is reused in place, so a consumer caching by pointer needs this to see a change.
    std::uint64_t generation = 0;
    bool wrapsHorizontally = false;  // the lens it was cast through joins its left and right edges, so neighbour reads wrap in x
    pathtracer::gfx::PixelLattice pixelLattice = pathtracer::gfx::PixelLattice::Square;  // where its texels sit on the film
};

// Row-parallel over disjoint rows, through the path tracer's own accel and bounce-0 sampling; previousCamera sets motionVector's origin.
void renderGBuffer(const Camera& camera, const Camera& previousCamera, const EmbreeAccel& accel,
                   const std::vector<ShadingTriangle>& shadingTriangles, const std::vector<MeshInstance>& instances,
                   const std::vector<AabbBounds>& instanceBounds, int width, int height, bool healpixCell, ThreadPool& threadPool,
                   GBuffer& out);

}  // namespace pathtracer::scene
