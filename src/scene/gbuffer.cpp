#include "pathtracer/scene/gbuffer.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <vector>

#include "pathtracer/debug/aov_routing.h"
#include "pathtracer/scene/bsdf.h"
#include "pathtracer/scene/false_color.h"
#include "pathtracer/scene/gbuffer_shading.h"
#include "pathtracer/scene/sampler.h"
#include "transport.h"

namespace pathtracer::scene {

namespace {

// The cube's 12 edges as corner-index pairs: the 4 of the min-z face, the 4 of the max-z face, then the 4 pillars.
constexpr std::array<std::array<int, 2>, 12> kBoxEdges{
    {{0, 1}, {1, 2}, {2, 3}, {3, 0}, {4, 5}, {5, 6}, {6, 7}, {7, 4}, {0, 4}, {1, 5}, {2, 6}, {3, 7}}};
constexpr std::size_t kBoxCornerCount = 8;

// Fixed on-screen line thickness in pixel sides, constant regardless of triangle/box size or distance.
constexpr float kLineThicknessPx = 1.0F;

constexpr glm::vec3 kWireframeColor(1.0F, 1.0F, 1.0F);

// One lens's forward model, chosen once per call: a pinhole stays an inline matrix product, any other lens goes through Camera::project.
struct Projector {
    const Camera& camera;
    Camera::ViewBasis basis;
    std::optional<Camera::PinholeMatrix> pinhole;

    [[nodiscard]] std::optional<glm::vec2> operator()(const glm::vec4& point) const {
        return pinhole ? Camera::project(*pinhole, point) : camera.project(basis, point);
    }
};

// Both views on the current aspect: a resize or render-scale change re-frames the image, it moves nothing.
Projector projectorFor(const Camera& camera, float aspect) {
    const Camera::ViewBasis basis = camera.viewBasis(aspect);
    const bool isPinhole = basis.lens.projection == LensProjection::Rectilinear;
    return Projector{camera, basis, isPinhole ? std::optional(camera.pinholeMatrix(basis)) : std::nullopt};
}

// The directions the eye sees a box in, bounded by its sphere's cone: a pixel outside is rejected before any edge.
struct ViewCone {
    glm::vec3 centreDir;
    float cosHalfAngle;
    float sinHalfAngle;
    bool containsEye;
};

// An instance box relative to the eye.
struct ViewBox {
    std::array<glm::vec3, kBoxCornerCount> corners;
    // Unit normals of the edges' eye planes as x, y, z rows, zero for an edge on a line through the eye: the reject vectorises over them.
    std::array<std::array<float, kBoxEdges.size()>, 3> edgeNormals;
    glm::vec3 color;
};

// A tree over the boxes, parents before children: a node whose cone rejects a pixel is skipped with all it holds.
struct BoxNode {
    ViewCone cone;  // of the box around every box below
    int end;        // the first node past this one's subtree
    int box;        // index into GBufferView::boxes at a leaf, else -1
};

// An eye inside the bounding sphere sees the box in every direction, so its cone never rejects.
ViewCone viewCone(const AabbBounds& box, const glm::vec3& eye) {
    const glm::vec3 centre = (0.5F * (box.min + box.max)) - eye;
    const float radius = 0.5F * glm::length(box.max - box.min);
    const float distance = glm::length(centre);
    const bool containsEye = distance <= radius;
    const float sinHalfAngle = containsEye ? 1.0F : radius / distance;
    return {containsEye ? glm::vec3(0.0F) : centre / distance, std::sqrt(1.0F - (sinHalfAngle * sinHalfAngle)), sinHalfAngle, containsEye};
}

// Corner order matches kBoxEdges.
ViewBox viewBox(const AabbBounds& box, const glm::vec3& eye, const glm::vec3& color) {
    ViewBox view{};
    view.corners = {glm::vec3(box.min.x, box.min.y, box.min.z) - eye, glm::vec3(box.max.x, box.min.y, box.min.z) - eye,
                    glm::vec3(box.max.x, box.max.y, box.min.z) - eye, glm::vec3(box.min.x, box.max.y, box.min.z) - eye,
                    glm::vec3(box.min.x, box.min.y, box.max.z) - eye, glm::vec3(box.max.x, box.min.y, box.max.z) - eye,
                    glm::vec3(box.max.x, box.max.y, box.max.z) - eye, glm::vec3(box.min.x, box.max.y, box.max.z) - eye};
    for (std::size_t e = 0; e < kBoxEdges.size(); ++e) {
        const glm::vec3 normal = glm::cross(view.corners[static_cast<std::size_t>(kBoxEdges[e][0])],
                                            view.corners[static_cast<std::size_t>(kBoxEdges[e][1])]);
        const float length = glm::length(normal);
        const glm::vec3 unit = length > 0.0F ? normal / length : glm::vec3(0.0F);
        for (int axis = 0; axis < 3; ++axis) {
            view.edgeNormals[static_cast<std::size_t>(axis)][e] = unit[axis];
        }
    }
    view.color = color;
    return view;
}

// NOLINTNEXTLINE(misc-no-recursion): appends the tree over `boxes`, indices into `bounds`, halved at the median centre on the widest axis.
void appendBoxTree(const std::vector<AabbBounds>& bounds, std::span<int> boxes, const glm::vec3& eye, std::vector<BoxNode>& nodes) {
    AabbBounds around = bounds[static_cast<std::size_t>(boxes.front())];
    for (const int box : boxes) {
        around.min = glm::min(around.min, bounds[static_cast<std::size_t>(box)].min);
        around.max = glm::max(around.max, bounds[static_cast<std::size_t>(box)].max);
    }
    const std::size_t node = nodes.size();
    nodes.push_back({viewCone(around, eye), 0, boxes.size() == 1 ? boxes.front() : -1});
    if (boxes.size() > 1) {
        const glm::vec3 extent = around.max - around.min;
        const int axis = extent.x >= extent.y && extent.x >= extent.z ? 0 : extent.y >= extent.z ? 1 : 2;
        const std::size_t half = boxes.size() / 2;
        std::ranges::nth_element(boxes, boxes.begin() + static_cast<std::ptrdiff_t>(half), {}, [&](int box) {
            return bounds[static_cast<std::size_t>(box)].min[axis] + bounds[static_cast<std::size_t>(box)].max[axis];
        });
        appendBoxTree(bounds, boxes.first(half), eye, nodes);
        appendBoxTree(bounds, boxes.subspan(half), eye, nodes);
    }
    nodes[node].end = static_cast<int>(nodes.size());
}

// Everything a row needs that is constant across the call, built once rather than per pixel.
struct GBufferView {
    pathtracer::gfx::PixelLattice lattice;
    Projector current;  // its basis is the primary rays' too
    Projector previous;
    glm::vec2 pixelsPerNdc;  // half the film extent, (W/2, -H rowPitch/2): NDC +Y up to column pitches with row 0 at the top
    glm::mat2 ndcPerPixel;  // d(ndc) per pixel side, the equal-area square: the unit of dirPerPixel, so of footprints and line widths
    std::vector<ViewBox> boxes;
    std::vector<BoxNode> boxTree;
    bool wrapsHorizontally;  // both views wrap, so a motion's x lives on a circle rather than a line
};

// A pixel-centre ray in the local linear image model d(p + dp) = d + J dp (Igehy 1999), J's columns d(dir) per pixel side in x, y.
struct PixelRay {
    Ray ray;
    glm::mat2x3 dirPerPixel;
};

// J's pseudo-inverse (J^T J)^-1 J^T: a tangent-plane offset at d back to pixels, built only for a pixel an edge survives at.
glm::mat3x2 pixelPerDir(const PixelRay& pixel) {
    const glm::mat3x2 transposed = glm::transpose(pixel.dirPerPixel);
    return glm::inverse(transposed * pixel.dirPerPixel) * transposed;
}

std::optional<PixelRay> pixelRay(const GBufferView& view, int x, int y) {
    const glm::vec2 centre = pathtracer::gfx::pixelCentre(view.lattice, x, y);
    const float ndcX = (centre.x / view.pixelsPerNdc.x) - 1.0F;
    const float ndcY = 1.0F + (centre.y / view.pixelsPerNdc.y);
    const std::optional<Camera::RayDifferential> differential = view.current.camera.primaryRayDifferential(view.current.basis, ndcX, ndcY);
    if (!differential) {
        return std::nullopt;
    }
    return PixelRay{differential->ray, differential->dirPerNdc * view.ndcPerPixel};
}

// Pixel distance to the image of the eye plane with normal n, |n.d| / |J^T n| (Baerentzen et al. 2006); NaN for n = 0 fails every test.
float planeDistancePx(const glm::vec3& normal, const PixelRay& pixel) {
    return std::abs(glm::dot(normal, pixel.ray.dir)) / glm::length(glm::transpose(pixel.dirPerPixel) * normal);
}

// Inside the hit triangle's image the nearest boundary point lies on one of its three edge planes: a spherical triangle is convex.
bool nearTriangleEdge(const ShadingTriangle& triangle, const PixelRay& pixel) {
    const glm::vec3 a = triangle.v0.position - pixel.ray.origin;
    const glm::vec3 b = triangle.v1.position - pixel.ray.origin;
    const glm::vec3 c = triangle.v2.position - pixel.ray.origin;
    return planeDistancePx(glm::cross(a, b), pixel) < kLineThicknessPx ||
           planeDistancePx(glm::cross(b, c), pixel) < kLineThicknessPx ||
           planeDistancePx(glm::cross(c, a), pixel) < kLineThicknessPx;
}

// The pixel's angular reach, atan(thickness * |J|_F) >= the angle any point within the line thickness subtends, against the cone.
bool coneRejects(const ViewCone& cone, const PixelRay& pixel, float cosReach, float sinReach) {
    return !cone.containsEye &&
           glm::dot(pixel.ray.dir, cone.centreDir) < (cone.cosHalfAngle * cosReach) - (cone.sinHalfAngle * sinReach);
}

// Edges whose eye plane lies within the reach of d, as a bit mask: (n.d)^2 = sin^2 of the angle to the plane, against sin^2(reach).
unsigned edgesWithinReach(const ViewBox& box, const glm::vec3& d, float sinReachSquared) {
    unsigned mask = 0;
    for (std::size_t e = 0; e < kBoxEdges.size(); ++e) {
        const float dot = (box.edgeNormals[0][e] * d.x) + (box.edgeNormals[1][e] * d.y) + (box.edgeNormals[2][e] * d.z);
        mask |= static_cast<unsigned>(dot * dot <= sinReachSquared) << e;
    }
    return mask;
}

// A box edge in the gnomonic plane at d, where a segment images as a segment: its nearest point in pixels and that point's 3D range.
std::optional<float> edgeRange(const glm::vec3& a, const glm::vec3& b, float da, float db, glm::vec2 qa, glm::vec2 qb,
                               const glm::mat3x2& toPixels) {
    if (da <= 0.0F && db <= 0.0F) {
        return std::nullopt;
    }
    // A front endpoint first: the other is either in front too, imaging a segment, or behind, imaging a half-line to infinity.
    const bool swap = da <= 0.0F;
    const glm::vec3& front = swap ? b : a;
    const glm::vec3& back = swap ? a : b;
    const float dFront = swap ? db : da;
    const float dBack = swap ? da : db;
    const glm::vec2 qFront = swap ? qb : qa;
    float s = 0.0F;
    if (dBack > 0.0F) {
        const LineProximity prox = nearLineSegmentPx(glm::vec2(0.0F), qFront, swap ? qa : qb, kLineThicknessPx);
        if (!prox.near) {
            return std::nullopt;
        }
        // The gnomonic map is projective along the edge: image parameter t is edge parameter s = t dF / ((1 - t) dB + t dF).
        s = (prox.t * dFront) / (((1.0F - prox.t) * dBack) + (prox.t * dFront));
    } else {
        // The edge leaves d's hemisphere at s0, X(s0) perpendicular to d: the image's direction at infinity, and lambda maps back to s.
        const float s0 = dFront / (dFront - dBack);
        const glm::vec2 direction = toPixels * (front + (s0 * (back - front)));
        const float lambda = std::max(0.0F, -glm::dot(qFront, direction) / glm::dot(direction, direction));
        if (!(glm::length(qFront + (lambda * direction)) < kLineThicknessPx)) {
            return std::nullopt;
        }
        s = (lambda * dFront * s0) / (1.0F + (lambda * dFront));
    }
    return glm::length(front + (s * (back - front)));
}

// The colour of the last box whose edge lies within the line thickness and before the first surface; geometry occludes edges only.
std::optional<glm::vec3> nearBoxEdge(const GBufferView& view, const PixelRay& pixel, float rangeLimit) {
    const glm::mat2x3& dirPerPixel = pixel.dirPerPixel;
    const float reachTanSquared = kLineThicknessPx * kLineThicknessPx *
                                  (glm::dot(dirPerPixel[0], dirPerPixel[0]) + glm::dot(dirPerPixel[1], dirPerPixel[1]));
    const float cosReach = 1.0F / std::sqrt(1.0F + reachTanSquared);
    const float sinReach = std::sqrt(reachTanSquared) * cosReach;
    const float sinReachSquared = reachTanSquared / (1.0F + reachTanSquared);
    int last = -1;
    std::optional<glm::mat3x2> toPixels;
    const glm::vec3& d = pixel.ray.dir;
    for (std::size_t n = 0; n < view.boxTree.size();) {
        const BoxNode& node = view.boxTree[n];
        if (coneRejects(node.cone, pixel, cosReach, sinReach)) {
            n = static_cast<std::size_t>(node.end);
            continue;
        }
        ++n;
        if (node.box <= last) {
            continue;
        }
        const ViewBox& box = view.boxes[static_cast<std::size_t>(node.box)];
        // Any point within the reach of d lies within it of the edge's eye plane too, so only edges in the mask can be near.
        for (unsigned mask = edgesWithinReach(box, d, sinReachSquared); mask != 0; mask &= mask - 1) {
            const auto e = static_cast<std::size_t>(std::countr_zero(mask));
            if (!toPixels) {
                toPixels = pixelPerDir(pixel);
            }
            const glm::vec3& a = box.corners[static_cast<std::size_t>(kBoxEdges[e][0])];
            const glm::vec3& b = box.corners[static_cast<std::size_t>(kBoxEdges[e][1])];
            const float da = glm::dot(d, a);
            const float db = glm::dot(d, b);
            // Each endpoint's gnomonic image C/(d.C) - d in pixel offsets; meaningful only where d.C > 0.
            const glm::vec2 qa = da > 0.0F ? *toPixels * ((a / da) - d) : glm::vec2(0.0F);
            const glm::vec2 qb = db > 0.0F ? *toPixels * ((b / db) - d) : glm::vec2(0.0F);
            const std::optional<float> range = edgeRange(a, b, da, db, qa, qb, *toPixels);
            if (range && *range >= pixel.ray.tMin && *range <= rangeLimit) {
                last = node.box;
                break;
            }
        }
    }
    return last >= 0 ? std::optional(view.boxes[static_cast<std::size_t>(last)].color) : std::nullopt;
}

// The surface fields every hit writes, a triangle's or a light shape's: depth, position, uv, frame, inputs and identity.
void writeSurface(GBuffer& result, int x, int y, float depth, const ShadingVertex& shading, const glm::vec3& normal,
                  const glm::vec3& tangent, const glm::vec3& geomNormal, const OpenPbrInputs<Constant>& inputs, int instanceIndex) {
    writeTexel(result.depth, x, y, depth);
    writeTexel(result.worldPos, x, y, shading.position);
    writeTexel(result.uv, x, y, glm::fract(shading.uv));
    writeTexel(result.normal, x, y, normal);
    writeTexel(result.geomNormal, x, y, geomNormal);
    writeTexel(result.albedo, x, y, (inputs.baseWeight * inputs.baseColor).vec3());
    writeTexel(result.metallic, x, y, inputs.baseMetalness);
    writeTexel(result.roughness, x, y, inputs.specularRoughness);
    writeTexel(result.tangent, x, y, tangent);
    writeTexel(result.objectId, x, y, falseColorForId(instanceIndex));
    writeTexel(result.iorAov, x, y, modulatedIor(inputs, std::nullopt));
}

// Resolves every surface field for one hit pixel: tracePath's bounce-0 sampling calls, never lighting or BSDF. Returns worldPos.
glm::vec3 shadeHit(GBuffer& result, int x, int y, const Hit& hit, const PixelRay& pixel, const ShadingTriangle& triangle,
                   const Material& material) {
    ShadingVertex shading = interpolateShading(triangle, hit.u, hit.v);
    shading.normal = viewAdaptedNormal(shading.normal, geometricNormalOf(triangle), -pixel.ray.dir);
    const pathtracer::gfx::TextureFootprint footprint = primaryHitFootprint(triangle, pixel.ray, hit.t, pixel.dirPerPixel);
    const ShadingFrame frame = buildShadingFrame(triangle, shading, material.geometryNormal);
    const OpenPbrInputs<Constant> inputs = resolveInputs(material, shading.uv, footprint, shading.colour);
    writeSurface(result, x, y, hit.t, shading, frame[2], frame[0], glm::normalize(shading.normal), inputs, triangle.instanceIndex);
    if (nearTriangleEdge(triangle, pixel)) {
        writeTexel(result.wireframe, x, y, kWireframeColor);
    }
    return shading.position;
}

// shadeHit's fields for a disk or sphere light: its analytic surface with Material{}'s inputs, as a quad light's triangles carry.
glm::vec3 shadeShapeHit(GBuffer& result, int x, int y, const Hit& hit, const PixelRay& pixel, const AnalyticShape& shape) {
    const ShadingVertex shading = shadingAt(shape, pixel.ray.origin + (hit.t * pixel.ray.dir));
    // Built once, not per shape pixel: a default Material's inputs are fixed.
    static const Material kDefaultMaterial{};
    const OpenPbrInputs<Constant> inputs = resolveInputs(kDefaultMaterial, shading.uv, {}, shading.colour);
    writeSurface(result, x, y, hit.t, shading, shading.normal, glm::vec3(shading.tangent), shading.normal, inputs, shape.instanceIndex);
    return shading.position;
}

// The scene a G-buffer call reads, bundled so a row's signature stays short.
struct GBufferScene {
    const EmbreeAccel& accel;
    const SceneTriangles& triangles;
    const std::vector<MeshInstance>& instances;
};

// x_now - x_previous by one projection of one point on both sides, so identical cameras give exactly zero; a miss moves by rotation.
void writeMotion(GBuffer& result, const GBufferView& view, int x, int y, const glm::vec4& point) {
    const std::optional<glm::vec2> now = view.current(point);
    const std::optional<glm::vec2> before = view.previous(point);
    if (!now || !before) {
        writeTexel(result.motionVector, x, y, glm::vec2(0.0F));
        return;
    }
    glm::vec2 motion = *now - *before;
    // Both ends on one lat-long's ndc circle of circumference 2: IEEE remainder is exact and takes the shorter arc across the seam.
    if (view.wrapsHorizontally) {
        motion.x = std::remainder(motion.x, 2.0F);
    }
    writeTexel(result.motionVector, x, y, motion * view.pixelsPerNdc);
}

void renderPixel(GBuffer& result, const GBufferView& view, const GBufferScene& scene, int x, int y) {
    // Past a fisheye's image circle the lens images nothing: every lane keeps its cleared background value.
    const std::optional<PixelRay> pixel = pixelRay(view, x, y);
    if (!pixel) {
        return;
    }
    std::optional<Hit> hit = intersectFromCamera(scene.accel, scene.triangles, scene.instances, pixel->ray);
    // OpenPBR's presence with one uniform per pixel, fixed so the buffer is stable: a cutout shows what lies behind where u >= alpha.
    std::optional<float> presence;
    Ray ray = pixel->ray;
    // A shape is a light's opaque surface, so presence never looks past one.
    while (hit && hit->shape < 0) {
        const Material& material = scene.instances[static_cast<std::size_t>(scene.triangles.instanceOf(hit->triangle()))].material;
        // A constant 1 is opacityAt's 1 without its uv or footprint, so neither is computed for an opaque surface.
        if (isConstant(material.geometryOpacity, 1.0F)) {
            break;
        }
        const SurfaceTriangle triangle = scene.triangles.at(hit->triangle());
        const float opacity = opacityAt(material, interpolateShading(triangle, hit->u, hit->v).uv,
                                        primaryHitFootprint(triangle, ray, hit->t, pixel->dirPerPixel));
        if (!(opacity < 1.0F)) {
            break;
        }
        if (!presence) {
            presence = Sampler(x, y, 0, 1, 0U).next1D();
        }
        if (*presence < opacity) {
            break;
        }
        // The same ray past the hit, so the next surface's footprint still measures from the camera.
        ray.tMin = std::nextafter(hit->t, std::numeric_limits<float>::infinity());
        hit = intersectFromCamera(scene.accel, scene.triangles, scene.instances, ray);
    }
    // A miss sees the environment, the plane at infinity, along the ray direction (w = 0); a hit is its worldPos (w = 1).
    glm::vec4 seen(pixel->ray.dir, 0.0F);
    if (hit && hit->shape >= 0) {
        seen = glm::vec4(shadeShapeHit(result, x, y, *hit, *pixel, scene.accel.shapes()[static_cast<std::size_t>(hit->shape)]), 1.0F);
    } else if (hit) {
        const SurfaceTriangle triangle = scene.triangles.at(hit->triangle());
        const auto instance = static_cast<std::size_t>(triangle.instanceIndex);
        seen = glm::vec4(shadeHit(result, x, y, *hit, *pixel, triangle, scene.instances[instance].material), 1.0F);
    }
    writeMotion(result, view, x, y, seen);
    if (const std::optional<glm::vec3> boxColor = nearBoxEdge(view, *pixel, hit ? hit->t : pixel->ray.tMax)) {
        writeTexel(result.wireframe, x, y, *boxColor);
    }
}

// Reallocated only on a resolution change; every other call reuses the storage and relies on the per-row clear.
void ensureLanes(GBuffer& result, int width, int height) {
    if (result.depth.width == width && result.depth.height == height) {
        return;
    }
    for (int i = 0; i < static_cast<int>(pathtracer::debug::AovId::Count); ++i) {
        const auto aov = static_cast<pathtracer::debug::AovId>(i);
        if (const pathtracer::debug::GBufferLane lane = pathtracer::debug::gbufferLane(aov)) {
            result.*lane = pathtracer::gfx::makeImage(width, height, pathtracer::debug::aovChannels(aov));
        }
    }
}

// Clearing a row of every lane is what makes the buffers reusable: zeroed while cache-warm, IOR's background -1 included.
void clearRow(GBuffer& result, int y) {
    const int width = result.depth.width;
    const std::size_t rowStart = static_cast<std::size_t>(y) * static_cast<std::size_t>(width);
    for (const pathtracer::debug::GBufferLane lane : pathtracer::debug::gbufferLanes()) {
        pathtracer::gfx::HdrImage& image = result.*lane;
        const auto channels = static_cast<std::size_t>(image.channels);
        float* row = image.texels.data() + (rowStart * channels);
        std::fill(row, row + (static_cast<std::size_t>(width) * channels), 0.0F);
    }
    for (int x = 0; x < width; ++x) {
        writeTexel(result.iorAov, x, y, -1.0F);
    }
}

}  // namespace

void renderGBuffer(const Camera& camera, const Camera& previousCamera, const EmbreeAccel& accel,
                   const SceneTriangles& triangles, const std::vector<MeshInstance>& instances,
                   const std::vector<AabbBounds>& instanceBounds, int width, int height, ThreadPool& threadPool, GBuffer& result) {
    ensureLanes(result, width, height);
    ++result.generation;
    result.wrapsHorizontally = wrapsHorizontally(camera.lens().projection);

    const pathtracer::gfx::PixelLattice lattice = camera.pixelLattice();
    result.pixelLattice = lattice;
    const glm::vec2 frame = pathtracer::gfx::frameExtent(lattice, width, height);
    const float aspect = frame.x / frame.y;
    const glm::vec2 pixelsPerNdc(0.5F * frame.x, -0.5F * frame.y);
    const float pixelSide = pathtracer::gfx::pixelSide(lattice);
    GBufferView view{lattice, projectorFor(camera, aspect), projectorFor(previousCamera, aspect), pixelsPerNdc,
                     glm::mat2(pixelSide / pixelsPerNdc.x, 0.0F, 0.0F, pixelSide / pixelsPerNdc.y), {}, {},
                     result.wrapsHorizontally && wrapsHorizontally(previousCamera.lens().projection)};
    // One box per visible instance in its ObjectID false colour; one that contributed no triangles has an empty box and no edges.
    std::vector<AabbBounds> shown;
    for (std::size_t i = 0; i < instanceBounds.size(); ++i) {
        if (instances[i].visible && !isEmpty(instanceBounds[i])) {
            shown.push_back(instanceBounds[i]);
            view.boxes.push_back(viewBox(instanceBounds[i], camera.position(), falseColorForId(static_cast<int>(i))));
        }
    }
    if (!shown.empty()) {
        std::vector<int> order(shown.size());
        std::iota(order.begin(), order.end(), 0);
        appendBoxTree(shown, order, camera.position(), view.boxTree);
    }
    const GBufferScene scene{accel, triangles, instances};
    // One slot per row, so threads write disjoint floats and the reduction is order-independent and deterministic.
    std::vector<float> rowDepthMax(static_cast<std::size_t>(height));
    threadPool.parallelFor(height, [&](int y) {
        clearRow(result, y);
        for (int x = 0; x < width; ++x) {
            renderPixel(result, view, scene, x, y);
        }
        // Read back while the row is cache-warm; depth is a ray distance, so the cleared 0 of a miss never exceeds a hit.
        const auto row = result.depth.texels.begin() + (static_cast<std::ptrdiff_t>(y) * width);
        rowDepthMax[static_cast<std::size_t>(y)] = *std::max_element(row, row + width);
    });
    result.depthMax = *std::max_element(rowDepthMax.begin(), rowDepthMax.end());
}

}  // namespace pathtracer::scene
