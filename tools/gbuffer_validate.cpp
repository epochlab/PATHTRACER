// renderGBuffer against a pixel-centre ray oracle through the same sampling functions, and its line metric against exact edge distances.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <glm/glm.hpp>

#include "pathtracer/gfx/hdr_image.h"
#include "pathtracer/gfx/pixel_lattice.h"
#include "pathtracer/scene/camera.h"
#include "pathtracer/scene/embree_accel.h"
#include "pathtracer/scene/false_color.h"
#include "pathtracer/scene/gbuffer.h"
#include "pathtracer/scene/gbuffer_shading.h"
#include "pathtracer/scene/gltf_loader.h"
#include "pathtracer/scene/material_binding.h"
#include "pathtracer/scene/random_checker.h"
#include "check.h"
#include "fixtures.h"
#include "pathtracer/scene/ray_types.h"
#include "pathtracer/scene/shading_scene.h"
#include "pathtracer/scene/thread_pool.h"

namespace {

using namespace pathtracer::scene;  // NOLINT(google-build-using-namespace) -- tool-local, mirrors embree_validate.cpp

constexpr int kWidth = 96;
constexpr int kHeight = 96;
constexpr int kTriangleCount = 150;
constexpr int kMaterialCount = 4;
// Depth span the triangle centres are drawn over.
constexpr float kSceneNearZ = 1.0F;
constexpr float kSceneFarZ = 16.0F;
constexpr float kEps = std::numeric_limits<float>::epsilon();
// camera_validate's budget for a dozen rounded operations, applied to each stage of a reprojection, a line distance or a bump gradient.
constexpr float kClosedFormUlps = 16.0F;
// The AOV's documented on-screen line width (gbuffer.cpp), the threshold every line classification compares against.
constexpr float kLineThicknessPx = 1.0F;
// Samples per edge for the exact-distance oracle: a 96 px image keeps chords under 0.1 px, whose sag is far inside the excluded band.
constexpr int kEdgeSamples = 1024;
constexpr Camera::FilmBack kFilmBack{36.0F, 24.0F};

using tools::fixtures::makeMaterial;
using tools::fixtures::tangentFor;

// Random triangles overlapping in depth, dense enough near z=-1 that a camera inside the cluster has some behind its near clip.
std::vector<ShadingTriangle> makeSyntheticTriangles(std::mt19937& rng) {
    std::uniform_real_distribution<float> centerXY(-8.0F, 8.0F);
    std::uniform_real_distribution<float> centerZ(-kSceneFarZ, -kSceneNearZ);
    std::uniform_real_distribution<float> offset(-1.5F, 1.5F);

    std::vector<ShadingTriangle> triangles;
    triangles.reserve(kTriangleCount);
    for (int i = 0; i < kTriangleCount; ++i) {
        const glm::vec3 center(centerXY(rng), centerXY(rng), centerZ(rng));
        const glm::vec3 p0 = center + glm::vec3(offset(rng), offset(rng), offset(rng) * 0.1F);
        const glm::vec3 p1 = center + glm::vec3(offset(rng), offset(rng), offset(rng) * 0.1F);
        const glm::vec3 p2 = center + glm::vec3(offset(rng), offset(rng), offset(rng) * 0.1F);
        const glm::vec3 normal = glm::normalize(glm::cross(p1 - p0, p2 - p0));
        if (!std::isfinite(normal.x)) {
            continue;  // degenerate (near-collinear) draw -- skip, next iteration redraws a fresh center
        }
        const glm::vec4 tangent = tangentFor(normal);
        ShadingTriangle tri;
        tri.v0 = ShadingVertex{p0, normal, glm::vec2(0.0F, 0.0F), tangent};
        tri.v1 = ShadingVertex{p1, normal, glm::vec2(1.0F, 0.0F), tangent};
        tri.v2 = ShadingVertex{p2, normal, glm::vec2(0.0F, 1.0F), tangent};
        tri.instanceIndex = i % kMaterialCount;
        triangles.push_back(tri);
    }
    return triangles;
}

std::vector<Triangle> worldTrianglesOf(const std::vector<ShadingTriangle>& shadingTriangles) {
    std::vector<Triangle> triangles;
    triangles.reserve(shadingTriangles.size());
    for (const ShadingTriangle& tri : shadingTriangles) {
        triangles.push_back(Triangle{tri.v0.position, tri.v1.position, tri.v2.position});
    }
    return triangles;
}

glm::vec3 texelAt(const pathtracer::gfx::HdrImage& image, int x, int y) {
    return image.rgb((static_cast<std::size_t>(y) * static_cast<std::size_t>(image.width)) + static_cast<std::size_t>(x));
}

// The film renderGBuffer frames in column pitches, whose ratio is every basis's aspect.
glm::vec2 frameOf(const Camera& camera) {
    return pathtracer::gfx::frameExtent(camera.pixelLattice(), kWidth, kHeight);
}

float aspectOf(const Camera& camera) {
    const glm::vec2 frame = frameOf(camera);
    return frame.x / frame.y;
}

// renderGBuffer's own pixel-centre expressions, so the oracle's ray is the producer's bit for bit.
glm::vec2 pixelNdc(const Camera& camera, int x, int y) {
    const glm::vec2 frame = frameOf(camera);
    const glm::vec2 pixelsPerNdc(0.5F * frame.x, -0.5F * frame.y);
    const glm::vec2 centre = pathtracer::gfx::pixelCentre(camera.pixelLattice(), x, y);
    return {(centre.x / pixelsPerNdc.x) - 1.0F, 1.0F + (centre.y / pixelsPerNdc.y)};
}

// Film position in pixel sides, the unit the producer's line widths are drawn in; a square pixel's side is exactly 1.
glm::dvec2 ndcToPixel(const Camera& camera, glm::dvec2 ndc) {
    const glm::dvec2 frame(frameOf(camera));
    return glm::dvec2((ndc.x + 1.0) * 0.5 * frame.x, (1.0 - ndc.y) * 0.5 * frame.y) /
           static_cast<double>(pathtracer::gfx::pixelSide(camera.pixelLattice()));
}

// One lat-long turn, the frame's width, in the same units.
double turnPx(const Camera& camera) {
    return static_cast<double>(frameOf(camera).x) / static_cast<double>(pathtracer::gfx::pixelSide(camera.pixelLattice()));
}

// Pixel (x, y)'s centre in the same units.
glm::dvec2 pixelPoint(const Camera& camera, int x, int y) {
    return glm::dvec2(pathtracer::gfx::pixelCentre(camera.pixelLattice(), x, y)) /
           static_cast<double>(pathtracer::gfx::pixelSide(camera.pixelLattice()));
}

// One scene and its accel, rebuilt per check: construction is milliseconds, and a check building its own world orders no other.
struct Fixture {
    SceneTriangles triangles;
    std::optional<EmbreeAccel> accel;
    std::vector<MeshInstance> instances;
    std::vector<AabbBounds> instanceBounds;
    ThreadPool threadPool;

    [[nodiscard]] GBuffer render(const Camera& camera, const Camera& previous) {
        GBuffer gbuffer;
        renderGBuffer(camera, previous, *accel, triangles, instances, instanceBounds, kWidth, kHeight, threadPool, gbuffer);
        return gbuffer;
    }
};

std::unique_ptr<Fixture> makeFixture(std::vector<ShadingTriangle> triangles, int instanceCount) {
    auto fixture = std::make_unique<Fixture>();
    fixture->triangles.world = std::move(triangles);
    fixture->accel = EmbreeAccel::build(worldTrianglesOf(fixture->triangles.world));
    const std::array<Rgb, kMaterialCount> colours{
        {{0.8F, 0.2F, 0.2F}, {0.2F, 0.8F, 0.2F}, {0.2F, 0.2F, 0.8F}, {0.8F, 0.8F, 0.2F}}};
    for (int i = 0; i < instanceCount; ++i) {
        const auto slot = static_cast<std::size_t>(i % kMaterialCount);
        fixture->instances.push_back(
            MeshInstance{makeMaterial(colours[slot], 0.2F + (0.25F * static_cast<float>(slot))), glm::mat4(1.0F), ""});
    }
    fixture->instanceBounds = computeInstanceBounds(fixture->triangles, instanceCount);
    return fixture;
}

std::unique_ptr<Fixture> makeClusterFixture(tools::check::Context& ctx) {
    std::mt19937 rng(static_cast<std::mt19937::result_type>(ctx.seed()));
    return makeFixture(makeSyntheticTriangles(rng), kMaterialCount);
}

Camera straightOnCamera() {
    return Camera(glm::vec3(0.0F), glm::vec3(0.0F), kFilmBack, 35.0F, 0.1F, 100.0F, 2.8F, 1.0F / 125.0F, 100.0F);
}

// The angled pose: off every axis and inside the cluster's depth span, so a frame holds both hits and misses.
Camera angledCamera(glm::vec3 offset = glm::vec3(0.0F), glm::vec3 rotationOffset = glm::vec3(0.0F), float focalMm = 35.0F) {
    return Camera(glm::vec3(3.0F, 2.0F, 1.0F) + offset, glm::vec3(-10.0F, 20.0F, 0.0F) + rotationOffset, kFilmBack, focalMm, 0.1F,
                  100.0F, 2.8F, 1.0F / 125.0F, 100.0F);
}

// An equidistant fisheye inside the cluster: at 220 degrees it images triangles behind its own optical plane, where planar z < 0.
Camera fisheyeCamera(float fieldOfViewDegrees, glm::vec3 offset = glm::vec3(0.0F), glm::vec3 rotationOffset = glm::vec3(0.0F)) {
    return Camera(glm::vec3(0.5F, -0.5F, -8.0F) + offset, glm::vec3(5.0F, 15.0F, 0.0F) + rotationOffset, kFilmBack, 8.0F, 0.1F,
                  100.0F, 2.8F, 1.0F / 125.0F, 100.0F, Lens{LensProjection::FisheyePolynomial, {}, fieldOfViewDegrees});
}

// The lat-long from the same spot: it sees the whole cluster around it, and behind it the environment through the seam.
Camera omnidirectionalCamera(glm::vec3 offset = glm::vec3(0.0F), glm::vec3 rotationOffset = glm::vec3(0.0F)) {
    return Camera(glm::vec3(0.5F, -0.5F, -8.0F) + offset, glm::vec3(5.0F, 15.0F, 0.0F) + rotationOffset, kFilmBack, 8.0F, 0.1F,
                  100.0F, 2.8F, 1.0F / 125.0F, 100.0F, Lens{LensProjection::Omnidirectional});
}

// The same camera on the hexagonal lattice: the pose, lens and exposure carry over, only the pixel centres and the aspect move.
Camera hexagonal(const Camera& camera) {
    return Camera(camera.position(), camera.rotationDegrees(), camera.filmBack(), camera.focalLengthMm(), camera.nearClip(),
                  camera.farClip(), camera.aperture(), camera.shutterSeconds(), camera.iso(), camera.lens(),
                  pathtracer::gfx::PixelLattice::Hexagonal);
}

// Smallest singular value of the per-pixel direction map: radians per pixel along its least-stretched axis.
float minDirPerPixel(const glm::mat2x3& dirPerPixel) {
    const float a = glm::dot(dirPerPixel[0], dirPerPixel[0]);
    const float b = glm::dot(dirPerPixel[0], dirPerPixel[1]);
    const float c = glm::dot(dirPerPixel[1], dirPerPixel[1]);
    const float half = 0.5F * (a + c);
    return std::sqrt(half - std::sqrt((0.25F * (a - c) * (a - c)) + (b * b)));
}

std::optional<glm::mat2x3> dirPerPixelAt(const Camera& camera, const Camera::ViewBasis& basis, glm::vec2 ndc) {
    const std::optional<Camera::RayDifferential> differential = camera.primaryRayDifferential(basis, ndc.x, ndc.y);
    if (!differential) {
        return std::nullopt;
    }
    const glm::vec2 frame = frameOf(camera);
    const glm::vec2 pixelsPerNdc(0.5F * frame.x, -0.5F * frame.y);
    const float side = pathtracer::gfx::pixelSide(camera.pixelLattice());
    return differential->dirPerNdc * glm::mat2(side / pixelsPerNdc.x, 0.0F, 0.0F, side / pixelsPerNdc.y);
}

struct PoseCounts {
    int hits = 0;
    int misses = 0;
    int unimaged = 0;
    int fieldMismatches = 0;
    int reprojectionFailures = 0;
    double worstReprojection = 0.0;  // in units of the per-pixel budget
};

// Every lane bar wireframe at a pixel without a surface: zero, IOR's -1 background, and zero motion between identical views.
bool isBackground(const GBuffer& g, int x, int y) {
    const std::array<const pathtracer::gfx::HdrImage*, 11> zeroLanes{
        &g.depth, &g.worldPos, &g.uv, &g.motionVector, &g.normal, &g.geomNormal, &g.albedo,
        &g.metallic, &g.roughness, &g.tangent, &g.objectId};
    return std::all_of(zeroLanes.begin(), zeroLanes.end(), [&](const auto* lane) { return texelAt(*lane, x, y) == glm::vec3(0.0F); }) &&
           texelAt(g.iorAov, x, y).x == -1.0F;
}

// The hit's lanes against the oracle's own sampling calls, compared bitwise: both resolve the same ray through the same functions.
bool matchesOracle(const GBuffer& g, int x, int y, const Ray& ray, const glm::mat2x3& dirPerPixel, const Hit& hit,
                   const Fixture& fixture) {
    const ShadingTriangle& triangle = fixture.triangles.world[static_cast<std::size_t>(hit.triangleIndex)];
    const auto instance = static_cast<std::size_t>(triangle.instanceIndex);
    const Material& material = fixture.instances[instance].material;
    const ShadingVertex shading = interpolateShading(triangle, hit.u, hit.v);
    const pathtracer::gfx::TextureFootprint footprint = primaryHitFootprint(triangle, ray, hit.t, dirPerPixel);
    const ShadingFrame frame = buildShadingFrame(triangle, shading, material.geometryNormal);
    const OpenPbrInputs<Constant> inputs = resolveInputs(material, shading.uv, footprint, shading.colour);
    return texelAt(g.depth, x, y).x == hit.t &&
           texelAt(g.worldPos, x, y) == shading.position && glm::vec2(texelAt(g.uv, x, y)) == glm::fract(shading.uv) &&
           texelAt(g.normal, x, y) == frame[2] && texelAt(g.geomNormal, x, y) == glm::normalize(shading.normal) &&
           texelAt(g.albedo, x, y) == (inputs.baseWeight * inputs.baseColor).vec3() && texelAt(g.metallic, x, y).x == inputs.baseMetalness &&
           texelAt(g.roughness, x, y).x == inputs.specularRoughness && texelAt(g.tangent, x, y) == frame[0] &&
           texelAt(g.objectId, x, y) == falseColorForId(triangle.instanceIndex) &&
           texelAt(g.iorAov, x, y).x == modulatedIor(inputs, std::nullopt) && glm::vec2(texelAt(g.motionVector, x, y)) == glm::vec2(0.0F);
}

// worldPos reprojected through Camera::project lands on its own pixel centre, within the hit's rounding over the incidence it is seen at.
double reprojectionRatio(const Camera& camera, const Camera::ViewBasis& basis, const ShadingTriangle& triangle, const Ray& ray,
                         glm::vec3 worldPos, glm::vec2 ndc) {
    const std::optional<glm::vec2> back = camera.project(basis, glm::vec4(worldPos, 1.0F));
    const std::optional<glm::mat2x3> dirPerPixel = dirPerPixelAt(camera, basis, ndc);
    if (!back || !dirPerPixel) {
        return std::numeric_limits<double>::infinity();
    }
    const glm::vec3 face =
        glm::normalize(glm::cross(triangle.v1.position - triangle.v0.position, triangle.v2.position - triangle.v0.position));
    const float extent = std::max({glm::length(triangle.v0.position - ray.origin), glm::length(triangle.v1.position - ray.origin),
                                   glm::length(triangle.v2.position - ray.origin)});
    const float range = glm::length(worldPos - ray.origin);
    // A barycentric rounding of k ulps of the extent moves the point along the surface by 1/cos(incidence), off the ray by its sine.
    const float angularBudget = (kClosedFormUlps * kEps * extent / (range * std::abs(glm::dot(face, ray.dir)))) +
                                (kClosedFormUlps * kEps * std::max(1.0F, glm::length(ndc)));
    const double errorPx = glm::length(ndcToPixel(camera, glm::dvec2(*back)) - ndcToPixel(camera, glm::dvec2(ndc)));
    return errorPx / (angularBudget / minDirPerPixel(*dirPerPixel));
}

PoseCounts checkPose(Fixture& fixture, const Camera& camera) {
    const GBuffer g = fixture.render(camera, camera);
    const Camera::ViewBasis basis = camera.viewBasis(aspectOf(camera));
    PoseCounts counts;
    for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            const glm::vec2 ndc = pixelNdc(camera, x, y);
            const std::optional<Ray> ray = camera.primaryRay(basis, ndc.x, ndc.y);
            const std::optional<Hit> hit = ray ? fixture.accel->intersect(*ray) : std::nullopt;
            if (!hit) {
                ++(ray ? counts.misses : counts.unimaged);
                counts.fieldMismatches += isBackground(g, x, y) ? 0 : 1;
                continue;
            }
            ++counts.hits;
            const std::optional<glm::mat2x3> dirPerPixel = dirPerPixelAt(camera, basis, ndc);
            counts.fieldMismatches += dirPerPixel && matchesOracle(g, x, y, *ray, *dirPerPixel, *hit, fixture) ? 0 : 1;
            const ShadingTriangle& triangle = fixture.triangles.world[static_cast<std::size_t>(hit->triangleIndex)];
            const double ratio = reprojectionRatio(camera, basis, triangle, *ray, texelAt(g.worldPos, x, y), ndc);
            counts.worstReprojection = std::max(counts.worstReprojection, ratio);
            counts.reprojectionFailures += ratio <= 1.0 ? 0 : 1;
        }
    }
    return counts;
}

void runPose(tools::check::Context& ctx, const char* name, const Camera& camera, bool expectUnimaged) {
    const std::unique_ptr<Fixture> fixture = makeClusterFixture(ctx);
    ctx.plan(4);
    const PoseCounts c = checkPose(*fixture, camera);
    std::cout << "gbuffer_validate: " << name << " -- " << c.hits << " hits, " << c.misses << " misses, " << c.unimaged
              << " outside the image circle, " << c.fieldMismatches << " lane mismatches, worst reprojection "
              << c.worstReprojection << " of budget\n";
    PT_EXPECT(ctx, c.hits > 0 && c.misses > 0, std::string(name) + ": the pose must show both surface and environment");
    PT_EXPECT(ctx, (c.unimaged > 0) == expectUnimaged, std::string(name) + ": unexpected image-circle coverage");
    PT_EXPECT(ctx, c.fieldMismatches == 0,
              std::string(name) + ": " + std::to_string(c.fieldMismatches) + " pixels departed from the ray oracle");
    PT_EXPECT(ctx, c.reprojectionFailures == 0,
              std::string(name) + ": " + std::to_string(c.reprojectionFailures) + " worldPos texels reprojected off their pixel");
}

PT_CHECK(gbuffer_pose_straight_on, Fast, Exact) {
    runPose(ctx, "straightOn", straightOnCamera(), false);
}

// Yawed and pitched off-axis, separating correct interpolation from one that works only when screen gradients are axis-aligned.
PT_CHECK(gbuffer_pose_angled, Fast, Exact) {
    runPose(ctx, "angled", angledCamera(), false);
}

// Near clip 5.0 puts it mid-cluster, so the ray's tMin skips surfaces closer than it.
PT_CHECK(gbuffer_pose_near_clip, Fast, Exact) {
    runPose(ctx, "nearClip",
            Camera(glm::vec3(0.0F), glm::vec3(5.0F, 5.0F, 0.0F), kFilmBack, 35.0F, 5.0F, 100.0F, 2.8F, 1.0F / 125.0F, 100.0F), false);
}

// A 180-degree circle wider than the gate's height: the corners lie outside it and must read as background.
PT_CHECK(gbuffer_pose_fisheye_180, Fast, Exact) {
    runPose(ctx, "fisheye180", fisheyeCamera(180.0F), true);
}

// Past 180 degrees the lens sees behind its optical plane: depth stays positive because it is the ray distance.
PT_CHECK(gbuffer_pose_fisheye_220, Fast, Exact) {
    runPose(ctx, "fisheye220", fisheyeCamera(220.0F), true);
}

// Offset rows at sqrt(3)/2 pitch: every lane must still be the oracle's own ray at the producer's hexagonal centre.
PT_CHECK(gbuffer_pose_hexagonal, Fast, Exact) {
    runPose(ctx, "hexagonal angled", hexagonal(angledCamera()), false);
}

// Every pixel is imaged and the pole rows' differentials are the most anisotropic of any lens, so reprojection is tested hardest there.
PT_CHECK(gbuffer_pose_omnidirectional, Fast, Exact) {
    runPose(ctx, "omnidirectional", omnidirectionalCamera(), false);
}

bool isBoxColorOf(glm::vec3 c, int instanceIndex) {
    return c == falseColorForId(instanceIndex);
}

bool isWireframeColor(glm::vec3 c) {
    return c == glm::vec3(1.0F);
}

// One 3D segment sampled and projected to pixels with each sample's range; a sample with no image breaks the polyline there.
struct ProjectedSample {
    std::optional<glm::dvec2> pixel;
    double range;
};

std::vector<ProjectedSample> projectSegment(const Camera& camera, const Camera::ViewBasis& basis, glm::vec3 a, glm::vec3 b) {
    std::vector<ProjectedSample> samples(kEdgeSamples + 1);
    std::optional<double> previousX;
    for (int i = 0; i <= kEdgeSamples; ++i) {
        const glm::vec3 point = glm::mix(a, b, static_cast<float>(i) / static_cast<float>(kEdgeSamples));
        const std::optional<glm::vec2> ndc = camera.project(basis, glm::vec4(point, 1.0F));
        std::optional<glm::dvec2> pixel = ndc ? std::optional(ndcToPixel(camera, glm::dvec2(*ndc))) : std::nullopt;
        // On a lat-long, each sample joins its predecessor the short way round, so the polyline lives on the universal cover.
        if (pixel && previousX && wrapsHorizontally(basis.lens.projection)) {
            pixel->x = *previousX + std::remainder(pixel->x - *previousX, turnPx(camera));
        }
        previousX = pixel ? std::optional(pixel->x) : std::nullopt;
        samples[static_cast<std::size_t>(i)] = {pixel, glm::length(glm::dvec3(point - camera.position()))};
    }
    return samples;
}

// The x offsets a pixel stands for: on a lat-long, its copies one turn either side meet any unwrapped polyline that winds past the seam.
std::vector<double> periodicShiftsPx(const Camera& camera) {
    const double turn = turnPx(camera);
    return wrapsHorizontally(camera.lens().projection) ? std::vector<double>{-turn, 0.0, turn} : std::vector<double>{0.0};
}

// Exact pixel distance from p to the polyline's chords whose nearer end lies within [rangeMin, rangeMax], infinity if none does.
double polylineDistancePx(const std::vector<ProjectedSample>& samples, glm::dvec2 p, double rangeMin, double rangeMax) {
    double best = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i + 1 < samples.size(); ++i) {
        if (!samples[i].pixel || !samples[i + 1].pixel) {
            continue;
        }
        const glm::dvec2 a = *samples[i].pixel;
        const glm::dvec2 ab = *samples[i + 1].pixel - a;
        const double t = glm::dot(ab, ab) > 0.0 ? std::clamp(glm::dot(p - a, ab) / glm::dot(ab, ab), 0.0, 1.0) : 0.0;
        const double range = glm::mix(samples[i].range, samples[i + 1].range, t);
        if (range >= rangeMin && range <= rangeMax) {
            best = std::min(best, glm::length(p - (a + (t * ab))));
        }
    }
    return best;
}

// The first-order model's relative error at distance d, d/2 * |dJ/dp| / sigma_min(J), by a one-pixel central difference of J.
double modelBand(const Camera& camera, const Camera::ViewBasis& basis, int x, int y) {
    const glm::vec2 ndc = pixelNdc(camera, x, y);
    const std::optional<glm::mat2x3> centre = dirPerPixelAt(camera, basis, ndc);
    const glm::vec2 stepX = pixelNdc(camera, x + 1, y) - ndc;
    const glm::vec2 stepY = pixelNdc(camera, x, y + 1) - ndc;
    const std::optional<glm::mat2x3> px = dirPerPixelAt(camera, basis, ndc + stepX);
    const std::optional<glm::mat2x3> mx = dirPerPixelAt(camera, basis, ndc - stepX);
    const std::optional<glm::mat2x3> py = dirPerPixelAt(camera, basis, ndc + stepY);
    const std::optional<glm::mat2x3> my = dirPerPixelAt(camera, basis, ndc - stepY);
    if (!centre || !px || !mx || !py || !my) {
        return std::numeric_limits<double>::infinity();
    }
    const auto norm = [](const glm::mat2x3& m) { return std::sqrt(glm::dot(m[0], m[0]) + glm::dot(m[1], m[1])); };
    const double rate = 0.5 * (norm(*px - *mx) + norm(*py - *my));
    return (0.5 * kLineThicknessPx * rate / minDirPerPixel(*centre)) + (kClosedFormUlps * kEps);
}

struct LineCounts {
    int lines = 0;
    int agreed = 0;
    int excluded = 0;
    int mismatches = 0;
};

// Classification against the exact distance, pixels inside the model's error band of the threshold excluded, and counted.
void classify(LineCounts& counts, bool drawn, double exactPx, double band) {
    if (std::abs(exactPx - kLineThicknessPx) <= kLineThicknessPx * band) {
        ++counts.excluded;
        return;
    }
    const bool expected = exactPx < kLineThicknessPx;
    counts.lines += expected ? 1 : 0;
    (drawn == expected ? counts.agreed : counts.mismatches) += 1;
}

// Every hit pixel's wire flag against the exact distance to its triangle's projected boundary. No boxes, so white is the mesh alone.
LineCounts checkWireframeDistances(const Camera& camera, tools::check::Context& ctx) {
    std::unique_ptr<Fixture> fixture = makeClusterFixture(ctx);
    fixture->instanceBounds.clear();
    const GBuffer g = fixture->render(camera, camera);
    const Camera::ViewBasis basis = camera.viewBasis(aspectOf(camera));
    const std::vector<double> shifts = periodicShiftsPx(camera);
    std::vector<std::array<std::vector<ProjectedSample>, 3>> edges(fixture->triangles.world.size());
    LineCounts counts;
    for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            const glm::vec2 ndc = pixelNdc(camera, x, y);
            const std::optional<Ray> ray = camera.primaryRay(basis, ndc.x, ndc.y);
            const std::optional<Hit> hit = ray ? fixture->accel->intersect(*ray) : std::nullopt;
            if (!hit) {
                continue;
            }
            const auto index = static_cast<std::size_t>(hit->triangleIndex);
            const ShadingTriangle& tri = fixture->triangles.world[index];
            if (edges[index][0].empty()) {
                edges[index] = {projectSegment(camera, basis, tri.v0.position, tri.v1.position),
                                projectSegment(camera, basis, tri.v1.position, tri.v2.position),
                                projectSegment(camera, basis, tri.v2.position, tri.v0.position)};
            }
            const glm::dvec2 p = pixelPoint(camera, x, y);
            const double unbounded = std::numeric_limits<double>::infinity();
            double exactPx = unbounded;
            for (const std::vector<ProjectedSample>& edge : edges[index]) {
                for (const double shift : shifts) {
                    exactPx = std::min(exactPx, polylineDistancePx(edge, p + glm::dvec2(shift, 0.0), 0.0, unbounded));
                }
            }
            classify(counts, isWireframeColor(texelAt(g.wireframe, x, y)), exactPx, modelBand(camera, basis, x, y));
        }
    }
    return counts;
}

void expectLines(tools::check::Context& ctx, const std::string& name, const LineCounts& c) {
    std::cout << "gbuffer_validate: " << name << " -- " << c.lines << " line pixels, " << c.agreed << " agreed, " << c.excluded
              << " inside the model band, " << c.mismatches << " mismatches\n";
    PT_EXPECT(ctx, c.lines > 0, name + ": no pixel lay within the line thickness, so the classification went unexercised");
    PT_EXPECT(ctx, c.mismatches == 0, name + ": " + std::to_string(c.mismatches) + " pixels disagreed with the exact edge distance");
}

PT_CHECK(wireframe_matches_the_exact_edge_distance, Fast, Exact) {
    ctx.plan(14);
    expectLines(ctx, "wireframe straightOn", checkWireframeDistances(straightOnCamera(), ctx));
    expectLines(ctx, "wireframe angled", checkWireframeDistances(angledCamera(), ctx));
    expectLines(ctx, "wireframe fisheye180", checkWireframeDistances(fisheyeCamera(180.0F), ctx));
    expectLines(ctx, "wireframe fisheye220", checkWireframeDistances(fisheyeCamera(220.0F), ctx));
    expectLines(ctx, "wireframe omnidirectional", checkWireframeDistances(omnidirectionalCamera(), ctx));
    expectLines(ctx, "wireframe hexagonal angled", checkWireframeDistances(hexagonal(angledCamera()), ctx));
    expectLines(ctx, "wireframe hexagonal omnidirectional", checkWireframeDistances(hexagonal(omnidirectionalCamera()), ctx));
}

// A single tiny (non-degenerate) triangle near `center` -- plants a known point into its instance's bounds without a real visible surface.
ShadingTriangle makeTinyTriangle(glm::vec3 center, float eps, int instanceIndex) {
    const glm::vec3 normal(0.0F, 0.0F, 1.0F);
    const glm::vec4 tangent(1.0F, 0.0F, 0.0F, 1.0F);
    ShadingTriangle tri;
    tri.v0 = ShadingVertex{center, normal, glm::vec2(0.0F, 0.0F), tangent};
    tri.v1 = ShadingVertex{center + glm::vec3(eps, 0.0F, 0.0F), normal, glm::vec2(1.0F, 0.0F), tangent};
    tri.v2 = ShadingVertex{center + glm::vec3(0.0F, eps, 0.0F), normal, glm::vec2(0.0F, 1.0F), tangent};
    tri.instanceIndex = instanceIndex;
    return tri;
}

// The box's 12 edges in gbuffer.cpp's corner order.
std::array<std::array<glm::vec3, 2>, 12> boxEdgesOf(const AabbBounds& box) {
    const std::array<glm::vec3, 8> c{glm::vec3(box.min.x, box.min.y, box.min.z), glm::vec3(box.max.x, box.min.y, box.min.z),
                                     glm::vec3(box.max.x, box.max.y, box.min.z), glm::vec3(box.min.x, box.max.y, box.min.z),
                                     glm::vec3(box.min.x, box.min.y, box.max.z), glm::vec3(box.max.x, box.min.y, box.max.z),
                                     glm::vec3(box.max.x, box.max.y, box.max.z), glm::vec3(box.min.x, box.max.y, box.max.z)};
    return {{{c[0], c[1]}, {c[1], c[2]}, {c[2], c[3]}, {c[3], c[0]}, {c[4], c[5]}, {c[5], c[6]},
             {c[6], c[7]}, {c[7], c[4]}, {c[0], c[4]}, {c[1], c[5]}, {c[2], c[6]}, {c[3], c[7]}}};
}

// Largest range change per pixel along any sampled edge: how far the range moves when the nearest point slides one pixel along it.
double rangePerPixel(const std::vector<std::vector<ProjectedSample>>& edges) {
    double rate = 0.0;
    for (const std::vector<ProjectedSample>& edge : edges) {
        for (std::size_t i = 0; i + 1 < edge.size(); ++i) {
            if (edge[i].pixel && edge[i + 1].pixel) {
                const double px = glm::length(*edge[i + 1].pixel - *edge[i].pixel);
                rate = px > 0.0 ? std::max(rate, std::abs(edge[i + 1].range - edge[i].range) / px) : rate;
            }
        }
    }
    return rate;
}

// Every pixel's box flag against the exact distance to the 12 projected edges, visible from the ray's tMin to its first surface.
LineCounts checkBoxDistances(const Camera& camera, const AabbBounds& box, std::vector<ShadingTriangle> occluder) {
    std::unique_ptr<Fixture> fixture = makeFixture(std::move(occluder), 1);
    fixture->instanceBounds = {box};
    const GBuffer g = fixture->render(camera, camera);
    const Camera::ViewBasis basis = camera.viewBasis(aspectOf(camera));
    std::vector<std::vector<ProjectedSample>> edges;
    for (const std::array<glm::vec3, 2>& edge : boxEdgesOf(box)) {
        edges.push_back(projectSegment(camera, basis, edge[0], edge[1]));
    }
    // The model's nearest point may sit up to a line width along the edge from the exact one, moving its range by this much.
    const double rangeBand = kLineThicknessPx * rangePerPixel(edges);
    // Each polyline's pixel bounds: a pixel farther than the line width outside them cannot be near that edge, an exact skip.
    std::vector<std::pair<glm::dvec2, glm::dvec2>> bounds;
    for (const std::vector<ProjectedSample>& edge : edges) {
        glm::dvec2 lo(std::numeric_limits<double>::infinity());
        glm::dvec2 hi(-std::numeric_limits<double>::infinity());
        for (const ProjectedSample& sample : edge) {
            lo = sample.pixel ? glm::min(lo, *sample.pixel) : lo;
            hi = sample.pixel ? glm::max(hi, *sample.pixel) : hi;
        }
        bounds.emplace_back(lo - glm::dvec2(kLineThicknessPx), hi + glm::dvec2(kLineThicknessPx));
    }
    const std::vector<double> shifts = periodicShiftsPx(camera);
    const auto nearestPx = [&edges, &bounds, &shifts](glm::dvec2 p, double rangeMin, double rangeMax) {
        double best = std::numeric_limits<double>::infinity();
        for (std::size_t e = 0; e < edges.size(); ++e) {
            for (const double shift : shifts) {
                const glm::dvec2 q = p + glm::dvec2(shift, 0.0);
                if (glm::all(glm::greaterThanEqual(q, bounds[e].first)) && glm::all(glm::lessThanEqual(q, bounds[e].second))) {
                    best = std::min(best, polylineDistancePx(edges[e], q, rangeMin, rangeMax));
                }
            }
        }
        return best;
    };
    LineCounts counts;
    for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            const glm::vec2 ndc = pixelNdc(camera, x, y);
            const std::optional<Ray> ray = camera.primaryRay(basis, ndc.x, ndc.y);
            if (!ray) {
                continue;
            }
            const std::optional<Hit> hit = fixture->accel->intersect(*ray);
            const double rangeMax = hit ? hit->t : ray->tMax;
            const glm::dvec2 p = pixelPoint(camera, x, y);
            // A pixel whose verdict flips within the range band is decided by the occluder's depth, not by the line metric under test.
            if (hit && (nearestPx(p, ray->tMin, rangeMax - rangeBand) < kLineThicknessPx) !=
                           (nearestPx(p, ray->tMin, rangeMax + rangeBand) < kLineThicknessPx)) {
                ++counts.excluded;
                continue;
            }
            classify(counts, isBoxColorOf(texelAt(g.wireframe, x, y), 0), nearestPx(p, ray->tMin, rangeMax),
                     modelBand(camera, basis, x, y));
        }
    }
    return counts;
}

// A plane through the box, tilted so its depth crosses the edges' depths: edges show only up to where it occludes them.
std::vector<ShadingTriangle> obliqueOccluder() {
    const glm::vec3 normal = glm::normalize(glm::vec3(0.6F, 0.0F, 1.0F));
    const glm::vec4 tangent = tangentFor(normal);
    // The plane 0.6 x + z = -9, two triangles spanning the view.
    const auto vertex = [&](float x, float y) {
        return ShadingVertex{glm::vec3(x, y, -9.0F - (0.6F * x)), normal, glm::vec2(x, y), tangent};
    };
    return {ShadingTriangle{vertex(-20.0F, -20.0F), vertex(20.0F, -20.0F), vertex(20.0F, 20.0F), 0},
            ShadingTriangle{vertex(-20.0F, -20.0F), vertex(20.0F, 20.0F), vertex(-20.0F, 20.0F), 0}};
}

// Outside the box, inside it (edges crossing behind the eye image as half-lines), through a fisheye and a lat-long, and half occluded.
PT_CHECK(box_edges_match_the_exact_edge_distance, Fast, Exact) {
    ctx.plan(10);
    const AabbBounds outside{glm::vec3(-2.0F, -1.5F, -12.0F), glm::vec3(2.5F, 1.0F, -6.0F)};
    expectLines(ctx, "box outside", checkBoxDistances(angledCamera(), outside, {}));
    expectLines(ctx, "box around the eye",
                checkBoxDistances(straightOnCamera(), {glm::vec3(-1.0F, -0.5F, -6.0F), glm::vec3(0.8F, 1.0F, 3.0F)}, {}));
    expectLines(ctx, "box around a fisheye",
                checkBoxDistances(fisheyeCamera(220.0F), {glm::vec3(-3.0F, -4.0F, -12.0F), glm::vec3(4.0F, 2.0F, -5.0F)}, {}));
    // The eye inside the box, so its edges wrap the whole sphere, through the seam and past both poles' rows.
    expectLines(ctx, "box around a lat-long",
                checkBoxDistances(omnidirectionalCamera(), {glm::vec3(-3.0F, -4.0F, -12.0F), glm::vec3(4.0F, 2.0F, -5.0F)}, {}));
    expectLines(ctx, "box cut by an oblique plane", checkBoxDistances(straightOnCamera(), outside, obliqueOccluder()));
}

// Boxes drawn together are each drawn alone and laid over one another in order, so the tree that culls them drops and reorders none.
PT_CHECK(many_boxes_draw_as_each_alone, Fast, Exact) {
    constexpr int kBoxes = 150;
    std::mt19937 rng(static_cast<std::mt19937::result_type>(ctx.seed()));
    std::uniform_real_distribution<float> place(-10.0F, 10.0F);
    std::uniform_real_distribution<float> logSize(-3.0F, 3.0F);
    std::unique_ptr<Fixture> fixture = makeFixture({}, kBoxes);
    const std::vector<AabbBounds> none = fixture->instanceBounds;
    std::vector<AabbBounds> boxes;
    for (int i = 0; i < kBoxes; ++i) {
        const glm::vec3 centre(place(rng), place(rng), place(rng));
        const glm::vec3 half(std::exp2(logSize(rng)), std::exp2(logSize(rng)), std::exp2(logSize(rng)));
        boxes.push_back({centre - half, centre + half});
    }
    const std::array<std::pair<const char*, Camera>, 3> cameras{
        {{"angled", angledCamera()}, {"fisheye", fisheyeCamera(220.0F)}, {"lat-long", omnidirectionalCamera()}}};
    ctx.plan(static_cast<int>(cameras.size()));
    for (const auto& [name, camera] : cameras) {
        std::vector<float> expected(static_cast<std::size_t>(kWidth) * kHeight * 3, 0.0F);
        for (std::size_t i = 0; i < boxes.size(); ++i) {
            fixture->instanceBounds = none;
            fixture->instanceBounds[i] = boxes[i];
            const std::vector<float> alone = fixture->render(camera, camera).wireframe.texels;
            for (std::size_t texel = 0; texel < alone.size(); texel += 3) {
                if (alone[texel] != 0.0F || alone[texel + 1] != 0.0F || alone[texel + 2] != 0.0F) {
                    std::copy_n(alone.begin() + static_cast<std::ptrdiff_t>(texel), 3, expected.begin() + static_cast<std::ptrdiff_t>(texel));
                }
            }
        }
        fixture->instanceBounds = boxes;
        PT_EXPECT(ctx, fixture->render(camera, camera).wireframe.texels == expected, std::string(name) + ": boxes together differ from each alone");
    }
}

// A flat quad (2 triangles) in the XY plane, centered at `center`.
std::array<ShadingTriangle, 2> makeQuad(float halfExtent, glm::vec3 center, int instanceIndex) {
    const glm::vec3 normal(0.0F, 0.0F, 1.0F);
    const glm::vec4 tangent(1.0F, 0.0F, 0.0F, 1.0F);
    const glm::vec3 a = center + glm::vec3(-halfExtent, -halfExtent, 0.0F);
    const glm::vec3 b = center + glm::vec3(halfExtent, -halfExtent, 0.0F);
    const glm::vec3 c = center + glm::vec3(halfExtent, halfExtent, 0.0F);
    const glm::vec3 d = center + glm::vec3(-halfExtent, halfExtent, 0.0F);
    ShadingTriangle t0;
    t0.v0 = ShadingVertex{a, normal, glm::vec2(0.0F, 0.0F), tangent};
    t0.v1 = ShadingVertex{b, normal, glm::vec2(1.0F, 0.0F), tangent};
    t0.v2 = ShadingVertex{c, normal, glm::vec2(1.0F, 1.0F), tangent};
    t0.instanceIndex = instanceIndex;
    ShadingTriangle t1;
    t1.v0 = ShadingVertex{a, normal, glm::vec2(0.0F, 0.0F), tangent};
    t1.v1 = ShadingVertex{c, normal, glm::vec2(1.0F, 1.0F), tangent};
    t1.v2 = ShadingVertex{d, normal, glm::vec2(0.0F, 1.0F), tangent};
    t1.instanceIndex = instanceIndex;
    return {t0, t1};
}

// Screen-space extent of one instance's box pixels: count plus the x range they occupy, inverted when the count is 0.
struct BoxPixels {
    int count;
    int minX;
    int maxX;
};

BoxPixels boxPixelsOf(const GBuffer& g, int instanceIndex) {
    BoxPixels found{0, kWidth, -1};
    for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            if (!isBoxColorOf(texelAt(g.wireframe, x, y), instanceIndex)) {
                continue;
            }
            ++found.count;
            found.minX = std::min(found.minX, x);
            found.maxX = std::max(found.maxX, x);
        }
    }
    return found;
}

// Box edges are range-tested against scene geometry, so a solid occluder in front should hide the edges behind it.
PT_CHECK(bounding_box_occlusion, Fast, Exact) {
    ctx.plan(2);
    const ShadingTriangle farMarker = makeTinyTriangle(glm::vec3(-0.5F, -0.5F, -15.0F), 0.05F, 0);
    const ShadingTriangle nearMarker = makeTinyTriangle(glm::vec3(0.5F, 0.5F, -5.0F), 0.05F, 0);
    // Box x/y in [-0.5,0.5], z in [-15,-5] with nothing solid: every edge is eligible.
    const std::unique_ptr<Fixture> open = makeFixture({farMarker, nearMarker}, 1);
    const int unoccluded = boxPixelsOf(open->render(straightOnCamera(), straightOnCamera()), 0).count;
    // An occluder at z=-4, nearer than the near corner at z=-5: its surface becomes the new near face, so those 4 edges stay visible.
    const std::array<ShadingTriangle, 2> occluder = makeQuad(0.5F, glm::vec3(0.0F, 0.0F, -4.0F), 0);
    const std::unique_ptr<Fixture> blocked = makeFixture({farMarker, occluder[0], occluder[1]}, 1);
    const int occluded = boxPixelsOf(blocked->render(straightOnCamera(), straightOnCamera()), 0).count;
    std::cout << "gbuffer_validate: boundingBox -- " << unoccluded << " unoccluded, " << occluded << " occluded pixels\n";
    PT_EXPECT(ctx, unoccluded > 0, "no box edges visible with nothing in front of the box");
    PT_EXPECT(ctx, occluded * 2 < unoccluded, "the occluder did not hide the box edges behind it");
}

// OpenPBR's presence in the G-buffer: an absent occluder shows the surface behind it, a present one hides it, at every pixel.
PT_CHECK(presence_walks_through_cutouts, Fast, Exact) {
    ctx.plan(2);
    const std::array<ShadingTriangle, 2> back = makeQuad(5.0F, glm::vec3(0.0F, 0.0F, -10.0F), 0);
    const std::array<ShadingTriangle, 2> front = makeQuad(5.0F, glm::vec3(0.0F, 0.0F, -5.0F), 1);
    const std::unique_ptr<Fixture> open = makeFixture({back[0], back[1]}, 2);
    const std::unique_ptr<Fixture> cut = makeFixture({back[0], back[1], front[0], front[1]}, 2);
    const GBuffer behind = open->render(straightOnCamera(), straightOnCamera());
    cut->instances[1].material.geometryOpacity = 0.0F;
    const GBuffer absent = cut->render(straightOnCamera(), straightOnCamera());
    cut->instances[1].material.geometryOpacity = 1.0F;
    const GBuffer present = cut->render(straightOnCamera(), straightOnCamera());
    PT_EXPECT(ctx, absent.depth.texels == behind.depth.texels && absent.objectId.texels == behind.objectId.texels,
              "an opacity-0 occluder changed the depth or object ID behind it");
    PT_EXPECT(ctx, present.depth.texels != behind.depth.texels, "an opacity-1 occluder did not hide the surface behind it");
}

// An invisible light is not there to the camera: every lane behind it reads as without it, and it draws no box of its own.
PT_CHECK(camera_looks_past_an_invisible_instance, Fast, Exact) {
    ctx.plan(2);
    const std::array<ShadingTriangle, 2> back = makeQuad(5.0F, glm::vec3(0.0F, 0.0F, -10.0F), 0);
    const std::array<ShadingTriangle, 2> front = makeQuad(1.0F, glm::vec3(0.0F, 0.0F, -5.0F), 1);
    const std::unique_ptr<Fixture> open = makeFixture({back[0], back[1]}, 1);
    const std::unique_ptr<Fixture> lit = makeFixture({back[0], back[1], front[0], front[1]}, 2);
    const GBuffer behind = open->render(straightOnCamera(), straightOnCamera());
    const GBuffer seen = lit->render(straightOnCamera(), straightOnCamera());
    lit->instances[1].visible = false;
    const GBuffer hidden = lit->render(straightOnCamera(), straightOnCamera());
    PT_EXPECT(ctx, hidden.depth.texels == behind.depth.texels && hidden.objectId.texels == behind.objectId.texels &&
                       hidden.wireframe.texels == behind.wireframe.texels,
              "an invisible instance changed the depth, object ID or wireframe and boxes behind it");
    PT_EXPECT(ctx, seen.depth.texels != behind.depth.texels, "the visible instance hid nothing, so the comparison is vacuous");
}

// The pass's row reduction is the Depth lane's own maximum bit for bit, through misses and a fisheye's unimaged corners alike.
PT_CHECK(depth_max_is_the_depth_lanes_maximum, Fast, Exact) {
    ctx.plan(3);
    const std::unique_ptr<Fixture> cluster = makeClusterFixture(ctx);
    for (const Camera& camera : {angledCamera(), fisheyeCamera(220.0F)}) {
        const GBuffer g = cluster->render(camera, camera);
        const float scanned = *std::max_element(g.depth.texels.begin(), g.depth.texels.end());
        PT_EXPECT(ctx, scanned > 0.0F && g.depthMax == scanned,
                  "depthMax " + std::to_string(g.depthMax) + " is not the depth lane's maximum " + std::to_string(scanned));
    }
    // A quad behind the camera: every pixel misses, so there is no span and the published maximum is the cleared 0.
    const std::array<ShadingTriangle, 2> behind = makeQuad(5.0F, glm::vec3(0.0F, 0.0F, 10.0F), 0);
    const GBuffer empty = makeFixture({behind[0], behind[1]}, 1)->render(straightOnCamera(), straightOnCamera());
    PT_EXPECT(ctx, empty.depthMax == 0.0F, "an all-miss frame published depthMax " + std::to_string(empty.depthMax));
}

// One box per instance: two separated quads must draw disjoint boxes, where a single fused box would span both.
PT_CHECK(per_instance_boxes, Fast, Exact) {
    ctx.plan(2);
    // Both at z=-10, where the 35mm lens on 36mm film sees x in about +-5.1, leaving both fully on screen with a clear gap between them.
    const std::array<ShadingTriangle, 2> left = makeQuad(0.5F, glm::vec3(-2.0F, 0.0F, -10.0F), 0);
    const std::array<ShadingTriangle, 2> right = makeQuad(0.5F, glm::vec3(2.0F, 0.0F, -10.0F), 1);
    const std::unique_ptr<Fixture> fixture = makeFixture({left[0], left[1], right[0], right[1]}, 2);
    const GBuffer g = fixture->render(straightOnCamera(), straightOnCamera());
    const BoxPixels leftBox = boxPixelsOf(g, 0);
    const BoxPixels rightBox = boxPixelsOf(g, 1);
    std::cout << "gbuffer_validate: perInstanceBoxes -- instance 0 " << leftBox.count << " px [x " << leftBox.minX << ","
              << leftBox.maxX << "], instance 1 " << rightBox.count << " px [x " << rightBox.minX << "," << rightBox.maxX << "]\n";
    PT_EXPECT(ctx, leftBox.count > 0 && rightBox.count > 0, "an instance drew no box edges in its own false colour");
    PT_EXPECT(ctx, leftBox.maxX < rightBox.minX, "the two boxes overlap in x, expected one box per instance");
}

// Must draw something (not silently empty) but only a thin fraction of hit pixels, not most of the mesh.
void expectThinWireframe(tools::check::Context& ctx, const char* name, const Camera& camera) {
    const std::unique_ptr<Fixture> fixture = makeClusterFixture(ctx);
    const GBuffer g = fixture->render(camera, camera);
    int hitPixels = 0;
    int wirePixels = 0;
    for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            if (texelAt(g.depth, x, y).x > 0.0F) {
                ++hitPixels;
                wirePixels += isWireframeColor(texelAt(g.wireframe, x, y)) ? 1 : 0;
            }
        }
    }
    std::cout << "gbuffer_validate: wireframe " << name << " -- " << wirePixels << " / " << hitPixels << " hit pixels\n";
    PT_EXPECT(ctx, wirePixels > 0, std::string(name) + ": no wireframe pixels drawn");
    PT_EXPECT(ctx, wirePixels * 2 <= hitPixels, std::string(name) + ": wireframe covers over half the hit pixels");
}

// Pinhole poses only: a 220-degree fisheye shrinks these triangles to a few pixels, where most of each lies within a pixel of an edge.
PT_CHECK(wireframe_sanity, Fast, Exact) {
    ctx.plan(4);
    expectThinWireframe(ctx, "straightOn", straightOnCamera());
    expectThinWireframe(ctx, "angled", angledCamera());
}

// A closed cube, each face an n x n grid; each lattice point is shared, so neighbours hold bitwise-identical positions.
std::vector<ShadingTriangle> makeClosedCube(int n, float halfExtent, float jitter, std::mt19937& rng) {
    const int side = n + 1;
    const float cell = 2.0F * halfExtent / static_cast<float>(n);
    std::uniform_real_distribution<float> offset(-jitter, jitter);
    const auto index = [side](glm::ivec3 c) {
        return static_cast<std::size_t>((((c.x * side) + c.y) * side) + c.z);
    };
    std::vector<glm::vec3> lattice(static_cast<std::size_t>(side) * side * side);
    for (int i = 0; i < side; ++i) {
        for (int j = 0; j < side; ++j) {
            for (int k = 0; k < side; ++k) {
                const glm::vec3 jitterOffset(offset(rng), offset(rng), offset(rng));
                lattice[index({i, j, k})] = ((glm::vec3(i, j, k) - (static_cast<float>(n) * 0.5F)) * cell) + jitterOffset;
            }
        }
    }
    std::vector<ShadingTriangle> triangles;
    triangles.reserve(static_cast<std::size_t>(12 * n * n));
    for (int axis = 0; axis < 3; ++axis) {
        const int u = (axis + 1) % 3;
        const int v = (axis + 2) % 3;
        for (const int layer : {0, n}) {
            glm::vec3 normal(0.0F);
            normal[axis] = layer == 0 ? 1.0F : -1.0F;  // facing inward, toward the camera
            const glm::vec4 tangent = tangentFor(normal);
            for (int p = 0; p < n; ++p) {
                for (int q = 0; q < n; ++q) {
                    const auto corner = [&](int du, int dv) {
                        glm::ivec3 c(0);
                        c[axis] = layer;
                        c[u] = p + du;
                        c[v] = q + dv;
                        return ShadingVertex{lattice[index(c)], normal, glm::vec2(du, dv), tangent};
                    };
                    triangles.push_back(ShadingTriangle{corner(0, 0), corner(1, 0), corner(1, 1), 0});
                    triangles.push_back(ShadingTriangle{corner(0, 0), corner(1, 1), corner(0, 1), 0});
                }
            }
        }
    }
    return triangles;
}

int uncoveredPixels(const GBuffer& g) {
    int uncovered = 0;
    for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            uncovered += texelAt(g.depth, x, y).x > 0.0F ? 0 : 1;
        }
    }
    return uncovered;
}

// Pixels past a fisheye's image circle: no ray, so no surface, and no crack either.
int unimagedPixels(const Camera& camera) {
    const Camera::ViewBasis basis = camera.viewBasis(aspectOf(camera));
    int unimaged = 0;
    for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            const glm::vec2 ndc = pixelNdc(camera, x, y);
            unimaged += camera.primaryRay(basis, ndc.x, ndc.y) ? 0 : 1;
        }
    }
    return unimaged;
}

// Watertightness, exact: from inside a closed mesh every imaged pixel must hit, with no oracle and no tolerance.
PT_CHECK(watertight_closed_mesh, Fast, Exact) {
    constexpr int kCells = 16;
    constexpr float kHalfExtent = 5.0F;
    constexpr int kSeededPoses = 8;
    // Any jitter that keeps the origin inside leaves the surface closed around the camera; a quarter cell keeps triangles well-shaped.
    constexpr float kJitter = 0.25F * (2.0F * kHalfExtent / static_cast<float>(kCells));
    std::mt19937 rng(static_cast<std::mt19937::result_type>(ctx.seed()));
    ctx.plan(2 + kSeededPoses);

    const auto expectWatertight = [&](const std::string& pose, const Camera& camera, Fixture& fixture) {
        const int uncovered = uncoveredPixels(fixture.render(camera, camera)) - unimagedPixels(camera);
        std::cout << "gbuffer_validate: watertight " << pose << " -- " << uncovered << " uncovered pixels\n";
        PT_EXPECT(ctx, uncovered == 0, pose + ": pixels uncovered from inside a closed mesh (a crack)");
    };

    const std::unique_ptr<Fixture> regular = makeFixture(makeClosedCube(kCells, kHalfExtent, 0.0F, rng), 1);
    expectWatertight("straightOn", straightOnCamera(), *regular);
    const std::unique_ptr<Fixture> jittered = makeFixture(makeClosedCube(kCells, kHalfExtent, kJitter, rng), 1);
    // A 360-degree fisheye images every direction, so a single frame sweeps the whole enclosing surface.
    const Camera allRound(glm::vec3(0.0F), glm::vec3(0.0F), kFilmBack, 4.0F, 0.1F, 100.0F, 2.8F, 1.0F / 125.0F, 100.0F,
                          Lens{LensProjection::FisheyePolynomial, {}, 360.0F});
    expectWatertight("fisheye360", allRound, *jittered);
    // Every axis over a whole turn: no orientation is singular now, so the poles and every roll are poses like any other.
    std::uniform_real_distribution<float> angle(-180.0F, 180.0F);
    for (int i = 0; i < kSeededPoses; ++i) {
        const glm::vec3 rotation(angle(rng), angle(rng), angle(rng));
        expectWatertight("rotation " + std::to_string(rotation.x) + " " + std::to_string(rotation.y) + " " + std::to_string(rotation.z),
                         Camera(glm::vec3(0.0F), rotation, kFilmBack, 35.0F, 0.1F, 100.0F, 2.8F, 1.0F / 125.0F, 100.0F), *jittered);
    }
}

// A triangle far larger than the view covers every pixel yet shows no wireframe: its edges lie far off-screen.
PT_CHECK(wireframe_ignores_offscreen_edges, Fast, Exact) {
    // Plane z = -10 - 0.3y: every frustum ray meets it in front of the camera, while its y = -1000 vertices sit at z = +290, behind it.
    const glm::vec3 normal = glm::normalize(glm::vec3(0.0F, 0.3F, 1.0F));
    const glm::vec4 tangent = tangentFor(normal);
    const std::unique_ptr<Fixture> fixture = makeFixture(
        {ShadingTriangle{ShadingVertex{glm::vec3(-1000.0F, -1000.0F, 290.0F), normal, glm::vec2(0.0F, 0.0F), tangent},
                         ShadingVertex{glm::vec3(1000.0F, -1000.0F, 290.0F), normal, glm::vec2(1.0F, 0.0F), tangent},
                         ShadingVertex{glm::vec3(0.0F, 1000.0F, -310.0F), normal, glm::vec2(0.0F, 1.0F), tangent}, 0}},
        1);
    fixture->instanceBounds.clear();
    const GBuffer g = fixture->render(straightOnCamera(), straightOnCamera());
    int wirePixels = 0;
    for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            wirePixels += isWireframeColor(texelAt(g.wireframe, x, y)) ? 1 : 0;
        }
    }
    const int uncovered = uncoveredPixels(g);
    std::cout << "gbuffer_validate: off-screen edges -- " << uncovered << " uncovered, " << wirePixels << " wireframe pixels\n";
    ctx.plan(2);
    PT_EXPECT(ctx, uncovered == 0, "the screen-covering triangle left pixels uncovered");
    PT_EXPECT(ctx, wirePixels == 0, "edges far outside the view were drawn as wireframe");
}

// Every input equal, compared bitwise: the two resolutions must agree exactly, not within a tolerance.
bool sameInputs(const OpenPbrInputs<Constant>& a, const OpenPbrInputs<Constant>& b) {
    bool same = true;
    forEachInput([&](const InputSpec&, const auto& x, const auto& y) { same = same && x == y; }, a, b);
    return same;
}

// A value inside the input's specification range, so the lookup's clamp is the identity and the two paths must agree exactly.
float sampleInRange(InputRange range, std::mt19937& rng) {
    std::uniform_real_distribution<float> unit(0.0F, 1.0F);
    switch (range) {
        case InputRange::Unit:
            return unit(rng);
        case InputRange::NonNegative:
            return 4.0F * unit(rng);
        case InputRange::Positive:
            return 0.5F + (2.5F * unit(rng));
        case InputRange::Signed:
            return (2.0F * unit(rng)) - 1.0F;
    }
    return 0.0F;
}

// Every OpenPBR input bound to a 1x1 texture reads its texel to two nested lerps' rounding, 6u, and resolves as the constant it read.
PT_CHECK(constant_inputs_match_unit_textures, Fast, Exact) {
    constexpr int kCases = 256;
    std::mt19937 rng(static_cast<std::mt19937::result_type>(ctx.seed()));
    std::uniform_real_distribution<float> unit(0.0F, 1.0F);
    std::uniform_real_distribution<float> wrappedUv(-4.0F, 4.0F);
    const auto unitTexture = [](const float* value, int channels) {
        return tools::fixtures::makeTexture(1, 1, channels, std::vector<float>(value, value + channels));
    };
    // Bilinear of equal texels is two nested lerps (1 - x)a + xa of 3u each: within 6u = 3 FLT_EPSILON of the texel.
    const auto within = [](glm::vec3 lookup, glm::vec3 texel) {
        return glm::all(glm::lessThanEqual(glm::abs(lookup - texel), 3.0F * std::numeric_limits<float>::epsilon() * glm::abs(texel)));
    };
    ctx.plan(4);
    int inputMismatches = 0;
    int frameMismatches = 0;
    int bumpMismatches = 0;
    int tangentMismatches = 0;
    for (int i = 0; i < kCases; ++i) {
        const glm::vec2 uv(wrappedUv(rng), wrappedUv(rng));
        Material textured;
        Material asRead;
        bool lookupsHold = true;
        forEachInput(
            [&](const InputSpec& spec, auto& texture, auto& read) {
                using T = std::decay_t<decltype(read)>;
                if constexpr (std::is_same_v<T, MaterialInput<float>>) {
                    const float value = sampleInRange(spec.range, rng);
                    texture = unitTexture(&value, pathtracer::gfx::kScalarChannels);
                    const float lookup = pathtracer::gfx::sampleTexture(**std::get_if<TextureHandle>(&texture), uv).r;
                    lookupsHold = lookupsHold && within(glm::vec3(lookup), glm::vec3(value));
                    read = lookup;
                } else {
                    const glm::vec3 value(sampleInRange(spec.range, rng), sampleInRange(spec.range, rng), sampleInRange(spec.range, rng));
                    texture = unitTexture(&value.x, pathtracer::gfx::kRgbChannels);
                    const glm::vec3 lookup = pathtracer::gfx::sampleTexture(**std::get_if<TextureHandle>(&texture), uv);
                    lookupsHold = lookupsHold && within(lookup, value);
                    read = Rgb(lookup);
                }
            },
            textured, asRead);
        const Rgb vertexColour(unit(rng), unit(rng), unit(rng));
        // Shading consumes a lookup exactly as a constant of the value it read: the texture path adds nothing past the filter.
        inputMismatches += lookupsHold && sameInputs(resolveInputs(asRead, uv, {}, vertexColour), resolveInputs(textured, uv, {}, vertexColour)) ? 0 : 1;

        // A 1x1 normal map of the flat encoding (1/2, 1/2, 1) builds the unmapped frame to the lookup's and normalisation's rounding.
        const glm::vec3 normal = glm::normalize(glm::vec3(unit(rng), unit(rng), unit(rng)) - glm::vec3(0.5F));
        glm::vec4 tangent = tangentFor(normal);
        tangent.w = unit(rng) < 0.5F ? -1.0F : 1.0F;
        const ShadingVertex vertex{glm::vec3(0.0F), normal, uv, tangent, vertexColour};
        // Unit edges along the tangent frame, uv advancing one unit along each: a well-conditioned dP/duv for the bump gradient.
        ShadingTriangle triangle{vertex, vertex, vertex, 0};
        triangle.v1.position = glm::vec3(tangent);
        triangle.v1.uv += glm::vec2(1.0F, 0.0F);
        triangle.v2.position = glm::cross(normal, glm::vec3(tangent)) * tangent.w;
        triangle.v2.uv += glm::vec2(0.0F, 1.0F);
        constexpr glm::vec3 kFlatEncoding(0.5F, 0.5F, 1.0F);
        Material mapped;
        mapped.geometryNormal.map = unitTexture(&kFlatEncoding.x, pathtracer::gfx::kRgbChannels);
        const ShadingFrame flat = buildShadingFrame(triangle, vertex, NormalInput{});
        const ShadingFrame viaMap = buildShadingFrame(triangle, vertex, mapped.geometryNormal);
        frameMismatches += glm::all(glm::lessThanEqual(glm::abs(viaMap[2] - flat[2]), glm::vec3(8.0F * std::numeric_limits<float>::epsilon()))) ? 0 : 1;
        // A tangent map's grey (1/2, 1/2) names no direction and keeps the mesh tangent; (1/2, 1) turns it onto the mesh bitangent.
        const auto tangentVia = [&](const glm::vec3& encoding) {
            NormalInput input;
            input.tangent = unitTexture(&encoding.x, pathtracer::gfx::kRgbChannels);
            return buildShadingFrame(triangle, vertex, input)[0];
        };
        const auto near = [](const glm::vec3& a, const glm::vec3& b) {
            return glm::all(glm::lessThanEqual(glm::abs(a - b), glm::vec3(8.0F * std::numeric_limits<float>::epsilon())));
        };
        tangentMismatches += near(tangentVia(glm::vec3(0.5F, 0.5F, 0.5F)), flat[0]) && near(tangentVia(glm::vec3(0.5F, 1.0F, 0.5F)), flat[1]) ? 0 : 1;
        // A constant's B-spline slope is a sum of derivative weights, exactly 0, with sum |w'| <= 1: rounding leaves at most 6u|h|.
        const float height = unit(rng);
        const TextureHandle bump = unitTexture(&height, pathtracer::gfx::kScalarChannels);
        const glm::vec2 slope = pathtracer::gfx::sampleTextureGradient(*bump, uv).dst;
        bumpMismatches += glm::all(glm::lessThanEqual(glm::abs(slope), glm::vec2(3.0F * std::numeric_limits<float>::epsilon() * height))) ? 0 : 1;
    }
    std::cout << "gbuffer_validate: constant vs 1x1 texture over " << kCases << " cases -- " << inputMismatches << " inputs, "
              << frameMismatches << " frame, " << bumpMismatches << " bump, " << tangentMismatches << " tangent mismatches\n";
    PT_EXPECT(ctx, inputMismatches == 0, "a 1x1 texture read past 6u of its texel, or resolved inputs unlike the constants it read");
    PT_EXPECT(ctx, frameMismatches == 0, "a flat-encoded 1x1 normal map tilted the shading normal past rounding");
    PT_EXPECT(ctx, bumpMismatches == 0, "a constant bump texture's slope exceeds the rounding of its exactly-zero derivative weights");
    PT_EXPECT(ctx, tangentMismatches == 0, "a tangent map did not keep the mesh tangent at grey or turn it onto the bitangent at (1/2, 1)");
}

// pcg3d against an independent Python transcription of Jarzynski & Olano's GLSL: a typo in any of its six mixes changes every row.
PT_CHECK(random_checker_pcg3d_reference, Fast, Exact) {
    const std::array<std::pair<glm::uvec3, glm::uvec3>, 4> rows = {{
        {{0U, 0U, 0U}, {0x9BAFD7C6U, 0xA8E88A6BU, 0x3F15482CU}},
        {{1U, 2U, 3U}, {0xFA9F79A6U, 0x48F2F44CU, 0x596F5AB1U}},
        {{99U, 0U, 7U}, {0x78A8071FU, 0x36D3943DU, 0xF98B771BU}},
        {{0xFFFFFFFFU, 12345U, 0x9E3779B9U}, {0x2D64A185U, 0xCD21050CU, 0x8C73CEEFU}},
    }};
    ctx.plan(static_cast<int>(rows.size()));
    for (const auto& [input, expected] : rows) {
        PT_EXPECT(ctx, pcg3d(input) == expected, "pcg3d disagrees with the reference transcription");
    }
}

// One bit per cell, pcg3d of floor(uv / cellSize) wrapped to uint32, negative cells too; unbound, every footprint reads the point.
PT_CHECK(random_checker_is_cellwise, Fast, Exact) {
    constexpr int kCases = 4096;
    std::mt19937 rng(static_cast<std::mt19937::result_type>(ctx.seed()));
    std::uniform_real_distribution<float> sizes(1e-3F, 1.0F);
    std::uniform_int_distribution<int> cells(-1000, 1000);
    std::uniform_real_distribution<float> inCell(0.05F, 0.95F);
    std::uniform_real_distribution<float> levels(0.0F, 1.0F);
    int definitionMismatches = 0;
    int cellMismatches = 0;
    int shadingMismatches = 0;
    int levelMismatches = 0;
    for (int i = 0; i < kCases; ++i) {
        const RandomChecker checker{sizes(rng), static_cast<std::uint32_t>(rng())};
        const glm::ivec2 cell(cells(rng), cells(rng));
        // Centre and points 5% inside a cell: (cell + f) * size / size rounds by far less than that margin, so each stays in its cell.
        const glm::vec2 centre = (glm::vec2(cell) + 0.5F) * checker.cellSize;
        const float value = randomCheckerAt(checker, centre);
        const glm::uvec3 index(static_cast<std::uint32_t>(cell.x), static_cast<std::uint32_t>(cell.y), checker.seed);
        definitionMismatches += value == static_cast<float>(pcg3d(index).x >> 31U) ? 0 : 1;
        cellMismatches += randomCheckerAt(checker, (glm::vec2(cell) + glm::vec2(inCell(rng), inCell(rng))) * checker.cellSize) == value ? 0 : 1;
        Material material;
        material.baseColor = checker;
        material.baseWeight = checker;
        const pathtracer::gfx::TextureFootprint wide{glm::vec2(4.0F * checker.cellSize, 0.0F), glm::vec2(0.0F, 4.0F * checker.cellSize)};
        const OpenPbrInputs<Constant> inputs = resolveInputs(material, centre, wide, Rgb(1.0F));
        shadingMismatches += inputs.baseColor == Rgb(value) && inputs.baseWeight == value ? 0 : 1;
        // The same cells at levels low <= high: a 1 bit reads high and a 0 bit low, through resolveInputs too.
        const float a = levels(rng);
        const float b = levels(rng);
        const RandomChecker levelled{checker.cellSize, checker.seed, std::min(a, b), std::max(a, b)};
        const float expected = value == 1.0F ? levelled.high : levelled.low;
        Material levelledMaterial;
        levelledMaterial.baseColor = levelled;
        const OpenPbrInputs<Constant> levelledInputs = resolveInputs(levelledMaterial, centre, wide, Rgb(1.0F));
        levelMismatches += randomCheckerAt(levelled, centre) == expected && levelledInputs.baseColor == Rgb(expected) ? 0 : 1;
    }
    std::cout << "gbuffer_validate: random checker over " << kCases << " cases -- " << definitionMismatches << " definition, " << cellMismatches
              << " cell, " << shadingMismatches << " shading, " << levelMismatches << " level mismatches\n";
    ctx.plan(4);
    PT_EXPECT(ctx, definitionMismatches == 0, "a random checker cell did not read its index's pcg3d bit, negative cells wrapped to uint32");
    PT_EXPECT(ctx, cellMismatches == 0, "a random checker varied within one cell");
    PT_EXPECT(ctx, shadingMismatches == 0, "resolveInputs did not read an unbound checker's bit at the point");
    PT_EXPECT(ctx, levelMismatches == 0, "a levelled random checker did not read high on a 1 bit and low on a 0 bit");
}

// Bound cells: a footprint of n x n cells reads their mean, one within a cell the hash's bit, and a lobe-shaping input always the bit.
PT_CHECK(random_checker_filters_over_its_footprint, Fast, Exact) {
    constexpr int kCells = 64;
    constexpr int kCases = 1024;
    constexpr float kCellSize = 0.01F;
    // Off the origin and into negative cells, so a pattern laid from the wrong corner reads other bits.
    constexpr glm::ivec2 kFirst(-20, 7);
    const RandomChecker authored{kCellSize, static_cast<std::uint32_t>(ctx.subSeed("filtered-checker")), 0.2F, 0.8F};
    const auto bound = [&](const glm::vec2& lo, const glm::vec2& hi) {
        ShadingVertex v0;
        ShadingVertex v1;
        ShadingVertex v2;
        v0.uv = lo;
        v1.uv = glm::vec2(hi.x, lo.y);
        v2.uv = hi;
        SceneTriangles triangles;
        triangles.world = {ShadingTriangle{v0, v1, v2, 0}};
        Material material;
        material.baseColor = authored;
        material.specularRoughness = authored;
        std::vector<MeshInstance> instances = {MeshInstance{material, glm::mat4(1.0F), ""}};
        bindCheckerCells(instances, triangles);
        return instances[0].material;
    };
    // Half a cell in from each side covers exactly kCells a side.
    const Material material = bound((glm::vec2(kFirst) + 0.5F) * kCellSize, (glm::vec2(kFirst + kCells) - 0.5F) * kCellSize);
    std::mt19937 rng(static_cast<std::mt19937::result_type>(ctx.seed()));
    std::uniform_real_distribution<float> inside(0.0F, static_cast<float>(kCells));
    std::uniform_real_distribution<float> turn(0.0F, 2.0F * std::numbers::pi_v<float>);
    int magnified = 0;
    int shaping = 0;
    for (int i = 0; i < kCases; ++i) {
        const glm::vec2 uv = (glm::vec2(kFirst) + glm::vec2(inside(rng), inside(rng))) * kCellSize;
        const float phi = turn(rng);
        const glm::vec2 axis = kCellSize * glm::vec2(std::cos(phi), std::sin(phi));
        const glm::vec2 across(-axis.y, axis.x);
        const float bit = randomCheckerAt(authored, uv);
        magnified += resolveInputs(material, uv, {0.99F * axis, 0.99F * across}, Rgb(1.0F)).baseColor == Rgb(bit) ? 0 : 1;
        shaping += resolveInputs(material, uv, {8.0F * axis, 8.0F * across}, Rgb(1.0F)).specularRoughness == bit ? 0 : 1;
    }
    // A block of n x n cells at its centre is one texel of MIP level log2(n), whose box filter is the block's own mean.
    float worst = 0.0F;
    for (int n = 2; n <= kCells; n *= 2) {
        for (int y = 0; y < kCells; y += n) {
            for (int x = 0; x < kCells; x += n) {
                float sum = 0.0F;
                for (int cell = 0; cell < n * n; ++cell) {
                    sum += randomCheckerAt(authored, (glm::vec2(kFirst + glm::ivec2(x + (cell % n), y + (cell / n))) + 0.5F) * kCellSize);
                }
                const auto side = static_cast<float>(n);
                const glm::vec2 centre = (glm::vec2(kFirst + glm::ivec2(x, y)) + (0.5F * side)) * kCellSize;
                const pathtracer::gfx::TextureFootprint block{glm::vec2(side * kCellSize, 0.0F), glm::vec2(0.0F, side * kCellSize)};
                worst = std::max(worst, std::abs(resolveInputs(material, centre, block, Rgb(1.0F)).baseColor.r - (sum / (side * side))));
            }
        }
    }
    // The reference sums up to kCells^2 values of at most 0.8, each addition rounding by at most half an ulp of the running sum.
    const float tolerance = 0.5F * std::numeric_limits<float>::epsilon() * static_cast<float>(kCells * kCells);
    const Material vast = bound(glm::vec2(0.0F), glm::vec2(1.0e6F * kCellSize));
    std::cout << "gbuffer_validate: bound checker -- " << magnified << " magnified, " << shaping << " lobe-shaping mismatches, block means within "
              << worst << " of " << tolerance << '\n';
    ctx.plan(4);
    PT_EXPECT(ctx, magnified == 0, "a footprint within one cell did not read the hash's own bit");
    PT_EXPECT(ctx, shaping == 0, "a lobe-shaping checker was averaged before shading");
    PT_EXPECT(ctx, worst <= tolerance, "a block of cells did not read its mean");
    PT_EXPECT(ctx, !std::get<RandomChecker>(vast.baseColor).cells, "a pattern past the texture cache was laid out in full");
}

// Fair, independent bits: fill, horizontal and vertical neighbour agreement, and next-seed agreement are each Binomial(n, 1/2).
PT_CHECK(random_checker_bits_are_fair_and_independent, Fast, Statistical) {
    // The paper's 10 mm cells over a 1 m UV square: n = 10^4 indicators per statistic.
    constexpr std::uint32_t kCells = 100U;
    constexpr float kCellSize = 0.01F;
    const RandomChecker checker{kCellSize, static_cast<std::uint32_t>(ctx.subSeed("random-checker"))};
    const RandomChecker next{kCellSize, checker.seed + 1U};
    const auto bit = [](const RandomChecker& c, std::uint32_t i, std::uint32_t j) {
        return randomCheckerAt(c, (glm::vec2(static_cast<float>(i), static_cast<float>(j)) + 0.5F) * c.cellSize);
    };
    double ones = 0.0;
    double horizontal = 0.0;
    double vertical = 0.0;
    double acrossSeeds = 0.0;
    for (std::uint32_t j = 0; j < kCells; ++j) {
        for (std::uint32_t i = 0; i < kCells; ++i) {
            const float b = bit(checker, i, j);
            ones += b;
            horizontal += b == bit(checker, i + 1U, j) ? 1.0 : 0.0;
            vertical += b == bit(checker, i, j + 1U) ? 1.0 : 0.0;
            acrossSeeds += b == bit(next, i, j) ? 1.0 : 0.0;
        }
    }
    const long long n = static_cast<long long>(kCells) * kCells;
    const std::array<std::pair<const char*, double>, 4> statistics = {
        {{"fill", ones}, {"horizontal agreement", horizontal}, {"vertical agreement", vertical}, {"seed agreement", acrossSeeds}}};
    ctx.plan(static_cast<int>(statistics.size()));
    // Clopper-Pearson: exact coverage of the binomial count, so 1/2 outside it rejects fairness at the per-assertion alpha.
    for (const auto& [name, count] : statistics) {
        const tools::stats::Band band = tools::stats::clopperPearsonBand(std::llround(count), n, ctx.alpha());
        char detail[160];
        std::snprintf(detail, sizeof(detail), "random checker %s %.4f, exact band [%.4f, %.4f] at n = %lld", name, count / static_cast<double>(n),
                      band.lo, band.hi, n);
        std::cout << "  " << detail << '\n';
        PT_EXPECT(ctx, band.contains(0.5), detail);
    }
}

// H = a*u + b*v is linear, so bilinear taps reproduce it and the true surface gradient of h = heightMetres*H is a 3x3 solve per triangle.
PT_CHECK(bump_gradient_is_world_height, Fast, Exact) {
    constexpr int kCases = 256;
    constexpr glm::vec2 kSlopeUv(0.6F, -0.8F);
    // Upper bound of |H| over [0,1]^2, the scale of each bilinear tap's rounding.
    constexpr float kHeightMax = 1.4F;
    // Each extreme texel size on each axis: the slope must not change with resolution, nor with model scale or uv mirroring.
    constexpr std::array<glm::ivec2, 3> kResolutions{{{16, 4096}, {256, 256}, {4096, 16}}};
    std::mt19937 rng(static_cast<std::mt19937::result_type>(ctx.seed()));
    std::uniform_real_distribution<float> unit(0.0F, 1.0F);
    std::uniform_real_distribution<float> signedUnit(-1.0F, 1.0F);
    std::uniform_real_distribution<float> interiorUv(0.2F, 0.8F);
    std::uniform_real_distribution<float> decades(-3.0F, 3.0F);
    ctx.plan(2);
    int failures = 0;
    int mirrored = 0;
    double worstRatio = 0.0;
    for (const glm::ivec2 resolution : kResolutions) {
        std::vector<float> heights(static_cast<std::size_t>(resolution.x) * static_cast<std::size_t>(resolution.y));
        for (int y = 0; y < resolution.y; ++y) {
            for (int x = 0; x < resolution.x; ++x) {
                heights[(static_cast<std::size_t>(y) * static_cast<std::size_t>(resolution.x)) + static_cast<std::size_t>(x)] =
                    glm::dot(kSlopeUv, (glm::vec2(x, y) + 0.5F) / glm::vec2(resolution));
            }
        }
        Material material;
        material.geometryNormal.height =
            tools::fixtures::makeTexture(resolution.x, resolution.y, pathtracer::gfx::kScalarChannels, std::move(heights));
        const glm::dvec2 texel = 1.0 / glm::dvec2(resolution);
        for (int i = 0; i < kCases; ++i) {
            const glm::vec3 normal = glm::normalize(glm::vec3(signedUnit(rng), signedUnit(rng), signedUnit(rng)));
            glm::vec4 tangent = tangentFor(normal);
            tangent.w = unit(rng) < 0.5F ? -1.0F : 1.0F;
            const glm::vec3 bitangent = glm::cross(normal, glm::vec3(tangent));
            const float scale = std::pow(10.0F, decades(rng));
            // In-plane edges at least a quarter as wide as long, so the triangle and its world-space reference stay well conditioned.
            glm::vec2 edge1;
            glm::vec2 edge2;
            do {
                edge1 = glm::vec2(signedUnit(rng), signedUnit(rng));
                edge2 = glm::vec2(signedUnit(rng), signedUnit(rng));
            } while (std::fabs((edge1.x * edge2.y) - (edge1.y * edge2.x)) < 0.25F);
            const glm::vec3 p0 = scale * glm::vec3(signedUnit(rng), signedUnit(rng), signedUnit(rng));
            const auto inPlane = [&](glm::vec2 e) { return p0 + (scale * ((e.x * glm::vec3(tangent)) + (e.y * bitangent))); };
            const auto uvAt = [&] { return glm::vec2(interiorUv(rng), interiorUv(rng)); };
            const ShadingTriangle triangle{ShadingVertex{p0, normal, uvAt(), tangent},
                                           ShadingVertex{inPlane(edge1), normal, uvAt(), tangent},
                                           ShadingVertex{inPlane(edge2), normal, uvAt(), tangent}, 0};
            float u = unit(rng);
            float v = unit(rng);
            if (u + v > 1.0F) {
                u = 1.0F - u;
                v = 1.0F - v;
            }
            material.geometryNormal.heightMetres = scale * signedUnit(rng);
            const glm::vec3 bumped = buildShadingFrame(triangle, interpolateShading(triangle, u, v), material.geometryNormal)[2];

            // Rows e1, e2, n: grad . e_k = dh_k with grad . n = 0, an independent route to the in-plane gradient.
            const glm::dvec3 e1 = glm::dvec3(triangle.v1.position) - glm::dvec3(triangle.v0.position);
            const glm::dvec3 e2 = glm::dvec3(triangle.v2.position) - glm::dvec3(triangle.v0.position);
            const glm::dvec3 n(normal);
            const glm::dmat3 solve = glm::inverse(glm::transpose(glm::dmat3(e1, e2, n)));
            const glm::dvec2 duv1 = glm::dvec2(triangle.v1.uv) - glm::dvec2(triangle.v0.uv);
            const glm::dvec2 duv2 = glm::dvec2(triangle.v2.uv) - glm::dvec2(triangle.v0.uv);
            const auto worldGradient = [&](glm::dvec2 slopeUv) {
                return solve * glm::dvec3(glm::dot(slopeUv, duv1), glm::dot(slopeUv, duv2), 0.0);
            };
            const double strength = material.geometryNormal.heightMetres;
            const glm::dvec3 gradient = worldGradient(strength * glm::dvec2(kSlopeUv));
            const glm::dvec3 expected = glm::normalize(n - gradient);
            mirrored += ((duv1.x * duv2.y) - (duv1.y * duv2.x)) < 0.0 ? 1 : 0;

            // Tap rounding over the 2-texel span, carried to world space by |grad u| and |grad v|; |n - grad| >= 1, so normalize adds none.
            const glm::dvec2 slopeErrorUv = std::abs(strength) * kClosedFormUlps * kEps * kHeightMax / (2.0 * texel);
            const double budget = (slopeErrorUv.x * glm::length(worldGradient({1.0, 0.0}))) +
                                  (slopeErrorUv.y * glm::length(worldGradient({0.0, 1.0}))) +
                                  (kClosedFormUlps * kEps * (1.0 + glm::length(gradient)));
            const double ratio = glm::length(glm::dvec3(bumped) - expected) / budget;
            worstRatio = std::max(worstRatio, ratio);
            failures += ratio <= 1.0 ? 0 : 1;
        }
    }
    const int total = kCases * static_cast<int>(kResolutions.size());
    std::cout << "gbuffer_validate: bump surface gradient over " << total << " cases (" << mirrored << " mirrored uv) -- " << failures
              << " outside the forward-error bound, worst " << worstRatio << " of it\n";
    PT_EXPECT(ctx, failures == 0, "a bumped normal left the closed-form surface gradient of h = heightMetres*H");
    PT_EXPECT(ctx, mirrored > 0 && mirrored < total, "the draw did not cover both uv orientations");
}

// Double-precision pinhole K [R | -R c] (Hartley & Zisserman 2004, eq. 6.8) on homogeneous (p, w): shares no arithmetic with project.
std::optional<glm::dvec2> pinholeNdc(const Camera& camera, const glm::dvec4& point) {
    const Camera::ViewBasis basis = camera.viewBasis(aspectOf(camera));
    const glm::dmat3 worldToView =
        glm::transpose(glm::dmat3(glm::dvec3(basis.right), glm::dvec3(basis.up), glm::dvec3(basis.forward)));
    const glm::dvec3 view = worldToView * (glm::dvec3(point) - (point.w * glm::dvec3(camera.position())));
    if (!(view.z > 0.0)) {
        return std::nullopt;
    }
    return glm::dvec2(view.x / (view.z * static_cast<double>(basis.halfWidth)), view.y / (view.z * static_cast<double>(basis.halfHeight)));
}

// Double-precision equidistant fisheye, r = f * theta (Kannala & Brandt 2006 with k = 0): the closed form, independent of project.
std::optional<glm::dvec2> equidistantNdc(const Camera& camera, const glm::dvec4& point) {
    const Camera::ViewBasis basis = camera.viewBasis(aspectOf(camera));
    const glm::dvec3 view = glm::dvec3(point) - (point.w * glm::dvec3(camera.position()));
    const glm::dvec2 lateral(glm::dot(view, glm::dvec3(basis.right)), glm::dot(view, glm::dvec3(basis.up)));
    const double theta = std::atan2(glm::length(lateral), glm::dot(view, glm::dvec3(basis.forward)));
    if (theta > static_cast<double>(basis.maxThetaRadians)) {
        return std::nullopt;
    }
    const double radiusMm = static_cast<double>(basis.focalLengthMm) * theta;
    return radiusMm * glm::normalize(lateral) / glm::dvec2(basis.halfWidthMm, basis.halfHeightMm);
}

// Double-precision lat-long: longitude pi x and latitude pi y / 2 on the camera frame, by atan2 alone, independent of lat_long.h.
std::optional<glm::dvec2> latLongNdc(const Camera& camera, const glm::dvec4& point) {
    const Camera::ViewBasis basis = camera.viewBasis(aspectOf(camera));
    const glm::dvec3 view = glm::dvec3(point) - (point.w * glm::dvec3(camera.position()));
    if (view == glm::dvec3(0.0)) {
        return std::nullopt;
    }
    const double right = glm::dot(view, glm::dvec3(basis.right));
    const double forward = glm::dot(view, glm::dvec3(basis.forward));
    const double latitude = std::atan2(glm::dot(view, glm::dvec3(basis.up)), std::hypot(right, forward));
    return glm::dvec2(std::atan2(right, forward) / std::numbers::pi, latitude / (0.5 * std::numbers::pi));
}

std::optional<glm::dvec2> oracleNdc(const Camera& camera, const glm::dvec4& point) {
    switch (camera.lens().projection) {
        case LensProjection::FisheyePolynomial:
            return equidistantNdc(camera, point);
        case LensProjection::Omnidirectional:
            return latLongNdc(camera, point);
        case LensProjection::Rectilinear:
        case LensProjection::Count:
            break;
    }
    return pinholeNdc(camera, point);
}

// Relative condition number: the pinhole divides by a depth formed by cancellation, |view| / |depth|; the fisheye's atan2 is 1.
double projectionCondition(const Camera& camera, const glm::dvec4& point) {
    const glm::dvec3 view = glm::dvec3(point) - (point.w * glm::dvec3(camera.position()));
    switch (camera.lens().projection) {
        case LensProjection::FisheyePolynomial:
            return 1.0;
        // Longitude is atan2 of the horizontal components, whose length is |view| sin(colatitude): it degrades as 1/sin at a pole.
        case LensProjection::Omnidirectional:
            return glm::length(view) / std::hypot(glm::dot(view, glm::dvec3(camera.viewBasis(aspectOf(camera)).right)),
                                                  glm::dot(view, glm::dvec3(camera.forward())));
        case LensProjection::Rectilinear:
        case LensProjection::Count:
            break;
    }
    return glm::length(view) / std::abs(glm::dot(view, glm::dvec3(camera.forward())));
}

// The oracle's motion at (x, y) and its float budget: two projections, each 16 ulps of its NDC magnitude times its conditioning.
struct OracleMotion {
    glm::dvec2 motion;
    double budgetPx;
};

// From the producer's own hit point, else its pixel-centre ray direction at infinity, in double.
OracleMotion oracleMotion(const GBuffer& g, const Camera& camera, const Camera& previous, int x, int y) {
    const glm::dvec2 frame(frameOf(camera));
    const double unitBudgetPx = kClosedFormUlps * kEps * 0.5 * frame.x;
    const glm::vec2 ndc = pixelNdc(camera, x, y);
    const std::optional<Ray> ray = camera.primaryRay(camera.viewBasis(aspectOf(camera)), ndc.x, ndc.y);
    if (!ray) {
        return {glm::dvec2(0.0), 0.0};
    }
    const bool hit = texelAt(g.depth, x, y).x > 0.0F;
    const glm::dvec4 point = hit ? glm::dvec4(glm::dvec3(texelAt(g.worldPos, x, y)), 1.0) : glm::dvec4(glm::dvec3(ray->dir), 0.0);
    const std::optional<glm::dvec2> now = oracleNdc(camera, point);
    const std::optional<glm::dvec2> before = oracleNdc(previous, point);
    if (!now || !before) {
        return {glm::dvec2(0.0), 0.0};
    }
    // A pinhole far off its axis images at |ndc| >> 1, and its float rounding grows with it: the budget is relative, floored at 1.
    const auto magnitude = [](glm::dvec2 v) { return std::max({1.0, std::abs(v.x), std::abs(v.y)}); };
    const double budget = unitBudgetPx * ((magnitude(*now) * projectionCondition(camera, point)) +
                                          (magnitude(*before) * projectionCondition(previous, point)));
    glm::dvec2 motion = *now - *before;
    // Both views lat-long: ndc x lives on a circle of circumference 2, and the motion is the shorter arc of it.
    if (wrapsHorizontally(camera.lens().projection) && wrapsHorizontally(previous.lens().projection)) {
        motion.x = std::remainder(motion.x, 2.0);
    }
    return {motion * glm::dvec2(0.5 * frame.x, -0.5 * frame.y), budget};
}

glm::vec2 motionAt(const GBuffer& g, int x, int y) {
    return glm::vec2(texelAt(g.motionVector, x, y));
}

int nonZeroMotion(const GBuffer& g) {
    int nonZero = 0;
    for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            nonZero += motionAt(g, x, y) == glm::vec2(0.0F) ? 0 : 1;
        }
    }
    return nonZero;
}

// Same camera both sides: one projection of one point twice, so every pixel, hit or miss, reads zero bitwise rather than nearly.
PT_CHECK(motion_vector_is_exactly_zero_for_an_unmoved_camera, Fast, Exact) {
    const std::unique_ptr<Fixture> fixture = makeClusterFixture(ctx);
    ctx.plan(9);
    for (const Camera& camera : {angledCamera(), fisheyeCamera(220.0F), omnidirectionalCamera()}) {
        const GBuffer g = fixture->render(camera, camera);
        const int misses = uncoveredPixels(g);
        PT_EXPECT(ctx, misses > 0, "the pose shows no environment, so the w = 0 path went unexercised");
        PT_EXPECT(ctx, misses < kWidth * kHeight, "the pose shows no geometry, so the w = 1 path went unexercised");
        PT_EXPECT(ctx, nonZeroMotion(g) == 0, std::to_string(nonZeroMotion(g)) + " pixels moved although the camera did not");
    }
}

// The worst error in units of each pixel's own budget, so 1 is the bound wherever the motion's magnitude puts it.
double worstMotionError(const GBuffer& g, const Camera& camera, const Camera& previous) {
    double worst = 0.0;
    for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            const OracleMotion oracle = oracleMotion(g, camera, previous, x, y);
            const glm::dvec2 error = glm::abs(glm::dvec2(motionAt(g, x, y)) - oracle.motion);
            const double largest = std::max(error.x, error.y);
            worst = std::max(worst, largest == 0.0 ? 0.0 : largest / oracle.budgetPx);
        }
    }
    return worst;
}

// Rotation, translation, both, zoom and lens toggles against the double oracle at every pixel, on both lattices.
PT_CHECK(motion_vector_matches_the_oracle, Fast, Exact) {
    const std::unique_ptr<Fixture> fixture = makeClusterFixture(ctx);
    const Lens equidistant{LensProjection::FisheyePolynomial, {}, 180.0F};
    const std::array<std::tuple<const char*, Camera, Camera>, 17> cases{{
        {"pinhole rotation", angledCamera(), angledCamera(glm::vec3(0.0F), glm::vec3(-2.0F, 3.0F, 0.0F))},
        {"pinhole roll", angledCamera(), angledCamera(glm::vec3(0.0F), glm::vec3(0.0F, 0.0F, 3.0F))},
        {"pinhole translation", angledCamera(), angledCamera(glm::vec3(0.3F, -0.2F, 0.5F))},
        {"pinhole rotation+translation", angledCamera(), angledCamera(glm::vec3(-0.4F, 0.1F, 0.25F), glm::vec3(1.5F, -4.0F, 2.0F))},
        {"pinhole zoom", angledCamera(), angledCamera(glm::vec3(0.0F), glm::vec3(0.0F), 50.0F)},
        {"pinhole from an equidistant fisheye", angledCamera(),
         Camera(glm::vec3(3.0F, 2.0F, 1.0F), glm::vec3(-10.0F, 20.0F, 0.0F), kFilmBack, 8.0F, 0.1F, 100.0F, 2.8F, 1.0F / 125.0F, 100.0F,
                equidistant)},
        {"fisheye rotation", fisheyeCamera(220.0F), fisheyeCamera(220.0F, glm::vec3(0.0F), glm::vec3(0.0F, 4.0F, 0.0F))},
        {"fisheye roll", fisheyeCamera(220.0F), fisheyeCamera(220.0F, glm::vec3(0.0F), glm::vec3(0.0F, 0.0F, 4.0F))},
        {"fisheye translation", fisheyeCamera(220.0F), fisheyeCamera(220.0F, glm::vec3(0.2F, 0.1F, -0.3F))},
        {"fisheye from a pinhole", fisheyeCamera(220.0F),
         Camera(glm::vec3(0.5F, -0.5F, -8.0F), glm::vec3(5.0F, 15.0F, 0.0F), kFilmBack, 35.0F, 0.1F, 100.0F, 2.8F, 1.0F / 125.0F, 100.0F)},
        {"lat-long rotation", omnidirectionalCamera(), omnidirectionalCamera(glm::vec3(0.0F), glm::vec3(0.0F, 4.0F, 0.0F))},
        {"lat-long roll", omnidirectionalCamera(), omnidirectionalCamera(glm::vec3(0.0F), glm::vec3(0.0F, 0.0F, 4.0F))},
        {"lat-long translation", omnidirectionalCamera(), omnidirectionalCamera(glm::vec3(0.2F, 0.1F, -0.3F))},
        {"lat-long from a fisheye", omnidirectionalCamera(), fisheyeCamera(220.0F)},
        {"hexagonal pinhole rotation+translation", hexagonal(angledCamera()),
         hexagonal(angledCamera(glm::vec3(-0.4F, 0.1F, 0.25F), glm::vec3(1.5F, -4.0F, 2.0F)))},
        {"hexagonal fisheye translation", hexagonal(fisheyeCamera(220.0F)), hexagonal(fisheyeCamera(220.0F, glm::vec3(0.2F, 0.1F, -0.3F)))},
        {"hexagonal lat-long roll", hexagonal(omnidirectionalCamera()),
         hexagonal(omnidirectionalCamera(glm::vec3(0.0F), glm::vec3(0.0F, 0.0F, 4.0F)))},
    }};
    ctx.plan(static_cast<int>(cases.size()));
    for (const auto& [name, camera, previous] : cases) {
        const double worst = worstMotionError(fixture->render(camera, previous), camera, previous);
        std::cout << "gbuffer_validate: motion " << name << " -- worst " << worst << " of budget\n";
        PT_EXPECT(ctx, worst <= 1.0, std::string(name) + ": worst motion error " + std::to_string(worst) + " of budget");
    }
}

// A level camera's yaw shifts every lat-long direction by one longitude, so each miss moves by the same pixels, the seam included.
PT_CHECK(motion_vector_takes_the_short_way_across_the_seam, Fast, Exact) {
    const std::unique_ptr<Fixture> fixture = makeClusterFixture(ctx);
    ctx.plan(3);
    constexpr float kYawStepDegrees = 4.0F;
    const Lens latLong{LensProjection::Omnidirectional};
    const Camera camera(glm::vec3(0.5F, -0.5F, -8.0F), glm::vec3(0.0F, 15.0F, 0.0F), kFilmBack, 8.0F, 0.1F, 100.0F, 2.8F, 1.0F / 125.0F,
                        100.0F, latLong);
    const Camera previous(glm::vec3(0.5F, -0.5F, -8.0F), glm::vec3(0.0F, 15.0F - kYawStepDegrees, 0.0F), kFilmBack, 8.0F, 0.1F, 100.0F,
                          2.8F, 1.0F / 125.0F, 100.0F, latLong);
    const GBuffer g = fixture->render(camera, previous);
    // Turning left by the step moves a fixed direction right by step / 360 of the width; float yaw and atan2 round to 16 ulps of a turn.
    const double expected = static_cast<double>(kYawStepDegrees) / 360.0 * kWidth;
    const double budget = static_cast<double>(kClosedFormUlps) * kEps * kWidth;
    int seamMisses = 0;
    int departures = 0;
    for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            if (texelAt(g.depth, x, y).x > 0.0F) {
                continue;
            }
            seamMisses += x < expected + 1.0 ? 1 : 0;
            departures += std::abs(static_cast<double>(motionAt(g, x, y).x) - expected) > budget ? 1 : 0;
        }
    }
    PT_EXPECT(ctx, seamMisses > 0, "no environment pixel lay where its previous image was across the seam");
    PT_EXPECT(ctx, departures == 0, std::to_string(departures) + " environment pixels moved other than by the yaw step");
    PT_EXPECT(ctx, g.wrapsHorizontally, "the G-buffer does not record that its lens wraps, so its display would clamp at the seam");
}

// Translation leaves the plane at infinity fixed (w = 0 drops the camera centre), so every miss reads zero bitwise while hits move.
PT_CHECK(motion_vector_holds_the_sky_still_under_translation, Fast, Exact) {
    const std::unique_ptr<Fixture> fixture = makeClusterFixture(ctx);
    ctx.plan(4);
    for (const auto& [camera, previous] : {std::pair{angledCamera(), angledCamera(glm::vec3(0.3F, -0.2F, 0.5F))},
                                           std::pair{fisheyeCamera(220.0F), fisheyeCamera(220.0F, glm::vec3(0.2F, 0.1F, -0.3F))}}) {
        const GBuffer g = fixture->render(camera, previous);
        int movedMisses = 0;
        int movedHits = 0;
        for (int y = 0; y < kHeight; ++y) {
            for (int x = 0; x < kWidth; ++x) {
                const bool moved = motionAt(g, x, y) != glm::vec2(0.0F);
                (texelAt(g.depth, x, y).x > 0.0F ? movedHits : movedMisses) += moved ? 1 : 0;
            }
        }
        PT_EXPECT(ctx, movedMisses == 0, std::to_string(movedMisses) + " environment pixels moved under a pure translation");
        PT_EXPECT(ctx, movedHits > 0, "no surface moved under a translation");
    }
}

// Turned half a revolution, the previous view faces away from everything this one sees: no image point exists, so motion reads zero.
PT_CHECK(motion_vector_is_zero_where_the_previous_view_has_no_image, Fast, Exact) {
    const std::unique_ptr<Fixture> fixture = makeClusterFixture(ctx);
    ctx.plan(1);
    const Camera previous(glm::vec3(0.0F), glm::vec3(0.0F, 180.0F, 0.0F), kFilmBack, 35.0F, 0.1F, 100.0F, 2.8F, 1.0F / 125.0F, 100.0F);
    const int nonZero = nonZeroMotion(fixture->render(straightOnCamera(), previous));
    PT_EXPECT(ctx, nonZero == 0, std::to_string(nonZero) + " pixels were given motion from a view that cannot see them");
}

}  // namespace

// Igehy's transfer against plane geometry: a facing plane maps a direction step to t times it, a plane tilted by 60 degrees twice that.
PT_CHECK(primary_hit_footprint_is_the_plane_transfer, Fast, Exact) {
    constexpr float kDistance = 5.0F;
    constexpr float kStep = 1.0e-3F;  // radians per footprint axis
    constexpr float kUvPerMetre = 3.0F;
    const Ray ray{glm::vec3(0.0F), glm::vec3(0.0F, 0.0F, -1.0F), 0.0F, 100.0F};
    const glm::mat2x3 dirFootprint(glm::vec3(kStep, 0.0F, 0.0F), glm::vec3(0.0F, kStep, 0.0F));
    ctx.plan(4);
    for (const float tiltDegrees : {0.0F, 60.0F}) {
        // Tilted about y: the footprint's x step runs along along = (cos a, 0, -sin a), foreshortened by 1/cos a; y stays t * step.
        const float tilt = glm::radians(tiltDegrees);
        const glm::vec3 along(std::cos(tilt), 0.0F, -std::sin(tilt));
        const glm::vec3 up(0.0F, 1.0F, 0.0F);
        const glm::vec3 hit(0.0F, 0.0F, -kDistance);
        // uv is affine in (along, up) at kUvPerMetre, through a sheared second edge so the Gram solve is not diagonal.
        const auto corner = [&](float a, float b) {
            return ShadingVertex{hit + (a * along) + (b * up), glm::cross(along, up), kUvPerMetre * glm::vec2(a, b),
                                 glm::vec4(along, 1.0F)};
        };
        const ShadingTriangle triangle{corner(0.0F, 0.0F), corner(1.0F, 0.0F), corner(1.0F, 1.0F), 0};
        const pathtracer::gfx::TextureFootprint footprint = primaryHitFootprint(triangle, ray, kDistance, dirFootprint);
        const glm::vec2 expectedDx(kUvPerMetre * kDistance * kStep / std::cos(tilt), 0.0F);
        const glm::vec2 expectedDy(0.0F, kUvPerMetre * kDistance * kStep);
        // Edges (1,0) and (1,1): Gram condition (3 + sqrt 5) / (3 - sqrt 5) ~ 6.9 over ~20 roundings of u = eps/2, 7 * 20 u = 70 eps.
        const float bound = 70.0F * std::numeric_limits<float>::epsilon() * glm::length(expectedDx);
        const float error = std::max(glm::length(footprint.dx - expectedDx), glm::length(footprint.dy - expectedDy));
        char detail[160];
        std::snprintf(detail, sizeof(detail), "tilt %.0f: footprint is %.3g from the plane's foreshortened step, over %.3g",
                      static_cast<double>(tiltDegrees), static_cast<double>(error), static_cast<double>(bound));
        PT_EXPECT(ctx, error <= bound, detail);
        // A cone kDistance * kStep wide covers the same square: across -z its axes are x and -y, so each step keeps its length.
        const pathtracer::gfx::TextureFootprint cone = coneHitFootprint(triangle, ray, kDistance * kStep);
        const float coneError = std::max(glm::length(glm::abs(cone.dx) - expectedDx), glm::length(glm::abs(cone.dy) - expectedDy));
        std::snprintf(detail, sizeof(detail), "tilt %.0f: cone footprint is %.3g from the plane's foreshortened step, over %.3g",
                      static_cast<double>(tiltDegrees), static_cast<double>(coneError), static_cast<double>(bound));
        PT_EXPECT(ctx, coneError <= bound, detail);
    }
}

PT_CHECK(mean_curvature_fits_the_sphere_and_plane, Fast, Exact) {
    constexpr float kRadius = 2.0F;
    // The sphere's octant: vertex normals p / R, so dn = e / R along every edge and dn/dp = I / R exactly.
    const auto octant = [&](float normalSign) {
        const auto corner = [&](const glm::vec3& axis) {
            return ShadingVertex{kRadius * axis, normalSign * axis, glm::vec2(0.0F), glm::vec4(1.0F, 0.0F, 0.0F, 1.0F)};
        };
        return ShadingTriangle{corner({1.0F, 0.0F, 0.0F}), corner({0.0F, 1.0F, 0.0F}), corner({0.0F, 0.0F, 1.0F}), 0};
    };
    // Edges at 60 degrees give a Gram condition of 3, over ~20 roundings of u = eps/2: 30 eps of 1/R.
    const float bound = 30.0F * std::numeric_limits<float>::epsilon() / kRadius;
    const float outward = meanCurvature(octant(1.0F));
    const float inward = meanCurvature(octant(-1.0F));
    ShadingTriangle flat = octant(1.0F);
    const glm::vec3 faceNormal = glm::normalize(glm::vec3(1.0F));
    flat.v0.normal = flat.v1.normal = flat.v2.normal = faceNormal;
    const float plane = meanCurvature(flat);
    ctx.plan(3);
    char detail[160];
    std::snprintf(detail, sizeof(detail), "outward normals: H %.9g, expected 1/R = %.9g within %.3g", static_cast<double>(outward),
                  static_cast<double>(1.0F / kRadius), static_cast<double>(bound));
    PT_EXPECT(ctx, std::abs(outward - (1.0F / kRadius)) <= bound, detail);
    std::snprintf(detail, sizeof(detail), "inward normals: H %.9g, expected -1/R = %.9g within %.3g", static_cast<double>(inward),
                  static_cast<double>(-1.0F / kRadius), static_cast<double>(bound));
    PT_EXPECT(ctx, std::abs(inward + (1.0F / kRadius)) <= bound, detail);
    // Equal normals leave every dn exactly zero, so the trace and H are exactly zero.
    std::snprintf(detail, sizeof(detail), "equal normals: H %.9g, expected exactly 0", static_cast<double>(plane));
    PT_EXPECT(ctx, plane == 0.0F, detail);
}

PT_CHECK_MAIN("gbuffer")
