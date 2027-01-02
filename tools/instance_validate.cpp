// Correctness check for instancing: copies against their triangles written out, the shapes primitives_mesh writes, and the scene of them.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <numbers>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <nlohmann/json.hpp>

#include "check.h"
#include "gltf_writer.h"
#include "pathtracer/config/scene_config.h"
#include "pathtracer/scene/embree_accel.h"
#include "pathtracer/scene/gbuffer_shading.h"
#include "pathtracer/scene/material_binding.h"
#include "pathtracer/scene/shading_scene.h"
#include "primitives_mesh.h"

namespace {

using pathtracer::scene::AabbBounds;
using pathtracer::scene::EmbreeAccel;
using pathtracer::scene::Hit;
using pathtracer::scene::makeCopy;
using pathtracer::scene::MeshCopy;
using pathtracer::scene::Ray;
using pathtracer::scene::SceneGeometry;
using pathtracer::scene::SceneTriangles;
using pathtracer::scene::ShadingTriangle;
using pathtracer::scene::ShadingVertex;
using pathtracer::scene::SharedMesh;
using pathtracer::scene::SurfaceTriangle;
using pathtracer::scene::TriangleRef;

constexpr auto kEveryInstance = [](int) { return true; };

SharedMesh sharedOf(const tools::GltfPrimitive& source) {
    std::vector<ShadingVertex> vertices;
    for (std::size_t i = 0; i < source.positions.size(); ++i) {
        vertices.push_back(ShadingVertex{source.positions[i], source.normals[i], source.uvs[i], source.tangents[i]});
    }
    std::vector<glm::uvec3> triangles;
    for (std::size_t i = 0; i < source.indices.size(); i += 3) {
        triangles.emplace_back(source.indices[i], source.indices[i + 1], source.indices[i + 2]);
    }
    return {std::move(vertices), std::move(triangles)};
}

template <typename Rng>
glm::vec3 randomDirection(Rng& rng) {
    std::normal_distribution<float> gauss;
    return glm::normalize(glm::vec3(gauss(rng), gauss(rng), gauss(rng)));
}

// Any rotation, then per-axis scales spread over 2^-spread to 2^spread, mirrored half the time.
template <typename Rng>
glm::mat3 randomLinear(Rng& rng, float spread) {
    std::uniform_real_distribution<float> exponent(-spread, spread);
    std::uniform_real_distribution<float> turn(0.0F, 2.0F * std::numbers::pi_v<float>);
    glm::vec3 scale(std::exp2(exponent(rng)), std::exp2(exponent(rng)), std::exp2(exponent(rng)));
    scale.x = rng() % 2 == 0 ? scale.x : -scale.x;
    // A turn before the scale too, so the axes it stretches are not the mesh's own.
    const glm::mat4 before = glm::rotate(glm::mat4(1.0F), turn(rng), randomDirection(rng));
    const glm::mat4 after = glm::rotate(glm::mat4(1.0F), turn(rng), randomDirection(rng));
    return glm::mat3(after) * glm::mat3(glm::scale(glm::mat4(1.0F), scale)) * glm::mat3(before);
}

glm::mat4 placedAt(const glm::mat3& linear, const glm::vec3& translation) {
    glm::mat4 matrix(linear);
    matrix[3] = glm::vec4(translation, 1.0F);
    return matrix;
}

std::optional<EmbreeAccel> accelOf(const SceneTriangles& scene) {
    std::vector<pathtracer::scene::Triangle> world;
    for (const ShadingTriangle& tri : scene.world) {
        world.push_back({tri.v0.position, tri.v1.position, tri.v2.position});
    }
    return EmbreeAccel::build(std::move(world), {}, scene.meshes, scene.copies);
}

// The nearest hit by a double-precision Cramer's solve of every triangle, and how near the ray passes to an edge as a barycentric weight.
struct Reference {
    double t = std::numeric_limits<double>::infinity();
    TriangleRef triangle;
    double edgeMargin = std::numeric_limits<double>::infinity();
};

Reference nearestOf(const std::vector<std::pair<TriangleRef, SurfaceTriangle>>& triangles, const Ray& ray) {
    Reference nearest;
    const glm::dvec3 o(ray.origin);
    const glm::dvec3 d(ray.dir);
    for (const auto& [ref, tri] : triangles) {
        const glm::dvec3 p0(tri.v0.position);
        const glm::dvec3 e1 = glm::dvec3(tri.v1.position) - p0;
        const glm::dvec3 e2 = glm::dvec3(tri.v2.position) - p0;
        const glm::dvec3 p = glm::cross(d, e2);
        const double determinant = glm::dot(e1, p);
        const double u = glm::dot(o - p0, p) / determinant;
        const glm::dvec3 q = glm::cross(o - p0, e1);
        const double v = glm::dot(d, q) / determinant;
        const double t = glm::dot(e2, q) / determinant;
        const double inside = std::min({u, v, 1.0 - u - v});
        if (t > 0.0) {
            nearest.edgeMargin = std::min(nearest.edgeMargin, std::abs(inside));
        }
        if (inside >= 0.0 && t > 0.0 && t < nearest.t) {
            nearest.t = t;
            nearest.triangle = ref;
        }
    }
    return nearest;
}

// Turned, unevenly scaled and mirrored copies among baked triangles: the same hit, face, place and shadow as each triangle solved alone.
PT_CHECK(copies_trace_as_their_triangles, Fast, Exact) {
    std::mt19937 rng(static_cast<std::mt19937::result_type>(ctx.seed()));
    constexpr int kCopies = 24;
    constexpr int kRays = 20000;
    std::uniform_real_distribution<float> place(-6.0F, 6.0F);
    SceneTriangles scene;
    scene.meshes = {std::make_shared<const SharedMesh>(sharedOf(tools::primitives::makeSphere(2))),
                    std::make_shared<const SharedMesh>(sharedOf(tools::primitives::makeTorus({12, 6, 0.4})))};
    for (int i = 0; i < kCopies; ++i) {
        const glm::mat4 matrix = placedAt(randomLinear(rng, 1.5F), {place(rng), place(rng), place(rng)});
        scene.copies.push_back(makeCopy(i % 2, i, matrix).value());
    }
    // The last copy written out instead, so both kinds of geometry share one BVH.
    std::vector<ShadingTriangle> baked;
    scene.forEach([](int instance) { return instance == kCopies - 1; }, [&](TriangleRef, const SurfaceTriangle& tri) { baked.push_back(tri); });
    scene.world = std::move(baked);
    scene.copies.pop_back();
    std::vector<std::pair<TriangleRef, SurfaceTriangle>> triangles;
    scene.forEach(kEveryInstance, [&](TriangleRef ref, const SurfaceTriangle& tri) { triangles.emplace_back(ref, tri); });
    const std::optional<EmbreeAccel> accel = accelOf(scene);
    ctx.plan(5);
    PT_EXPECT(ctx, accel.has_value() && static_cast<long long>(triangles.size()) == scene.placedCount(), "the scene did not build in full");
    if (!accel) {
        return;
    }
    // A float test of an edge errs by about its own precision over the triangle's extent: within 1e-4 either answer is a rounding.
    constexpr double kEdgeMargin = 1e-4;
    constexpr double kRelative = 1e-4;
    int excused = 0;
    int mismatches = 0;
    int copyHits = 0;
    double worstPlace = 0.0;
    for (int i = 0; i < kRays; ++i) {
        const glm::vec3 origin = 12.0F * randomDirection(rng);
        const glm::vec3 target(place(rng), place(rng), place(rng));
        const Ray ray{origin, glm::normalize(target - origin), 0.0F, std::numeric_limits<float>::infinity()};
        const Reference reference = nearestOf(triangles, ray);
        if (reference.edgeMargin < kEdgeMargin) {
            ++excused;
            continue;
        }
        const std::optional<Hit> hit = accel->intersect(ray);
        const bool hits = std::isfinite(reference.t);
        bool agree = hit.has_value() == hits && accel->occluded(ray) == hits;
        if (agree && hit) {
            const TriangleRef ref = hit->triangle();
            agree = ref.index == reference.triangle.index && ref.copy == reference.triangle.copy &&
                    std::abs(hit->t - reference.t) <= kRelative * reference.t &&
                    hit->front == (glm::dot(ray.dir, pathtracer::scene::geometricNormalOf(scene.at(ref))) < 0.0F);
            // u and v must name the same point in world space, mirrored copies' included.
            const glm::vec3 position = pathtracer::scene::interpolateShading(scene.at(ref), hit->u, hit->v).position;
            worstPlace = std::max(worstPlace, static_cast<double>(glm::length(position - (ray.origin + (hit->t * ray.dir)))) / reference.t);
            copyHits += ref.copy >= 0 ? 1 : 0;
        }
        mismatches += agree ? 0 : 1;
    }
    char detail[192];
    std::snprintf(detail, sizeof(detail), "%d of %d rays mismatched, %d edge rays excused, %d hit copies, worst place %.2e of t", mismatches,
                  kRays - excused, excused, copyHits, worstPlace);
    PT_EXPECT(ctx, mismatches == 0, detail);
    PT_EXPECT(ctx, worstPlace <= kRelative, detail);
    PT_EXPECT(ctx, copyHits > kRays / 10, detail);
    PT_EXPECT(ctx, excused * 20 < kRays, detail);
}

// A ray spawned off a copy never meets the face it left, at any scale, shear or distance from the origin; without the bound some do.
PT_CHECK(spawned_rays_clear_their_copy, Fast, Exact) {
    std::mt19937 rng(static_cast<std::mt19937::result_type>(ctx.seed()));
    constexpr int kPlacements = 400;
    constexpr int kRaysEach = 500;
    std::uniform_real_distribution<float> unit(0.0F, 1.0F);
    const auto sphere = std::make_shared<const SharedMesh>(sharedOf(tools::primitives::makeSphere(3)));
    long long spawned = 0;
    long long met = 0;
    long long metUnbounded = 0;
    for (const float scale : {1e-4F, 1.0F, 1e4F}) {
        for (const float distance : {0.0F, 10.0F, 1e5F}) {
            for (int p = 0; p < kPlacements / 9; ++p) {
                SceneTriangles scene;
                scene.meshes = {sphere};
                const glm::mat3 linear = randomLinear(rng, 2.0F) * scale;
                scene.copies.push_back(makeCopy(0, 0, placedAt(linear, scale * distance * randomDirection(rng))).value());
                const std::optional<EmbreeAccel> accel = accelOf(scene);
                if (!accel) {
                    continue;
                }
                for (int r = 0; r < kRaysEach; ++r) {
                    const TriangleRef ref{static_cast<int>(rng() % sphere->triangles.size()), 0};
                    const SurfaceTriangle tri = scene.at(ref);
                    const float root = std::sqrt(unit(rng));
                    const float split = unit(rng);
                    const float u = root * (1.0F - split);
                    const float v = root * split;
                    const glm::vec3 geoNormal = pathtracer::scene::geometricNormalOf(tri);
                    const bool normalSide = rng() % 2 == 0;
                    glm::vec3 dir = randomDirection(rng);
                    dir = (glm::dot(dir, geoNormal) > 0.0F) == normalSide ? dir : -dir;
                    const auto meetsItself = [&](const SurfaceTriangle& from) {
                        const glm::vec3 origin = pathtracer::scene::spawnOrigin(from, u, v, geoNormal, normalSide);
                        const std::optional<Hit> hit = accel->intersect({origin, dir, 0.0F, std::numeric_limits<float>::infinity()});
                        return hit && hit->triangleIndex == ref.index;
                    };
                    ++spawned;
                    met += meetsItself(tri) ? 1 : 0;
                    metUnbounded += meetsItself(SurfaceTriangle{static_cast<const ShadingTriangle&>(tri)}) ? 1 : 0;
                }
            }
        }
    }
    char detail[192];
    std::snprintf(detail, sizeof(detail), "%lld of %lld spawned rays met the face they left, %lld without the copy's rounding bound", met, spawned,
                  metUnbounded);
    std::printf("instance_validate: %s\n", detail);
    ctx.plan(3);
    PT_EXPECT(ctx, spawned == 9LL * (kPlacements / 9) * kRaysEach, "a placement did not build");
    PT_EXPECT(ctx, met == 0, detail);
    PT_EXPECT(ctx, metUnbounded > 0, detail);
}

// A copy's box holds every corner it places, and is the mesh's own where the copy does not turn; a flattening matrix makes no copy.
PT_CHECK(copy_bounds_hold_their_triangles, Fast, Exact) {
    std::mt19937 rng(static_cast<std::mt19937::result_type>(ctx.seed()));
    std::uniform_real_distribution<float> place(-1e3F, 1e3F);
    constexpr int kCopies = 200;
    SceneTriangles scene;
    scene.meshes = {std::make_shared<const SharedMesh>(sharedOf(tools::primitives::makeSphere(4)))};
    for (int i = 0; i < kCopies; ++i) {
        scene.copies.push_back(makeCopy(0, i, placedAt(randomLinear(rng, 4.0F), {place(rng), place(rng), place(rng)})).value());
    }
    const std::vector<AabbBounds> bounds = pathtracer::scene::computeInstanceBounds(scene, kCopies);
    bool held = true;
    scene.forEach(kEveryInstance, [&](TriangleRef ref, const SurfaceTriangle& tri) {
        const AabbBounds& box = bounds[static_cast<std::size_t>(tri.instanceIndex)];
        held = held && ref.copy == tri.instanceIndex && scene.instanceOf(ref) == tri.instanceIndex;
        for (const ShadingVertex* v : {&tri.v0, &tri.v1, &tri.v2}) {
            held = held && glm::all(glm::lessThanEqual(box.min, v->position)) && glm::all(glm::lessThanEqual(v->position, box.max));
        }
    });
    SceneTriangles upright{{}, scene.meshes, {makeCopy(0, 0, placedAt(glm::mat3(2.0F), glm::vec3(3.0F))).value()}};
    const AabbBounds box = pathtracer::scene::computeInstanceBounds(upright, 1).front();
    const glm::vec3 extentError = glm::abs((box.max - box.min) - (2.0F * (scene.meshes[0]->bounds.max - scene.meshes[0]->bounds.min)));
    ctx.plan(3);
    PT_EXPECT(ctx, held, "a placed corner lies outside its copy's box, or a triangle names another instance");
    PT_EXPECT(ctx, std::max({extentError.x, extentError.y, extentError.z}) < 1e-5F, "an unturned copy's box is not the mesh's own, scaled");
    PT_EXPECT(ctx, !makeCopy(0, 0, placedAt(glm::mat3(glm::scale(glm::mat4(1.0F), {1.0F, 0.0F, 1.0F})), glm::vec3(0.0F))),
              "a matrix with no inverse made a copy");
}

// Every directed edge of a closed solid is met once, and its reverse once by the face beside it; corners weld by position.
bool isClosed(const tools::GltfPrimitive& mesh) {
    using Point = std::array<float, 3>;
    std::map<std::pair<Point, Point>, int> edges;
    const auto pointAt = [&](std::size_t i) {
        const glm::vec3 p = mesh.positions[mesh.indices[i]] + 0.0F;  // -0 welds to +0
        return Point{p.x, p.y, p.z};
    };
    for (std::size_t i = 0; i < mesh.indices.size(); i += 3) {
        for (std::size_t c = 0; c < 3; ++c) {
            ++edges[{pointAt(i + c), pointAt(i + ((c + 1) % 3))}];
        }
    }
    return std::ranges::all_of(edges, [&](const auto& edge) {
        const auto reverse = edges.find({edge.first.second, edge.first.first});
        return edge.second == 1 && reverse != edges.end() && reverse->second == 1;
    });
}

// The signed volume the faces enclose about the origin: positive where they wind outward.
double signedVolume(const tools::GltfPrimitive& mesh) {
    double volume = 0.0;
    for (std::size_t i = 0; i < mesh.indices.size(); i += 3) {
        const glm::dvec3 a(mesh.positions[mesh.indices[i]]);
        volume += glm::dot(a, glm::cross(glm::dvec3(mesh.positions[mesh.indices[i + 1]]), glm::dvec3(mesh.positions[mesh.indices[i + 2]]))) / 6.0;
    }
    return volume;
}

// Unit normals and tangents at right angles, normals facing the way each face winds, uvs along the tangent, and no face without area.
bool isWellFormed(const tools::GltfPrimitive& mesh) {
    for (std::size_t i = 0; i < mesh.positions.size(); ++i) {
        const glm::vec3 tangent(mesh.tangents[i]);
        if (std::abs(glm::length(mesh.normals[i]) - 1.0F) > 1e-6F || std::abs(glm::length(tangent) - 1.0F) > 1e-6F ||
            std::abs(glm::dot(mesh.normals[i], tangent)) > 1e-6F) {
            return false;
        }
    }
    for (std::size_t i = 0; i < mesh.indices.size(); i += 3) {
        const std::array<std::size_t, 3> c{mesh.indices[i], mesh.indices[i + 1], mesh.indices[i + 2]};
        const glm::vec3 e1 = mesh.positions[c[1]] - mesh.positions[c[0]];
        const glm::vec3 e2 = mesh.positions[c[2]] - mesh.positions[c[0]];
        const glm::vec3 face = glm::cross(e1, e2);
        const glm::vec2 t1 = mesh.uvs[c[1]] - mesh.uvs[c[0]];
        const glm::vec2 t2 = mesh.uvs[c[2]] - mesh.uvs[c[0]];
        const float chart = (t1.x * t2.y) - (t2.x * t1.y);
        const glm::vec3 alongU = ((e1 * t2.y) - (e2 * t1.y)) * chart;
        for (const std::size_t corner : c) {
            if (!(glm::dot(face, mesh.normals[corner]) > 0.0F) || !(glm::dot(alongU, glm::vec3(mesh.tangents[corner])) > 0.0F)) {
                return false;
            }
        }
        // v runs down the image, so an unmirrored chart winds against the face.
        if (!(chart < 0.0F)) {
            return false;
        }
    }
    return true;
}

// Each shape at several resolutions: closed or open, its triangle count, its unit box, its volume, and frames that suit its texture.
PT_CHECK(shapes_are_the_solids_they_name, Fast, Exact) {
    struct Row {
        std::string name;
        tools::GltfPrimitive mesh;
        std::size_t triangles;
        glm::vec3 size;
        std::optional<double> volume;  // nullopt on an open shape
    };
    // A regular n-gon's area inside a circle of radius r.
    const auto polygon = [](int n, double r) { return 0.5 * n * r * r * std::sin(2.0 * std::numbers::pi / n); };
    std::vector<Row> rows = {{"cube", tools::primitives::makeCube(), 12, glm::vec3(1.0F), 1.0},
                             {"plane", tools::primitives::makePlane(), 2, {1.0F, 0.0F, 1.0F}, std::nullopt}};
    // Multiples of 4, whose corners reach the unit box on every side.
    for (const int n : {4, 32, 128}) {
        const auto count = static_cast<std::size_t>(n);
        const std::string at = " at " + std::to_string(n);
        const double base = polygon(n, 0.5);
        rows.push_back({"cylinder" + at, tools::primitives::makeCylinder({n, 1.0, 1.0}), 4 * count, glm::vec3(1.0F), base});
        rows.push_back({"cone" + at, tools::primitives::makeCylinder({n, 1.0, 0.0}), 2 * count, glm::vec3(1.0F), base / 3.0});
        rows.push_back({"cone on its point" + at, tools::primitives::makeCylinder({n, 0.0, 1.0}), 2 * count, glm::vec3(1.0F), base / 3.0});
        // A frustum of end widths 1 and 1/2 holds (1 + 1/2 + 1/4) / 3 of its base times its height.
        rows.push_back({"tapered cylinder" + at, tools::primitives::makeCylinder({n, 1.0, 0.5}), 4 * count, glm::vec3(1.0F), base * 1.75 / 3.0});
        rows.push_back({"disk" + at, tools::primitives::makeDisk(n), count, {1.0F, 0.0F, 1.0F}, std::nullopt});
        // Pappus over the polygonal ring: a tube polygon A swept along n chords encloses A times twice the ring polygon's area over R.
        const double ring = 0.4;
        rows.push_back({"torus" + at, tools::primitives::makeTorus({n, n, 0.25}), 2 * count * count, {1.0F, 0.2F, 1.0F},
                        polygon(n, 0.1) * 2.0 * polygon(n, ring) / ring});
    }
    for (const int n : {1, 2, 7, 32}) {
        rows.push_back({"sphere at " + std::to_string(n), tools::primitives::makeSphere(n), 20 * static_cast<std::size_t>(n * n), glm::vec3(1.0F), {}});
        rows.back().volume = signedVolume(rows.back().mesh);  // no closed form: bounded below instead
    }
    ctx.plan((5 * static_cast<int>(rows.size())) + 4);
    for (const Row& row : rows) {
        const AabbBounds box = sharedOf(row.mesh).bounds;
        PT_EXPECT(ctx, row.mesh.indices.size() == 3 * row.triangles, row.name + " has another number of triangles");
        PT_EXPECT(ctx, isWellFormed(row.mesh), row.name + " has a face its normals, tangents or uvs disagree with");
        PT_EXPECT(ctx, isClosed(row.mesh) == row.volume.has_value(), row.name + " is not closed as it should be, or is");
        // The icosahedron's widest corners stop short of the box sideways, so a sphere need only fit in it and reach both poles.
        const bool round = row.name.starts_with("sphere");
        const glm::vec3 offCentre = glm::abs(box.max + box.min);
        const glm::vec3 size = box.max - box.min;
        PT_EXPECT(ctx, round ? box.max.y == 0.5F && box.min.y == -0.5F && std::max({size.x, size.z}) <= 1.0F
                             : glm::length(offCentre) < 1e-6F && glm::length(size - row.size) < 1e-6F,
                  row.name + " does not fill its unit box");
        const double volume = signedVolume(row.mesh);
        PT_EXPECT(ctx, !row.volume || (volume > 0.0 && std::abs(volume - *row.volume) < 1e-6), row.name + " encloses another volume, or inward");
    }
    const double fine = signedVolume(rows.back().mesh);
    constexpr double kBall = std::numbers::pi / 6.0;
    PT_EXPECT(ctx, fine < kBall && fine > 0.998 * kBall, "the finest sphere does not near the ball's volume from inside");
    const tools::primitives::Settings shipped =
        tools::primitives::loadSettings(std::filesystem::path(ASSET_ROOT_DIR) / "config" / "geometry.json");
    PT_EXPECT(ctx, std::abs(tools::primitives::torusPolygonAspect(shipped.torus) - 1.0) < 1e-12, "the shipped torus's polygons are not square");
    PT_EXPECT(ctx, tools::primitives::areaSpread(tools::primitives::makeSphere(shipped.sphereSubdivisions)) < 1.2,
              "the shipped sphere's triangles differ by more than a fifth in area");
    PT_EXPECT(ctx, tools::primitives::makeAll(shipped).size() == tools::primitives::kFixedNames.size() + shipped.cylinders.size(),
              "a shape the settings name was not written");
}

// Each setting no shape can be made from is refused, by an exception naming it; the block they are edited from is accepted.
PT_CHECK(shape_settings_refuse_impossible_shapes, Fast, Exact) {
    std::ifstream file(std::filesystem::path(ASSET_ROOT_DIR) / "config" / "geometry.json");
    const nlohmann::json shipped = nlohmann::json::parse(file).at("primitivesMesh");
    const auto refused = [&](const char* pointer, const nlohmann::json& value) {
        nlohmann::json edited = shipped;
        edited[nlohmann::json::json_pointer(pointer)] = value;
        try {
            static_cast<void>(tools::primitives::parseSettings(edited));
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    const std::vector<std::pair<const char*, nlohmann::json>> rows = {
        {"/sphere/subdivisions", 0},
        {"/sphere/subdivisions", 2.5},
        {"/sphere/subdivisions", 1 << 20},
        {"/disk/radial", 2},
        {"/torus/x", 2},
        {"/torus/y", 2},
        {"/torus/ratio", 0.0},
        {"/torus/ratio", 1.0},
        {"/cylinders/cone/radial", 2},
        {"/cylinders/cone/topDiameter", -0.5},
        {"/cylinders/cone/bottomDiameter", 0.0},
        {"/cylinders/cube", shipped.at("cylinders").at("cone")},
        {"/torus/radial", 8},
        {"/cylinders/cone/height", 2.0},
        {"/pyramid", nlohmann::json::object()},
    };
    ctx.plan(static_cast<int>(rows.size()) + 1);
    PT_EXPECT(ctx, !refused("/disk/radial", 16), "the block the rows edit is itself refused");
    for (const auto& [pointer, value] : rows) {
        PT_EXPECT(ctx, refused(pointer, value), std::string(pointer) + " = " + value.dump() + " was accepted");
    }
}

// A scratch asset root holding one glTF: two named shapes and a parent node over both.
class ScratchAssets {
public:
    explicit ScratchAssets(const std::string& name) : root_(std::filesystem::temp_directory_path() / ("instance_validate_" + name)) {
        std::filesystem::create_directories(root_);
        const std::vector<tools::GltfMesh> meshes{{"ball", {tools::primitives::makeSphere(2)}},
                                                  {"box", {tools::primitives::makeCube(), tools::primitives::makePlane()}}};
        const nlohmann::json nodes = {{{"name", "ball"}, {"mesh", 0}},
                                      {{"name", "box"}, {"mesh", 1}, {"translation", {0.0, 2.0, 0.0}}},
                                      {{"name", "pair"}, {"children", {3, 4}}, {"translation", {1.0, 0.0, 0.0}}},
                                      {{"name", "left"}, {"mesh", 0}},
                                      {{"name", "right"}, {"mesh", 1}, {"scale", {1.0, 2.0, 1.0}}}};
        tools::writeGltf(root_ / "shapes.gltf", meshes, nodes, 3);
        tools::writeGltf(root_ / "ball.gltf", {meshes.front()});
        nlohmann::json box = nodes.at(1);
        box["mesh"] = 0;
        tools::writeGltf(root_ / "box.gltf", {meshes.back()}, nlohmann::json::array({box}), 1);
    }
    ~ScratchAssets() {
        std::error_code ignored;
        std::filesystem::remove_all(root_, ignored);
    }
    ScratchAssets(const ScratchAssets&) = delete;
    ScratchAssets& operator=(const ScratchAssets&) = delete;

    // The scene geometry of an "instances" block, read as a scene file is; the glTF's own scene for null.
    [[nodiscard]] std::optional<SceneGeometry> build(const nlohmann::json& instances) const {
        nlohmann::json scene = {
            {"model", {{"gltfPath", "shapes.gltf"}, {"position", {0.0, 0.0, 10.0}}, {"rotation", {0.0, 90.0, 0.0}}}},
            {"environment", {{"hdriPath", "unread.exr"}}},
            {"materialPath", "unread.json"},
            {"camera", {{"position", {0, 0, 9}}, {"rotation", {0, 0, 0}}, {"nearClip", 0.01}, {"farClip", 100}}}};
        if (!instances.is_null()) {
            scene["instances"] = instances;
        }
        const std::filesystem::path path = root_ / "scene.json";
        std::ofstream(path) << scene.dump();
        const std::optional<pathtracer::config::SceneConfig> config = pathtracer::config::loadSceneConfig(path.string(), root_.string());
        std::string error;
        return config ? pathtracer::scene::buildSceneGeometry(root_.string(), config->model, {}, error) : std::nullopt;
    }

private:
    std::filesystem::path root_;
};

bool nearlyEqual(const glm::mat4& a, const glm::mat4& b) {
    float worst = 0.0F;
    for (int c = 0; c < 4; ++c) {
        for (int r = 0; r < 4; ++r) {
            worst = std::max(worst, std::abs(a[c][r] - b[c][r]));
        }
    }
    return worst < 1e-5F;
}

// Transforms multiply down the tree under the model root, a subtree takes its copy's name, and a repeated mesh is stored once.
PT_CHECK(scene_tree_places_shared_meshes, Fast, Exact) {
    const ScratchAssets assets("tree");
    nlohmann::json balls = nlohmann::json::array();
    for (int i = 0; i < 100; ++i) {
        balls.push_back({{"name", "ball" + std::to_string(i)}, {"node", "ball"}, {"position", {i, 0, 0}}});
    }
    const std::optional<SceneGeometry> many = assets.build(balls);
    const nlohmann::json nested = {
        {{"position", {1, 0, 0}},
         {"rotation", {0, 0, 90}},
         {"children",
          {{{"name", "a"}, {"node", "ball"}, {"position", {0, 2, 0}}, {"scale", {1, -2, 3}}, {"children", {{{"name", "b"}, {"node", "pair"}}}}}}}}};
    const std::optional<SceneGeometry> tree = assets.build(nested);
    const std::optional<SceneGeometry> own = assets.build(nullptr);
    ctx.plan(8);
    PT_EXPECT(ctx, many && tree && own, "a scene of instances did not build");
    if (!many || !tree || !own) {
        return;
    }
    PT_EXPECT(ctx, many->model.triangles.meshes.size() == 1 && many->model.triangles.copies.size() == 100 && many->model.worldTriangles.empty() &&
                       many->model.triangles.placedCount() == 100 * 80,
              "100 copies of one ball did not store it once");
    const glm::mat4 i(1.0F);
    const glm::mat4 root = glm::translate(i, {0.0F, 0.0F, 10.0F}) * glm::rotate(i, glm::radians(90.0F), {0.0F, 1.0F, 0.0F});
    const glm::mat4 group = glm::translate(i, {1.0F, 0.0F, 0.0F}) * glm::rotate(i, glm::radians(90.0F), {0.0F, 0.0F, 1.0F});
    const glm::mat4 a = root * group * glm::translate(i, {0.0F, 2.0F, 0.0F}) * glm::scale(i, {1.0F, -2.0F, 3.0F});
    const glm::mat4 pair = a * glm::translate(i, {1.0F, 0.0F, 0.0F});
    // a's ball, then b's left ball and right box, whose cube and plane are an instance each.
    const std::vector<pathtracer::scene::MeshInstance>& placed = tree->model.instances;
    PT_EXPECT(ctx, placed.size() == 4 && placed[0].name == "a" && placed[1].name == "b" && placed[2].name == "b" && placed[3].name == "b",
              "a node's subtree did not come as instances of its copy's name");
    PT_EXPECT(ctx, placed.size() == 4 && nearlyEqual(placed[0].transform, a) && nearlyEqual(placed[1].transform, pair) &&
                       nearlyEqual(placed[2].transform, pair * glm::scale(i, {1.0F, 2.0F, 1.0F})),
              "transforms did not multiply down the tree");
    // The ball is placed twice, so shared; the box once, so written out.
    const SceneTriangles& triangles = tree->model.triangles;
    PT_EXPECT(ctx, triangles.meshes.size() == 1 && triangles.copies.size() == 2 && triangles.world.size() == 14,
              "the repeated ball was not shared, or the single box not baked");
    bool outward = true;
    triangles.forEach(kEveryInstance, [&](TriangleRef, const SurfaceTriangle& tri) {
        outward = outward && glm::dot(pathtracer::scene::geometricNormalOf(tri), tri.v0.normal) > 0.0F;
    });
    PT_EXPECT(ctx, outward, "a mirrored copy's or baked mesh's faces wind inward");
    // The file's own scene draws ball and box twice each: two nodes of one mesh share it without any instances key.
    PT_EXPECT(ctx, own->model.triangles.meshes.size() == 3 && own->model.triangles.copies.size() == 6 && own->model.triangles.world.empty(),
              "a glTF whose nodes repeat a mesh did not share it");
    PT_EXPECT(ctx, !assets.build({{{"name", "x"}, {"node", "absent"}}}), "a copy of a node the glTF lacks was accepted");
}

// Copies from several files make the triangles one file holding every node makes; a file or node that is not there is refused.
PT_CHECK(scene_places_nodes_of_several_files, Fast, Exact) {
    const ScratchAssets assets("files");
    const auto scene = [&](const nlohmann::json& ballFile, const nlohmann::json& boxFile) {
        nlohmann::json copies = {{{"name", "a"}, {"node", "ball"}, {"position", {1, 0, 0}}},
                                 {{"name", "b"}, {"node", "ball"}, {"scale", {1, -2, 3}}},
                                 {{"name", "c"}, {"node", "box"}, {"rotation", {0, 30, 0}}}};
        for (nlohmann::json& copy : copies) {
            if (const nlohmann::json& file = copy["node"] == "ball" ? ballFile : boxFile; !file.is_null()) {
                copy["gltfPath"] = file;
            }
        }
        return assets.build(copies);
    };
    // Each triangle's corners under its copy's name, as the order files load in is no part of the scene.
    const auto placed = [](const SceneGeometry& geometry) {
        std::multiset<std::pair<std::string, std::array<float, 9>>> faces;
        geometry.model.triangles.forEach(kEveryInstance, [&](TriangleRef, const SurfaceTriangle& tri) {
            std::array<float, 9> corners{};
            const std::array<glm::vec3, 3> positions{tri.v0.position, tri.v1.position, tri.v2.position};
            for (std::size_t i = 0; i < corners.size(); ++i) {
                corners[i] = positions[i / 3][static_cast<int>(i % 3)];
            }
            faces.emplace(geometry.model.instances[static_cast<std::size_t>(tri.instanceIndex)].name, corners);
        });
        return faces;
    };
    const std::optional<SceneGeometry> one = scene(nullptr, nullptr);
    const std::optional<SceneGeometry> two = scene("ball.gltf", "box.gltf");
    ctx.plan(4);
    PT_EXPECT(ctx, one && two && placed(*one) == placed(*two), "two files' nodes did not make the one file's scene");
    PT_EXPECT(ctx, two && two->model.triangles.meshes.size() == 1 && two->model.triangles.copies.size() == 2,
              "a file's repeated ball was not shared");
    PT_EXPECT(ctx, !scene("absent.gltf", nullptr), "a copy from a file that is not there was accepted");
    PT_EXPECT(ctx, !scene("box.gltf", nullptr), "a copy of a node its own file lacks was accepted");
}

// The shipped test scene: every shape stored once and used, all but the floor's repeated, and no object touching or inside another.
PT_CHECK(primitives_scene_objects_stay_apart, Slow, Exact) {
    const std::filesystem::path assets(ASSET_ROOT_DIR);
    const std::optional<pathtracer::config::SceneConfig> config =
        pathtracer::config::loadSceneConfig((assets / "scenes" / "primitives.json").string(), assets.string());
    std::string error;
    const std::optional<SceneGeometry> scene =
        config ? pathtracer::scene::buildSceneGeometry(assets.string(), config->model, {}, error) : std::nullopt;
    ctx.plan(4);
    PT_EXPECT(ctx, scene.has_value(), "primitives.json did not build: " + error);
    if (!scene) {
        return;
    }
    const SceneTriangles& triangles = scene->model.triangles;
    const std::size_t shapes = tools::primitives::makeAll(tools::primitives::loadSettings(assets / "config" / "geometry.json")).size();
    PT_EXPECT(ctx, triangles.meshes.size() == shapes - 1 && triangles.world.size() == 2, "a shape but the floor's plane is unused or unrepeated");
    // Two triangle meshes meet only where an edge of one crosses a face of the other, so cast every edge of each at all the others.
    std::string touching;
    std::string inside;
    for (std::size_t subject = 0; subject < scene->model.instances.size(); ++subject) {
        SceneTriangles others{.world = {}, .meshes = triangles.meshes, .copies = {}};
        std::ranges::copy_if(triangles.world, std::back_inserter(others.world),
                             [&](const ShadingTriangle& tri) { return tri.instanceIndex != static_cast<int>(subject); });
        std::ranges::copy_if(triangles.copies, std::back_inserter(others.copies),
                             [&](const MeshCopy& copy) { return copy.instanceIndex != static_cast<int>(subject); });
        const std::optional<EmbreeAccel> accel = accelOf(others);
        if (!accel) {
            touching += " (no BVH)";
            break;
        }
        std::optional<glm::vec3> corner;
        bool crosses = false;
        triangles.forEach([&](int instance) { return instance == static_cast<int>(subject); },
                          [&](TriangleRef, const SurfaceTriangle& tri) {
                              corner = tri.v0.position;
                              for (const auto& [from, to] : {std::pair(tri.v0.position, tri.v1.position), std::pair(tri.v1.position, tri.v2.position),
                                                             std::pair(tri.v2.position, tri.v0.position)}) {
                                  crosses = crosses || accel->occluded({from, to - from, 0.0F, 1.0F});
                              }
                          });
        touching += crosses ? " " + scene->model.instances[subject].name : "";
        // Leaving a closed solid crosses one more face outward than inward; an open shape, crossed once either way, encloses nothing.
        std::map<int, int> outwardCrossings;
        Ray ray{corner.value(), glm::normalize(glm::vec3(0.31F, 0.83F, 0.47F)), 0.0F, std::numeric_limits<float>::infinity()};
        while (const std::optional<Hit> hit = accel->intersect(ray)) {
            const glm::vec3 normal = pathtracer::scene::geometricNormalOf(others.at(hit->triangle()));
            outwardCrossings[others.instanceOf(hit->triangle())] += glm::dot(normal, ray.dir) > 0.0F ? 1 : -1;
            ray.tMin = std::nextafter(hit->t, ray.tMax);
        }
        for (const auto& [instance, crossings] : outwardCrossings) {
            const std::string& name = scene->model.instances[static_cast<std::size_t>(instance)].name;
            const bool open = name == "floor" || name.starts_with("disk");
            inside += crossings > 0 && !open ? " " + scene->model.instances[subject].name + " in " + name : "";
        }
    }
    PT_EXPECT(ctx, touching.empty(), "objects touch:" + touching);
    PT_EXPECT(ctx, inside.empty(), "objects lie inside others:" + inside);
}

}  // namespace

PT_CHECK_MAIN("instance")
