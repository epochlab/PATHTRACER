#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <map>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <glm/glm.hpp>
#include <nlohmann/json.hpp>

#include "gltf_writer.h"

// The shapes a scene's instances copy: primitives_mesh writes them, instance_validate measures them. Each fits a unit box, +Y up.
namespace tools::primitives {

// Relative to the asset root, as every asset path is.
inline constexpr const char* kMeshPath = "geometry/primitives/primitives_v001.gltf";

// A cylinder of height 1 with its own diameter at each end: equal ends are a cylinder, a zero one comes to a cone's point.
struct Cylinder {
    int radial;  // divisions around the axis
    double bottomDiameter;
    double topDiameter;
};

// A ring about +Y of outer diameter 1.
struct Torus {
    int x;  // divisions around the ring
    int y;  // divisions around the tube
    double ratio;  // tube radius over ring radius
};

// geometry.json's primitivesMesh: how finely each curved shape is cut.
struct Settings {
    int sphereSubdivisions;  // parts each icosahedron edge splits into
    std::map<std::string, Cylinder> cylinders;  // by the node name each is written under
    int diskRadial;
    Torus torus;
};

// The shapes other than cylinders, whose names a cylinder entry may not take.
inline constexpr std::array kFixedNames{"sphere", "cube", "torus", "disk", "plane"};

// Throws std::invalid_argument naming the key where a value cannot make its shape, or is misspelt.
inline Settings parseSettings(const nlohmann::json& block) {
    const auto require = [](bool valid, const std::string& what) {
        if (!valid) {
            throw std::invalid_argument("primitivesMesh." + what);
        }
    };
    const auto onlyKeys = [&](const nlohmann::json& object, const std::string& where, std::initializer_list<const char*> known) {
        for (const auto& item : object.items()) {
            require(std::ranges::find(known, item.key()) != known.end(), where + item.key() + " is not a known key");
        }
    };
    const auto countOf = [&](const nlohmann::json& object, const char* key, const std::string& where, int least) {
        const nlohmann::json& value = object.at(key);
        // A hit names its triangle by an int, so each factor of a shape's count stays within the square root of its range.
        constexpr int kMost = 1 << 13;
        require(value.is_number_integer() && value.get<std::int64_t>() >= least && value.get<std::int64_t>() <= kMost,
                where + key + " must be an integer from " + std::to_string(least) + " to " + std::to_string(kMost));
        return value.get<int>();
    };
    onlyKeys(block, "", {"sphere", "cylinders", "disk", "torus"});
    Settings settings{};
    onlyKeys(block.at("sphere"), "sphere.", {"subdivisions"});
    settings.sphereSubdivisions = countOf(block.at("sphere"), "subdivisions", "sphere.", 1);
    for (const auto& [name, entry] : block.at("cylinders").items()) {
        const std::string where = "cylinders." + name + ".";
        require(!name.empty() && std::ranges::find(kFixedNames, name) == kFixedNames.end(), where + " takes another shape's name or none");
        onlyKeys(entry, where, {"radial", "bottomDiameter", "topDiameter"});
        const Cylinder cylinder{countOf(entry, "radial", where, 3), entry.at("bottomDiameter").get<double>(), entry.at("topDiameter").get<double>()};
        const double widest = std::max(cylinder.bottomDiameter, cylinder.topDiameter);
        require(std::min(cylinder.bottomDiameter, cylinder.topDiameter) >= 0.0 && widest > 0.0 && widest <= std::numeric_limits<float>::max(),
                where + " needs finite diameters of at least 0, one of them positive");
        settings.cylinders.emplace(name, cylinder);
    }
    onlyKeys(block.at("disk"), "disk.", {"radial"});
    settings.diskRadial = countOf(block.at("disk"), "radial", "disk.", 3);
    const nlohmann::json& torus = block.at("torus");
    onlyKeys(torus, "torus.", {"x", "y", "ratio"});
    settings.torus = {countOf(torus, "x", "torus.", 3), countOf(torus, "y", "torus.", 3), torus.at("ratio").get<double>()};
    require(settings.torus.ratio > 0.0 && settings.torus.ratio < 1.0, "torus.ratio must lie between 0 and 1, or the tube meets itself");
    return settings;
}

inline Settings loadSettings(const std::filesystem::path& config) {
    std::ifstream file(config);
    return parseSettings(nlohmann::json::parse(file).at("primitivesMesh"));
}

// A corner with an authored tangent along increasing u; glTF's v runs down the image, so cross(n, t) is image-up on every shape here.
inline unsigned int addVertex(GltfPrimitive& mesh, const glm::dvec3& position, const glm::dvec3& normal, const glm::dvec3& tangent, const glm::dvec2& uv) {
    mesh.positions.emplace_back(position);
    mesh.normals.emplace_back(normal);
    mesh.tangents.emplace_back(glm::dvec4(tangent, 1.0));
    mesh.uvs.emplace_back(uv);
    return static_cast<unsigned int>(mesh.positions.size() - 1);
}

// The horizontal direction at longitude u of a turn, from +Z toward +X, and the tangent along it.
struct Longitude {
    explicit Longitude(double turn) : out(std::sin(2.0 * std::numbers::pi * turn), 0.0, std::cos(2.0 * std::numbers::pi * turn)), along(out.z, 0.0, -out.x) {}
    // Step i of n, the last landing on the first exactly so the surface closes.
    Longitude(int i, int n) : Longitude(static_cast<double>(i % n) / n) {}

    glm::dvec3 out;
    glm::dvec3 along;
};

// a turned toward b by fraction t of the angle between them.
inline glm::dvec3 slerp(const glm::dvec3& a, const glm::dvec3& b, double t) {
    const double angle = std::acos(std::clamp(glm::dot(a, b), -1.0, 1.0));
    return angle > 0.0 ? ((std::sin((1.0 - t) * angle) * a) + (std::sin(t * angle) * b)) / std::sin(angle) : a;
}

// An icosahedron with corners at +Y and -Y, each edge cut at n equal angles: 20 n^2 near-equal triangles on the sphere of diameter 1.
inline GltfPrimitive makeSphere(int n) {
    std::array<glm::dvec3, 12> corners;
    corners[0] = {0.0, 1.0, 0.0};
    corners[11] = {0.0, -1.0, 0.0};
    const double ringY = 1.0 / std::sqrt(5.0);
    for (std::size_t k = 0; k < 5; ++k) {
        const double turn = static_cast<double>(k) / 5.0;
        corners[1 + k] = (2.0 * ringY * Longitude(turn).out) + glm::dvec3(0.0, ringY, 0.0);
        corners[6 + k] = (2.0 * ringY * Longitude(turn + 0.1).out) - glm::dvec3(0.0, ringY, 0.0);
    }
    std::vector<std::array<std::size_t, 3>> faces;
    for (std::size_t k = 0; k < 5; ++k) {
        const std::size_t next = (k + 1) % 5;
        faces.push_back({0, 1 + k, 1 + next});
        faces.push_back({1 + k, 6 + k, 1 + next});
        faces.push_back({1 + next, 6 + k, 6 + next});
        faces.push_back({6 + k, 11, 6 + next});
    }
    // Lower corner first, so the two faces sharing an edge place its points identically and the surface closes.
    const auto onEdge = [&](std::size_t a, std::size_t b, int fromA) {
        return a < b ? slerp(corners[a], corners[b], static_cast<double>(fromA) / n) : slerp(corners[b], corners[a], static_cast<double>(n - fromA) / n);
    };
    GltfPrimitive mesh;
    // Textures wrap by longitude and latitude: corners split where u jumps a turn, and at a pole, where each face takes its own u.
    std::map<std::pair<std::array<float, 3>, float>, unsigned int> indexOf;
    const auto addFace = [&](const std::array<glm::dvec3, 3>& points) {
        std::array<double, 3> u{};
        std::array<bool, 3> pole{};
        for (std::size_t c = 0; c < 3; ++c) {
            pole[c] = points[c].x == 0.0 && points[c].z == 0.0;
            u[c] = 0.5 + (std::atan2(points[c].x, points[c].z) / (2.0 * std::numbers::pi));
        }
        for (std::size_t c = 0; c < 3; ++c) {
            for (std::size_t other = 0; other < 3; ++other) {
                if (!pole[c] && !pole[other] && u[other] - u[c] > 0.5) {
                    u[c] += 1.0;
                }
            }
        }
        for (std::size_t c = 0; c < 3; ++c) {
            if (pole[c]) {
                u[c] = 0.5 * (u[(c + 1) % 3] + u[(c + 2) % 3]);
            }
        }
        for (std::size_t c = 0; c < 3; ++c) {
            const glm::vec3 key(points[c]);
            const auto [it, added] = indexOf.try_emplace({{key.x, key.y, key.z}, static_cast<float>(u[c])}, 0U);
            if (added) {
                const double v = std::acos(std::clamp(points[c].y, -1.0, 1.0)) / std::numbers::pi;
                it->second = addVertex(mesh, 0.5 * points[c], points[c], Longitude(u[c] - 0.5).along, {u[c], v});
            }
            mesh.indices.push_back(it->second);
        }
    };
    for (const auto& [a, b, c] : faces) {
        // Row i from a toward the edge bc, j along it: on an edge the shared points, inside the mean of the three ways to cut the face.
        const auto point = [&](int i, int j) {
            const int k = n - i;
            if (i == 0) {
                return corners[a];
            }
            if (j == 0) {
                return onEdge(a, b, i);
            }
            if (j == i) {
                return onEdge(a, c, i);
            }
            if (k == 0) {
                return onEdge(b, c, j);
            }
            const int towardB = i - j;
            return glm::normalize(slerp(onEdge(a, b, i), onEdge(a, c, i), static_cast<double>(j) / i) +
                                  slerp(onEdge(b, a, n - towardB), onEdge(b, c, n - towardB), static_cast<double>(j) / (n - towardB)) +
                                  slerp(onEdge(c, a, n - j), onEdge(c, b, n - j), static_cast<double>(towardB) / (n - j)));
        };
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j <= i; ++j) {
                addFace({point(i, j), point(i + 1, j), point(i + 1, j + 1)});
                if (j < i) {
                    addFace({point(i, j), point(i + 1, j + 1), point(i, j + 1)});
                }
            }
        }
    }
    return mesh;
}

// A flat cap of n sides at height y facing up or down, its texture a disc inscribed in the unit square.
inline void addCap(GltfPrimitive& mesh, int n, double radius, double y, bool up) {
    const double side = up ? 1.0 : -1.0;
    const glm::dvec3 normal(0.0, side, 0.0);
    const glm::dvec3 tangent(1.0, 0.0, 0.0);
    const unsigned int centre = addVertex(mesh, {0.0, y, 0.0}, normal, tangent, {0.5, 0.5});
    for (int i = 0; i < n; ++i) {
        const glm::dvec3 out = Longitude(i, n).out;
        addVertex(mesh, (radius * out) + glm::dvec3(0.0, y, 0.0), normal, tangent, {0.5 + (0.5 * out.x), 0.5 + (0.5 * side * out.z)});
    }
    for (int i = 0; i < n; ++i) {
        const unsigned int here = centre + 1U + static_cast<unsigned int>(i);
        const unsigned int next = centre + 1U + static_cast<unsigned int>((i + 1) % n);
        mesh.indices.insert(mesh.indices.end(), {centre, up ? here : next, up ? next : here});
    }
}

// The side, smooth around the axis, and a cap at each end of some width.
inline GltfPrimitive makeCylinder(const Cylinder& shape) {
    GltfPrimitive mesh;
    const int n = shape.radial;
    const double bottom = 0.5 * shape.bottomDiameter;
    const double top = 0.5 * shape.topDiameter;
    // Perpendicular to the slant, which climbs 1 while the radius changes by top - bottom.
    const auto normalAt = [&](const Longitude& at) { return glm::normalize(at.out + glm::dvec3(0.0, bottom - top, 0.0)); };
    const auto addRim = [&](int i, double radius, double y, double v) {
        const Longitude at(i, n);
        return addVertex(mesh, (radius * at.out) + glm::dvec3(0.0, y, 0.0), normalAt(at), at.along, {static_cast<double>(i) / n, v});
    };
    for (int i = 0; i < n; ++i) {
        // A point has no one normal, so each face meeting there takes its own middle's.
        const Longitude middle((i + 0.5) / n);
        const auto addPoint = [&](double y, double v) {
            return addVertex(mesh, {0.0, y, 0.0}, normalAt(middle), middle.along, {(i + 0.5) / n, v});
        };
        if (top == 0.0) {
            mesh.indices.insert(mesh.indices.end(), {addRim(i, bottom, -0.5, 1.0), addRim(i + 1, bottom, -0.5, 1.0), addPoint(0.5, 0.0)});
        } else if (bottom == 0.0) {
            mesh.indices.insert(mesh.indices.end(), {addPoint(-0.5, 1.0), addRim(i + 1, top, 0.5, 0.0), addRim(i, top, 0.5, 0.0)});
        } else {
            const unsigned int b0 = addRim(i, bottom, -0.5, 1.0);
            const unsigned int b1 = addRim(i + 1, bottom, -0.5, 1.0);
            const unsigned int t0 = addRim(i, top, 0.5, 0.0);
            const unsigned int t1 = addRim(i + 1, top, 0.5, 0.0);
            mesh.indices.insert(mesh.indices.end(), {b0, b1, t1, b0, t1, t0});
        }
    }
    if (top > 0.0) {
        addCap(mesh, n, top, 0.5, true);
    }
    if (bottom > 0.0) {
        addCap(mesh, n, bottom, -0.5, false);
    }
    return mesh;
}

inline GltfPrimitive makeDisk(int radial) {
    GltfPrimitive mesh;
    addCap(mesh, radial, 0.5, 0.0, true);
    return mesh;
}

// A unit square spanned by tangent and cross(normal, tangent) about `centre`, as two triangles.
inline void addSquare(GltfPrimitive& mesh, const glm::dvec3& centre, const glm::dvec3& normal, const glm::dvec3& tangent) {
    const glm::dvec3 up = glm::cross(normal, tangent);
    const auto corner = [&](double s, double t) { return addVertex(mesh, centre + (s * tangent) + (t * up), normal, tangent, {0.5 + s, 0.5 - t}); };
    const unsigned int p00 = corner(-0.5, -0.5);
    const unsigned int p10 = corner(0.5, -0.5);
    const unsigned int p11 = corner(0.5, 0.5);
    const unsigned int p01 = corner(-0.5, 0.5);
    mesh.indices.insert(mesh.indices.end(), {p00, p10, p11, p00, p11, p01});
}

inline GltfPrimitive makePlane() {
    GltfPrimitive mesh;
    addSquare(mesh, {0.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {1.0, 0.0, 0.0});
    return mesh;
}

inline GltfPrimitive makeCube() {
    GltfPrimitive mesh;
    for (const double side : {-1.0, 1.0}) {
        addSquare(mesh, {0.0, 0.0, 0.5 * side}, {0.0, 0.0, side}, {side, 0.0, 0.0});
        addSquare(mesh, {0.5 * side, 0.0, 0.0}, {side, 0.0, 0.0}, {0.0, 0.0, -side});
        addSquare(mesh, {0.0, 0.5 * side, 0.0}, {0.0, side, 0.0}, {1.0, 0.0, 0.0});
    }
    return mesh;
}

inline GltfPrimitive makeTorus(const Torus& shape) {
    GltfPrimitive mesh;
    const double ring = 0.5 / (1.0 + shape.ratio);
    const double tube = ring * shape.ratio;
    for (int i = 0; i <= shape.x; ++i) {
        const Longitude at(i, shape.x);
        for (int j = 0; j <= shape.y; ++j) {
            const double angle = 2.0 * std::numbers::pi * (j % shape.y) / shape.y;
            const glm::dvec3 normal = (std::cos(angle) * at.out) + glm::dvec3(0.0, std::sin(angle), 0.0);
            addVertex(mesh, (ring * at.out) + (tube * normal), normal, at.along, {static_cast<double>(i) / shape.x, 1.0 - (static_cast<double>(j) / shape.y)});
        }
    }
    const auto vertex = [&](int i, int j) { return static_cast<unsigned int>((i * (shape.y + 1)) + j); };
    for (int i = 0; i < shape.x; ++i) {
        for (int j = 0; j < shape.y; ++j) {
            mesh.indices.insert(mesh.indices.end(), {vertex(i, j), vertex(i + 1, j), vertex(i + 1, j + 1), vertex(i, j), vertex(i + 1, j + 1), vertex(i, j + 1)});
        }
    }
    return mesh;
}

// A torus polygon's width over its height midway between the rims: 1 is square, which y = x * ratio gives.
inline double torusPolygonAspect(const Torus& shape) { return shape.y / (shape.x * shape.ratio); }

// The largest triangle's area over the smallest's.
inline double areaSpread(const GltfPrimitive& mesh) {
    double least = std::numeric_limits<double>::infinity();
    double most = 0.0;
    for (std::size_t i = 0; i + 2 < mesh.indices.size(); i += 3) {
        const glm::dvec3 p(mesh.positions[mesh.indices[i]]);
        const double area = glm::length(glm::cross(glm::dvec3(mesh.positions[mesh.indices[i + 1]]) - p, glm::dvec3(mesh.positions[mesh.indices[i + 2]]) - p));
        least = std::min(least, area);
        most = std::max(most, area);
    }
    return most / least;
}

// Every shape under the node name a scene's instances copy it by.
inline std::vector<GltfMesh> makeAll(const Settings& settings) {
    std::vector<GltfMesh> meshes{{"sphere", {makeSphere(settings.sphereSubdivisions)}},
                                 {"cube", {makeCube()}},
                                 {"torus", {makeTorus(settings.torus)}},
                                 {"disk", {makeDisk(settings.diskRadial)}},
                                 {"plane", {makePlane()}}};
    for (const auto& [name, cylinder] : settings.cylinders) {
        meshes.push_back({name, {makeCylinder(cylinder)}});
    }
    return meshes;
}

}  // namespace tools::primitives
