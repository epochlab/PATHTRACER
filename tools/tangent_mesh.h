#pragma once

#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numbers>
#include <stdexcept>

#include <nlohmann/json.hpp>

// The generated torus the tangent check loads: what tangent_mesh writes and io_validate measures against.
namespace tools::torus {

// Relative to the asset root, as every asset path is.
inline constexpr const char* kMeshPath = "geometry/tangent/tangent_v001.gltf";

// The torus of revolution of least bending energy, a stereographic Clifford torus (Marques and Neves 2014, sec. 1.1).
inline constexpr double kMajorRadius = std::numbers::sqrt2;
inline constexpr double kMinorRadius = 1.0;

// profile.json's tangentMesh.segments, around the axis and the tube alike; even, as half are mirrored, and at least 4 to enclose a volume.
inline int segments(const std::filesystem::path& profile) {
    std::ifstream file(profile);
    const int count = nlohmann::json::parse(file).at("tangentMesh").at("segments").get<int>();
    if (count < 4 || count % 2 != 0) {
        throw std::invalid_argument(profile.string() + ": tangentMesh.segments must be an even integer of at least 4");
    }
    return count;
}

// A face's dP/du is its chord, pi/n off the vertex's; projecting to the normal plane and averaging stay in that cone. Plus vertex rounding.
inline float tangentErrorBound(int segments) {
    const double chordAngle = std::numbers::pi / segments;
    const double vertexRounding = std::numbers::sqrt3 * (kMajorRadius + kMinorRadius) * std::numeric_limits<float>::epsilon();
    const double shortestChord = 2.0 * (kMajorRadius - kMinorRadius) * std::sin(chordAngle);
    return static_cast<float>(chordAngle + (vertexRounding / shortestChord));
}

}  // namespace tools::torus
