// Writes the torus io_validate checks generated tangents against: exact positions, normals and dP/du, half of it with mirrored UVs.

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <iostream>
#include <numbers>

#include <glm/glm.hpp>

#include "gltf_writer.h"
#include "tangent_mesh.h"

namespace {

// Half the torus, u from firstSegment over n/2 segments. A mirrored half runs its texture against u, so its frame is left-handed.
tools::GltfPrimitive makeHalf(int n, int firstSegment, bool mirrored) {
    tools::GltfPrimitive half;
    const double step = 2.0 * std::numbers::pi / n;
    const double sign = mirrored ? -1.0 : 1.0;
    const auto columns = static_cast<unsigned int>(n / 2);
    const auto rows = static_cast<unsigned int>(n);
    for (unsigned int i = 0; i <= columns; ++i) {
        const double u = (firstSegment + static_cast<int>(i)) * step;
        for (unsigned int j = 0; j <= rows; ++j) {
            const double v = j * step;
            // MathWorld, Torus: the standard parametrisation, with F = 0, so dP/du lies in the tangent plane, orthogonal to dP/dv.
            const glm::dvec3 normal(std::cos(v) * std::cos(u), std::cos(v) * std::sin(u), std::sin(v));
            const glm::dvec3 axisCircle(std::cos(u), std::sin(u), 0.0);
            half.positions.emplace_back((tools::torus::kMajorRadius * axisCircle) + (tools::torus::kMinorRadius * normal));
            half.normals.emplace_back(normal);
            half.tangents.emplace_back(glm::dvec4(sign * -std::sin(u), sign * std::cos(u), 0.0, sign));
            // glTF's v runs down the image, so image-up is dP/dv and the bitangent cross(n, t) * w points along it on both halves.
            const double along = static_cast<double>(i) / columns;
            half.uvs.emplace_back(mirrored ? 1.0 - along : along, 1.0 - (static_cast<double>(j) / rows));
        }
    }
    const auto vertex = [rows](unsigned int i, unsigned int j) { return (i * (rows + 1)) + j; };
    for (unsigned int i = 0; i < columns; ++i) {
        for (unsigned int j = 0; j < rows; ++j) {
            // Counter-clockwise in (u, v), which faces along dP/du x dP/dv: outward.
            half.indices.insert(half.indices.end(), {vertex(i, j), vertex(i + 1, j), vertex(i + 1, j + 1),
                                                     vertex(i, j), vertex(i + 1, j + 1), vertex(i, j + 1)});
        }
    }
    return half;
}

}  // namespace

int main(int argc, char** argv) {
    std::filesystem::path outPath = std::filesystem::path(ASSET_ROOT_DIR) / tools::torus::kMeshPath;
    if (argc == 3 && std::strcmp(argv[1], "--out") == 0) {
        outPath = argv[2];
    } else if (argc != 1) {
        std::cerr << "usage: tangent_mesh [--out PATH.gltf]\n";
        return EXIT_FAILURE;
    }
    try {
        const int n = tools::torus::segments(std::filesystem::path(ASSET_ROOT_DIR) / "config/geometry.json");
        if (outPath.has_parent_path()) {
            std::filesystem::create_directories(outPath.parent_path());
        }
        tools::writeGltf(outPath, {makeHalf(n, 0, false), makeHalf(n, n / 2, true)}, {glm::vec3(1.0F)});
        std::cout << "tangent_mesh: wrote " << outPath.string() << " (" << n << "x" << n << " segments)\n";
    } catch (const std::exception& e) {
        std::cerr << "tangent_mesh: " << e.what() << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
