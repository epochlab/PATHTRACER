// Converts the Stanford dragon's published PLY to glTF: its geometry untouched, and the vertex normals the scan does not store.

#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <iostream>
#include <span>
#include <utility>
#include <vector>

#include <glm/glm.hpp>

#include "dragon_mesh.h"
#include "gltf_writer.h"

namespace {

// Each face's normal weighted by its angle at the vertex, so how a flat region is triangulated moves none (Thurmer and Wuthrich 1998).
std::vector<glm::vec3> vertexNormals(const tools::dragon::Scan& scan) {
    std::vector<glm::dvec3> sums(scan.positions.size(), glm::dvec3(0.0));
    for (std::size_t i = 0; i < scan.indices.size(); i += 3) {
        const std::array<unsigned int, 3> corner{scan.indices[i], scan.indices[i + 1], scan.indices[i + 2]};
        for (std::size_t c = 0; c < corner.size(); ++c) {
            const glm::dvec3 at(scan.positions[corner[c]]);
            const glm::dvec3 a = glm::dvec3(scan.positions[corner[(c + 1) % 3]]) - at;
            const glm::dvec3 b = glm::dvec3(scan.positions[corner[(c + 2) % 3]]) - at;
            const glm::dvec3 normal = glm::cross(a, b);
            const double twiceArea = glm::length(normal);
            // A face of no area faces nowhere.
            if (twiceArea > 0.0) {
                sums[corner[c]] += normal * (std::atan2(twiceArea, glm::dot(a, b)) / twiceArea);
            }
        }
    }
    std::vector<glm::vec3> normals;
    normals.reserve(sums.size());
    for (const glm::dvec3& sum : sums) {
        normals.emplace_back(glm::normalize(sum));
    }
    return normals;
}

}  // namespace

int main(int argc, char** argv) {
    const std::span<char*> args(argv, static_cast<std::size_t>(argc));
    if (args.size() != 5 || std::strcmp(args[1], "--scan") != 0 || std::strcmp(args[3], "--out") != 0) {
        std::cerr << "usage: dragon_mesh --scan dragon_vrip.ply --out PATH.gltf\n";
        return EXIT_FAILURE;
    }
    try {
        const std::filesystem::path outPath = args[4];
        tools::dragon::Scan scan = tools::dragon::readScan(args[2]);
        const std::size_t triangles = scan.indices.size() / 3;
        std::vector<glm::vec3> normals = vertexNormals(scan);
        std::vector<tools::GltfMesh> meshes(1);
        meshes.front().name = tools::dragon::kNodeName;
        meshes.front().primitives.push_back({.positions = std::move(scan.positions), .normals = std::move(normals),
                                             .indices = std::move(scan.indices)});
        std::filesystem::create_directories(outPath.parent_path());
        tools::writeGltf(outPath, meshes);
        std::cout << "dragon_mesh: wrote " << outPath.string() << " (" << triangles << " triangles)\n";
    } catch (const std::exception& e) {
        std::cerr << "dragon_mesh: " << e.what() << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
