#pragma once

#include <array>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <glm/glm.hpp>

// The Stanford dragon scenes/dragon.json renders: what dragon_mesh converts and io_validate checks.
namespace tools::dragon {

// Relative to the asset root, as every asset path is.
inline constexpr const char* kMeshPath = "geometry/dragon/dragon.gltf";

// The glTF node that draws it.
inline constexpr const char* kNodeName = "dragon";

// The scan as published: every vertex and triangle in file order, in metres.
struct Scan {
    std::vector<glm::vec3> positions;
    std::vector<unsigned int> indices;
};

// Reads the repository's ASCII PLY of float positions and triangles; throws std::runtime_error on any other layout or a short file.
inline Scan readScan(const std::filesystem::path& path) {
    std::ifstream file(path);
    const auto require = [&path](bool valid, const char* what) {
        if (!valid) {
            throw std::runtime_error(path.string() + ": " + what);
        }
    };
    std::size_t vertexCount = 0;
    std::size_t faceCount = 0;
    std::string header;
    for (std::string line; line != "end_header";) {
        require(static_cast<bool>(std::getline(file, line)), "no PLY header");
        if (line.starts_with("element vertex ")) {
            vertexCount = std::stoul(line.substr(line.rfind(' ')));
        } else if (line.starts_with("element face ")) {
            faceCount = std::stoul(line.substr(line.rfind(' ')));
        }
        if (!line.starts_with("comment ") && !line.starts_with("element ")) {
            header += line + '\n';
        }
    }
    require(header == "ply\nformat ascii 1.0\nproperty float x\nproperty float y\nproperty float z\n"
                      "property list uchar int vertex_indices\nend_header\n", "not an ASCII PLY of positions and faces alone");
    Scan scan;
    scan.positions.resize(vertexCount);
    for (glm::vec3& position : scan.positions) {
        file >> position.x >> position.y >> position.z;
    }
    scan.indices.reserve(faceCount * 3);
    for (std::size_t face = 0; face < faceCount; ++face) {
        int corners = 0;
        std::array<unsigned int, 3> corner{};
        file >> corners >> corner[0] >> corner[1] >> corner[2];
        require(file && corners == 3, "a face is missing or no triangle");
        for (const unsigned int index : corner) {
            require(index < vertexCount, "a face names a vertex past the last");
            scan.indices.push_back(index);
        }
    }
    return scan;
}

}  // namespace tools::dragon
