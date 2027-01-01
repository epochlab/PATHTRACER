#pragma once

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

#include <glm/glm.hpp>
#include <nlohmann/json.hpp>

// Writes meshes as glTF 2.0: the io_validate fixtures and the generated tangent mesh.
namespace tools {

// One glTF primitive's data, written verbatim so each caller states the exact attributes it exercises; empty means absent.
struct GltfPrimitive {
    std::vector<glm::vec3> positions;
    std::vector<glm::vec3> normals;
    std::vector<glm::vec2> uvs;
    std::vector<glm::vec4> tangents;
    std::vector<unsigned int> indices;
    int mode = 4;  // glTF primitive.mode: 0 POINTS, 1 LINES, 4 TRIANGLES, 5 TRIANGLE_STRIP, 6 TRIANGLE_FAN
    std::vector<glm::vec3> colours = {};  // COLOR_0
};

// A named mesh and the unmoved node of its name that draws it.
struct GltfMesh {
    std::string name;
    std::vector<GltfPrimitive> primitives;
};

// Writes the meshes and `nodes`, the first `roots` of them the scene's, at `path` with its .bin beside it; throws std::ios_base::failure.
inline void writeGltf(const std::filesystem::path& path, const std::vector<GltfMesh>& sources, const nlohmann::json& nodes, std::size_t roots) {
    std::vector<unsigned char> bin;
    nlohmann::json bufferViews = nlohmann::json::array();
    nlohmann::json accessors = nlohmann::json::array();
    const auto addAccessor = [&](const auto& values, int componentType, const char* type) {
        const auto* first = reinterpret_cast<const unsigned char*>(values.data());
        const std::size_t bytes = values.size() * sizeof(values[0]);
        bufferViews.push_back({{"buffer", 0}, {"byteOffset", bin.size()}, {"byteLength", bytes}});
        bin.insert(bin.end(), first, first + bytes);
        accessors.push_back({{"bufferView", bufferViews.size() - 1}, {"componentType", componentType}, {"count", values.size()}, {"type", type}});
        return accessors.size() - 1;
    };
    constexpr int kFloat = 5126;
    constexpr int kUnsignedInt = 5125;
    nlohmann::json meshes = nlohmann::json::array();
    const auto addPrimitive = [&](const GltfPrimitive& prim) {
        nlohmann::json primitive = {{"mode", prim.mode}, {"attributes", {{"POSITION", addAccessor(prim.positions, kFloat, "VEC3")}}}};
        // glTF 2.0 3.7.2.1 requires POSITION's bounds, equal to the stored values: a float widens to JSON's double exactly.
        glm::vec3 low = prim.positions.at(0);
        glm::vec3 high = low;
        for (const glm::vec3& position : prim.positions) {
            low = glm::min(low, position);
            high = glm::max(high, position);
        }
        accessors.back()["min"] = {low.x, low.y, low.z};
        accessors.back()["max"] = {high.x, high.y, high.z};
        if (!prim.normals.empty()) {
            primitive["attributes"]["NORMAL"] = addAccessor(prim.normals, kFloat, "VEC3");
        }
        if (!prim.uvs.empty()) {
            primitive["attributes"]["TEXCOORD_0"] = addAccessor(prim.uvs, kFloat, "VEC2");
        }
        if (!prim.tangents.empty()) {
            primitive["attributes"]["TANGENT"] = addAccessor(prim.tangents, kFloat, "VEC4");
        }
        if (!prim.colours.empty()) {
            primitive["attributes"]["COLOR_0"] = addAccessor(prim.colours, kFloat, "VEC3");
        }
        if (!prim.indices.empty()) {
            primitive["indices"] = addAccessor(prim.indices, kUnsignedInt, "SCALAR");
        }
        return primitive;
    };
    for (const GltfMesh& source : sources) {
        nlohmann::json mesh = {{"primitives", nlohmann::json::array()}};
        if (!source.name.empty()) {
            mesh["name"] = source.name;
        }
        for (const GltfPrimitive& prim : source.primitives) {
            mesh["primitives"].push_back(addPrimitive(prim));
        }
        meshes.push_back(mesh);
    }
    const std::filesystem::path binPath = std::filesystem::path(path).replace_extension(".bin");
    std::vector<std::size_t> sceneNodes(roots);
    std::iota(sceneNodes.begin(), sceneNodes.end(), std::size_t{0});
    const nlohmann::json gltf = {{"asset", {{"version", "2.0"}}},
                                 {"scene", 0},
                                 {"scenes", {{{"nodes", sceneNodes}}}},
                                 {"nodes", nodes},
                                 {"meshes", meshes},
                                 {"accessors", accessors},
                                 {"bufferViews", bufferViews},
                                 {"buffers", {{{"uri", binPath.filename().string()}, {"byteLength", bin.size()}}}}};
    std::ofstream file;
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.open(binPath, std::ios::binary);
    file.write(reinterpret_cast<const char*>(bin.data()), static_cast<std::streamsize>(bin.size()));
    file.close();
    file.open(path);
    file << gltf.dump();
    file.close();
}

// Writes each mesh once with one unmoved node of its name.
inline void writeGltf(const std::filesystem::path& path, const std::vector<GltfMesh>& meshes) {
    nlohmann::json nodes = nlohmann::json::array();
    for (const GltfMesh& mesh : meshes) {
        nodes.push_back({{"name", mesh.name}, {"mesh", nodes.size()}});
    }
    writeGltf(path, meshes, nodes, nodes.size());
}

// Writes one mesh with one node per entry of nodeScales.
inline void writeGltf(const std::filesystem::path& path, const std::vector<GltfPrimitive>& prims, const std::vector<glm::vec3>& nodeScales) {
    nlohmann::json nodes = nlohmann::json::array();
    for (const glm::vec3& scale : nodeScales) {
        nodes.push_back({{"mesh", 0}, {"scale", {scale.x, scale.y, scale.z}}});
    }
    writeGltf(path, {GltfMesh{"", prims}}, nodes, nodes.size());
}

}  // namespace tools
