#pragma once

#include <cstddef>
#include <filesystem>
#include <fstream>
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

// Writes a one-mesh .gltf at `path` with its .bin beside it, one node per entry of nodeScales; throws std::ios_base::failure on any error.
inline void writeGltf(const std::filesystem::path& path, const std::vector<GltfPrimitive>& prims, const std::vector<glm::vec3>& nodeScales) {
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
    nlohmann::json primitives = nlohmann::json::array();
    for (const GltfPrimitive& prim : prims) {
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
        primitives.push_back(primitive);
    }
    nlohmann::json nodes = nlohmann::json::array();
    nlohmann::json sceneNodes = nlohmann::json::array();
    for (const glm::vec3& scale : nodeScales) {
        sceneNodes.push_back(nodes.size());
        nodes.push_back({{"mesh", 0}, {"scale", {scale.x, scale.y, scale.z}}});
    }
    const std::filesystem::path binPath = std::filesystem::path(path).replace_extension(".bin");
    const nlohmann::json gltf = {{"asset", {{"version", "2.0"}}},
                                 {"scene", 0},
                                 {"scenes", {{{"nodes", sceneNodes}}}},
                                 {"nodes", nodes},
                                 {"meshes", {{{"primitives", primitives}}}},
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

}  // namespace tools
