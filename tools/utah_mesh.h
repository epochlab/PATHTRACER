#pragma once

#include <filesystem>
#include <fstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

// The 2026 Utah Teapot scenes/utah.json renders: what utah_mesh writes and io_validate checks.
namespace tools::utah {

// Relative to the asset root, as every asset path is.
inline constexpr const char* kMeshPath = "geometry/utah/utah_2026.gltf";

struct Settings {
    int resolution;       // segments along each patch edge
    float metresPerUnit;  // the source model is unitless
};

// profile.json's utahMesh; resolution has the official page's range less 1, at which its mesh is not closed.
inline Settings settings(const std::filesystem::path& profile) {
    std::ifstream file(profile);
    const nlohmann::json block = nlohmann::json::parse(file).at("utahMesh");
    const Settings result{block.at("resolution").get<int>(), block.at("metresPerUnit").get<float>()};
    if (result.resolution < 2 || result.resolution > 128) {
        throw std::invalid_argument(profile.string() + ": utahMesh.resolution must be an integer from 2 to 128");
    }
    if (!(result.metresPerUnit > 0.0F)) {
        throw std::invalid_argument(profile.string() + ": utahMesh.metresPerUnit must be positive");
    }
    return result;
}

}  // namespace tools::utah
