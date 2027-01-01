// Writes the basic shapes a scene's instances copy as one glTF, a mesh and a node of its name per shape.

#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <iostream>
#include <vector>

#include "gltf_writer.h"
#include "primitives_mesh.h"

int main(int argc, char** argv) {
    namespace primitives = tools::primitives;
    std::filesystem::path outPath = std::filesystem::path(ASSET_ROOT_DIR) / primitives::kMeshPath;
    if (argc == 3 && std::strcmp(argv[1], "--out") == 0) {
        outPath = argv[2];
    } else if (argc != 1) {
        std::cerr << "usage: primitives_mesh [--out PATH.gltf]\n";
        return EXIT_FAILURE;
    }
    try {
        const primitives::Settings settings = primitives::loadSettings(std::filesystem::path(ASSET_ROOT_DIR) / "config/geometry.json");
        if (outPath.has_parent_path()) {
            std::filesystem::create_directories(outPath.parent_path());
        }
        const std::vector<tools::GltfMesh> meshes = primitives::makeAll(settings);
        tools::writeGltf(outPath, meshes);
        std::cout << "primitives_mesh: wrote " << outPath.string() << '\n';
        for (const tools::GltfMesh& mesh : meshes) {
            std::cout << "  " << mesh.name << ": " << mesh.primitives.front().indices.size() / 3 << " triangles\n";
        }
        std::cout << "  sphere's largest triangle is " << primitives::areaSpread(meshes.front().primitives.front())
                  << " times its smallest; torus polygons are " << primitives::torusPolygonAspect(settings.torus) << " times as wide as high\n";
    } catch (const std::exception& e) {
        std::cerr << "primitives_mesh: " << e.what() << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
