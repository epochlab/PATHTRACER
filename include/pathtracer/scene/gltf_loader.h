#pragma once

#include <optional>
#include <string>
#include <vector>

#include <glm/glm.hpp>

#include "pathtracer/scene/light.h"
#include "pathtracer/scene/material.h"
#include "pathtracer/scene/ray_types.h"
#include "pathtracer/scene/shading_scene.h"

namespace pathtracer::scene {

// One placed glTF primitive: its material and world transform. Geometry lives only in LoadedModel's triangles.
struct MeshInstance {
    Material material;
    glm::mat4 transform;
    std::string name;  // owning glTF node's name, empty if the node has none; keys SceneConfig::materialOverrides/textures
    bool caster = false;  // SceneConfig::casters names it: manifold NEE walks its smooth surface toward the lights
    bool visible = true;  // LightConfig::visible: false where camera rays pass a light's surface by
};

struct LoadedModel {
    std::vector<MeshInstance> instances;
    std::vector<Triangle> worldTriangles;  // triangles.world's positions, index for index, for EmbreeAccel::build
    SceneTriangles triangles;
    // Disk and sphere lights' native surfaces, for EmbreeAccel::build; a glTF contributes none.
    std::vector<AnalyticShape> shapes;
};

// One copy of a glTF node's subtree: the node by name, the name its instances take, and its transform under the model root.
struct NodeCopy {
    std::string node;
    std::string name;
    glm::mat4 transform;
};

// path's geometry with neutral materials, `placed` in place of the file's own scene; vertexColor false reads COLOR_0 as absent (white).
std::optional<LoadedModel> loadGltf(const std::string& path, const glm::mat4& rootTransform = glm::mat4(1.0F),
                                    bool vertexColor = true, const std::optional<std::vector<NodeCopy>>& placed = std::nullopt);

// Adds another file's model to `model`, its instances after those there and every index into them moved to match.
void appendModel(LoadedModel& model, LoadedModel other);

// Appends each light's emitting surface and one instance to `model`, and its index to `instanceLightIndex`, pre-sized to instances, all -1.
void appendLightGeometry(LoadedModel& model, const std::vector<AreaLight>& lights, std::vector<int>& instanceLightIndex);

}  // namespace pathtracer::scene
