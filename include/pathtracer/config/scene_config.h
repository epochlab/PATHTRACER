#pragma once

#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <variant>
#include <vector>

#include <glm/glm.hpp>

#include "pathtracer/scene/cie.h"
#include "pathtracer/scene/material.h"
#include "pathtracer/scene/measured.h"
#include "pathtracer/scene/rgb.h"
#include "pathtracer/scene/spectrum.h"

namespace pathtracer::config {

// One entry of the scene's instance tree: a copy of a glTF node, a group, or both, its transform applying to its children.
struct InstanceConfig {
    std::string name;  // unique where the entry places a node: what materialOverrides, textures and casters call the copy
    std::optional<std::string> node;  // the glTF node whose subtree it places; nullopt on a group
    std::optional<std::string> gltfPath;  // the file node is in, relative to ASSET_ROOT_DIR; nullopt is the scene model's
    glm::vec3 position{0.0F};
    glm::vec3 rotation{0.0F};  // degrees; Rz*Ry*Rx as ModelConfig::rotation, so X applies first
    glm::vec3 scale{1.0F};  // per axis, applied before rotation; negative mirrors, and loadSceneConfig rejects zero
    std::vector<InstanceConfig> children;
};

// What geometry to load and where to place it: the root pose lights and requests turn even when no glTF is named.
struct ModelConfig {
    std::optional<std::string> gltfPath;  // relative to ASSET_ROOT_DIR, as every asset path is; nullopt when the scene has no model
    glm::vec3 position;         // model root, composed on top of the glTF's own node transforms
    glm::vec3 rotation;  // degrees; the root rotation is Rz*Ry*Rx, so X applies first
    bool vertexColor = true;  // glTF COLOR_0 multiplies base_color; false reads every vertex as white. Optional, default true
    std::optional<std::vector<InstanceConfig>> instances;  // the copies to draw in place of the glTF's own scene; nullopt draws that scene
};

// What lights the scene, IBL half.
struct EnvironmentConfig {
    std::string hdriPath;  // environment map, relative to ASSET_ROOT_DIR
    // Whether the environment is a light (NEE, MIS, contributing to every miss) rather than just the background. Optional, default true.
    bool lightEnabled = true;
    std::optional<std::string> colorSpace;  // the map's OCIO colour space, overriding its file's tag. Optional
    std::optional<float> illuminanceLux;  // lux on an upward plane in the map's frame its texels are scaled to; absent reads them as cd/m^2
};

// A height map supplying a normal input by bump: the image and the world-space height, in metres, of one unit of its value.
struct BumpConfig {
    std::string path;
    float heightMetres;
};

// One input's texture relative to ASSET_ROOT_DIR; colorSpace only on a colour input, channel only on a scalar one, bump only on a normal.
struct TextureConfig {
    std::optional<std::string> path;  // required except on a normal input, which may be a bump alone
    std::optional<std::string> colorSpace;  // OCIO space overriding the file's tag
    int channel = 0;  // R, G or B as 0, 1, 2: the channel a scalar input reads, so a packed glTF metallic-roughness map binds
    std::optional<BumpConfig> bump;
};

// A size.x by size.y rectangle in the local XY plane, width along X and height along Y; loadSceneConfig rejects non-positive extents.
struct QuadShape {
    glm::vec2 size;
};

// A disk of `radius` in the local XY plane; loadSceneConfig rejects a non-positive one.
struct DiskShape {
    float radius;
};

// A sphere of `radius`, closed so emitting outward only: it takes no twoSided key. loadSceneConfig rejects a non-positive radius.
struct SphereShape {
    float radius;
};

// A glTF's triangles, materials ignored, pivoting on their bounding-box centre and uniformly scaled about it before rotation.
struct MeshShape {
    std::string gltfPath;  // relative to ASSET_ROOT_DIR
    float scale = 1.0F;    // optional, default 1; loadSceneConfig rejects a non-positive one
};

// scene.json's nits: luminance in cd/m^2 at every emitting point, the scene-linear unit.
struct Luminance {
    float candelasPerSquareMetre;
};

// A Lambertian emitter's luminous flux; buildLights resolves it to Phi / (pi A sides) over the placed emitting area.
struct LuminousFlux {
    float lumens;
};

// An area light about its local origin, spectrum * luminance leaving along local -Z (quad, disk), outward (sphere) or each face's front.
struct LightConfig {
    glm::vec3 position;  // the shape's centre, before the model root transform
    glm::vec3 rotation;  // degrees; Rz*Ry*Rx as ModelConfig::rotation, so X applies first
    std::variant<QuadShape, DiskShape, SphereShape, MeshShape> shape;
    pathtracer::scene::EmissionSpectrum spectrum;  // at 1 cd/m^2: the source's (colour, kelvin, CIE lamp or CSV) times the filter
    std::variant<Luminance, LuminousFlux> emission;  // exactly one of scene.json's nits or lumens, positive
    bool twoSided = false;  // a sphere's stays false
    // The locus a kelvin override resolves on; a colour, CIE lamp or CSV source keeps the blackbody default.
    pathtracer::scene::cie::Illuminant illuminant = pathtracer::scene::cie::Illuminant::Blackbody;
    pathtracer::scene::cie::Spectrum filter = pathtracer::scene::cie::kUnitSpectrum;  // transmittance; a kelvin override keeps it
    bool visible = true;  // false hides its surface from the camera alone: it still lights, reflects and casts shadows
};

// A volume material file, MaterialX anisotropic_vdf's inputs: coefficients per unit of the grid's own space at density 1.
struct VolumeMaterialConfig {
    pathtracer::scene::Rgb absorption;
    pathtracer::scene::Rgb scattering;
    float anisotropy;  // Henyey-Greenstein g in (-1, 1), positive forward
    float density = 1.0F;  // multiplies the grid's values: thickness without changing colour or albedo. Optional, default 1
};

// Where the scene's camera stands and the depths it sees, which follow the scene's scale; lens, film and exposure are profile.json's.
struct SceneCameraConfig {
    glm::vec3 position;
    glm::vec3 rotation;  // degrees; Rz*Ry*Rx as every rotation key, so X applies first
    // Metres along the ray; Camera::validate holds 0 < nearClip < farClip once the camera is assembled.
    float nearClip;
    float farClip;
};

// A VDB density grid as a heterogeneous medium in world space, not under the model root: sigma(x) = density(x) * coefficient.
struct VolumeConfig {
    std::string vdbPath;  // relative to ASSET_ROOT_DIR
    std::string grid;  // the FloatGrid's name in the file
    glm::vec3 position;
    glm::vec3 rotation;  // degrees; Rz*Ry*Rx as ModelConfig::rotation, so X applies first
    float scale = 1.0F;  // uniform, applied first; coefficients are in grid units, so scaling keeps the optical depth
    std::string materialPath;  // a VolumeMaterialConfig file, relative to ASSET_ROOT_DIR
};

// A material file: OpenPBR Surface v1.1.1 constants under their specification names, every omitted input at its default.
struct MaterialConfig : pathtracer::scene::OpenPbrInputs<pathtracer::scene::Constant> {
    pathtracer::scene::RandomCheckerInputs randomCheckers;  // inputs a {"randomChecker": {...}} object drives; their constants stay default
    std::shared_ptr<const pathtracer::scene::MeasuredMaterial> measuredData;  // what measured views; null where nothing is measured
};

// A node's material: a material file's path relative to ASSET_ROOT_DIR, or a material written in place in the scene file.
using MaterialSource = std::variant<std::string, MaterialConfig>;

// The asset to load and how to shade and light it: what is specific to this scene, as against ProfileConfig's session-wide defaults.
struct SceneConfig {
    ModelConfig model;  // optional in the file: absent is no glTF at the identity pose
    EnvironmentConfig environment;
    // Relative to ASSET_ROOT_DIR, a material JSON (materials/clay.json), matching ModelConfig::gltfPath; required exactly with a model.
    std::optional<std::string> materialPath;
    // glTF node name -> material path or inline material, overriding materialPath for that instance. Optional; absent means none.
    std::map<std::string, MaterialSource> materialOverrides;
    // glTF node name -> {OpenPBR input name -> texture}, a path string or a TextureConfig object; the only texture source. Optional.
    std::map<std::string, std::map<std::string, TextureConfig>> textures;
    // glTF node names manifold NEE walks through: smooth all-delta surfaces only, checked once materials bind. Optional; absent is none.
    std::set<std::string> casters;
    // Area lights, in the glTF's own vertex space (ModelConfig position/rotation applies too). Optional; absent means none.
    std::vector<LightConfig> lights;
    // VDB media in world space. Optional; absent means none.
    std::vector<VolumeConfig> volumes;
    SceneCameraConfig camera;
};

// Reads and parses path, light CSVs from assetRoot; nullopt and a stderr log on any failure. User input: surfaced, not asserted.
[[nodiscard]] std::optional<SceneConfig> loadSceneConfig(const std::string& path, const std::string& assetRoot);

// Reads and parses a material file (e.g. assets/materials/clay.json), its spectral data from assetRoot. Fails as loadSceneConfig.
[[nodiscard]] std::optional<MaterialConfig> loadMaterialConfig(const std::string& path, const std::string& assetRoot);

// Reads and validates a volume material file (e.g. assets/materials/volume.json). Same failure contract as loadSceneConfig.
[[nodiscard]] std::optional<VolumeMaterialConfig> loadVolumeMaterialConfig(const std::string& path);

}  // namespace pathtracer::config
