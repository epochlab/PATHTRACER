#include "pathtracer/scene/material_binding.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string_view>
#include <type_traits>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include <glm/gtc/matrix_transform.hpp>

#include "pathtracer/scene/rotation.h"
#include "transport.h"

namespace pathtracer::scene {

namespace {

// A key naming no instance is a typo: rejected, so a scene never renders silently with the wrong material or texture.
template <typename Overrides>
bool everyKeyNamesAnInstance(const Overrides& overrides, std::span<const MeshInstance> instances, const char* caller,
                             const char* field) {
    std::set<std::string_view> instanceNames;
    for (const MeshInstance& instance : instances) {
        instanceNames.insert(instance.name);
    }
    for (const auto& entry : overrides) {
        // A map's key, or a set's element: both name a node.
        const std::string& key = [&]() -> const std::string& {
            if constexpr (requires { entry.first; }) {
                return entry.first;
            } else {
                return entry;
            }
        }();
        if (!instanceNames.contains(key)) {
            std::cerr << caller << ": " << field << " key '" << key << "' matches no glTF node\n";
            return false;
        }
    }
    return true;
}

// Why a material cannot bound a manifold chain, or nullptr: every lobe a delta with untextured bend inputs (Hanika et al. 2015).
const char* casterRejection(const Material& material) {
    const auto fixed = [](const MaterialInput<float>& input) { return std::holds_alternative<float>(input); };
    if (material.geometryThinWalled) {
        return "is thin-walled, so it bends nothing";
    }
    if (!isConstant(material.geometryOpacity, 1.0F)) {
        return "has geometry_opacity below 1";
    }
    if (!isConstant(material.specularRoughness, 0.0F) || !isConstant(material.fuzzWeight, 0.0F) ||
        !(isConstant(material.coatWeight, 0.0F) || isConstant(material.coatRoughness, 0.0F))) {
        return "is not smooth: specular_roughness, fuzz_weight and any coat's roughness must be 0";
    }
    if (!isConstant(material.baseMetalness, 1.0F) && !isConstant(material.transmissionWeight, 1.0F)) {
        return "keeps a non-delta base: base_metalness or transmission_weight must be 1";
    }
    if (material.geometryNormal.map || material.geometryNormal.height || material.geometryCoatNormal.map ||
        material.geometryCoatNormal.height) {
        return "has a normal or bump input";
    }
    if (!fixed(material.specularIor) || !fixed(material.specularWeight) || !fixed(material.baseMetalness) ||
        !fixed(material.transmissionDispersionScale) || !fixed(material.transmissionDispersionAbbeNumber)) {
        return "has a textured index, specular_weight, base_metalness or dispersion";
    }
    return nullptr;
}

// translate * rotationXyz: the one placement convention shared by the model root and every light.
glm::mat4 placementTransform(const glm::vec3& position, const glm::vec3& rotationDegrees) {
    return glm::translate(glm::mat4(1.0F), position) * glm::mat4(rotationXyz(rotationDegrees));
}

// NOLINTNEXTLINE(misc-no-recursion): the scene file's tree as one matrix per copy, so a ray crosses one level however deep the tree.
void flattenInstances(const std::vector<pathtracer::config::InstanceConfig>& entries, const glm::mat4& parent, const std::string& modelPath,
                      std::map<std::string, std::optional<std::vector<NodeCopy>>>& files) {
    for (const pathtracer::config::InstanceConfig& entry : entries) {
        const glm::mat4 transform = parent * placementTransform(entry.position, entry.rotation) * glm::scale(glm::mat4(1.0F), entry.scale);
        if (entry.node) {
            std::optional<std::vector<NodeCopy>>& copies = files[entry.gltfPath.value_or(modelPath)];
            if (!copies) {
                copies.emplace();
            }
            copies->push_back({*entry.node, entry.name, transform});
        }
        flattenInstances(entry.children, transform, modelPath, files);
    }
}

// The frame a normal input's map or bump bends: each a tangent-space map, a bump, or both, rather than a texture replacing a constant.
constexpr NormalInput Material::*normalInputNamed(std::string_view name) {
    return name == "geometry_normal"        ? &Material::geometryNormal
           : name == "geometry_coat_normal" ? &Material::geometryCoatNormal
                                            : nullptr;
}

// The frame a tangent input's map turns: RGB data like a normal map, giving the anisotropy's direction.
constexpr NormalInput Material::*tangentInputNamed(std::string_view name) {
    return name == "geometry_tangent"        ? &Material::geometryNormal
           : name == "geometry_coat_tangent" ? &Material::geometryCoatNormal
                                             : nullptr;
}

// A file opens once per (path, channel count, role, colour space, channel offset), however many inputs and nodes share it.
using TextureKey = std::tuple<std::string, int, pathtracer::gfx::ImageRole, std::optional<std::string>, int>;

// An input's specification and channel count by name; nullopt for a name that is no OpenPBR input.
struct NamedInput {
    InputSpec spec;
    int channels;
};

std::optional<NamedInput> inputNamed(std::string_view name) {
    const OpenPbrInputs<Constant> defaults{};  // every input at its specification default
    std::optional<NamedInput> found;
    forEachInput(
        [&](const InputSpec& spec, const auto& value) {
            if (spec.name == name) {
                found = NamedInput{spec, std::is_same_v<std::decay_t<decltype(value)>, float> ? pathtracer::gfx::kScalarChannels
                                                                                               : pathtracer::gfx::kRgbChannels};
            }
        },
        defaults);
    return found;
}

// One image a binding opens, and the range its texels are clamped into; none for a normal or height map, whose any finite value is data.
struct ImageKey {
    TextureKey key;
    std::optional<InputRange> range;
};

// A binding resolved against its input: the input's image (a normal input's map) and a normal input's height map.
struct ResolvedBinding {
    std::optional<ImageKey> image;
    std::optional<ImageKey> bump;
    float bumpHeightMetres = 0.0F;
};

// The images a binding opens, or why it cannot apply to its input.
std::variant<ResolvedBinding, std::string> resolveBinding(const std::string& name, const pathtracer::config::TextureConfig& texture) {
    using pathtracer::gfx::ImageRole;
    if (name == "geometry_thin_walled") {
        return "is uniform: not textureable";
    }
    if (normalInputNamed(name) != nullptr) {
        if (texture.channel != 0) {
            return "a normal map reads R, G and B, so it takes no channel";
        }
        ResolvedBinding resolved;
        if (texture.path) {
            resolved.image = ImageKey{{*texture.path, pathtracer::gfx::kRgbChannels, ImageRole::Data, texture.colorSpace, 0}, std::nullopt};
        }
        if (texture.bump) {
            resolved.bump = ImageKey{{texture.bump->path, pathtracer::gfx::kScalarChannels, ImageRole::Data, std::nullopt, 0}, std::nullopt};
            resolved.bumpHeightMetres = texture.bump->heightMetres;
        }
        if (!resolved.image && !resolved.bump) {
            return "binds neither a normal map nor a bump";
        }
        return resolved;
    }
    if (tangentInputNamed(name) != nullptr) {
        if (!texture.path) {
            return "binds no path";
        }
        if (texture.bump || texture.channel != 0) {
            return "a tangent map reads R, G and B, so it takes no channel and no bump";
        }
        return ResolvedBinding{ImageKey{{*texture.path, pathtracer::gfx::kRgbChannels, ImageRole::Data, texture.colorSpace, 0}, std::nullopt},
                               std::nullopt};
    }
    const std::optional<NamedInput> input = inputNamed(name);
    if (!input) {
        return "is not an OpenPBR input";
    }
    if (!texture.path) {
        return "binds no path";
    }
    if (texture.bump) {
        return "only a normal input takes a bump";
    }
    if (input->channels != pathtracer::gfx::kScalarChannels && texture.channel != 0) {
        return "a colour input reads R, G and B, so it takes no channel";
    }
    return ResolvedBinding{ImageKey{{*texture.path, input->channels, input->spec.role, texture.colorSpace, texture.channel}, input->spec.range},
                           std::nullopt};
}

// A texture with the extremes of its finest level: every texel lies in an interval input's range iff both extremes do.
struct OpenedTexture {
    TextureHandle texture;
    float min;
    float max;
};

// Opens the texture and scans its finest level once, so a tiled file served in place is checked as a derived one is.
std::optional<OpenedTexture> openScanned(const std::string& path, const TextureKey& key) {
    const auto& [file, channels, role, colorSpace, offset] = key;
    TextureHandle texture = pathtracer::gfx::openTexture(path, channels, role, pathtracer::gfx::TextureWrap::Repeat, colorSpace, offset);
    const std::optional<pathtracer::gfx::HdrImage> texels = texture ? pathtracer::gfx::readTexels(*texture) : std::nullopt;
    if (!texels || !std::all_of(texels->texels.begin(), texels->texels.end(), [](float t) { return std::isfinite(t); })) {
        return std::nullopt;
    }
    const auto [min, max] = std::minmax_element(texels->texels.begin(), texels->texels.end());
    return OpenedTexture{std::move(texture), *min, *max};
}

// Opens an image once into `loaded`; false, logged, when it fails. A texel past the range is reported here and clamped at lookup.
bool openImage(std::map<TextureKey, OpenedTexture>& loaded, const ImageKey& image, const std::string& assetRoot, const std::string& where) {
    auto it = loaded.find(image.key);
    if (it == loaded.end()) {
        std::optional<OpenedTexture> opened = openScanned(assetRoot + "/" + std::get<0>(image.key), image.key);
        if (!opened) {
            std::cerr << "bindSceneTextures: " << where << " texture '" << std::get<0>(image.key) << "' failed to load or holds a non-finite texel\n";
            return false;
        }
        it = loaded.emplace(image.key, std::move(*opened)).first;
    }
    const OpenedTexture& opened = it->second;
    if (image.range && !(inRange(opened.min, *image.range) && inRange(opened.max, *image.range))) {
        std::cerr << "bindSceneTextures: " << where << " texture '" << std::get<0>(image.key) << "' spans [" << opened.min << ", " << opened.max
                  << "], outside the input's range; texels are clamped into it\n";
    }
    return true;
}

// Writes one resolved binding into the material: its input's texture, or a normal input's map and height map.
void assignBinding(Material& material, const std::string& name, const ResolvedBinding& binding,
                   const std::map<TextureKey, OpenedTexture>& loaded) {
    const auto textureOf = [&](const std::optional<ImageKey>& image) { return image ? loaded.at(image->key).texture : nullptr; };
    // Field by field: a frame's normal and tangent inputs bind independently, in either order.
    if (NormalInput Material::*const normal = normalInputNamed(name); normal != nullptr) {
        NormalInput& input = material.*normal;
        input.map = textureOf(binding.image);
        input.height = textureOf(binding.bump);
        input.heightMetres = binding.bumpHeightMetres;
        return;
    }
    if (NormalInput Material::*const tangent = tangentInputNamed(name); tangent != nullptr) {
        (material.*tangent).tangent = textureOf(binding.image);
        return;
    }
    forEachInput(
        [&](const InputSpec& spec, auto& input) {
            if (spec.name == name) {
                input = textureOf(binding.image);
            }
        },
        material);
}

}  // namespace

bool applySceneMaterials(std::span<MeshInstance> instances, const std::string& materialPath,
                         const std::map<std::string, pathtracer::config::MaterialSource>& materialOverrides, const std::string& assetRoot) {
    if (!everyKeyNamesAnInstance(materialOverrides, instances, "applySceneMaterials", "materialOverrides")) {
        return false;
    }
    // Each file parsed and each inline material resolved once, however many nodes or primitives share it; failure touches no instance.
    std::map<std::string, Material> byPath;
    const auto load = [&](const std::string& path) -> const Material* {
        if (const auto it = byPath.find(path); it != byPath.end()) {
            return &it->second;
        }
        const std::optional<pathtracer::config::MaterialConfig> constants =
            pathtracer::config::loadMaterialConfig(assetRoot + "/" + path, assetRoot);
        if (!constants) {
            std::cerr << "applySceneMaterials: material '" << path << "' failed to load\n";
            return nullptr;
        }
        return &byPath.emplace(path, materialOf(*constants, constants->randomCheckers, constants->measuredData)).first->second;
    };
    const Material* base = load(materialPath);
    if (base == nullptr) {
        return false;
    }
    std::map<std::string, Material> written;  // inline overrides by node; std::map keeps the pointers below stable
    std::map<std::string, const Material*> byNode;
    for (const auto& [node, source] : materialOverrides) {
        const Material* material = nullptr;
        if (const std::string* path = std::get_if<std::string>(&source)) {
            material = load(*path);
        } else {
            const pathtracer::config::MaterialConfig& config = std::get<pathtracer::config::MaterialConfig>(source);
            material = &written.emplace(node, materialOf(config, config.randomCheckers, config.measuredData)).first->second;
        }
        if (material == nullptr) {
            return false;
        }
        byNode.emplace(node, material);
    }
    for (MeshInstance& instance : instances) {
        const auto it = byNode.find(instance.name);
        instance.material = it == byNode.end() ? *base : *it->second;
    }
    return true;
}

bool markCasters(std::span<MeshInstance> instances, const std::set<std::string>& casters) {
    if (!everyKeyNamesAnInstance(casters, instances, "markCasters", "casters")) {
        return false;
    }
    for (const MeshInstance& instance : instances) {
        if (casters.contains(instance.name)) {
            if (const char* reason = casterRejection(instance.material)) {
                std::cerr << "markCasters: casters node '" << instance.name << "' " << reason << '\n';
                return false;
            }
        }
    }
    for (MeshInstance& instance : instances) {
        instance.caster = casters.contains(instance.name);
    }
    return true;
}

bool bindSceneTextures(std::span<MeshInstance> instances,
                       const std::map<std::string, std::map<std::string, pathtracer::config::TextureConfig>>& textures,
                       const std::string& assetRoot) {
    if (!everyKeyNamesAnInstance(textures, instances, "bindSceneTextures", "textures")) {
        return false;
    }
    for (const MeshInstance& instance : instances) {
        if (const auto it = textures.find(instance.name); it != textures.end()) {
            for (const auto& entry : it->second) {
                // A texture would replace a measured input's RGB and leave its spectrum, so it cannot bind there.
                if (instance.material.measuredData && measures(*instance.material.measuredData, entry.first)) {
                    std::cerr << "bindSceneTextures: '" << instance.name << "' " << entry.first << " is measured: a texture cannot replace it\n";
                    return false;
                }
            }
        }
    }
    // Every binding resolved and every image opened before any instance changes, each distinct image once.
    std::map<std::pair<std::string, std::string>, ResolvedBinding> resolved;
    std::map<TextureKey, OpenedTexture> loaded;
    for (const auto& [nodeName, inputs] : textures) {
        for (const auto& [name, texture] : inputs) {
            const std::string where = "'" + nodeName + "' " + name;
            std::variant<ResolvedBinding, std::string> binding = resolveBinding(name, texture);
            if (const std::string* fault = std::get_if<std::string>(&binding)) {
                std::cerr << "bindSceneTextures: " << where << ": " << *fault << "\n";
                return false;
            }
            const ResolvedBinding& images = std::get<ResolvedBinding>(binding);
            if ((images.image && !openImage(loaded, *images.image, assetRoot, where)) ||
                (images.bump && !openImage(loaded, *images.bump, assetRoot, where))) {
                return false;
            }
            resolved.emplace(std::pair{nodeName, name}, images);
        }
    }
    for (MeshInstance& instance : instances) {
        if (const auto it = textures.find(instance.name); it != textures.end()) {
            for (const auto& entry : it->second) {
                assignBinding(instance.material, entry.first, resolved.at({instance.name, entry.first}), loaded);
            }
        }
    }
    return true;
}

namespace {

// A checker's pattern, whatever its levels: inputs sharing one share its cells.
using CheckerPattern = std::pair<float, std::uint32_t>;

// The pattern's bits over every cell that bounds touch, one texel each; null, logged, where the tile cache could not hold them.
std::shared_ptr<const CheckerCells> cellsOver(const CheckerPattern& pattern, const glm::vec2& lo, const glm::vec2& hi) {
    const auto& [cellSize, seed] = pattern;
    const glm::dvec2 first = glm::floor(glm::dvec2(lo) / static_cast<double>(cellSize));
    const glm::dvec2 count = glm::floor(glm::dvec2(hi) / static_cast<double>(cellSize)) - first + 1.0;
    if (!(count.x * count.y * sizeof(float) <= static_cast<double>(pathtracer::gfx::textureCacheBytes()))) {
        std::cerr << "bindCheckerCells: a randomChecker spans " << count.x << " x " << count.y
                  << " cells, past the texture cache: it stays point-sampled, noisy where minified\n";
        return nullptr;
    }
    pathtracer::gfx::HdrImage bits =
        pathtracer::gfx::makeImage(static_cast<int>(count.x), static_cast<int>(count.y), pathtracer::gfx::kScalarChannels);
    for (int y = 0; y < bits.height; ++y) {
        for (int x = 0; x < bits.width; ++x) {
            pathtracer::gfx::writeTexel(bits, x, y, checkerBit(first + glm::dvec2(x, y), seed) ? 1.0F : 0.0F);
        }
    }
    TextureHandle texture = pathtracer::gfx::makeTexture(bits, pathtracer::gfx::TextureWrap::Repeat);
    return texture ? std::make_shared<const CheckerCells>(CheckerCells{std::move(texture), first, count}) : nullptr;
}

// visit(checker) over each random checker among the material's inputs.
template <typename Visit>
void forEachChecker(Material& material, Visit visit) {
    forEachInput(
        [&](const InputSpec&, auto& input) {
            if (auto* checker = std::get_if<RandomChecker>(&input)) {
                visit(*checker);
            }
        },
        material);
}

}  // namespace

void bindCheckerCells(std::span<MeshInstance> instances, const SceneTriangles& triangles) {
    struct Extent {
        glm::vec2 lo{std::numeric_limits<float>::infinity()};
        glm::vec2 hi{-std::numeric_limits<float>::infinity()};
        std::shared_ptr<const CheckerCells> cells;
    };
    std::vector<std::vector<Extent*>> patternsOf(instances.size());
    std::map<CheckerPattern, Extent> extents;
    for (std::size_t i = 0; i < instances.size(); ++i) {
        forEachChecker(instances[i].material,
                       [&](const RandomChecker& checker) { patternsOf[i].push_back(&extents[{checker.cellSize, checker.seed}]); });
    }
    if (extents.empty()) {
        return;
    }
    // Lights' instances follow the surfaces' and carry no material input of their own.
    const auto checkered = [&](int instance) {
        return static_cast<std::size_t>(instance) < instances.size() && !patternsOf[static_cast<std::size_t>(instance)].empty();
    };
    triangles.forEach(checkered, [&](TriangleRef, const SurfaceTriangle& triangle) {
        for (Extent* covered : patternsOf[static_cast<std::size_t>(triangle.instanceIndex)]) {
            covered->lo = glm::min(covered->lo, glm::min(triangle.v0.uv, glm::min(triangle.v1.uv, triangle.v2.uv)));
            covered->hi = glm::max(covered->hi, glm::max(triangle.v0.uv, glm::max(triangle.v1.uv, triangle.v2.uv)));
        }
    });
    for (auto& [pattern, covered] : extents) {
        covered.cells = cellsOver(pattern, covered.lo, covered.hi);
    }
    for (MeshInstance& instance : instances) {
        forEachChecker(instance.material, [&](RandomChecker& checker) { checker.cells = extents.at({checker.cellSize, checker.seed}).cells; });
    }
}

std::optional<std::vector<AreaLight>> buildLights(const std::vector<pathtracer::config::LightConfig>& lights, const glm::mat4& sceneTransform,
                                                  const std::string& assetRoot) {
    std::vector<AreaLight> placed;
    placed.reserve(lights.size());
    for (const pathtracer::config::LightConfig& light : lights) {
        const glm::mat4 lightToWorld = sceneTransform * placementTransform(light.position, light.rotation);
        const glm::vec3 centre(lightToWorld * glm::vec4(0.0F, 0.0F, 0.0F, 1.0F));
        const glm::mat3 axes(lightToWorld);
        // Placed at unit-luminance colour first: a lumens light's luminance needs the placed area, a mesh's known only once loaded.
        const EmissionSpectrum& radiance = light.spectrum;
        if (const auto* quad = std::get_if<pathtracer::config::QuadShape>(&light.shape)) {
            const glm::vec2 halfSize = 0.5F * quad->size;
            // edge0 = +X, edge1 = -Y: cross(edge0, edge1) is local -Z, the emitting side, from the (-x, +y) corner.
            placed.emplace_back(QuadLight{
                glm::vec3(lightToWorld * glm::vec4(-halfSize.x, halfSize.y, 0.0F, 1.0F)),
                glm::vec3(lightToWorld * glm::vec4(quad->size.x, 0.0F, 0.0F, 0.0F)),
                glm::vec3(lightToWorld * glm::vec4(0.0F, -quad->size.y, 0.0F, 0.0F)),
                radiance,
                light.twoSided,
            });
        } else if (const auto* disk = std::get_if<pathtracer::config::DiskShape>(&light.shape)) {
            placed.emplace_back(DiskLight{centre, glm::mat3(axes[0], -axes[1], -axes[2]), disk->radius, radiance, light.twoSided});
        } else if (const auto* sphere = std::get_if<pathtracer::config::SphereShape>(&light.shape)) {
            placed.emplace_back(SphereLight{centre, axes, sphere->radius, radiance});
        } else {
            const auto& mesh = std::get<pathtracer::config::MeshShape>(light.shape);
            std::optional<LoadedModel> model = loadGltf(assetRoot + "/" + mesh.gltfPath, glm::mat4(1.0F), /*vertexColor=*/false);
            if (!model) {
                return std::nullopt;
            }
            // Pivot on the bounding-box centre, so position places it and rotation and scale turn and size it in place.
            glm::vec3 lo(std::numeric_limits<float>::infinity());
            glm::vec3 hi(-std::numeric_limits<float>::infinity());
            // A light's faces are its light-tree leaves, each in world space, so a mesh the file repeats is written out here.
            std::vector<Triangle> faces;
            faces.reserve(static_cast<std::size_t>(model->triangles.placedCount()));
            model->triangles.forEach([](int) { return true; }, [&](TriangleRef, const ShadingTriangle& tri) {
                faces.push_back({tri.v0.position, tri.v1.position, tri.v2.position});
                lo = glm::min(lo, glm::min(tri.v0.position, glm::min(tri.v1.position, tri.v2.position)));
                hi = glm::max(hi, glm::max(tri.v0.position, glm::max(tri.v1.position, tri.v2.position)));
            });
            const glm::mat4 meshToWorld = lightToWorld * glm::scale(glm::mat4(1.0F), glm::vec3(mesh.scale)) *
                                          glm::translate(glm::mat4(1.0F), -0.5F * (lo + hi));
            for (Triangle& tri : faces) {
                for (glm::vec3* vertex : {&tri.v0, &tri.v1, &tri.v2}) {
                    *vertex = glm::vec3(meshToWorld * glm::vec4(*vertex, 1.0F));
                }
            }
            MeshLight meshLight(std::move(faces), radiance, light.twoSided);
            // A zero area has no point to sample and no surface to hit: an authoring error, not a dark light.
            if (!(meshLight.area > 0.0F)) {
                std::cerr << "buildLights: mesh light " << mesh.gltfPath << " has no area\n";
                return std::nullopt;
            }
            placed.emplace_back(std::move(meshLight));
        }
        const float luminance = emittedLuminance(light, placed.back());
        std::visit([luminance](auto& emitter) { emitter.radiance *= luminance; }, placed.back());
    }
    return placed;
}

float emittedLuminance(const pathtracer::config::LightConfig& light, const AreaLight& placed) {
    if (const auto* luminance = std::get_if<pathtracer::config::Luminance>(&light.emission)) {
        return luminance->candelasPerSquareMetre;
    }
    // Lambertian: M = pi L leaves each emitting side, so Phi = pi L A per side.
    return std::get<pathtracer::config::LuminousFlux>(light.emission).lumens / fluxPerRadiance(placed);
}

std::optional<SceneGeometry> buildSceneGeometry(const std::string& assetRoot, const pathtracer::config::ModelConfig& model,
                                                const std::vector<pathtracer::config::LightConfig>& lights, std::string& error) {
    const glm::mat4 rootTransform = placementTransform(model.position, model.rotation);
    // Each file the scene draws from, read once, and the copies it places of that file's nodes; nullopt draws the file's own scene.
    std::map<std::string, std::optional<std::vector<NodeCopy>>> files;
    if (model.instances) {
        flattenInstances(*model.instances, glm::mat4(1.0F), *model.gltfPath, files);
    } else if (model.gltfPath) {
        files.emplace(*model.gltfPath, std::nullopt);
    }
    LoadedModel loaded;
    for (const auto& [file, copies] : files) {
        std::optional<LoadedModel> read = loadGltf(assetRoot + "/" + file, rootTransform, model.vertexColor, copies);
        if (!read) {
            error = "failed to load glTF " + assetRoot + "/" + file;
            return std::nullopt;
        }
        appendModel(loaded, std::move(*read));
    }
    std::vector<int> instanceLightIndex(loaded.instances.size(), -1);
    std::optional<std::vector<AreaLight>> areaLights = buildLights(lights, rootTransform, assetRoot);
    if (!areaLights) {
        error = "failed to build the scene's lights";
        return std::nullopt;
    }
    appendLightGeometry(loaded, *areaLights, instanceLightIndex);
    for (std::size_t i = 0; i < loaded.instances.size(); ++i) {
        if (const int light = instanceLightIndex[i]; light >= 0) {
            loaded.instances[i].visible = lights[static_cast<std::size_t>(light)].visible;
        }
    }
    // After appendLightGeometry, so the lights' own instances are bounded too, and before the shapes move into the accel.
    std::vector<AabbBounds> instanceBounds =
        computeInstanceBounds(loaded.triangles, static_cast<int>(loaded.instances.size()), loaded.shapes);
    const auto accelStart = std::chrono::steady_clock::now();
    std::optional<EmbreeAccel> accel = EmbreeAccel::build(std::move(loaded.worldTriangles), std::move(loaded.shapes),
                                                          loaded.triangles.meshes, loaded.triangles.copies);
    if (!accel) {
        error = "Embree scene build failed";
        return std::nullopt;
    }
    const double accelBuildMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - accelStart).count();
    return SceneGeometry{std::move(loaded), std::move(*areaLights), std::move(instanceLightIndex), EmitterSet{}, std::move(instanceBounds),
                         std::move(*accel), accelBuildMs};
}

void bindEmitters(SceneGeometry& geometry) {
    geometry.emitters =
        buildEmitterSet(geometry.lights, geometry.model.triangles, geometry.model.instances, geometry.instanceLightIndex);
}

PathTraceSettings baseSettingsOf(const pathtracer::config::ProfileConfig& profile) {
    return PathTraceSettings{
        .samplesPerPass = 1,
        .maxBounces = profile.pathTracer.maxBounces,
        .russianRouletteStartBounce = profile.pathTracer.russianRouletteStartBounce,
        .aoMaxDistance = profile.pathTracer.aoMaxDistance,
        .replicates = profile.pathTracer.replicates,
        .denoiseFeatures = profile.denoiser.enabled,
        .lightCandidates = profile.pathTracer.lightCandidates,
        .guideProbability = profile.pathTracer.guideProbability,
        .adaptive = {profile.pathTracer.adaptiveThreshold, profile.pathTracer.adaptiveConfidence, profile.pathTracer.adaptiveMinSamples,
                     profile.pathTracer.adaptiveMarSlope, profile.pathTracer.adaptiveDynamicRange},
    };
}

}  // namespace pathtracer::scene
