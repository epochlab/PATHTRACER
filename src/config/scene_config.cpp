#include "pathtracer/config/scene_config.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "json_glm.h"
#include "pathtracer/config/spectral_data.h"
#include "pathtracer/scene/cie.h"

namespace pathtracer::config {

namespace {

// An optional string key: absent is nullopt, any other type a json type_error the caller reports.
std::optional<std::string> optionalString(const nlohmann::json& object, const char* key) {
    const auto it = object.find(key);
    return it == object.end() ? std::nullopt : std::optional(it->get<std::string>());
}

// "r", "g" or "b" as a channel offset; any other value a json error, a typo never silently reading R.
int channelIndex(const nlohmann::json& value) {
    const std::string name = value.get<std::string>();
    constexpr std::string_view kChannels = "rgb";
    const std::size_t index = kChannels.find(name);
    if (name.size() != 1 || index == std::string_view::npos) {
        throw nlohmann::json::type_error::create(302, "texture channel '" + name + "' is not one of r, g, b", &value);
    }
    return static_cast<int>(index);
}

// A JSON unsigned integer in [0, 2^32 - 1]; a float, negative or wider value is a json error, never truncated.
std::uint32_t uint32Of(const nlohmann::json& value) {
    const std::uint64_t integer = value.is_number_unsigned() ? value.get<std::uint64_t>() : 0U;
    if (!value.is_number_unsigned() || integer > std::numeric_limits<std::uint32_t>::max()) {
        throw nlohmann::json::type_error::create(302, value.dump() + " is not an integer in [0, 2^32 - 1]", &value);
    }
    return static_cast<std::uint32_t>(integer);
}

// One binding: a path string, or {path, colorSpace, channel, bump: {path, height}} under a closed key set.
std::optional<TextureConfig> parseTexture(const nlohmann::json& binding, const std::string& path) {
    if (binding.is_string()) {
        return TextureConfig{binding.get<std::string>(), std::nullopt, 0, std::nullopt};
    }
    if (!onlyKnownKeys(binding, {"path", "colorSpace", "channel", "bump"}, path, "loadSceneConfig", "texture")) {
        return std::nullopt;
    }
    TextureConfig texture{optionalString(binding, "path"), optionalString(binding, "colorSpace"), 0, std::nullopt};
    if (const auto it = binding.find("channel"); it != binding.end()) {
        texture.channel = channelIndex(*it);
    }
    if (const auto it = binding.find("bump"); it != binding.end()) {
        if (!onlyKnownKeys(*it, {"path", "height"}, path, "loadSceneConfig", "bump")) {
            return std::nullopt;
        }
        texture.bump = BumpConfig{it->at("path").get<std::string>(), toFloat(it->at("height"))};
    }
    return texture;
}

// The optional "textures" block: node -> OpenPBR input name -> binding. Input names are checked where the inputs are known.
std::optional<std::map<std::string, std::map<std::string, TextureConfig>>> parseTextures(const nlohmann::json& j, const std::string& path) {
    std::map<std::string, std::map<std::string, TextureConfig>> textures;
    const auto it = j.find("textures");
    if (it == j.end()) {
        return textures;
    }
    for (const auto& [node, slots] : it->get<std::map<std::string, nlohmann::json>>()) {
        for (const auto& [slot, binding] : slots.get<std::map<std::string, nlohmann::json>>()) {
            std::optional<TextureConfig> texture = parseTexture(binding, path);
            if (!texture) {
                return std::nullopt;
            }
            textures[node][slot] = std::move(*texture);
        }
    }
    return textures;
}

// The prefix a light's data-file fault is logged under.
std::string lightCaller(const std::string& path, std::size_t index) {
    return "loadSceneConfig: " + path + ": lights[" + std::to_string(index) + "]";
}

// Logs lights[index]'s authoring error and yields nullopt, for the caller to return.
template <typename... Why>
std::nullopt_t rejectLight(const std::string& path, std::size_t index, const Why&... why) {
    ((std::cerr << "loadSceneConfig: " << path << ": lights[" << index << "] ") << ... << why) << '\n';
    return std::nullopt;
}

// A light's unit-luminance spectrum (its source times its filter), the filter, and the locus a kelvin override resolves on.
struct LightColor {
    pathtracer::scene::EmissionSpectrum spectrum;
    pathtracer::scene::cie::Spectrum filter;
    pathtracer::scene::cie::Illuminant illuminant;
};

// The source's relative spectral power: a scene-space color, a kelvin on onLocus, a CIE lamp illuminant or a measured spectrum CSV.
std::optional<pathtracer::scene::cie::Spectrum> sourcePower(const nlohmann::json& light, const std::string& path, std::size_t index,
                                                            const std::string& assetRoot, pathtracer::scene::cie::Illuminant onLocus) {
    namespace cie = pathtracer::scene::cie;
    if (const auto color = light.find("color"); color != light.end()) {
        const auto rgb = color->get<pathtracer::scene::Rgb>();
        // Negative radiance is unrepresentable and would propagate through NEE as a permanent bias no downstream clamp removes.
        if (pathtracer::scene::minChannel(rgb) < 0.0F || !(pathtracer::scene::luminance(rgb) > 0.0F)) {
            return rejectLight(path, index, "color is negative or black");
        }
        return pathtracer::scene::rgbPower(rgb);
    }
    if (const auto kelvin = light.find("kelvin"); kelvin != light.end()) {
        const double value = kelvin->get<double>();
        std::optional<cie::Spectrum> power = cie::illuminantSpectrum(onLocus, value);
        if (power) {
            return power;
        }
        if (onLocus == cie::Illuminant::Daylight) {
            return rejectLight(path, index, value, " K lies outside CIE daylight's ", cie::kDaylightMinKelvin, "-", cie::kDaylightMaxKelvin, " K");
        }
        return rejectLight(path, index, value, " K is not positive or radiates no luminance");
    }
    if (const auto spectrum = light.find("spectrum"); spectrum != light.end()) {
        return loadSpectrumCsv(assetRoot + "/" + spectrum->get<std::string>(), std::numeric_limits<double>::infinity(), Beyond::Zero,
                               lightCaller(path, index));
    }
    const auto name = light.at("illuminant").get<std::string>();
    std::optional<cie::Spectrum> power = cie::lampSpectrum(name);
    if (!power) {
        return rejectLight(path, index, "has unknown illuminant '", name,
                           "', expected blackbody or daylight with kelvin, or a CIE 015:2018 lamp: FL1-FL12, FL3.1-FL3.15, HP1-HP5, "
                           "LED-B1-B5, LED-BH1, LED-RGB1, LED-V1, LED-V2");
    }
    return power;
}

// Exactly one source (sourcePower's) and an optional filter CSV, a transmittance the light's nits or lumens include (PhysLight).
std::optional<LightColor> lightColor(const nlohmann::json& light, const std::string& path, std::size_t index, const std::string& assetRoot) {
    namespace cie = pathtracer::scene::cie;
    const std::optional<std::string> illuminant = optionalString(light, "illuminant");
    const bool locus = illuminant == "blackbody" || illuminant == "daylight";
    const bool hasKelvin = light.contains("kelvin");
    const int sources = static_cast<int>(light.contains("color")) + static_cast<int>(hasKelvin) +
                        static_cast<int>(light.contains("spectrum")) + static_cast<int>(illuminant && !locus);
    if (sources != 1) {
        return rejectLight(path, index, "needs exactly one of color, kelvin, spectrum or a CIE lamp illuminant");
    }
    if (locus && !hasKelvin) {
        return rejectLight(path, index, "illuminant ", *illuminant, " needs kelvin");
    }
    const cie::Illuminant onLocus = illuminant == "daylight" ? cie::Illuminant::Daylight : cie::Illuminant::Blackbody;
    const std::optional<cie::Spectrum> power = sourcePower(light, path, index, assetRoot, onLocus);
    if (!power) {
        return std::nullopt;
    }
    cie::Spectrum filter = cie::kUnitSpectrum;
    if (const auto it = light.find("filter"); it != light.end()) {
        std::optional<cie::Spectrum> transmittance =
            loadSpectrumCsv(assetRoot + "/" + it->get<std::string>(), 1.0, Beyond::Zero, lightCaller(path, index));
        if (!transmittance) {
            return std::nullopt;
        }
        filter = *transmittance;
    }
    std::optional<pathtracer::scene::EmissionSpectrum> emission = pathtracer::scene::filteredEmission(*power, filter);
    if (!emission) {
        return rejectLight(path, index, "passes no luminance: its spectrum or filter is dark over the visible range");
    }
    return LightColor{*emission, filter, onLocus};
}

// Exactly one of nits (luminance, cd/m^2) or lumens (luminous flux), positive: a zero light is an authoring error, not a dark one.
std::optional<std::variant<Luminance, LuminousFlux>> lightEmission(const nlohmann::json& light, const std::string& path,
                                                                   std::size_t index) {
    const auto luminance = light.find("nits");
    const auto lumens = light.find("lumens");
    if ((luminance == light.end()) == (lumens == light.end())) {
        std::cerr << "loadSceneConfig: " << path << ": lights[" << index << "] needs exactly one of nits or lumens\n";
        return std::nullopt;
    }
    const bool isLuminance = luminance != light.end();
    const float value = toFloat(isLuminance ? *luminance : *lumens);
    if (!(value > 0.0F)) {
        std::cerr << "loadSceneConfig: " << path << ": lights[" << index << "] " << (isLuminance ? "nits " : "lumens ") << value
                  << " is not positive\n";
        return std::nullopt;
    }
    if (isLuminance) {
        return Luminance{value};
    }
    return LuminousFlux{value};
}

// The type's own shape, its keys closed per type; nullopt logs an unknown type, a foreign key or a non-positive extent.
std::optional<std::variant<QuadShape, DiskShape, SphereShape, MeshShape>> lightShape(const nlohmann::json& light, const std::string& path,
                                                                                 std::size_t index) {
    const auto type = light.at("type").get<std::string>();
    const auto reject = [&](const char* why) {
        std::cerr << "loadSceneConfig: " << path << ": lights[" << index << "] " << why << '\n';
        return std::nullopt;
    };
    // Each extent is a measure: zero subtends no solid angle, and a negative size would mirror a quad and flip which face emits.
    if (type == "quad") {
        if (!onlyKnownKeys(light, {"type", "position", "rotation", "size", "color", "kelvin", "illuminant", "spectrum", "filter", "nits", "lumens", "twoSided", "visible"},
                           path, "loadSceneConfig", "light")) {
            return std::nullopt;
        }
        const QuadShape quad{light.at("size").get<glm::vec2>()};
        if (!(quad.size.x > 0.0F) || !(quad.size.y > 0.0F)) {
            return reject("has a non-positive size");
        }
        return quad;
    }
    if (type == "disk") {
        if (!onlyKnownKeys(light, {"type", "position", "rotation", "radius", "color", "kelvin", "illuminant", "spectrum", "filter", "nits", "lumens", "twoSided", "visible"},
                           path, "loadSceneConfig", "light")) {
            return std::nullopt;
        }
        const DiskShape disk{toFloat(light.at("radius"))};
        if (!(disk.radius > 0.0F)) {
            return reject("has a non-positive radius");
        }
        return disk;
    }
    if (type == "sphere") {
        if (!onlyKnownKeys(light, {"type", "position", "rotation", "radius", "color", "kelvin", "illuminant", "spectrum", "filter", "nits", "lumens", "visible"},
                           path, "loadSceneConfig", "light")) {
            return std::nullopt;
        }
        const SphereShape sphere{toFloat(light.at("radius"))};
        if (!(sphere.radius > 0.0F)) {
            return reject("has a non-positive radius");
        }
        return sphere;
    }
    if (type == "mesh") {
        if (!onlyKnownKeys(light, {"type", "position", "rotation", "gltfPath", "scale", "color", "kelvin", "illuminant", "spectrum", "filter", "nits", "lumens",
                                   "twoSided", "visible"},
                           path, "loadSceneConfig", "light")) {
            return std::nullopt;
        }
        const float scale = light.contains("scale") ? toFloat(light.at("scale")) : 1.0F;
        if (!(scale > 0.0F)) {
            return reject("has a non-positive scale");
        }
        return MeshShape{light.at("gltfPath").get<std::string>(), scale};
    }
    // Dispatched on rather than ignored: an unrecognised type must not silently load as another.
    std::cerr << "loadSceneConfig: " << path << ": lights[" << index << "] has unknown type '" << type
              << "', expected quad, disk, sphere or mesh\n";
    return std::nullopt;
}

// Parses and validates the optional "lights" array. Separate so each stays one screen, and every check is an authoring boundary.
std::optional<std::vector<LightConfig>> parseLights(const nlohmann::json& j, const std::string& path, const std::string& assetRoot) {
    std::vector<LightConfig> lights;
    const auto it = j.find("lights");
    if (it == j.end()) {
        return lights;
    }
    for (const nlohmann::json& light : *it) {
        const std::size_t index = lights.size();
        const auto shape = lightShape(light, path, index);
        if (!shape) {
            return std::nullopt;
        }
        const std::optional<LightColor> color = lightColor(light, path, index, assetRoot);
        if (!color) {
            return std::nullopt;
        }
        const auto emission = lightEmission(light, path, index);
        if (!emission) {
            return std::nullopt;
        }
        lights.push_back(LightConfig{
            light.at("position").get<glm::vec3>(),
            light.at("rotation").get<glm::vec3>(),
            *shape,
            color->spectrum,
            *emission,
            light.value("twoSided", false),
            color->illuminant,
            color->filter,
            light.value("visible", true),
        });
    }
    return lights;
}

// Parses and validates the optional "volumes" array, each entry a grid, its world placement and its volume material.
std::optional<std::vector<VolumeConfig>> parseVolumes(const nlohmann::json& j, const std::string& path) {
    std::vector<VolumeConfig> volumes;
    const auto it = j.find("volumes");
    if (it == j.end()) {
        return volumes;
    }
    for (const nlohmann::json& volume : *it) {
        if (!onlyKnownKeys(volume, {"vdbPath", "grid", "position", "rotation", "scale", "materialPath"}, path, "loadSceneConfig", "volume")) {
            return std::nullopt;
        }
        VolumeConfig config{
            volume.at("vdbPath").get<std::string>(),
            volume.at("grid").get<std::string>(),
            volume.at("position").get<glm::vec3>(),
            volume.at("rotation").get<glm::vec3>(),
            1.0F,
            volume.at("materialPath").get<std::string>(),
        };
        if (const auto scale = volume.find("scale"); scale != volume.end()) {
            config.scale = toFloat(*scale);
        }
        // A zero or negative scale has no inverse placement; NaN fails the comparison too.
        if (!(config.scale > 0.0F) || !std::isfinite(config.scale)) {
            std::cerr << "loadSceneConfig: " << path << ": volumes[" << volumes.size() << "] scale must be finite and positive\n";
            return std::nullopt;
        }
        volumes.push_back(std::move(config));
    }
    return volumes;
}

// One input's constant: in its specification range per channel.
template <typename T>
bool validInput(const pathtracer::scene::InputSpec& spec, const T& value, const std::string& path) {
    const pathtracer::scene::Rgb channels(value);
    for (int c = 0; c < (std::is_same_v<T, float> ? 1 : 3); ++c) {
        if (!pathtracer::scene::inRange(channels[c], spec.range)) {
            std::cerr << "loadMaterialConfig: " << path << ": " << spec.name << " " << channels[c] << " is outside its OpenPBR range\n";
            return false;
        }
    }
    return true;
}

// {"randomChecker": {cellSize, seed, min, max}} replaces spec's constant; each level, default 0 and 1, must be a valid constant.
bool addRandomChecker(const pathtracer::scene::InputSpec& spec, const nlohmann::json& binding, MaterialConfig& material,
                      const std::string& path) {
    if (!onlyKnownKeys(binding, {"randomChecker"}, path, "loadSceneConfig", "material input") ||
        !onlyKnownKeys(binding.at("randomChecker"), {"cellSize", "seed", "min", "max"}, path, "loadSceneConfig", "randomChecker")) {
        return false;
    }
    const nlohmann::json& checker = binding.at("randomChecker");
    const float cellSize = toFloat(checker.at("cellSize"));
    if (!(cellSize > 0.0F) || !std::isfinite(cellSize)) {
        std::cerr << "loadMaterialConfig: " << path << ": " << spec.name << " random checker cellSize must be positive and finite\n";
        return false;
    }
    const auto seed = checker.find("seed");
    pathtracer::scene::RandomChecker pattern{cellSize, seed == checker.end() ? 0U : uint32Of(*seed)};
    if (checker.contains("min")) {
        pattern.low = toFloat(checker.at("min"));
    }
    if (checker.contains("max")) {
        pattern.high = toFloat(checker.at("max"));
    }
    if (!validInput(spec, pattern.low, path) || !validInput(spec, pattern.high, path)) {
        return false;
    }
    if (!(pattern.low <= pattern.high)) {
        std::cerr << "loadMaterialConfig: " << path << ": " << spec.name << " random checker min " << pattern.low << " exceeds max " << pattern.high
                  << '\n';
        return false;
    }
    material.randomCheckers.emplace(spec.name, pattern);
    return true;
}

// Logs the material input's authoring error and yields false, for the caller to return.
template <typename... Why>
bool rejectInput(const std::string& path, std::string_view input, const Why&... why) {
    ((std::cerr << "loadMaterialConfig: " << path << ": " << input << ' ') << ... << why) << '\n';
    return false;
}

// {"spectrum": csv} or {"chart": {"spectra", "columns", "rows"}} on a colour input: reflectances or transmittances in [0, 1].
bool addMeasuredColour(const pathtracer::scene::MeasuredColourInput& input, const nlohmann::json& binding, pathtracer::scene::MeasuredMaterial& measured,
                       const std::string& path, const std::string& assetRoot) {
    const std::string caller = "loadMaterialConfig: " + path + ": " + std::string(input.name);
    if (const auto spectrum = binding.find("spectrum"); spectrum != binding.end()) {
        const std::optional<pathtracer::scene::cie::Spectrum> values =
            loadSpectrumCsv(assetRoot + "/" + spectrum->get<std::string>(), 1.0, Beyond::Nearest, caller);
        if (!values) {
            return false;
        }
        measured.*input.data = pathtracer::scene::measuredColour(*values);
        return true;
    }
    const nlohmann::json& chart = binding.at("chart");
    if (!onlyKnownKeys(chart, {"spectra", "columns", "rows"}, path, "loadSceneConfig", "chart")) {
        return false;
    }
    const int columns = chart.at("columns").get<int>();
    const int rows = chart.at("rows").get<int>();
    const std::optional<std::vector<ChartPatch>> patches = loadChartCsv(assetRoot + "/" + chart.at("spectra").get<std::string>(), caller);
    if (!patches) {
        return false;
    }
    if (columns < 1 || rows < 1 || patches->size() != static_cast<std::size_t>(columns) * static_cast<std::size_t>(rows)) {
        return rejectInput(path, input.name, "chart has ", patches->size(), " patches, not columns x rows ", columns, " x ", rows);
    }
    pathtracer::scene::MeasuredColour colour{{}, {}, columns, rows};
    for (const ChartPatch& patch : *patches) {
        colour.append(patch.reflectance);
    }
    measured.*input.data = std::move(colour);
    return true;
}

// {"nk": csv} on base_color: the conductor's measured complex index sets base_color and specular_color, F82's two points, per wavelength.
bool addConductor(const nlohmann::json& file, pathtracer::scene::MeasuredMaterial& measured, const std::string& path, const std::string& assetRoot) {
    const std::optional<ComplexIndexSpectrum> index = loadNkCsv(assetRoot + "/" + file.get<std::string>(), "loadMaterialConfig: " + path + ": base_color");
    if (!index) {
        return false;
    }
    const pathtracer::scene::ConductorColours colours = pathtracer::scene::conductorColours(index->n, index->k);
    measured.baseColor = pathtracer::scene::measuredColour(colours.f0);
    measured.specularColor = pathtracer::scene::measuredColour(colours.tint);
    measured.conductorEta = pathtracer::scene::tabulate(index->n);
    measured.conductorKappa = pathtracer::scene::tabulate(index->k);
    return true;
}

// {"sellmeier": {"b": [B1, B2, B3], "c": [C1, C2, C3]}} on specular_ior, C in um^2: the glass's catalogue dispersion.
bool addSellmeier(const nlohmann::json& binding, pathtracer::scene::MeasuredMaterial& measured, const std::string& path) {
    if (!onlyKnownKeys(binding, {"b", "c"}, path, "loadSceneConfig", "sellmeier")) {
        return false;
    }
    const pathtracer::scene::cie::Spectrum index =
        pathtracer::scene::sellmeierIndex(binding.at("b").get<std::array<double, 3>>(), binding.at("c").get<std::array<double, 3>>());
    // A resonance inside the grid makes a neighbouring sample imaginary, or n <= 1: no transparent glass's index.
    if (!std::ranges::all_of(index, [](double n) { return std::isfinite(n) && n > 1.0; })) {
        return rejectInput(path, "specular_ior", "sellmeier has no real index above 1 over ", pathtracer::scene::cie::kLambdaMinNm, "-",
                           pathtracer::scene::cie::kLambdaMaxNm, " nm");
    }
    measured.specularIor = pathtracer::scene::tabulate(index);
    return true;
}

// One object binding in place of spec's constant: a random checker, or measured data where that input takes it.
bool addBinding(const pathtracer::scene::InputSpec& spec, const nlohmann::json& binding, MaterialConfig& material,
                pathtracer::scene::MeasuredMaterial& measured, const std::string& path, const std::string& assetRoot) {
    if (binding.size() != 1) {
        return rejectInput(path, spec.name, "binding needs exactly one of randomChecker, spectrum, chart, nk or sellmeier");
    }
    const std::string& kind = binding.items().begin().key();
    if (kind == "randomChecker") {
        return addRandomChecker(spec, binding, material, path);
    }
    if (kind == "nk" && spec.name == "base_color") {
        return addConductor(binding.at("nk"), measured, path, assetRoot);
    }
    if (kind == "sellmeier" && spec.name == "specular_ior") {
        return addSellmeier(binding.at("sellmeier"), measured, path);
    }
    const auto colour = std::ranges::find(pathtracer::scene::kMeasuredColourInputs, spec.name, &pathtracer::scene::MeasuredColourInput::name);
    if ((kind == "spectrum" || kind == "chart") && colour != pathtracer::scene::kMeasuredColourInputs.end()) {
        return addMeasuredColour(*colour, binding, measured, path, assetRoot);
    }
    return rejectInput(path, spec.name, "cannot take a '", kind, "' binding");
}

// Measured data's constants (scene RGB, n_d) and views; false where an authored input contradicts what the data sets.
bool applyMeasured(pathtracer::scene::MeasuredMaterial measured, const nlohmann::json& j, MaterialConfig& material, const std::string& path) {
    if (measured.conductorEta && j.contains("specular_color")) {
        return rejectInput(path, "specular_color", "is set by base_color's nk");
    }
    if (measured.specularIor && (j.contains("transmission_dispersion_scale") || j.contains("transmission_dispersion_abbe_number"))) {
        return rejectInput(path, "transmission_dispersion", "is set by specular_ior's sellmeier");
    }
    for (const pathtracer::scene::MeasuredColourInput& input : pathtracer::scene::kMeasuredColourInputs) {
        const std::optional<pathtracer::scene::MeasuredColour>& colour = measured.*input.data;
        if (colour && colour->spectra.size() == 1) {
            material.*input.constant = colour->rgb.front();
        }
    }
    if (measured.specularIor) {
        material.specularIor = pathtracer::scene::sampleTabulated(*measured.specularIor, pathtracer::scene::kLambdaDNm);
    }
    auto data = std::make_shared<const pathtracer::scene::MeasuredMaterial>(std::move(measured));
    material.measured = pathtracer::scene::uniformView(*data);
    material.measuredData = std::move(data);
    return true;
}

// A material's OpenPBR inputs from j, a file's root or a scene's inline override; path names it in every log line.
std::optional<MaterialConfig> parseMaterialConfig(const nlohmann::json& j, const std::string& path, const std::string& assetRoot) {
    try {
        // Closed key set: a legacy or misspelt key would otherwise load as the input's default, silently.
        const MaterialConfig defaults;
        std::vector<std::string_view> names{"geometry_thin_walled"};
        pathtracer::scene::forEachInput([&](const pathtracer::scene::InputSpec& spec, const auto&) { names.push_back(spec.name); },
                                        defaults);
        for (const auto& item : j.items()) {
            if (std::find(names.begin(), names.end(), item.key()) == names.end()) {
                std::cerr << "loadMaterialConfig: " << path << ": '" << item.key() << "' is not an OpenPBR input\n";
                return std::nullopt;
            }
        }
        MaterialConfig material;
        material.geometryThinWalled = j.value("geometry_thin_walled", false);
        pathtracer::scene::MeasuredMaterial measured;
        bool ok = true;
        pathtracer::scene::forEachInput(
            [&](const pathtracer::scene::InputSpec& spec, auto& value) {
                const auto it = j.find(spec.name);
                if (it == j.end()) {
                    return;
                }
                if (it->is_object()) {
                    ok = addBinding(spec, *it, material, measured, path, assetRoot) && ok;
                    return;
                }
                if constexpr (std::is_same_v<std::decay_t<decltype(value)>, float>) {
                    value = toFloat(*it);
                } else {
                    value = it->template get<pathtracer::scene::Rgb>();
                }
                ok = validInput(spec, value, path) && ok;
            },
            material);
        const bool anyMeasured = measured.baseColor || measured.specularColor || measured.transmissionColor || measured.specularIor;
        if (!ok || (anyMeasured && !applyMeasured(std::move(measured), j, material, path))) {
            return std::nullopt;
        }
        return material;
    } catch (const nlohmann::json::exception& e) {
        std::cerr << "loadMaterialConfig: " << path << ": " << e.what() << '\n';
        return std::nullopt;
    }
}

// No model is a scene of lights and volumes alone; the surface keys all name the model's nodes, so they come with it.
std::optional<ModelConfig> parseModel(const nlohmann::json& j, const std::string& path) {
    ModelConfig model{.gltfPath = std::nullopt, .position = glm::vec3(0.0F), .rotation = glm::vec3(0.0F)};
    if (const auto it = j.find("model"); it != j.end()) {
        if (!onlyKnownKeys(*it, {"gltfPath", "position", "rotation", "vertexColor"}, path, "loadSceneConfig", "model")) {
            return std::nullopt;
        }
        model = ModelConfig{it->at("gltfPath").get<std::string>(), it->at("position").get<glm::vec3>(),
                            it->at("rotation").get<glm::vec3>(), it->value("vertexColor", true), std::nullopt};
    } else if (j.contains("instances") || j.contains("materialPath") || j.contains("materialOverrides") || j.contains("textures") || j.contains("casters")) {
        std::cerr << "loadSceneConfig: " << path << ": instances, materialPath, materialOverrides, textures and casters need a model\n";
        return std::nullopt;
    }
    return model;
}

// A path to a material file, or the material itself; where names it in every log line.
std::optional<MaterialSource> parseMaterialSource(const nlohmann::json& source, const std::string& where, const std::string& assetRoot) {
    if (source.is_string()) {
        return source.get<std::string>();
    }
    if (!source.is_object()) {
        std::cerr << "loadSceneConfig: " << where << " is neither a material path nor a material\n";
        return std::nullopt;
    }
    std::optional<MaterialConfig> material = parseMaterialConfig(source, where, assetRoot);
    return material ? std::optional<MaterialSource>(std::move(*material)) : std::nullopt;
}

// Each node's replacement material.
std::optional<std::map<std::string, MaterialSource>> parseMaterialOverrides(const nlohmann::json& j, const std::string& path,
                                                                            const std::string& assetRoot) {
    std::map<std::string, MaterialSource> materialOverrides;
    if (const auto it = j.find("materialOverrides"); it != j.end()) {
        for (const auto& [node, source] : it->items()) {
            std::optional<MaterialSource> material = parseMaterialSource(source, path + ": materialOverrides." + node, assetRoot);
            if (!material) {
                return std::nullopt;
            }
            materialOverrides.emplace(node, std::move(*material));
        }
    }
    return materialOverrides;
}

// Hard cap on the instance tree's depth, whose walk recurses: a scene file is user input.
constexpr int kMaxInstanceDepth = 256;

// Logs an instance entry's authoring error and yields false, for the caller to return.
template <typename... Why>
bool rejectInstance(const std::string& path, const std::string& name, const Why&... why) {
    ((std::cerr << "loadSceneConfig: " << path << ": instance '" << name << "' ") << ... << why) << '\n';
    return false;
}

// NOLINTNEXTLINE(misc-no-recursion): the "instances" tree into `instances`, each copy's "material" joining the overrides under its name.
bool parseInstances(const nlohmann::json& entries, const std::string& path, const std::string& assetRoot, std::set<std::string>& placedNames,
                    std::map<std::string, MaterialSource>& materialOverrides, std::vector<InstanceConfig>& instances, int depth = 0) {
    if (!entries.is_array() || entries.empty()) {
        std::cerr << "loadSceneConfig: " << path << ": instances and children must be non-empty arrays\n";
        return false;
    }
    if (depth >= kMaxInstanceDepth) {
        std::cerr << "loadSceneConfig: " << path << ": instances nest deeper than " << kMaxInstanceDepth << '\n';
        return false;
    }
    for (const nlohmann::json& entry : entries) {
        if (!onlyKnownKeys(entry, {"name", "node", "gltfPath", "position", "rotation", "scale", "material", "children"}, path,
                           "loadSceneConfig", "instance")) {
            return false;
        }
        InstanceConfig instance{.name = entry.value("name", ""), .node = optionalString(entry, "node"),
                                .gltfPath = optionalString(entry, "gltfPath")};
        instance.position = entry.value("position", instance.position);
        instance.rotation = entry.value("rotation", instance.rotation);
        instance.scale = entry.value("scale", instance.scale);
        // A zero scale flattens the copy to nothing a ray can enter.
        if (instance.scale.x == 0.0F || instance.scale.y == 0.0F || instance.scale.z == 0.0F) {
            return rejectInstance(path, instance.name, "has a zero scale");
        }
        if (!instance.node && !entry.contains("children")) {
            return rejectInstance(path, instance.name, "has neither a node nor children");
        }
        if (!instance.node && instance.gltfPath) {
            return rejectInstance(path, instance.name, "is a group, so it takes no gltfPath");
        }
        if (instance.node && (instance.name.empty() || !placedNames.insert(instance.name).second)) {
            return rejectInstance(path, instance.name, "places a node, so it needs a name no other copy has");
        }
        if (const auto material = entry.find("material"); material != entry.end()) {
            if (!instance.node) {
                return rejectInstance(path, instance.name, "is a group, so it takes no material");
            }
            if (materialOverrides.contains(instance.name)) {
                return rejectInstance(path, instance.name, "has both a material and a materialOverrides entry");
            }
            std::optional<MaterialSource> source = parseMaterialSource(*material, path + ": instance " + instance.name, assetRoot);
            if (!source) {
                return false;
            }
            materialOverrides.emplace(instance.name, std::move(*source));
        }
        if (const auto children = entry.find("children");
            children != entry.end() &&
            !parseInstances(*children, path, assetRoot, placedNames, materialOverrides, instance.children, depth + 1)) {
            return false;
        }
        instances.push_back(std::move(instance));
    }
    return true;
}

std::optional<EnvironmentConfig> parseEnvironment(const nlohmann::json& environment, const std::string& path) {
    // A calibration target: zero would scale the sky to black, which lightEnabled false already expresses.
    std::optional<float> illuminanceLux;
    if (const auto it = environment.find("lux"); it != environment.end()) {
        illuminanceLux = toFloat(*it);
        if (!(*illuminanceLux > 0.0F)) {
            std::cerr << "loadSceneConfig: " << path << ": environment lux " << *illuminanceLux
                      << " lx is not positive\n";
            return std::nullopt;
        }
    }
    return EnvironmentConfig{environment.at("hdriPath").get<std::string>(), environment.value("lightEnabled", true),
                             optionalString(environment, "colorSpace"), illuminanceLux};
}

}  // namespace

std::optional<SceneConfig> loadSceneConfig(const std::string& path, const std::string& assetRoot) {
    const std::optional<nlohmann::json> parsed = readJson(path, "loadSceneConfig");
    if (!parsed) {
        return std::nullopt;
    }
    try {
        const nlohmann::json& j = *parsed;

        const nlohmann::json& environment = j.at("environment");
        if (!onlyKnownKeys(j, {"model", "instances", "environment", "materialPath", "materialOverrides", "textures", "casters", "lights", "volumes", "camera"},
                           path, "loadSceneConfig", "top-level") ||
            !onlyKnownKeys(environment, {"hdriPath", "lightEnabled", "colorSpace", "lux"}, path, "loadSceneConfig", "environment")) {
            return std::nullopt;
        }
        std::optional<ModelConfig> model = parseModel(j, path);
        std::optional<std::map<std::string, MaterialSource>> materialOverrides = parseMaterialOverrides(j, path, assetRoot);
        if (!model || !materialOverrides) {
            return std::nullopt;
        }
        if (const auto it = j.find("instances"); it != j.end()) {
            std::set<std::string> placedNames;
            if (!parseInstances(*it, path, assetRoot, placedNames, *materialOverrides, model->instances.emplace())) {
                return std::nullopt;
            }
        }
        const std::set<std::string> casters = j.value("casters", std::set<std::string>{});
        std::optional<std::map<std::string, std::map<std::string, TextureConfig>>> textures = parseTextures(j, path);
        std::optional<std::vector<LightConfig>> lights = parseLights(j, path, assetRoot);
        std::optional<std::vector<VolumeConfig>> volumes = parseVolumes(j, path);
        if (!textures || !lights || !volumes) {
            return std::nullopt;
        }

        std::optional<EnvironmentConfig> environmentConfig = parseEnvironment(environment, path);
        if (!environmentConfig) {
            return std::nullopt;
        }

        const nlohmann::json& camera = j.at("camera");
        if (!onlyKnownKeys(camera, {"position", "rotation", "nearClip", "farClip"}, path, "loadSceneConfig", "camera")) {
            return std::nullopt;
        }

        const bool hasModel = model->gltfPath.has_value();
        return SceneConfig{
            std::move(*model),
            std::move(*environmentConfig),
            hasModel ? std::optional(j.at("materialPath").get<std::string>()) : std::nullopt,
            std::move(*materialOverrides),
            std::move(*textures),
            casters,
            std::move(*lights),
            std::move(*volumes),
            SceneCameraConfig{camera.at("position").get<glm::vec3>(), camera.at("rotation").get<glm::vec3>(),
                              toFloat(camera.at("nearClip")), toFloat(camera.at("farClip"))},
        };
    } catch (const nlohmann::json::exception& e) {
        std::cerr << "loadSceneConfig: " << path << ": " << e.what() << '\n';
        return std::nullopt;
    }
}

std::optional<VolumeMaterialConfig> loadVolumeMaterialConfig(const std::string& path) {
    const std::optional<nlohmann::json> parsed = readJson(path, "loadVolumeMaterialConfig");
    if (!parsed) {
        return std::nullopt;
    }
    try {
        const nlohmann::json& j = *parsed;
        if (!onlyKnownKeys(j, {"absorption", "scattering", "anisotropy", "density"}, path, "loadVolumeMaterialConfig", "volume material")) {
            return std::nullopt;
        }
        VolumeMaterialConfig material{
            j.at("absorption").get<pathtracer::scene::Rgb>(),
            j.at("scattering").get<pathtracer::scene::Rgb>(),
            toFloat(j.at("anisotropy")),
        };
        if (const auto it = j.find("density"); it != j.end()) {
            material.density = toFloat(*it);
        }
        if (!(material.density >= 0.0F) || !std::isfinite(material.density)) {
            std::cerr << "loadVolumeMaterialConfig: " << path << ": density must be finite and non-negative\n";
            return std::nullopt;
        }
        // A negative coefficient is no medium; NaN fails both comparisons, and so does an infinite one, which tracking cannot bound.
        const auto validCoefficient = [](const pathtracer::scene::Rgb& c) {
            return pathtracer::scene::minChannel(c) >= 0.0F && pathtracer::scene::maxChannel(c) < std::numeric_limits<float>::infinity();
        };
        if (!validCoefficient(material.absorption) || !validCoefficient(material.scattering)) {
            std::cerr << "loadVolumeMaterialConfig: " << path << ": absorption and scattering must be finite and non-negative\n";
            return std::nullopt;
        }
        // |g| = 1 is a delta lobe Henyey-Greenstein cannot normalise.
        if (!(std::abs(material.anisotropy) < 1.0F)) {
            std::cerr << "loadVolumeMaterialConfig: " << path << ": anisotropy must lie in (-1, 1)\n";
            return std::nullopt;
        }
        return material;
    } catch (const nlohmann::json::exception& e) {
        std::cerr << "loadVolumeMaterialConfig: " << path << ": " << e.what() << '\n';
        return std::nullopt;
    }
}

std::optional<MaterialConfig> loadMaterialConfig(const std::string& path, const std::string& assetRoot) {
    const std::optional<nlohmann::json> parsed = readJson(path, "loadMaterialConfig");
    return parsed ? parseMaterialConfig(*parsed, path, assetRoot) : std::nullopt;
}

}  // namespace pathtracer::config
