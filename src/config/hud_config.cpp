#include "pathtracer/config/hud_config.h"

#include <iostream>

#include <nlohmann/json.hpp>

#include "json_glm.h"

namespace pathtracer::config {

std::optional<HudConfig> loadHudConfig(const std::string& path) {
    const std::optional<nlohmann::json> j = readJson(path, "loadHudConfig");
    if (!j) {
        return std::nullopt;
    }
    try {
        const nlohmann::json& controls = j->at("controls");
        const nlohmann::json& monitor = j->at("performanceMonitor");
        if (!onlyKnownKeys(*j, {"controls", "performanceMonitor"}, path, "loadHudConfig", "top-level") ||
            !onlyKnownKeys(controls, {"flySpeedMetersPerSecond", "orbitSensitivityDegPerPixel"}, path, "loadHudConfig", "controls") ||
            !onlyKnownKeys(monitor, {"samplesPerSecond"}, path, "loadHudConfig", "performanceMonitor")) {
            return std::nullopt;
        }
        const HudConfig config{{toFloat(controls.at("flySpeedMetersPerSecond")), toFloat(controls.at("orbitSensitivityDegPerPixel"))},
                               {toFloat(monitor.at("samplesPerSecond"))}};
        // At or below zero there is no exponential gap to wait; toFloat has already refused an overflow to infinity.
        if (!(config.performanceMonitor.samplesPerSecond > 0.0F)) {
            std::cerr << "loadHudConfig: " << path << " has a performanceMonitor.samplesPerSecond outside (0, inf)\n";
            return std::nullopt;
        }
        return config;
    } catch (const nlohmann::json::exception& e) {
        std::cerr << "loadHudConfig: " << path << ": " << e.what() << '\n';
        return std::nullopt;
    }
}

}  // namespace pathtracer::config
