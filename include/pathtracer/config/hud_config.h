#pragma once

#include <optional>
#include <string>

namespace pathtracer::config {

struct ControlsConfig {
    float flySpeedMetersPerSecond;
    float orbitSensitivityDegPerPixel;
};

// The profiler's mean sampling rate while the monitor window samples.
struct PerformanceMonitorConfig {
    float samplesPerSecond;  // Poisson instants per second of trace dispatch; finite and positive
};

// hud.json: what only the interactive viewer reads, so nothing here can change a render.
struct HudConfig {
    ControlsConfig controls;
    PerformanceMonitorConfig performanceMonitor;
};

// Reads and validates path; nullopt and a stderr log on any failure, since it is user-edited input.
[[nodiscard]] std::optional<HudConfig> loadHudConfig(const std::string& path);

}  // namespace pathtracer::config
