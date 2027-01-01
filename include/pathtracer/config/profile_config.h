#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include <glm/glm.hpp>

#include "pathtracer/debug/denoiser.h"
#include "pathtracer/debug/hud_overlay.h"
#include "pathtracer/gfx/ocio_display_transform.h"
#include "pathtracer/gfx/scalar_type.h"
#include "pathtracer/scene/camera.h"

namespace pathtracer::config {

// The session's camera body: film, lens and exposure. Its pose and clips are the scene's, SceneCameraConfig.
struct CameraConfig {
    // Resolved against assets/config/sensor.json by name at startup; loadProfileConfig cannot validate it, not loading that file.
    std::string defaultFilmBackPresetName;
    float focalLengthMm;
    float aperture;
    float shutterSeconds;
    float iso;
    // Projection selector plus the polynomial; Camera::validate checks both whichever is active, as the HUD dropdown switches either way.
    pathtracer::scene::Lens lens;
    pathtracer::gfx::PixelLattice pixelLattice;
    float acceptanceAngleDegrees;  // a compound-eye facet's half-maximum width; 0 is a camera's film filter
};

struct ControlsConfig {
    float flySpeedMetersPerSecond;
    float orbitSensitivityDegPerPixel;
};

struct RenderConfig {
    // The authored image, in pixels. Independent of the window, which fits it at launch and zooms it by powers of two.
    int width;
    int height;
    // The window's framebuffer, in pixels (2x its points on Retina); the image is drawn inside it with a 1 px bounds ring.
    int displayWidth;
    int displayHeight;
    // Fraction of width x height traced, magnified to the viewport by the display draw. Both in (0,1].
    float renderScale;
    float interactiveRenderScale;  // the same, while the camera is moving
    // Index into pathtracer::debug::AovId / kAovNames (aov.h) (0 = Beauty).
    int defaultAov;
    pathtracer::gfx::OcioDisplayTransform::Lut defaultLut;
    // true paces each frame to the display's vblank (DisplayLink); false runs uncapped, bounded only by the one-frame-in-flight fence.
    bool vsync;
    // profile.json displayBitDepth, the path-traced display texture's GL storage: 16 -> Float16, 32 -> Float32. 8-bit UNORM would clamp.
    pathtracer::gfx::ScalarType displayFormat;
    // The glare PSF's scattered fraction in [0,1], 0 = off: the HUD Bloom slider's starting value, applied to picture AOVs only.
    float bloomStrength;
    pathtracer::debug::PixelProbeReadout pixelProbe;  // profile.json "colour", "photometric" or "none"
    pathtracer::debug::RenderMode renderMode;  // profile.json "progressive" or "offline": the HUD dropdown's starting value
};

struct PathTracerConfig {
    int samplesPerPixel;  // a finished frame's samples per texel, viewer and headless alike; 0 = unbounded (progressive only)
    int maxBounces;        // path tracer startup default; secondary/indirect bounces beyond the primary hit, 0 = direct lighting only
    int russianRouletteStartBounce;  // 0-based bounce index RR kicks in from
    float aoMaxDistance;  // ray-traced AO occlusion range, scene units; occluders beyond it don't darken
    int replicates;  // independent scrambles interleaved by sample, whose spread is the SNR's standard error; divides samplesPerPixel
    int lightCandidates;  // lights drawn per shadow ray, one kept by its unshadowed light (Talbot et al. 2005); 1 keeps the one drawn
    float guideProbability;  // the learned light's weight: RIS's target share, one-sample MIS's draw odds; in [0, 1), 0 off
    // pathTracer.adaptive: texels stop once each channel's error is within threshold of the mean channel level, at this FDR confidence.
    float adaptiveThreshold;
    float adaptiveConfidence;
    int adaptiveMinSamples;  // the first checkpoint, replicates times a power of two
    float adaptiveMarSlope;  // adaptive.foveation.marSlope: the threshold loosens with eccentricity from the frame centre; 0 is off
    float adaptiveDynamicRange;  // adaptive.dynamicRange: stops below the exposure's clip where relative error turns absolute
};

// profile.json's denoiser block: OIDN for the Denoised AOV, and the feature chain its albedo and normal come from.
struct DenoiserConfig {
    bool enabled;  // false skips the integrator's feature chain and withholds the Denoised AOV
    pathtracer::debug::DenoiserOptions options;
};

// profile.json's performanceMonitor block: the profiler's mean sampling rate while the monitor window samples.
struct PerformanceMonitorConfig {
    float samplesPerSecond;  // Poisson instants per second of trace dispatch; finite and positive
};

// Session-wide defaults: the controller's initial and reset pose, lens, exposure and tuning constants -- what is not specific to one scene.
struct ProfileConfig {
    CameraConfig camera;
    ControlsConfig controls;
    RenderConfig render;
    PathTracerConfig pathTracer;
    DenoiserConfig denoiser;
    PerformanceMonitorConfig performanceMonitor;
};

// The sample, bounce and size counts and their cross-constraints, logged against `source`; main re-checks after its overrides.
[[nodiscard]] bool validCounts(const RenderConfig& render, const PathTracerConfig& pathTracer, const std::string& source);

// Reads and validates path; nullopt and a stderr log on any failure, since it is user-edited input.
[[nodiscard]] std::optional<ProfileConfig> loadProfileConfig(const std::string& path);

// Reads the film-back preset catalogue, a JSON array of {name, widthMm, heightMm}; each must pass Camera::validFilmBack.
[[nodiscard]] std::optional<std::vector<pathtracer::scene::Camera::FilmBackPreset>> loadFilmBackPresets(
    const std::string& path);

// The preset the profile's camera names, as an index into `presets`; nullopt sets error when sensor.json lists no such name.
[[nodiscard]] std::optional<std::size_t> defaultFilmBackIndex(const std::vector<pathtracer::scene::Camera::FilmBackPreset>& presets,
                                                              const CameraConfig& camera, std::string& error);

}  // namespace pathtracer::config
