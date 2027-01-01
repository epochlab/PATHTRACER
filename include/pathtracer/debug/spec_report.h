#pragma once

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace pathtracer::debug {

struct GpuInfo;

// Everything the System tab reports that is not queryable from the host: the scene, its settings, and the cost of loading it.
struct EngineSpec {
    const char* scenePath;
    const char* hdriPath;
    const char* aovName;
    int imageWidth;
    int imageHeight;
    float renderScale;
    float interactiveRenderScale;
    int maxBounces;
    int russianRouletteStartBounce;
    int samplesPerPixel;  // 0 = unbounded
    float aoMaxDistance;
    unsigned int pathTraceThreads;
    unsigned int gbufferThreads;
    int instanceCount;
    int lightCount;
    long long triangleCount;
    double modelLoadMs;
    double bvhBuildMs;
    std::size_t bvhBytes;
    bool khrDebugAvailable;
    bool gpuTimerAvailable;
    double refreshHz;  // the window's display, measured by DisplayLink
};

// One titled block of label/value rows: BUILD, SYSTEM, SCENE or RENDER.
struct SpecSection {
    std::string name;
    std::vector<std::pair<std::string, std::string>> rows;
};

// The provenance the monitor's System tab shows, built once the GL context and scene exist, so every field is real.
[[nodiscard]] std::vector<SpecSection> engineSpec(const EngineSpec& spec, const GpuInfo& gpu);

}  // namespace pathtracer::debug
