#include "pathtracer/debug/spec_report.h"

#include <array>
#include <cstdarg>
#include <cstdio>
#include <filesystem>
#include <string>

#include "pathtracer/debug/memory_tracker.h"
#include "pathtracer/debug/system_info.h"

namespace pathtracer::debug {

namespace {

constexpr double kMiB = 1024.0 * 1024.0;
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

// One value cell, printf-formatted, as each row owns its format.
__attribute__((format(printf, 1, 2))) std::string format(const char* pattern, ...) {
    std::array<char, 256> buffer{};
    std::va_list args;
    va_start(args, pattern);
    std::vsnprintf(buffer.data(), buffer.size(), pattern, args);
    va_end(args);
    return buffer.data();
}

// The error_code overload: relative() throws on a filesystem error, and shortening a path for display must not abort startup.
std::string displayPath(const char* path) {
    std::error_code ec;
    const std::filesystem::path relative = std::filesystem::relative(path, ec);
    // A scene outside the working directory relativises to a run of "..", which is longer and harder to read than the absolute path.
    if (ec || relative.empty() || relative.native().starts_with("..")) {
        return path;
    }
    return relative.string();
}

// Two levels reported separately: E-cores are several times slower, so a pool sized to hw.logicalcpu is not N equal workers.
void addHost(SpecSection& section, const HostInfo& host) {
    section.rows.emplace_back("os", format("macOS %s (build %s)", host.osProductVersion.c_str(), host.osBuild.c_str()));
    if (!host.perfLevel1Name.empty()) {
        section.rows.emplace_back("cpu", format("%d logical cores: %d %s (L2 %.1f MiB) + %d %s (L2 %.1f MiB)", host.logicalCpuTotal,
                                                host.perfLevel0LogicalCpu, host.perfLevel0Name.c_str(),
                                                static_cast<double>(host.perfLevel0L2Bytes) / kMiB, host.perfLevel1LogicalCpu,
                                                host.perfLevel1Name.c_str(), static_cast<double>(host.perfLevel1L2Bytes) / kMiB));
    } else {
        section.rows.emplace_back("cpu", format("%d logical cores (L2 %.1f MiB)", host.logicalCpuTotal,
                                                static_cast<double>(host.perfLevel0L2Bytes) / kMiB));
    }
    section.rows.emplace_back("memory", format("%.2f GiB  %d B cache line", static_cast<double>(totalSystemBytes()) / kGiB,
                                               host.cacheLineBytes));
}

}  // namespace

std::vector<SpecSection> engineSpec(const EngineSpec& spec, const GpuInfo& gpu) {
    const BuildInfo build = buildInfo();
    const LibraryVersions libs = queryLibraryVersions();
    SpecSection buildSection{"BUILD", {}};
    buildSection.rows.emplace_back("version", format("%s  %s", build.buildType, build.gitSha));
    buildSection.rows.emplace_back("compiler", build.compiler);
    buildSection.rows.emplace_back("flags", format("-march=%s  IPO %s", build.march, build.ipo ? "on" : "off"));
    buildSection.rows.emplace_back("libraries", format("embree %s  oiio %s  ocio %s  glew %s  glm %s", libs.embree.c_str(), libs.oiio.c_str(),
                                                       libs.ocio.c_str(), libs.glew.c_str(), libs.glm.c_str()));
    buildSection.rows.emplace_back("glfw", libs.glfw);

    SpecSection system{"SYSTEM", {}};
    addHost(system, queryHostInfo());
    // GL_RENDERER leads the gpu row: on a unified-memory part it names the machine as well as the GPU, hence no CPU brand row above.
    system.rows.emplace_back("gpu", format("%s  %s  %.2f Hz", gpu.renderer.c_str(), gpu.version.c_str(), spec.refreshHz));
    system.rows.emplace_back("extensions", format("GL_KHR_debug %s  GL_ARB_timer_query %s", spec.khrDebugAvailable ? "yes" : "no",
                                                  spec.gpuTimerAvailable ? "yes" : "no"));

    SpecSection scene{"SCENE", {}};
    scene.rows.emplace_back("file", displayPath(spec.scenePath));
    scene.rows.emplace_back("geometry", format("%d instances (%d light)  %lld triangles", spec.instanceCount, spec.lightCount, spec.triangleCount));
    scene.rows.emplace_back("hdri", spec.hdriPath);
    scene.rows.emplace_back("load", format("model %.1f ms  bvh %.1f ms  bvh %.1f MiB", spec.modelLoadMs, spec.bvhBuildMs,
                                           static_cast<double>(spec.bvhBytes) / kMiB));

    SpecSection render{"RENDER", {}};
    render.rows.emplace_back("resolution", format("%dx%d  scale %.2f (interactive %.2f)  aov %s", spec.imageWidth, spec.imageHeight,
                                                  static_cast<double>(spec.renderScale), static_cast<double>(spec.interactiveRenderScale),
                                                  spec.aovName));
    render.rows.emplace_back("path trace", format("%u threads  %d bounces  RR@%d", spec.pathTraceThreads, spec.maxBounces,
                                                  spec.russianRouletteStartBounce));
    render.rows.emplace_back("sampling", spec.samplesPerPixel > 0
                                             ? format("%d spp  ao range %.2f", spec.samplesPerPixel, static_cast<double>(spec.aoMaxDistance))
                                             : format("unlimited samples  ao range %.2f", static_cast<double>(spec.aoMaxDistance)));
    render.rows.emplace_back("gbuffer", format("%u threads", spec.gbufferThreads));
    return {std::move(buildSection), std::move(system), std::move(scene), std::move(render)};
}

}  // namespace pathtracer::debug
