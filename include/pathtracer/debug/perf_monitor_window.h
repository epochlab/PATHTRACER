#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "pathtracer/debug/frame_profile.h"
#include "pathtracer/debug/render_stats.h"
#include "pathtracer/debug/spec_report.h"
#include "pathtracer/platform/window.h"

struct GLFWwindow;
struct ImGuiContext;

namespace pathtracer::debug {

class FrameStats;

// What the Objects tab names, resolved once at load: each instance's node and the material file or light group it falls under.
struct MonitorOwners {
    std::vector<std::string> instanceNames;
    std::vector<std::string> instanceGroups;
};

// Everything one draw reads: the sampled frame, the render thread's own frame, and live memory.
struct MonitorFrame {
    const FrameProfile& profile;
    int samplesPerPixel;  // 0 = unbounded
    bool sampling;        // Start/Stop's state
    double targetSamplesPerSecond;
    const FrameStageTimes& stages;  // this frame's render-thread stages, averaged by the Viewer tab
    const FrameStats& frameStats;   // the display loop's recent frame times, for its percentiles
    float frameMs;                  // this frame's wall interval, which the stages reconcile against
    float presentGpuMs;             // the post-process blit's GL_TIME_ELAPSED
    double refreshHz;               // the viewer's display, measured by DisplayLink
    bool vsync;
    std::size_t ramBytes;
    std::size_t gpuBytes;
    std::size_t bvhBytes;
    std::size_t systemAvailableBytes;
    std::uint64_t systemTotalBytes;
};

// The buttons pressed in this draw.
struct MonitorActions {
    bool toggleSampling = false;
    bool restartRender = false;  // Reset: the same view as a new accumulation, so the figures start with its first pass
};

// The performance monitor: its own macOS window and ImGui context beside the viewer, drawn only while shown and not minimised.
class PerfMonitorWindow {
public:
    // Opens hidden; the caller's GL context is current again on return. spec is the System tab's provenance, fixed for the run.
    PerfMonitorWindow(MonitorOwners owners, std::vector<SpecSection> spec);
    ~PerfMonitorWindow();
    PerfMonitorWindow(const PerfMonitorWindow&) = delete;
    PerfMonitorWindow& operator=(const PerfMonitorWindow&) = delete;
    PerfMonitorWindow(PerfMonitorWindow&&) = delete;
    PerfMonitorWindow& operator=(PerfMonitorWindow&&) = delete;

    void setVisible(bool visible);
    [[nodiscard]] bool visible() const { return visible_; }
    // True once per click of the close button; the window stays alive, hidden by the caller through setVisible.
    [[nodiscard]] bool takeCloseRequest();

    // Builds, draws and swaps the monitor, then restores the caller's GL and ImGui contexts; a no-op while hidden or minimised.
    [[nodiscard]] MonitorActions draw(const MonitorFrame& frame);

private:
    PerfMonitorWindow(GLFWwindow* caller, MonitorOwners owners, std::vector<SpecSection> spec);
    void accumulate(const MonitorFrame& frame);
    void drawHeader(const MonitorFrame& frame, MonitorActions& actions) const;
    void drawFeatures(const MonitorFrame& frame) const;
    void drawObjects(const MonitorFrame& frame) const;
    void drawViewer(const MonitorFrame& frame) const;
    void drawSystem(const MonitorFrame& frame) const;

    platform::Window window_;
    ImGuiContext* context_ = nullptr;
    MonitorOwners owners_;
    std::vector<SpecSection> spec_;
    bool visible_ = false;
    float lastDrawMs_ = 0.0F;  // this window's previous draw, for its own Viewer row
    // The Viewer tab's sums since the frame began, reset when its generation or first pass changes, as on Reset.
    FrameStageTimes stageSums_{};
    FrameStageTimes stageLast_{};  // each stage's latest non-zero cost: a G-buffer or filter fires on few frames, which a mean dilutes
    float frameMsSum_ = 0.0F;
    float presentGpuMsSum_ = 0.0F;
    int stageFrames_ = 0;
    std::uint64_t stageGeneration_ = 0;
    int stageFirstPass_ = 0;
};

}  // namespace pathtracer::debug
