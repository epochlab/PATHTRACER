#include "pathtracer/debug/perf_monitor_window.h"

// GLEW before GLFW: see gl_debug.cpp for why.
#include <GL/glew.h>
#include <GLFW/glfw3.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <map>
#include <string>
#include <utility>

#include "pathtracer/debug/frame_stats.h"

#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>

namespace pathtracer::debug {

namespace {

// The window's opening framebuffer in pixels, half that in points on a Retina display: a tall column beside the viewer.
constexpr int kFramebufferWidth = 1280;
constexpr int kFramebufferHeight = 1600;

constexpr ImVec4 kCyan(0.0F, 0.85F, 0.85F, 1.0F);

enum Column : ImGuiID { kName, kSelf, kTotal, kShare, kBar, kError };

constexpr ImGuiTableFlags kTableFlags = ImGuiTableFlags_Sortable | ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV |
                                        ImGuiTableFlags_Resizable | ImGuiTableFlags_ScrollY | ImGuiTableFlags_SizingFixedFit;

// The tables' shared header: sortable by name, self, total or error; the share and its bar sort as the total does.
void setupColumns(const char* first) {
    ImGui::TableSetupScrollFreeze(0, 1);
    ImGui::TableSetupColumn(first, ImGuiTableColumnFlags_WidthStretch | ImGuiTableColumnFlags_NoHide, 0.0F, kName);
    ImGui::TableSetupColumn("Self ms", ImGuiTableColumnFlags_PreferSortDescending, 0.0F, kSelf);
    ImGui::TableSetupColumn("Total ms", ImGuiTableColumnFlags_DefaultSort | ImGuiTableColumnFlags_PreferSortDescending, 0.0F, kTotal);
    ImGui::TableSetupColumn("% frame", ImGuiTableColumnFlags_PreferSortDescending, 0.0F, kShare);
    ImGui::TableSetupColumn("", ImGuiTableColumnFlags_NoSort | ImGuiTableColumnFlags_WidthFixed, 120.0F, kBar);
    ImGui::TableSetupColumn("+/- ms", ImGuiTableColumnFlags_PreferSortDescending, 0.0F, kError);
    ImGui::TableHeadersRow();
}

// The trees are at most seven rows deep (frame_profile.h), which bounds this recursion and drawTreeRow's.

// NOLINTNEXTLINE(misc-no-recursion)
void sortRows(std::vector<ProfileRow>& rows, const ImGuiTableColumnSortSpecs& spec) {
    const bool ascending = spec.SortDirection == ImGuiSortDirection_Ascending;
    std::stable_sort(rows.begin(), rows.end(), [&](const ProfileRow& a, const ProfileRow& b) {
        const auto key = [&](const ProfileRow& row) {
            return spec.ColumnUserID == kSelf ? row.selfMs : spec.ColumnUserID == kError ? row.errorMs : row.totalMs;
        };
        if (spec.ColumnUserID == kName) {
            return ascending ? a.name < b.name : a.name > b.name;
        }
        return ascending ? key(a) < key(b) : key(a) > key(b);
    });
    for (ProfileRow& row : rows) {
        sortRows(row.children, spec);
    }
}

void sortBySpecs(std::vector<ProfileRow>& rows) {
    const ImGuiTableSortSpecs* specs = ImGui::TableGetSortSpecs();
    if (specs != nullptr && specs->SpecsCount > 0) {
        sortRows(rows, specs->Specs[0]);
    }
}

void drawCells(const ProfileRow& row, double frameMs) {
    const double share = frameMs > 0.0 ? row.totalMs / frameMs : 0.0;
    ImGui::TableSetColumnIndex(kSelf);
    ImGui::Text("%9.2f", row.selfMs);
    ImGui::TableSetColumnIndex(kTotal);
    ImGui::Text("%9.2f", row.totalMs);
    ImGui::TableSetColumnIndex(kShare);
    ImGui::Text("%5.1f", 100.0 * share);
    ImGui::TableSetColumnIndex(kBar);
    ImGui::ProgressBar(static_cast<float>(std::clamp(share, 0.0, 1.0)), ImVec2(-1.0F, 0.0F), "");
    ImGui::TableSetColumnIndex(kError);
    if (row.errorMs >= 0.0) {
        ImGui::Text("%7.2f", row.errorMs);
    }
}

// A row and, while open, its children; the top three levels open by default, so the dispatch's rows show at a glance.

// NOLINTNEXTLINE(misc-no-recursion)
void drawTreeRow(const ProfileRow& row, double frameMs, int depth) {
    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(kName);
    const bool leaf = row.children.empty();
    ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_SpanAvailWidth;
    flags |= leaf ? ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_NoTreePushOnOpen : 0;
    flags |= depth < 3 ? ImGuiTreeNodeFlags_DefaultOpen : 0;
    const bool open = ImGui::TreeNodeEx(row.name.c_str(), flags);
    drawCells(row, frameMs);
    if (open && !leaf) {
        for (const ProfileRow& child : row.children) {
            drawTreeRow(child, frameMs, depth + 1);
        }
        ImGui::TreePop();
    }
}

const char* finishName(FrameFinish finish) {
    switch (finish) {
        case FrameFinish::Running:
            return "running";
        case FrameFinish::ErrorTarget:
            return "finished: error target";
        case FrameFinish::SampleCap:
            return "finished: sample cap";
    }
    return "running";
}

// The render thread's stages in loop order. Present includes the upload and filter it triggers; the Viewer tab subtracts them.
struct Stage {
    const char* name;
    float FrameStageTimes::*ms;
};
constexpr std::array<Stage, 15> kStages{{{"Vsync wait", &FrameStageTimes::paceMs},
                                         {"GPU wait", &FrameStageTimes::fenceMs},
                                         {"Poll input", &FrameStageTimes::pollMs},
                                         {"Camera", &FrameStageTimes::cameraMs},
                                         {"G-buffer", &FrameStageTimes::gbufferMs},
                                         {"AOV filter (OIDN and derived AOVs)", &FrameStageTimes::filterMs},
                                         {"Texture upload", &FrameStageTimes::uploadMs},
                                         {"Present (with upload and filter)", &FrameStageTimes::presentMs},
                                         {"Histogram", &FrameStageTimes::histogramMs},
                                         {"Over-range readout", &FrameStageTimes::overRangeMs},
                                         {"Pixel probe", &FrameStageTimes::probeMs},
                                         {"HUD (with its render)", &FrameStageTimes::hudMs},
                                         {"HUD render", &FrameStageTimes::hudRenderMs},
                                         {"Performance monitor", &FrameStageTimes::monitorMs},
                                         {"Swap", &FrameStageTimes::swapMs}}};

// The stages that partition the frame: Present and HUD already contain upload, filter and HUD render, so those are not summed again.
float stagesTotal(const FrameStageTimes& t) {
    return t.paceMs + t.fenceMs + t.pollMs + t.cameraMs + t.gbufferMs + t.presentMs + t.histogramMs + t.overRangeMs + t.probeMs + t.hudMs +
           t.monitorMs + t.swapMs;
}

constexpr double kMiB = 1024.0 * 1024.0;
constexpr double kGiB = 1024.0 * kMiB;

}  // namespace

PerfMonitorWindow::PerfMonitorWindow(MonitorOwners owners, std::vector<SpecSection> spec)
    : PerfMonitorWindow(glfwGetCurrentContext(), std::move(owners), std::move(spec)) {}

PerfMonitorWindow::PerfMonitorWindow(GLFWwindow* caller, MonitorOwners owners, std::vector<SpecSection> spec)
    : window_(kFramebufferWidth, kFramebufferHeight, "Performance Monitor", /*visible=*/false),
      context_(ImGui::CreateContext()),
      owners_(std::move(owners)),
      spec_(std::move(spec)) {
    // Window's constructor left this window's GL context current, so the backends' GL objects live here; the caller's is restored last.
    glfwSwapInterval(0);  // the viewer's DisplayLink paces the loop; this window must never block it on its own vblank
    ImGuiContext* previous = ImGui::GetCurrentContext();
    ImGui::SetCurrentContext(context_);
    ImGui::GetIO().IniFilename = nullptr;
    ImGui::StyleColorsDark();
    ImGui::GetStyle().WindowRounding = 0.0F;
    // An inactive window gets no cursor moves, so its first click would land where the cursor last was: ImGui reads the press after this.
    window_.setMouseButtonCallback([this](int, int) {
        ImGuiContext* previous = ImGui::GetCurrentContext();
        ImGui::SetCurrentContext(context_);
        const auto [x, y] = window_.cursorPosition();
        ImGui::GetIO().AddMousePosEvent(static_cast<float>(x), static_cast<float>(y));
        ImGui::SetCurrentContext(previous);
    });
    if (!ImGui_ImplGlfw_InitForOpenGL(window_.nativeHandle(), true) || !ImGui_ImplOpenGL3_Init("#version 410")) {
        std::cerr << "PerfMonitorWindow: ImGui backend init failed\n";
        std::exit(EXIT_FAILURE);
    }
    ImGui::SetCurrentContext(previous);
    glfwMakeContextCurrent(caller);
}

PerfMonitorWindow::~PerfMonitorWindow() {
    GLFWwindow* previousGl = glfwGetCurrentContext();
    ImGuiContext* previousUi = ImGui::GetCurrentContext();
    glfwMakeContextCurrent(window_.nativeHandle());
    ImGui::SetCurrentContext(context_);
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext(context_);
    ImGui::SetCurrentContext(previousUi == context_ ? nullptr : previousUi);
    glfwMakeContextCurrent(previousGl);
}

void PerfMonitorWindow::setVisible(bool visible) {
    visible_ = visible;
    if (visible) {
        glfwShowWindow(window_.nativeHandle());
        glfwFocusWindow(window_.nativeHandle());
    } else {
        glfwHideWindow(window_.nativeHandle());
    }
}

bool PerfMonitorWindow::takeCloseRequest() {
    if (!window_.shouldClose()) {
        return false;
    }
    window_.setShouldClose(false);
    return true;
}

void PerfMonitorWindow::drawHeader(const MonitorFrame& frame, MonitorActions& actions) const {
    const FrameProfile& profile = frame.profile;
    if (profile.empty()) {
        ImGui::TextDisabled(frame.sampling ? "Waiting for the next pass..." : "Stopped. Start samples from the next pass.");
    } else {
        ImGui::TextColored(kCyan, "Frame %d x %d   passes %d to %d%s   %s", profile.width(), profile.height(), profile.firstPass(),
                           profile.lastPass(), profile.partial() ? "  (partial)" : "", finishName(profile.finish(frame.samplesPerPixel)));
        const double texels = static_cast<double>(profile.width()) * static_cast<double>(profile.height());
        const double seconds = profile.dispatchMs() / 1000.0;
        ImGui::Text("wall %.1f ms   sampling %.1f%% of texels   %.2f Mray/s   core use %.0f%%", profile.wallMs(),
                    texels > 0.0 ? 100.0 * static_cast<double>(profile.activeTexels()) / texels : 0.0,
                    seconds > 0.0 ? static_cast<double>(profile.rays().total()) / seconds / 1.0e6 : 0.0, 100.0 * profile.coreUse());
        const RayCounts& rays = profile.rays();
        const auto mray = [seconds](std::uint64_t n) { return seconds > 0.0 ? static_cast<double>(n) / seconds / 1.0e6 : 0.0; };
        ImGui::Text("rays Mray/s  primary %.2f  bounce %.2f  shadow %.2f  ao %.2f   %.2f rays/sample  depth %.2f", mray(rays.primary),
                    mray(rays.bounce), mray(rays.shadow), mray(rays.ao),
                    rays.primary > 0 ? static_cast<double>(rays.total()) / static_cast<double>(rays.primary) : 0.0,
                    rays.primary > 0 ? 1.0 + (static_cast<double>(rays.bounce) / static_cast<double>(rays.primary)) : 0.0);
        ImGui::Text("profiler %.0f of %.0f samples/s", profile.samplesPerSecond(), frame.targetSamplesPerSecond);
    }
    actions.toggleSampling = ImGui::Button(frame.sampling ? "Stop" : "Start");
    ImGui::SameLine();
    actions.restartRender = ImGui::Button("Reset");
}

void PerfMonitorWindow::drawFeatures(const MonitorFrame& frame) const {
    if (frame.profile.empty()) {
        ImGui::TextDisabled("No sampled pass yet.");
        return;
    }
    if (!ImGui::BeginTable("##features", 6, kTableFlags)) {
        return;
    }
    setupColumns("Call tree");
    const double frameMs = frame.profile.wallMs();
    std::vector<ProfileRow> rows;
    rows.push_back(frame.profile.tree());
    sortBySpecs(rows);
    for (const ProfileRow& row : rows) {
        drawTreeRow(row, frameMs, 0);
    }
    ImGui::EndTable();
}

// Owners grouped under their material file, the light group, or alone as Camera and Volumes; the dispatch's time, not the frame's.
void PerfMonitorWindow::drawObjects(const MonitorFrame& frame) const {
    if (frame.profile.empty()) {
        ImGui::TextDisabled("No sampled pass yet.");
        return;
    }
    std::map<std::string, ProfileRow> groups;
    std::vector<ProfileRow> rows;
    for (const OwnerTime& owner : frame.profile.owners()) {
        if (owner.owner < kFirstInstanceOwner) {
            rows.push_back({owner.owner == kCameraOwner ? "Camera (before a first hit)" : "Volumes", owner.ms, owner.ms, owner.errorMs, {}});
            continue;
        }
        const std::size_t instance = owner.owner - kFirstInstanceOwner;
        const std::string& groupName = owners_.instanceGroups[instance];
        ProfileRow& group = groups.try_emplace(groupName, ProfileRow{groupName, 0.0, 0.0, -1.0, {}}).first->second;
        group.totalMs += owner.ms;
        group.children.push_back({owners_.instanceNames[instance], owner.ms, owner.ms, owner.errorMs, {}});
    }
    for (auto& [name, group] : groups) {
        rows.push_back(std::move(group));
    }
    if (!ImGui::BeginTable("##objects", 6, kTableFlags)) {
        return;
    }
    setupColumns("Material / object");
    sortBySpecs(rows);
    const double frameMs = frame.profile.wallMs();
    for (const ProfileRow& row : rows) {
        drawTreeRow(row, frameMs, 0);
    }
    ImGui::EndTable();
}

// The render thread's stages run beside the passes, so they are per displayed frame, never part of the frame tree's sum.
void PerfMonitorWindow::drawViewer(const MonitorFrame& frame) const {
    const double n = std::max(stageFrames_, 1);
    const auto mean = [n](float sum) { return static_cast<double>(sum) / n; };
    const double budgetMs = frame.refreshHz > 0.0 ? 1000.0 / frame.refreshHz : 0.0;
    ImGui::Text("display %.2f Hz  %s   budget %.2f ms   frame p50 %.2f  p95 %.2f  max %.2f ms", frame.refreshHz,
                frame.vsync ? "vsync" : "uncapped", budgetMs, static_cast<double>(frame.frameStats.percentileMs(0.5F)),
                static_cast<double>(frame.frameStats.percentileMs(0.95F)), static_cast<double>(frame.frameStats.maxMs()));
    if (!ImGui::BeginTable("##viewer", 3, ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_SizingFixedFit)) {
        return;
    }
    ImGui::TableSetupColumn("Stage", ImGuiTableColumnFlags_WidthStretch);
    ImGui::TableSetupColumn("mean ms/frame");
    ImGui::TableSetupColumn("latest ms");
    ImGui::TableHeadersRow();
    const auto row = [](const char* name, double meanMs, double latestMs) {
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::TextUnformatted(name);
        ImGui::TableSetColumnIndex(1);
        ImGui::Text("%8.3f", meanMs);
        ImGui::TableSetColumnIndex(2);
        if (latestMs >= 0.0) {
            ImGui::Text("%8.3f", latestMs);
        }
    };
    for (const Stage& stage : kStages) {
        row(stage.name, mean(stageSums_.*stage.ms), static_cast<double>(stageLast_.*stage.ms));
    }
    const double stages = mean(stagesTotal(stageSums_));
    const double measured = mean(frameMsSum_);
    row("Stages total", stages, -1.0);
    row("Frame measured", measured, -1.0);
    // A growing residual means a stage exists that nothing measures.
    row("Unaccounted", measured - stages, -1.0);
    row("GPU present blit (GL_TIME_ELAPSED)", mean(presentGpuMsSum_), -1.0);
    ImGui::EndTable();
}

void PerfMonitorWindow::drawSystem(const MonitorFrame& frame) const {
    if (!ImGui::BeginTable("##system", 2, ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_SizingStretchProp)) {
        return;
    }
    ImGui::TableSetupColumn("", ImGuiTableColumnFlags_WidthFixed, 160.0F);
    ImGui::TableSetupColumn("");
    const auto row = [](const char* label, const std::string& value) {
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::TextUnformatted(label);
        ImGui::TableSetColumnIndex(1);
        ImGui::TextWrapped("%s", value.c_str());
    };
    const auto heading = [](const char* name) {
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::TextColored(kCyan, "%s", name);
    };
    heading("MEMORY");
    std::array<char, 160> memory{};
    std::snprintf(memory.data(), memory.size(), "rss %.2f GiB   gl %.1f MiB   bvh %.1f MiB   system %.2f of %.2f GiB free",
                  static_cast<double>(frame.ramBytes) / kGiB, static_cast<double>(frame.gpuBytes) / kMiB,
                  static_cast<double>(frame.bvhBytes) / kMiB, static_cast<double>(frame.systemAvailableBytes) / kGiB,
                  static_cast<double>(frame.systemTotalBytes) / kGiB);
    row("live", memory.data());
    for (const SpecSection& section : spec_) {
        heading(section.name.c_str());
        for (const auto& [label, value] : section.rows) {
            row(label.c_str(), value);
        }
    }
    ImGui::EndTable();
}

void PerfMonitorWindow::accumulate(const MonitorFrame& frame) {
    if (frame.profile.generation() != stageGeneration_ || frame.profile.firstPass() != stageFirstPass_) {
        stageSums_ = {};
        frameMsSum_ = 0.0F;
        presentGpuMsSum_ = 0.0F;
        stageFrames_ = 0;
        stageGeneration_ = frame.profile.generation();
        stageFirstPass_ = frame.profile.firstPass();
    }
    // The caller's timer around this draw has not stopped yet, so the monitor's own row reads its previous draw.
    FrameStageTimes stages = frame.stages;
    stages.monitorMs = lastDrawMs_;
    for (const Stage& stage : kStages) {
        stageSums_.*stage.ms += stages.*stage.ms;
        if (stages.*stage.ms > 0.0F) {
            stageLast_.*stage.ms = stages.*stage.ms;
        }
    }
    frameMsSum_ += frame.frameMs;
    presentGpuMsSum_ += frame.presentGpuMs;
    ++stageFrames_;
}

MonitorActions PerfMonitorWindow::draw(const MonitorFrame& frame) {
    MonitorActions actions;
    GLFWwindow* handle = window_.nativeHandle();
    if (!visible_ || glfwGetWindowAttrib(handle, GLFW_ICONIFIED) != 0) {
        return actions;
    }
    accumulate(frame);
    const ScopedCpuTimer drawTimer(lastDrawMs_);

    GLFWwindow* previousGl = glfwGetCurrentContext();
    ImGuiContext* previousUi = ImGui::GetCurrentContext();
    glfwMakeContextCurrent(handle);
    ImGui::SetCurrentContext(context_);
    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();
    const ImGuiViewport* viewport = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(viewport->Pos);
    ImGui::SetNextWindowSize(viewport->Size);
    ImGui::Begin("##monitor", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings);
    drawHeader(frame, actions);
    // Every tab always exists, so the selection never jumps when the frame empties; Features is first, so the window opens on it.
    if (ImGui::BeginTabBar("##tabs")) {
        if (ImGui::BeginTabItem("Features")) {
            drawFeatures(frame);
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Objects")) {
            drawObjects(frame);
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Viewer")) {
            drawViewer(frame);
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("System")) {
            drawSystem(frame);
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }
    ImGui::End();
    ImGui::Render();
    const auto [width, height] = window_.framebufferSize();
    glViewport(0, 0, width, height);
    glClearColor(0.0F, 0.0F, 0.0F, 1.0F);
    glClear(GL_COLOR_BUFFER_BIT);
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
    window_.swapBuffers();
    ImGui::SetCurrentContext(previousUi);
    glfwMakeContextCurrent(previousGl);
    return actions;
}

}  // namespace pathtracer::debug
