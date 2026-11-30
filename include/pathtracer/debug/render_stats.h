#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace pathtracer::debug {

class Profiler;
struct ProfileTally;

// Ray counts per path/chunk/pass, never atomic. tracePath takes `RayCounts& __restrict`: +4.6% by value, +0.3% by plain reference (noise).
struct RayCounts {
    std::uint64_t primary = 0;  // one per sample: the camera ray at bounce 0
    std::uint64_t bounce = 0;   // BSDF-sampled continuation rays, bounce >= 1
    std::uint64_t ao = 0;       // one bounded occlusion ray per sample
    std::uint64_t shadow = 0;   // NEE occlusion rays, one per light sample

    void add(const RayCounts& other) {
        primary += other.primary;
        bounce += other.bounce;
        ao += other.ao;
        shadow += other.shadow;
    }

    [[nodiscard]] std::uint64_t total() const { return primary + bounce + ao + shadow; }
};

// Concurrent ray/chunk accumulator for one renderPathTraced() call. Workers merge once per chunk: a fetch_add per ray is ~15M RMWs.
class PassStats {
public:
    PassStats() = default;
    // The profiler renderPathTraced samples its dispatch with, when it is enabled; null never samples.
    explicit PassStats(Profiler* profiler) : profiler_(profiler) {}

    // Driver thread only, before dispatch.
    void reset() {
        primary_.store(0, std::memory_order_relaxed);
        bounce_.store(0, std::memory_order_relaxed);
        ao_.store(0, std::memory_order_relaxed);
        shadow_.store(0, std::memory_order_relaxed);
        chunksCompleted_.store(0, std::memory_order_relaxed);
        chunksCancelled_.store(0, std::memory_order_relaxed);
        coreUse_ = 0.0;
        dispatchMs_ = 0.0;
        trainMs_ = 0.0;
        tally_.reset();
    }

    // Worker threads, once per completed chunk.
    void addChunk(const RayCounts& counts) {
        addRays(counts);
        chunksCompleted_.fetch_add(1, std::memory_order_relaxed);
    }

    // Worker threads, on the stale-generation early-out: the rays traced before it still count, or a cancelled pass reads as a short one.
    void addCancelledChunk(const RayCounts& counts) {
        addRays(counts);
        chunksCancelled_.fetch_add(1, std::memory_order_relaxed);
    }

    // Driver thread, after the trace dispatch returns: ThreadPool::lastCoreUse of that dispatch.
    void setCoreUse(double coreUse) { coreUse_ = coreUse; }
    // Driver thread, after the dispatch: its wall time, the guide's training time and the profiler's tally, null if unsampled.
    void setDispatch(double dispatchMs, double trainMs, std::shared_ptr<const ProfileTally> tally) {
        dispatchMs_ = dispatchMs;
        trainMs_ = trainMs;
        tally_ = std::move(tally);
    }

    // Valid only once parallelFor has returned -- see the ordering argument above.
    [[nodiscard]] RayCounts rays() const {
        return {primary_.load(std::memory_order_relaxed), bounce_.load(std::memory_order_relaxed),
                ao_.load(std::memory_order_relaxed), shadow_.load(std::memory_order_relaxed)};
    }

    [[nodiscard]] std::uint64_t chunksCompleted() const { return chunksCompleted_.load(std::memory_order_relaxed); }
    [[nodiscard]] std::uint64_t chunksCancelled() const { return chunksCancelled_.load(std::memory_order_relaxed); }
    [[nodiscard]] double coreUse() const { return coreUse_; }
    [[nodiscard]] Profiler* profiler() const { return profiler_; }
    [[nodiscard]] double dispatchMs() const { return dispatchMs_; }
    [[nodiscard]] double trainMs() const { return trainMs_; }
    [[nodiscard]] const std::shared_ptr<const ProfileTally>& tally() const { return tally_; }

private:
    void addRays(const RayCounts& counts) {
        primary_.fetch_add(counts.primary, std::memory_order_relaxed);
        bounce_.fetch_add(counts.bounce, std::memory_order_relaxed);
        ao_.fetch_add(counts.ao, std::memory_order_relaxed);
        shadow_.fetch_add(counts.shadow, std::memory_order_relaxed);
    }

    std::atomic<std::uint64_t> primary_{0};
    std::atomic<std::uint64_t> bounce_{0};
    std::atomic<std::uint64_t> ao_{0};
    std::atomic<std::uint64_t> shadow_{0};
    std::atomic<std::uint64_t> chunksCompleted_{0};
    std::atomic<std::uint64_t> chunksCancelled_{0};
    double coreUse_ = 0.0;  // written and read on the driver thread only, outside any dispatch, as are the three below
    double dispatchMs_ = 0.0;
    double trainMs_ = 0.0;
    std::shared_ptr<const ProfileTally> tally_;
    Profiler* profiler_ = nullptr;
};

// Immutable snapshot of one finished or cancelled pass, copied wholesale under statsMutex_ exactly as result_ is under resultMutex_.
struct PassRecord {
    std::uint64_t generation = 0;  // which request this pass belonged to; 0 = no pass has run yet
    int passIndex = 0;             // n, the accumulated sample count this pass produced
    int width = 0;
    int height = 0;
    double traceMs = 0.0;       // renderPathTraced
    double dispatchMs = 0.0;    // its trace dispatch, the span the profiler samples
    double trainMs = 0.0;       // its guide training after the dispatch
    double accumulateMs = 0.0;  // accumulateMean
    double retireMs = 0.0;      // retireConvergedTexels at an adaptive checkpoint
    double overRangeMs = 0.0;   // reduceOverRange, the HUD's over-range statistics
    double publishMs = 0.0;     // resultMutex_ hold
    double passMs = 0.0;        // the whole iteration, including buffer acquisition
    RayCounts rays;
    std::uint64_t chunksCompleted = 0;
    std::uint64_t chunksCancelled = 0;
    double coreUse = 0.0;  // the trace dispatch's share of the pool's cores busy, ThreadPool::lastCoreUse
    std::size_t activeTexels = 0;  // texels the next pass traces; 0 once adaptive sampling has stopped every one
    bool cancelled = false;  // superseded mid-flight and discarded; its rays were still traced and paid for
    std::chrono::steady_clock::time_point finished{};  // when the pass ended, passMs after it began
    std::shared_ptr<const ProfileTally> tally;  // the profiler's reads of the dispatch; null while the monitor is not sampling
};

// Passes per second of the newest accumulation: its finished passes over their summed passMs, restarted on a new generation.
class PassRate {
public:
    // Records in pass order, as takePassRecords returns them. A cancelled pass published no image, so it is not a frame.
    void add(const PassRecord& pass) {
        if (pass.cancelled) {
            return;
        }
        if (pass.generation != generation_) {
            generation_ = pass.generation;
            count_ = 0;
            totalMs_ = 0.0;
        }
        ++count_;
        totalMs_ += pass.passMs;
    }

    [[nodiscard]] double avgMs() const { return count_ > 0 ? totalMs_ / static_cast<double>(count_) : 0.0; }
    [[nodiscard]] double fps() const { return totalMs_ > 0.0 ? 1000.0 * static_cast<double>(count_) / totalMs_ : 0.0; }

private:
    std::uint64_t generation_ = 0;
    int count_ = 0;
    double totalMs_ = 0.0;
};

// Per-frame render-thread stage times, ms; one thread writes and reads, so unsynchronized. Zeroed each frame, so a skipped stage reads 0.
struct FrameStageTimes {
    float fenceMs = 0.0F;       // wait for the previous frame's GPU work: non-zero only when the GPU, not the display, bounds the frame
    float paceMs = 0.0F;        // DisplayLink::waitForNextVblank: slack, not engine cost
    float pollMs = 0.0F;
    float cameraMs = 0.0F;
    float gbufferMs = 0.0F;     // renderGBuffer, only on a trigger change into a G-buffer AOV
    float filterMs = 0.0F;      // evaluateFilterAov, only when a newly published pass invalidates the filter cache
    float uploadMs = 0.0F;      // the display texture upload, only when a newly published pass invalidates it
    bool uploaded = false;      // the upload ran this frame: an explicit event flag, since a timed stage can legitimately read 0
    float presentMs = 0.0F;     // presentFrame, INCLUSIVE of uploadMs and filterMs -- the blit's own cost is the difference
    float histogramMs = 0.0F;
    float overRangeMs = 0.0F;   // the O(kOverRangeBinCount) read of the driver's reduction, every frame
    float probeMs = 0.0F;       // samplePixelProbe: one HdrImage texel fetch, the filter cache already warm from presentFrame
    float hudMs = 0.0F;         // HUD draw + camera write-back + render, INCLUSIVE of hudRenderMs -- the build half is the difference
    float hudRenderMs = 0.0F;   // HudOverlay::render (ImGui::Render + RenderDrawData), unconditional so it is paid with the HUD hidden
    float monitorMs = 0.0F;     // the performance monitor window's build, draw and swap; 0 while it is closed
    // swapBuffers at swap interval 0: the hand-off to the compositor, no vblank wait. Its tail is WindowServer latency, not engine time.
    float swapMs = 0.0F;
};

// RAII steady_clock scope timer into a caller-owned float. Serial contexts only, and never per-pixel or per-ray: now() is ~20ns.
class ScopedCpuTimer {
public:
    explicit ScopedCpuTimer(float& outMs) : outMs_(outMs), start_(std::chrono::steady_clock::now()) {}

    ~ScopedCpuTimer() {
        outMs_ = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - start_).count();
    }

    ScopedCpuTimer(const ScopedCpuTimer&) = delete;
    ScopedCpuTimer& operator=(const ScopedCpuTimer&) = delete;
    ScopedCpuTimer(ScopedCpuTimer&&) = delete;
    ScopedCpuTimer& operator=(ScopedCpuTimer&&) = delete;

private:
    float& outMs_;
    std::chrono::steady_clock::time_point start_;
};

}  // namespace pathtracer::debug
