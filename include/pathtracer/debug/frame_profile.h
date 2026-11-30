#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "pathtracer/debug/profiler.h"
#include "pathtracer/debug/render_stats.h"

namespace pathtracer::debug {

// A time-tree row in ms of frame wall time, a sampled total with one standard error; its copy recurses at most seven levels deep.

// NOLINTNEXTLINE(misc-no-recursion)
struct ProfileRow {
    std::string name;
    double selfMs = 0.0;
    double totalMs = 0.0;
    double errorMs = -1.0;  // negative on a timed, exact row
    std::vector<ProfileRow> children;
};

// One owner's share of the dispatch: kCameraOwner, kVolumeOwner, or instance owner - kFirstInstanceOwner.
struct OwnerTime {
    std::uint32_t owner;
    double ms;
    double errorMs;
};

// Why the frame stopped: still running, every texel met the adaptive error target, or the sample cap was reached.
enum class FrameFinish { Running, ErrorTarget, SampleCap };

// The monitor's frame: the sampled passes of one accumulation, from the first the monitor saw to the latest.
class FrameProfile {
public:
    // Forgets everything: the next sampled pass starts a new frame, mid-accumulation if need be.
    void reset();
    // In pass order. A new generation restarts the frame; a cancelled or unsampled pass is skipped, its time unaccounted.
    void add(const PassRecord& pass);

    [[nodiscard]] bool empty() const { return passes_ == 0; }
    [[nodiscard]] std::uint64_t generation() const { return generation_; }
    [[nodiscard]] int firstPass() const { return firstPass_; }
    [[nodiscard]] int lastPass() const { return lastPass_; }
    // The frame began before the monitor sampled: its first pass is not the accumulation's.
    [[nodiscard]] bool partial() const { return firstPass_ > 1; }
    [[nodiscard]] int width() const { return width_; }
    [[nodiscard]] int height() const { return height_; }
    [[nodiscard]] double wallMs() const;
    [[nodiscard]] std::size_t activeTexels() const { return activeTexels_; }
    [[nodiscard]] const RayCounts& rays() const { return rays_; }
    [[nodiscard]] double dispatchMs() const { return dispatchMs_; }
    [[nodiscard]] double coreUse() const { return dispatchMs_ > 0.0 ? coreUseMs_ / dispatchMs_ : 0.0; }
    // The achieved instants per second of dispatch: below the target when the sampler wakes late.
    [[nodiscard]] double samplesPerSecond() const { return dispatchMs_ > 0.0 ? 1000.0 * static_cast<double>(instants_) / dispatchMs_ : 0.0; }
    [[nodiscard]] FrameFinish finish(int samplesPerPixel) const;

    // Frame > Trace > Dispatch > zone rows by call path, then the pass phases and what no phase accounts for.
    [[nodiscard]] ProfileRow tree() const;
    // Dispatch time by owner, largest first.
    [[nodiscard]] std::vector<OwnerTime> owners() const;

private:
    [[nodiscard]] double sampledMs(const RowCounts& counts) const;
    [[nodiscard]] double sampledErrorMs(const RowCounts& counts) const;
    [[nodiscard]] ProfileRow zoneRow(std::uint32_t path) const;

    std::uint64_t generation_ = 0;
    int passes_ = 0;
    int firstPass_ = 0;
    int lastPass_ = 0;
    int width_ = 0;
    int height_ = 0;
    std::chrono::steady_clock::time_point started_{};
    std::chrono::steady_clock::time_point finished_{};
    double traceMs_ = 0.0;
    double dispatchMs_ = 0.0;
    double trainMs_ = 0.0;
    double accumulateMs_ = 0.0;
    double retireMs_ = 0.0;
    double overRangeMs_ = 0.0;
    double publishMs_ = 0.0;
    double coreUseMs_ = 0.0;  // core use weighted by each dispatch's wall time
    RayCounts rays_;
    std::size_t activeTexels_ = 0;
    std::uint32_t workers_ = 0;
    std::uint64_t instants_ = 0;
    double seconds_ = 0.0;        // the readings' summed weights, the dispatch time they stand for
    double secondSquares_ = 0.0;
    std::vector<std::pair<std::uint32_t, RowCounts>> self_;
    std::vector<std::pair<std::uint32_t, RowCounts>> total_;
    std::vector<RowCounts> owners_;
    RowCounts idle_;
};

}  // namespace pathtracer::debug
