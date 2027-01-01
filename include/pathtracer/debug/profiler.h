#pragma once

#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <random>
#include <stop_token>
#include <thread>
#include <vector>

namespace pathtracer::debug {

// The trace's time-tree rows. A worker's tag holds up to kProfileDepth nested zones, innermost in the low byte; None is the empty path.
enum class Zone : std::uint8_t {
    None = 0,
    SampleSetup,
    PathRays,
    AoRays,
    FresnelEstimate,
    ShadowRays,
    VolumeFlight,
    VolumeTransmittance,
    Textures,
    RgbToSpectrum,
    MaterialSetup,
    LightSampling,
    EnvironmentLookup,
    BsdfSampling,
    BsdfEvaluation,
    PathGuiding,
    ManifoldNee,
    ManifoldFirstSolution,
    ManifoldTrials,
    ManifoldChainLight,
    ManifoldDensity,
    ManifoldCasterTest,
    PathGraph,
    Count
};

// Index-parallel with Zone; None names the work a busy worker does outside every scope.
inline constexpr std::array<const char*, static_cast<std::size_t>(Zone::Count)> kZoneNames{
    "Path logic",          "Sample setup",       "Path rays",           "AO rays",          "Fresnel estimate", "Shadow rays",
    "Volume flight",       "Volume transmittance", "Textures",          "RGB to spectrum",  "Material setup",
    "Light sampling",      "Environment lookup", "BSDF sampling",       "BSDF evaluation",  "Path guiding",
    "Manifold NEE",        "Manifold first solution", "Manifold trials", "Manifold light through chain", "Manifold density",
    "Manifold caster test", "Path graph",
};

inline constexpr int kProfileDepth = 4;
inline constexpr std::uint64_t kPathMask = 0xFFFF'FFFFULL;
inline constexpr std::uint64_t kBusyBit = 1ULL << 63;
inline constexpr int kOwnerShift = 32;
inline constexpr std::uint64_t kOwnerMask = 0x7FFF'FFFFULL << kOwnerShift;

// Owners: the camera until a path's first hit, the VDB media, then instance i at kFirstInstanceOwner + i.
inline constexpr std::uint32_t kCameraOwner = 0;
inline constexpr std::uint32_t kVolumeOwner = 1;
inline constexpr std::uint32_t kFirstInstanceOwner = 2;

// One worker's busy bit, owner and zone path, alone on an M1 cache line so the sampler's reads never false-share a neighbour's writes.
struct alignas(128) ProfileTag {
    std::atomic<std::uint64_t> word{0};
};

// The path one level out: the parent row in the time tree, 0 at the top level.
[[nodiscard]] constexpr std::uint32_t parentPath(std::uint32_t path) { return path >> 8U; }
[[nodiscard]] constexpr Zone innermostZone(std::uint32_t path) { return static_cast<Zone>(path & 0xFFU); }

[[nodiscard]] constexpr std::uint64_t ownerBits(std::uint32_t owner) { return static_cast<std::uint64_t>(owner) << kOwnerShift; }

// A worker took a chunk: busy, owned by the camera, at the empty path. Null tags are a disabled profiler, so every helper is a branch.
inline void enterChunk(ProfileTag* tag) {
    if (tag != nullptr) {
        static_assert(ownerBits(kCameraOwner) == 0, "the busy bit alone names the camera");
        tag->word.store(kBusyBit, std::memory_order_relaxed);
    }
}

inline void leaveChunk(ProfileTag* tag) {
    if (tag != nullptr) {
        tag->word.store(0, std::memory_order_relaxed);
    }
}

inline void setOwner(ProfileTag* tag, std::uint32_t owner) {
    if (tag != nullptr) {
        const std::uint64_t word = tag->word.load(std::memory_order_relaxed);
        tag->word.store((word & ~kOwnerMask) | ownerBits(owner), std::memory_order_relaxed);
    }
}

// Pushes a zone onto the worker's path; restores the path, never the owner, so an owner set inside the scope stands.
class ProfileScope {
public:
    ProfileScope(ProfileTag* tag, Zone zone) : tag_(tag) {
        if (tag_ != nullptr) {
            const std::uint64_t word = tag_->word.load(std::memory_order_relaxed);
            previousPath_ = word & kPathMask;
            assert((previousPath_ >> (8U * (kProfileDepth - 1))) == 0 && "zone nesting past kProfileDepth");
            const std::uint64_t path = ((previousPath_ << 8U) | static_cast<std::uint64_t>(zone)) & kPathMask;
            tag_->word.store((word & ~kPathMask) | path, std::memory_order_relaxed);
        }
    }
    ~ProfileScope() {
        if (tag_ != nullptr) {
            const std::uint64_t word = tag_->word.load(std::memory_order_relaxed);
            tag_->word.store((word & ~kPathMask) | previousPath_, std::memory_order_relaxed);
        }
    }
    ProfileScope(const ProfileScope&) = delete;
    ProfileScope& operator=(const ProfileScope&) = delete;
    ProfileScope(ProfileScope&&) = delete;
    ProfileScope& operator=(ProfileScope&&) = delete;

private:
    ProfileTag* tag_;
    std::uint64_t previousPath_ = 0;
};

// The owner for a scope's duration, restored on exit: a VDB flight is the media's whoever's ray it extends.
class ProfileOwnerScope {
public:
    ProfileOwnerScope(ProfileTag* tag, std::uint32_t owner) : tag_(tag) {
        if (tag_ != nullptr) {
            previousOwner_ = tag_->word.load(std::memory_order_relaxed) & kOwnerMask;
            setOwner(tag_, owner);
        }
    }
    ~ProfileOwnerScope() {
        if (tag_ != nullptr) {
            const std::uint64_t word = tag_->word.load(std::memory_order_relaxed);
            tag_->word.store((word & ~kOwnerMask) | previousOwner_, std::memory_order_relaxed);
        }
    }
    ProfileOwnerScope(const ProfileOwnerScope&) = delete;
    ProfileOwnerScope& operator=(const ProfileOwnerScope&) = delete;
    ProfileOwnerScope(ProfileOwnerScope&&) = delete;
    ProfileOwnerScope& operator=(ProfileOwnerScope&&) = delete;

private:
    ProfileTag* tag_;
    std::uint64_t previousOwner_ = 0;
};

// f() inside a zone, for a call in an expression.
template <typename F>
decltype(auto) profiled(ProfileTag* tag, Zone zone, F&& f) {
    const ProfileScope scope(tag, zone);
    return f();
}

// One row's worker count c at each reading, weighted by the seconds w since the one before: a late wake-up widens its own interval.
struct RowCounts {
    double weighted = 0.0;  // sum of w c, the row's worker-seconds
    double squares = 0.0;   // sum of (w c)^2
    double crossed = 0.0;   // sum of w^2 c, the row's covariance with the readings' own weights in the ratio estimator's variance

    void add(std::uint32_t count, double seconds) {
        const double x = seconds * static_cast<double>(count);
        weighted += x;
        squares += x * x;
        crossed += seconds * x;
    }
    void merge(const RowCounts& other) {
        weighted += other.weighted;
        squares += other.squares;
        crossed += other.crossed;
    }
};

// One dispatch's reads: rows keyed by zone path (self at the full path, total at every prefix), owners, idle workers.
struct ProfileTally {
    std::uint32_t workers = 0;
    std::uint64_t instants = 0;
    double seconds = 0.0;         // sum of the readings' weights: the dispatch time they stand for
    double secondSquares = 0.0;   // sum of their squares
    std::vector<std::pair<std::uint32_t, RowCounts>> self;   // busy workers by full path; path 0 is Path logic
    std::vector<std::pair<std::uint32_t, RowCounts>> total;  // busy workers by every non-empty prefix of their path
    std::vector<RowCounts> owners;  // busy workers by owner id
    RowCounts idle;
};

// Reads every worker's tag at Poisson instants during a trace dispatch (Wolff 1982), each weighted by the time since the one before.
class Profiler {
public:
    // seed draws the instants only, never anything the image reads.
    Profiler(unsigned int workers, std::uint64_t seed);
    ~Profiler();
    Profiler(const Profiler&) = delete;
    Profiler& operator=(const Profiler&) = delete;
    Profiler(Profiler&&) = delete;
    Profiler& operator=(Profiler&&) = delete;

    // Any thread. Mean instants per second; 0 stops sampling from the next dispatch. Starts the sampler thread on first use.
    void setSamplesPerSecond(double samplesPerSecond);

    // Dispatching thread: whether this dispatch is sampled, its workers then tagging through tag(worker).
    [[nodiscard]] bool beginDispatch();
    [[nodiscard]] ProfileTag* tag(unsigned int worker) { return &tags_[worker]; }
    // Dispatching thread, after a sampled dispatch returns: its tally, every worker idle again.
    [[nodiscard]] std::shared_ptr<const ProfileTally> endDispatch();

private:
    void samplerLoop(const std::stop_token& stopToken);
    void read();  // one instant, under mutex_

    std::vector<ProfileTag> tags_;
    std::mutex mutex_;
    std::condition_variable_any wake_;
    double samplesPerSecond_ = 0.0;  // under mutex_
    bool sampling_ = false;          // under mutex_: a sampled dispatch is in flight
    std::shared_ptr<ProfileTally> tally_;  // under mutex_
    std::chrono::steady_clock::time_point lastRead_{};  // under mutex_: the dispatch's start, then its latest reading
    std::mt19937_64 rng_;  // sampler thread only
    std::jthread sampler_;  // last, so it stops before the state it reads goes
};

}  // namespace pathtracer::debug
