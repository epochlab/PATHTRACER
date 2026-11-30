#include "pathtracer/debug/profiler.h"

#include <algorithm>
#include <chrono>

namespace pathtracer::debug {

namespace {

// One instant's worker count per key, few keys per instant: a linear scan beats any map.
using InstantCounts = std::vector<std::pair<std::uint32_t, std::uint32_t>>;

void bump(InstantCounts& counts, std::uint32_t key) {
    const auto it = std::find_if(counts.begin(), counts.end(), [key](const auto& entry) { return entry.first == key; });
    if (it != counts.end()) {
        ++it->second;
    } else {
        counts.emplace_back(key, 1U);
    }
}

void mergeInto(std::vector<std::pair<std::uint32_t, RowCounts>>& rows, const InstantCounts& counts, double seconds) {
    for (const auto& [key, count] : counts) {
        const auto it = std::find_if(rows.begin(), rows.end(), [key](const auto& row) { return row.first == key; });
        (it != rows.end() ? it->second : rows.emplace_back(key, RowCounts{}).second).add(count, seconds);
    }
}

}  // namespace

Profiler::Profiler(unsigned int workers, std::uint64_t seed) : tags_(workers), rng_(seed) {}

Profiler::~Profiler() = default;

void Profiler::setSamplesPerSecond(double samplesPerSecond) {
    const std::lock_guard<std::mutex> lock(mutex_);
    samplesPerSecond_ = samplesPerSecond;
    if (samplesPerSecond > 0.0 && !sampler_.joinable()) {
        sampler_ = std::jthread([this](const std::stop_token& stopToken) { samplerLoop(stopToken); });
    }
}

bool Profiler::beginDispatch() {
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        if (!(samplesPerSecond_ > 0.0)) {
            return false;
        }
        tally_ = std::make_shared<ProfileTally>();
        tally_->workers = static_cast<std::uint32_t>(tags_.size());
        lastRead_ = std::chrono::steady_clock::now();
        sampling_ = true;
    }
    wake_.notify_all();
    return true;
}

std::shared_ptr<const ProfileTally> Profiler::endDispatch() {
    std::shared_ptr<const ProfileTally> tally;
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        sampling_ = false;
        tally = std::move(tally_);
    }
    wake_.notify_all();
    return tally;
}

void Profiler::samplerLoop(const std::stop_token& stopToken) {
    std::unique_lock<std::mutex> lock(mutex_);
    while (!stopToken.stop_requested()) {
        if (!wake_.wait(lock, stopToken, [this] { return sampling_; })) {
            return;
        }
        // Stopped mid-dispatch: no gap exists at rate 0, so the rest of this dispatch goes unread.
        if (!(samplesPerSecond_ > 0.0)) {
            wake_.wait(lock, stopToken, [this] { return !sampling_; });
            continue;
        }
        // Exponential gaps, so the instants never fall into step with the work; a late wake-up is weighed by its gap, not lost.
        std::exponential_distribution<double> gap(samplesPerSecond_);
        const auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(gap(rng_)));
        // Woken early only when the dispatch ends: its instants stop there, the unread gap belonging to no dispatch.
        if (!wake_.wait_until(lock, stopToken, deadline, [this] { return !sampling_; }) && sampling_) {
            read();
        }
    }
}

void Profiler::read() {
    ProfileTally& tally = *tally_;
    const auto now = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(now - lastRead_).count();
    lastRead_ = now;
    ++tally.instants;
    tally.seconds += seconds;
    tally.secondSquares += seconds * seconds;
    InstantCounts self;
    InstantCounts total;
    InstantCounts owners;
    std::uint32_t idle = 0;
    for (const ProfileTag& tag : tags_) {
        const std::uint64_t word = tag.word.load(std::memory_order_relaxed);
        if ((word & kBusyBit) == 0) {
            ++idle;
            continue;
        }
        const auto path = static_cast<std::uint32_t>(word & kPathMask);
        bump(self, path);
        bump(owners, static_cast<std::uint32_t>((word & kOwnerMask) >> kOwnerShift));
        for (std::uint32_t prefix = path; prefix != 0; prefix = parentPath(prefix)) {
            bump(total, prefix);
        }
    }
    tally.idle.add(idle, seconds);
    mergeInto(tally.self, self, seconds);
    mergeInto(tally.total, total, seconds);
    for (const auto& [owner, count] : owners) {
        if (owner >= tally.owners.size()) {
            tally.owners.resize(owner + 1);
        }
        tally.owners[owner].add(count, seconds);
    }
}

}  // namespace pathtracer::debug
