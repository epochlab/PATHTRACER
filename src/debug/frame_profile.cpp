#include "pathtracer/debug/frame_profile.h"

#include <algorithm>
#include <cmath>

namespace pathtracer::debug {

namespace {

const RowCounts* find(const std::vector<std::pair<std::uint32_t, RowCounts>>& rows, std::uint32_t path) {
    const auto it = std::find_if(rows.begin(), rows.end(), [path](const auto& row) { return row.first == path; });
    return it != rows.end() ? &it->second : nullptr;
}

void mergeRows(std::vector<std::pair<std::uint32_t, RowCounts>>& into, const std::vector<std::pair<std::uint32_t, RowCounts>>& rows) {
    for (const auto& [path, counts] : rows) {
        const auto it = std::find_if(into.begin(), into.end(), [path](const auto& row) { return row.first == path; });
        (it != into.end() ? it->second : into.emplace_back(path, RowCounts{}).second).merge(counts);
    }
}

void sortByTotal(std::vector<ProfileRow>& rows) {
    std::stable_sort(rows.begin(), rows.end(), [](const ProfileRow& a, const ProfileRow& b) { return a.totalMs > b.totalMs; });
}

ProfileRow timedRow(const char* name, double ms) {
    return ProfileRow{name, ms, ms, -1.0, {}};
}

}  // namespace

void FrameProfile::reset() {
    *this = FrameProfile{};
}

void FrameProfile::add(const PassRecord& pass) {
    if (pass.cancelled || pass.tally == nullptr) {
        return;
    }
    if (passes_ == 0 || pass.generation != generation_) {
        reset();
        generation_ = pass.generation;
        firstPass_ = pass.passIndex;
        started_ = pass.finished - std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                       std::chrono::duration<double, std::milli>(pass.passMs));
        workers_ = pass.tally->workers;
    }
    ++passes_;
    lastPass_ = pass.passIndex;
    width_ = pass.width;
    height_ = pass.height;
    finished_ = pass.finished;
    traceMs_ += pass.traceMs;
    dispatchMs_ += pass.dispatchMs;
    trainMs_ += pass.trainMs;
    accumulateMs_ += pass.accumulateMs;
    retireMs_ += pass.retireMs;
    overRangeMs_ += pass.overRangeMs;
    publishMs_ += pass.publishMs;
    coreUseMs_ += pass.coreUse * pass.dispatchMs;
    rays_.add(pass.rays);
    activeTexels_ = pass.activeTexels;
    const ProfileTally& tally = *pass.tally;
    instants_ += tally.instants;
    seconds_ += tally.seconds;
    secondSquares_ += tally.secondSquares;
    mergeRows(self_, tally.self);
    mergeRows(total_, tally.total);
    if (owners_.size() < tally.owners.size()) {
        owners_.resize(tally.owners.size());
    }
    for (std::size_t owner = 0; owner < tally.owners.size(); ++owner) {
        owners_[owner].merge(tally.owners[owner]);
    }
    idle_.merge(tally.idle);
}

double FrameProfile::wallMs() const {
    return passes_ > 0 ? std::chrono::duration<double, std::milli>(finished_ - started_).count() : 0.0;
}

FrameFinish FrameProfile::finish(int samplesPerPixel) const {
    if (passes_ > 0 && activeTexels_ == 0) {
        return FrameFinish::ErrorTarget;
    }
    return samplesPerPixel > 0 && lastPass_ >= samplesPerPixel ? FrameFinish::SampleCap : FrameFinish::Running;
}

// A ratio estimator: the row's worker-seconds over the workers' read seconds is its share of the pooled dispatches' time.
double FrameProfile::sampledMs(const RowCounts& counts) const {
    if (!(seconds_ > 0.0)) {
        return 0.0;
    }
    return counts.weighted / (static_cast<double>(workers_) * seconds_) * dispatchMs_;
}

// The ratio estimator's standard error (Cochran 1977, 6.3), over readings rather than workers, which one reading sees together.
double FrameProfile::sampledErrorMs(const RowCounts& counts) const {
    if (instants_ < 2) {
        return dispatchMs_;  // one reading or none bounds nothing
    }
    const auto n = static_cast<double>(instants_);
    const double read = static_cast<double>(workers_) * seconds_;  // sum of y = W w
    const double share = counts.weighted / read;
    const double residual = counts.squares - (2.0 * share * static_cast<double>(workers_) * counts.crossed) +
                            (share * share * static_cast<double>(workers_ * workers_) * secondSquares_);
    const double variance = std::max(0.0, residual / (n - 1.0)) * n / (read * read);
    return std::sqrt(variance) * dispatchMs_;
}

// A path's children extend it by one zone, so the recursion is at most kProfileDepth deep.

// NOLINTNEXTLINE(misc-no-recursion)
ProfileRow FrameProfile::zoneRow(std::uint32_t path) const {
    const RowCounts* total = find(total_, path);
    const RowCounts* self = find(self_, path);
    ProfileRow row{kZoneNames[static_cast<std::size_t>(innermostZone(path))], self != nullptr ? sampledMs(*self) : 0.0,
                   total != nullptr ? sampledMs(*total) : 0.0, total != nullptr ? sampledErrorMs(*total) : 0.0, {}};
    for (const auto& [child, counts] : total_) {
        if (parentPath(child) == path) {
            row.children.push_back(zoneRow(child));
        }
    }
    sortByTotal(row.children);
    return row;
}

ProfileRow FrameProfile::tree() const {
    ProfileRow dispatch = timedRow("Dispatch", dispatchMs_);
    if (seconds_ > 0.0) {
        dispatch.selfMs = 0.0;
        for (const auto& [path, counts] : total_) {
            if (parentPath(path) == 0) {
                dispatch.children.push_back(zoneRow(path));
            }
        }
        if (const RowCounts* logic = find(self_, 0)) {
            dispatch.children.push_back({kZoneNames[0], sampledMs(*logic), sampledMs(*logic), sampledErrorMs(*logic), {}});
        }
        dispatch.children.push_back({"Idle", sampledMs(idle_), sampledMs(idle_), sampledErrorMs(idle_), {}});
        sortByTotal(dispatch.children);
    }
    ProfileRow trace{"Trace", 0.0, traceMs_, -1.0, {}};
    // push_back, not a braced list: an initializer_list's elements are const, so it would deep-copy the moved subtrees.
    trace.children.reserve(3);
    trace.children.push_back(std::move(dispatch));
    trace.children.push_back(timedRow("Guide training", trainMs_));
    trace.children.push_back(timedRow("Trace setup", std::max(0.0, traceMs_ - dispatchMs_ - trainMs_)));
    const double phases = traceMs_ + accumulateMs_ + retireMs_ + overRangeMs_ + publishMs_;
    ProfileRow frame{"Frame", 0.0, wallMs(), -1.0, {}};
    frame.children.reserve(6);
    frame.children.push_back(std::move(trace));
    frame.children.push_back(timedRow("Accumulate", accumulateMs_));
    frame.children.push_back(timedRow("Adaptive retire", retireMs_));
    frame.children.push_back(timedRow("Over-range", overRangeMs_));
    frame.children.push_back(timedRow("Publish", publishMs_));
    frame.children.push_back(timedRow("Unaccounted", std::max(0.0, wallMs() - phases)));
    return frame;
}

std::vector<OwnerTime> FrameProfile::owners() const {
    std::vector<OwnerTime> times;
    for (std::size_t owner = 0; owner < owners_.size(); ++owner) {
        if (owners_[owner].weighted > 0.0) {
            times.push_back({static_cast<std::uint32_t>(owner), sampledMs(owners_[owner]), sampledErrorMs(owners_[owner])});
        }
    }
    std::stable_sort(times.begin(), times.end(), [](const OwnerTime& a, const OwnerTime& b) { return a.ms > b.ms; });
    return times;
}

}  // namespace pathtracer::debug
