#include "pathtracer/scene/light_tree.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <numeric>
#include <utility>

#include "shading_math.h"

namespace pathtracer::scene {

namespace {

// A set of emitters' bounds while building: the box and normal cone that hold them all, and their summed energy.
struct Cluster {
    AabbBounds box;
    glm::vec3 axis;
    float normalCone;
    bool twoSided;
    double energy;
};

Cluster clusterOf(const EmitterBounds& emitter) { return {emitter.box, emitter.axis, emitter.normalCone, emitter.twoSided, emitter.energy}; }

// Conty Estevez and Kulla 2018 Algorithm 1: the smallest cone holding both, its axis on the arc between theirs.
void uniteCones(Cluster& a, const Cluster& b) {
    const bool twoSided = a.twoSided || b.twoSided;
    // A two-sided cone holds its mirror image, so the nearer of b's two axes serves.
    const glm::vec3 other = twoSided && glm::dot(a.axis, b.axis) < 0.0F ? -b.axis : b.axis;
    a.twoSided = twoSided;
    if (a.normalCone >= kPi) {
        return;
    }
    const float between = angleBetween(a.axis, other);
    if (std::min(between + b.normalCone, kPi) <= a.normalCone) {
        return;
    }
    if (std::min(between + a.normalCone, kPi) <= b.normalCone) {
        a.axis = other;
        a.normalCone = b.normalCone;
        return;
    }
    const float cone = 0.5F * (a.normalCone + between + b.normalCone);
    if (cone >= kPi) {
        a.normalCone = kPi;
        return;
    }
    const glm::vec3 across = other - (glm::dot(a.axis, other) * a.axis);
    const float length = glm::length(across);
    // Opposed axes lie on no one arc, so any perpendicular carries the turn.
    const glm::vec3 toward = length > 0.0F ? across / length : glm::transpose(toFrameAbout(a.axis))[0];
    const float turn = cone - a.normalCone;
    a.axis = glm::normalize((std::cos(turn) * a.axis) + (std::sin(turn) * toward));
    a.normalCone = cone;
}

void unite(Cluster& a, const Cluster& b) {
    a.box = {glm::min(a.box.min, b.box.min), glm::max(a.box.max, b.box.max)};
    uniteCones(a, b);
    a.energy += b.energy;
}

double surfaceArea(const AabbBounds& box) {
    const glm::dvec3 size(box.max - box.min);
    return 2.0 * ((size.x * size.y) + (size.y * size.z) + (size.z * size.x));
}

// Eq. 1 with theta_e = pi/2: the solid angle of the normals plus the cosine-weighted band beyond, pi for a flat face, 4 pi at most.
double orientationMeasure(const Cluster& cluster) {
    constexpr double kFullSphere = 4.0 * std::numbers::pi;
    const double o = cluster.normalCone;
    const double w = std::min(o + (0.5 * std::numbers::pi), std::numbers::pi);
    const double sinO = std::sin(o);
    const double cosO = std::cos(o);
    const double measure = (2.0 * std::numbers::pi * (1.0 - cosO)) +
                           (0.5 * std::numbers::pi * ((2.0 * w * sinO) - std::cos(o - (2.0 * w)) - (2.0 * o * sinO) + cosO));
    return cluster.twoSided ? std::min(2.0 * measure, kFullSphere) : measure;
}

// Eq. 2's term for one side of a split.
double splitTerm(const Cluster& cluster) { return cluster.energy * surfaceArea(cluster.box) * orientationMeasure(cluster); }

// Emitters in [begin, end) of each axis's order, which hold the same set.
struct Range {
    std::size_t begin;
    std::size_t end;
    int node;
};

struct Split {
    double cost = std::numeric_limits<double>::infinity();
    std::size_t imbalance = std::numeric_limits<std::size_t>::max();
    int axis = -1;
    std::size_t at = 0;  // the right side's first position in that axis's order
};

// Wald and Havran 2006: centroids sorted once per axis, each split swept over all three and its sides kept sorted by stable partition.
class Builder {
public:
    explicit Builder(std::span<const EmitterBounds> emitters)
        : emitters_(emitters), suffix_(emitters.size()), onLeft_(emitters.size()), scratch_(emitters.size()) {
        for (int axis = 0; axis < 3; ++axis) {
            std::vector<int>& order = orders_[static_cast<std::size_t>(axis)];
            order.resize(emitters.size());
            std::iota(order.begin(), order.end(), 0);
            // Doubled centroids, and ties by index, so the order and the tree are the same on every run.
            const auto key = [&](int i) {
                const AabbBounds& box = emitters[static_cast<std::size_t>(i)].box;
                return box.min[axis] + box.max[axis];
            };
            std::ranges::stable_sort(order, {}, key);
        }
    }

    // The cheapest split over every axis and position, the most balanced of equals: coincident emitters then halve, not peel.
    Split best(const Range& range) {
        AabbBounds box = emitterAt(0, range.begin).box;
        for (std::size_t i = range.begin + 1; i < range.end; ++i) {
            const AabbBounds& other = emitterAt(0, i).box;
            box = {glm::min(box.min, other.min), glm::max(box.max, other.max)};
        }
        const glm::vec3 size = box.max - box.min;
        const float longest = std::max({size.x, size.y, size.z});
        Split best;
        for (int axis = 0; axis < 3; ++axis) {
            // K_r = longest / this side: a box flat on this axis has no position to split at.
            if (size[axis] > 0.0F) {
                sweep(range, axis, static_cast<double>(longest) / static_cast<double>(size[axis]), best);
            }
        }
        return best;
    }

    // Moves the split's two sides together in the other axes' orders, each staying sorted.
    void partition(const Range& range, const Split& split) {
        const std::vector<int>& chosen = orders_[static_cast<std::size_t>(split.axis)];
        for (std::size_t i = range.begin; i < range.end; ++i) {
            onLeft_[static_cast<std::size_t>(chosen[i])] = i < split.at ? 1 : 0;
        }
        for (int axis = 0; axis < 3; ++axis) {
            if (axis == split.axis) {
                continue;
            }
            std::vector<int>& order = orders_[static_cast<std::size_t>(axis)];
            // The left side closes up in place, never past the entry being read; the right waits aside.
            std::size_t left = range.begin;
            std::size_t right = 0;
            for (std::size_t i = range.begin; i < range.end; ++i) {
                const int emitter = order[i];
                if (onLeft_[static_cast<std::size_t>(emitter)] != 0) {
                    order[left++] = emitter;
                } else {
                    scratch_[right++] = emitter;
                }
            }
            std::copy_n(scratch_.begin(), right, order.begin() + static_cast<std::ptrdiff_t>(left));
        }
    }

    [[nodiscard]] int emitterOf(const Range& range) const { return orders_[0][range.begin]; }

private:
    [[nodiscard]] const EmitterBounds& emitterAt(int axis, std::size_t position) const {
        return emitters_[static_cast<std::size_t>(orders_[static_cast<std::size_t>(axis)][position])];
    }

    void sweep(const Range& range, int axis, double regularisation, Split& best) {
        Cluster right = clusterOf(emitterAt(axis, range.end - 1));
        suffix_[range.end - 1] = splitTerm(right);
        for (std::size_t i = range.end - 1; i-- > range.begin + 1;) {
            unite(right, clusterOf(emitterAt(axis, i)));
            suffix_[i] = splitTerm(right);
        }
        Cluster left = clusterOf(emitterAt(axis, range.begin));
        for (std::size_t at = range.begin + 1; at < range.end; ++at) {
            const double cost = regularisation * (splitTerm(left) + suffix_[at]);
            const std::size_t leftCount = at - range.begin;
            const std::size_t rightCount = range.end - at;
            const std::size_t imbalance = std::max(leftCount, rightCount) - std::min(leftCount, rightCount);
            if (std::pair(cost, imbalance) < std::pair(best.cost, best.imbalance)) {
                best = {cost, imbalance, axis, at};
            }
            unite(left, clusterOf(emitterAt(axis, at)));
        }
    }

    std::span<const EmitterBounds> emitters_;
    std::array<std::vector<int>, 3> orders_;
    std::vector<double> suffix_;  // the right side's term for a split at each position
    std::vector<std::uint8_t> onLeft_;
    std::vector<int> scratch_;
};

void describe(LightTree::Node& node, const Cluster& cluster) {
    const glm::vec3 halfDiagonal = 0.5F * (cluster.box.max - cluster.box.min);
    node.centre = cluster.box.min + halfDiagonal;
    node.radius2 = glm::dot(halfDiagonal, halfDiagonal);
    node.radius = std::sqrt(node.radius2);
    node.axis = cluster.axis;
    node.cosNormalCone = std::cos(cluster.normalCone);
    node.sinNormalCone = std::sin(cluster.normalCone);
    node.energy = static_cast<float>(cluster.energy);
    node.twoSided = cluster.twoSided;
}

// An angle in [0, pi] by its cosine and sine.
struct Angle {
    float cos;
    float sin;
};

Angle angleOf(float cos) { return {cos, std::sqrt(std::max(0.0F, 1.0F - (cos * cos)))}; }

// max(a - b, 0).
Angle reduced(const Angle& a, const Angle& b) {
    return a.cos >= b.cos ? Angle{1.0F, 0.0F} : Angle{(a.cos * b.cos) + (a.sin * b.sin), (a.sin * b.cos) - (a.cos * b.sin)};
}

// Eq. 3, the most light the node could send the receiver, up to scale: 0 only where every emitter in it faces away or lies behind.
float importance(const LightTree::Node& node, const LightReceiver& receiver) {
    const glm::vec3 fromCentre = receiver.position - node.centre;
    const float distance2 = glm::dot(fromCentre, fromCentre);
    // Sec. 6: the centre stands for no emitter this near, so the distance is at least half the radius.
    const float falloff = node.energy / std::max(distance2, 0.25F * node.radius2);
    // Inside the bounding sphere an emitter may lie in any direction, so neither angle bounds anything.
    if (distance2 <= node.radius2) {
        return falloff;
    }
    const float inverseDistance = 1.0F / std::sqrt(distance2);
    const Angle subtended{std::sqrt(1.0F - (node.radius2 / distance2)), node.radius * inverseDistance};
    const float cosAxis = glm::dot(node.axis, fromCentre) * inverseDistance;
    const Angle fromAxis = angleOf(node.twoSided ? std::abs(cosAxis) : cosAxis);
    const float cosEmitted = reduced(reduced(fromAxis, {node.cosNormalCone, node.sinNormalCone}), subtended).cos;
    if (!(cosEmitted > 0.0F)) {
        return 0.0F;
    }
    if (receiver.normal == glm::vec3(0.0F)) {
        return falloff * cosEmitted;
    }
    const float cosNormal = -glm::dot(receiver.normal, fromCentre) * inverseDistance;
    const float cosReceived = reduced(angleOf(receiver.transmits ? std::abs(cosNormal) : cosNormal), subtended).cos;
    return cosReceived > 0.0F ? falloff * cosEmitted * cosReceived : 0.0F;
}

// The largest float below 1: a rescaled draw stays in [0, 1).
constexpr float kBelowOne = 1.0F - (0.5F * std::numeric_limits<float>::epsilon());

// Takes the first child or the second by u, rescaling u to its position within the one taken (Algorithm 2).
bool takesSecond(float first, float second, float& u) {
    const float total = first + second;
    const float scaled = u * total;
    const bool takes = scaled >= first;
    u = std::min(takes ? (scaled - first) / second : scaled / first, kBelowOne);
    return takes;
}

}  // namespace

LightTree::LightTree(std::span<const EmitterBounds> emitters) : leaves_(emitters.size()) {
    if (emitters.empty()) {
        return;
    }
    const auto at = [this](int index) -> Node& { return nodes_[static_cast<std::size_t>(index)]; };
    nodes_.reserve((2 * emitters.size()) - 1);
    nodes_.push_back({.parent = -1, .firstChild = -1, .emitter = -1});
    Builder builder(emitters);
    std::vector<Range> pending{{0, emitters.size(), 0}};
    while (!pending.empty()) {
        const Range range = pending.back();
        pending.pop_back();
        if (range.end - range.begin == 1) {
            const int emitter = builder.emitterOf(range);
            at(range.node).emitter = emitter;
            leaves_[static_cast<std::size_t>(emitter)] = range.node;
            continue;
        }
        const Split split = builder.best(range);
        builder.partition(range, split);
        const int child = static_cast<int>(nodes_.size());
        at(range.node).firstChild = child;
        nodes_.push_back({.parent = range.node, .firstChild = -1, .emitter = -1});
        nodes_.push_back({.parent = range.node, .firstChild = -1, .emitter = -1});
        pending.push_back({range.begin, split.at, child});
        pending.push_back({split.at, range.end, child + 1});
    }
    // Children follow their parent, so a reverse pass unites each pair before the node that holds it.
    std::vector<Cluster> clusters(nodes_.size());
    for (std::size_t i = nodes_.size(); i-- > 0;) {
        Node& node = nodes_[i];
        if (node.emitter >= 0) {
            clusters[i] = clusterOf(emitters[static_cast<std::size_t>(node.emitter)]);
        } else {
            clusters[i] = clusters[static_cast<std::size_t>(node.firstChild)];
            unite(clusters[i], clusters[static_cast<std::size_t>(node.firstChild) + 1]);
        }
        describe(node, clusters[i]);
    }
}

std::optional<LightTree::Pick> LightTree::pick(const LightReceiver& receiver, float u) const {
    if (nodes_.empty()) {
        return std::nullopt;
    }
    float probability = 1.0F;
    const Node* node = nodes_.data();
    while (node->emitter < 0) {
        const Node* children = &nodes_[static_cast<std::size_t>(node->firstChild)];
        const float first = importance(children[0], receiver);
        const float second = importance(children[1], receiver);
        if (!(first + second > 0.0F)) {
            return std::nullopt;
        }
        const bool takes = takesSecond(first, second, u);
        probability *= (takes ? second : first) / (first + second);
        node = &children[takes ? 1 : 0];
    }
    return Pick{node->emitter, probability};
}

float LightTree::probability(int emitter, const LightReceiver& receiver) const {
    float probability = 1.0F;
    int index = leaves_[static_cast<std::size_t>(emitter)];
    for (int parent = nodes_[static_cast<std::size_t>(index)].parent; parent >= 0; parent = nodes_[static_cast<std::size_t>(index)].parent) {
        const int firstChild = nodes_[static_cast<std::size_t>(parent)].firstChild;
        const float own = importance(nodes_[static_cast<std::size_t>(index)], receiver);
        if (!(own > 0.0F)) {
            return 0.0F;
        }
        const int sibling = index == firstChild ? firstChild + 1 : firstChild;
        probability *= own / (own + importance(nodes_[static_cast<std::size_t>(sibling)], receiver));
        index = parent;
    }
    return probability;
}

int LightTree::pickByEnergy(float u) const {
    const Node* node = nodes_.data();
    while (node->emitter < 0) {
        const Node* children = &nodes_[static_cast<std::size_t>(node->firstChild)];
        node = &children[takesSecond(children[0].energy, children[1].energy, u) ? 1 : 0];
    }
    return node->emitter;
}

float LightTree::energyProbability(int emitter) const {
    return nodes_[static_cast<std::size_t>(leaves_[static_cast<std::size_t>(emitter)])].energy / nodes_.front().energy;
}

}  // namespace pathtracer::scene
