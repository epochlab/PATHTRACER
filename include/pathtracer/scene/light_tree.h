#pragma once

#include <optional>
#include <span>
#include <vector>

#include <glm/glm.hpp>

#include "pathtracer/scene/shading_scene.h"

namespace pathtracer::scene {

// The point a light is picked for: what may light it bounds a pick, and a light hit's MIS density reads the same record.
struct LightReceiver {
    glm::vec3 position{0.0F};
    glm::vec3 normal{0.0F};  // the geometric one on the viewer's side; zero in a volume, where no direction is favoured
    bool transmits = false;  // light from behind the surface reaches the viewer too
};

// One emitter as the tree sees it: every face emits as a cosine, so a cone of its normals bounds where its light can go.
struct EmitterBounds {
    AabbBounds box;
    glm::vec3 axis;    // unit, the mean normal
    float normalCone;  // radians from axis to the farthest normal: 0 for a flat face, pi for a sphere
    bool twoSided;     // emits about -axis as well
    float energy;      // luminance times the largest area it can show, in candela: > 0
};

// Conty Estevez and Kulla 2018: a binary tree over emitters, walked from the root by how much each child may light the receiver.
class LightTree {
public:
    struct Pick {
        int emitter;
        float probability;  // > 0
    };

    // Node 0 is the root; an interior node's children are adjacent, so one index finds both.
    struct Node {
        glm::vec3 centre;  // the box's, and its bounding sphere's
        float radius;
        float radius2;
        glm::vec3 axis;
        float cosNormalCone;
        float sinNormalCone;
        float energy;
        bool twoSided;
        int parent;      // -1 at the root
        int firstChild;  // -1 at a leaf
        int emitter;     // -1 at an interior node
    };

    LightTree() = default;  // no emitters, so nothing to pick
    explicit LightTree(std::span<const EmitterBounds> emitters);

    [[nodiscard]] int size() const { return static_cast<int>(leaves_.size()); }

    // Walks down by u in [0, 1); nullopt where the tree is empty or no emitter below the node reached can light the receiver.
    [[nodiscard]] std::optional<Pick> pick(const LightReceiver& receiver, float u) const;

    // pick's probability of `emitter` at the receiver, walked from its leaf to the root: 0 where pick never returns it.
    [[nodiscard]] float probability(int emitter, const LightReceiver& receiver) const;

    // A pick by energy alone, for light that bends on its way and so arrives from no predictable direction; the tree is not empty.
    [[nodiscard]] int pickByEnergy(float u) const;
    [[nodiscard]] float energyProbability(int emitter) const;

    [[nodiscard]] std::span<const Node> nodes() const { return nodes_; }

private:
    std::vector<Node> nodes_;
    std::vector<int> leaves_;  // each emitter's node
};

}  // namespace pathtracer::scene
