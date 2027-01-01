// The light tree alone (Conty Estevez and Kulla 2018): its odds, its bounds and what it may refuse to draw, over random flat emitters.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <iterator>
#include <limits>
#include <numbers>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <vector>

#include <glm/glm.hpp>

#include "check.h"
#include "fixtures.h"
#include "pathtracer/scene/light_tree.h"
#include "stats.h"

namespace {

using pathtracer::scene::AabbBounds;
using pathtracer::scene::EmitterBounds;
using pathtracer::scene::LightReceiver;
using pathtracer::scene::LightTree;

constexpr double kEpsilon = std::numeric_limits<float>::epsilon();
// An angle the tree recovers as sqrt(1 - c^2) from a cosine a few ulp out is out by the root of that, however small the angle.
const double kAngleRounding = std::sqrt(8.0 * kEpsilon);

// A triangle emitter and the bounds the tree is given for it.
struct Face {
    std::array<glm::vec3, 3> v;
    EmitterBounds bounds;
};

glm::vec3 randomUnit(std::mt19937& rng) {
    std::normal_distribution<float> normal;
    return glm::normalize(glm::vec3(normal(rng), normal(rng), normal(rng)));
}

// Small faces in a 20 m cube, each any way up, a third two-sided, their energies over four decades.
std::vector<Face> randomFaces(int count, std::mt19937& rng) {
    std::uniform_real_distribution<float> place(-10.0F, 10.0F);
    std::uniform_real_distribution<float> decade(-2.0F, 2.0F);
    std::vector<Face> faces;
    for (int i = 0; i < count; ++i) {
        const glm::vec3 centre(place(rng), place(rng), place(rng));
        Face face{{centre + (0.3F * randomUnit(rng)), centre + (0.3F * randomUnit(rng)), centre + (0.3F * randomUnit(rng))}, {}};
        const auto& [a, b, c] = face.v;
        face.bounds = {{glm::min(a, glm::min(b, c)), glm::max(a, glm::max(b, c))}, glm::normalize(glm::cross(b - a, c - a)), 0.0F, i % 3 == 0,
                       std::pow(10.0F, decade(rng))};
        faces.push_back(face);
    }
    return faces;
}

std::vector<EmitterBounds> boundsOf(const std::vector<Face>& faces) {
    std::vector<EmitterBounds> bounds;
    std::ranges::transform(faces, std::back_inserter(bounds), &Face::bounds);
    return bounds;
}

// Receivers among the emitters and beyond them, in turn on an opaque surface, a transmitting one and in a volume.
std::vector<LightReceiver> randomReceivers(int count, std::mt19937& rng) {
    std::uniform_real_distribution<float> place(-15.0F, 15.0F);
    std::vector<LightReceiver> receivers;
    for (int i = 0; i < count; ++i) {
        receivers.push_back({glm::vec3(place(rng), place(rng), place(rng)), i % 3 == 2 ? glm::vec3(0.0F) : randomUnit(rng), i % 3 == 1});
    }
    return receivers;
}

// Every emitter's probability at a receiver, and the chance that the walk ends where nothing below can light it, sum to 1.
PT_CHECK(probabilities_match_the_picks, Fast, Statistical) {
    constexpr int kFaces = 24;
    constexpr int kReceivers = 12;
    constexpr int kPicks = 20000;
    std::mt19937 rng(static_cast<std::mt19937::result_type>(ctx.seed()));
    const LightTree tree(boundsOf(randomFaces(kFaces, rng)));
    std::uniform_real_distribution<float> unit(0.0F, 1.0F);
    ctx.plan(1 + (kReceivers * kFaces) + kFaces);
    int densityMismatches = 0;
    for (const LightReceiver& receiver : randomReceivers(kReceivers, rng)) {
        std::array<long long, kFaces> counts{};
        for (int i = 0; i < kPicks; ++i) {
            if (const std::optional<LightTree::Pick> pick = tree.pick(receiver, unit(rng))) {
                ++counts[static_cast<std::size_t>(pick->emitter)];
                // Each level rounds a sum, a quotient and a product on either walk.
                const double slack = 6.0 * kFaces * kEpsilon * static_cast<double>(pick->probability);
                const auto walkedBack = static_cast<double>(tree.probability(pick->emitter, receiver));
                densityMismatches += std::abs(static_cast<double>(pick->probability) - walkedBack) <= slack ? 0 : 1;
            }
        }
        for (int e = 0; e < kFaces; ++e) {
            const auto odds = static_cast<double>(tree.probability(e, receiver));
            const long long count = counts[static_cast<std::size_t>(e)];
            const tools::stats::Band band = tools::stats::clopperPearsonBand(count, kPicks, ctx.alpha());
            PT_EXPECT(ctx, odds > 0.0 ? band.contains(odds) : count == 0,
                      "emitter " + std::to_string(e) + " picked " + std::to_string(count) + " times at odds " + std::to_string(odds));
        }
    }
    PT_EXPECT(ctx, densityMismatches == 0, std::to_string(densityMismatches) + " picks whose probability is not their leaf's");
    std::array<long long, kFaces> counts{};
    for (int i = 0; i < kPicks; ++i) {
        ++counts[static_cast<std::size_t>(tree.pickByEnergy(unit(rng)))];
    }
    for (int e = 0; e < kFaces; ++e) {
        const long long count = counts[static_cast<std::size_t>(e)];
        PT_EXPECT(ctx, tools::stats::clopperPearsonBand(count, kPicks, ctx.alpha()).contains(static_cast<double>(tree.energyProbability(e))),
                  "emitter " + std::to_string(e) + " picked by energy " + std::to_string(count) + " times");
    }
}

// The odds sum to 1 wherever no walk can end early, and never above it.
PT_CHECK(probabilities_sum_to_one, Fast, Exact) {
    constexpr int kFaces = 300;
    std::mt19937 rng(7U);
    const LightTree tree(boundsOf(randomFaces(kFaces, rng)));
    // Every one of up to kFaces terms is a product over its depth, which is under kFaces.
    const double slack = 6.0 * kFaces * kEpsilon;
    int over = 0;
    int complete = 0;
    int incomplete = 0;
    for (const LightReceiver& receiver : randomReceivers(600, rng)) {
        double sum = 0.0;
        for (int e = 0; e < kFaces; ++e) {
            sum += static_cast<double>(tree.probability(e, receiver));
        }
        over += sum <= 1.0 + slack ? 0 : 1;
        bool ends = false;
        for (int i = 0; i < 64; ++i) {
            ends = ends || !tree.pick(receiver, (static_cast<float>(i) + 0.5F) / 64.0F);
        }
        complete += sum >= 1.0 - slack ? 1 : 0;
        // A walk seen to end early must be missing from the sum.
        incomplete += ends && sum >= 1.0 - slack ? 1 : 0;
    }
    std::cout << "light_tree_validate: odds sum to 1 at " << complete << " of 600 receivers\n";
    ctx.plan(3);
    PT_EXPECT(ctx, over == 0, std::to_string(over) + " receivers whose odds sum above 1");
    PT_EXPECT(ctx, incomplete == 0, std::to_string(incomplete) + " receivers whose walk ended although their odds sum to 1");
    PT_EXPECT(ctx, complete > 0, "no receiver's odds sum to 1");
}

// A node stands for its emitters: its sphere holds their corners, its cone their normals and its energy their sum.
PT_CHECK(nodes_hold_their_emitters, Fast, Exact) {
    std::mt19937 rng(11U);
    const std::vector<Face> faces = randomFaces(500, rng);
    const LightTree tree(boundsOf(faces));
    const std::span<const LightTree::Node> nodes = tree.nodes();
    int outside = 0;
    int offCone = 0;
    std::vector<double> energy(nodes.size(), 0.0);
    std::vector<int> leaves(faces.size(), 0);
    for (const LightTree::Node& leaf : nodes) {
        if (leaf.emitter < 0) {
            continue;
        }
        const auto index = static_cast<std::size_t>(leaf.emitter);
        ++leaves[index];
        const Face& face = faces[index];
        for (int i = static_cast<int>(&leaf - nodes.data()); i >= 0; i = nodes[static_cast<std::size_t>(i)].parent) {
            const LightTree::Node& node = nodes[static_cast<std::size_t>(i)];
            energy[static_cast<std::size_t>(i)] += static_cast<double>(face.bounds.energy);
            for (const glm::vec3& corner : face.v) {
                // Coordinates reach 11 m, and a centre, an offset and its square each round.
                const double distance = glm::length(glm::dvec3(corner) - glm::dvec3(node.centre));
                outside += distance <= std::sqrt(static_cast<double>(node.radius2)) + (88.0 * kEpsilon) ? 0 : 1;
            }
            const double cosAxis = glm::dot(glm::dvec3(face.bounds.axis), glm::dvec3(node.axis));
            const double angle = std::acos(std::clamp(node.twoSided ? std::abs(cosAxis) : cosAxis, -1.0, 1.0));
            const double cone = std::acos(std::clamp(static_cast<double>(node.cosNormalCone), -1.0, 1.0));
            offCone += angle <= cone + kAngleRounding && (node.twoSided || !face.bounds.twoSided) ? 0 : 1;
        }
    }
    int wrongEnergy = 0;
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        wrongEnergy += std::abs(energy[i] - static_cast<double>(nodes[i].energy)) <= kEpsilon * energy[i] ? 0 : 1;
    }
    ctx.plan(4);
    PT_EXPECT(ctx, std::ranges::all_of(leaves, [](int n) { return n == 1; }), "an emitter is not exactly one leaf");
    PT_EXPECT(ctx, outside == 0, std::to_string(outside) + " corners outside a node above them");
    PT_EXPECT(ctx, offCone == 0, std::to_string(offCone) + " normals outside a cone above them");
    PT_EXPECT(ctx, wrongEnergy == 0, std::to_string(wrongEnergy) + " nodes whose energy is not their emitters' sum");
}

// Odds of 0 are a claim that the emitter cannot light the receiver: no corner both above its horizon and seen from a side that emits.
PT_CHECK(no_light_is_refused_that_could_arrive, Fast, Exact) {
    std::mt19937 rng(13U);
    const std::vector<Face> faces = randomFaces(200, rng);
    const LightTree tree(boundsOf(faces));
    int refused = 0;
    int lost = 0;
    for (const LightReceiver& receiver : randomReceivers(600, rng)) {
        for (std::size_t e = 0; e < faces.size(); ++e) {
            if (tree.probability(static_cast<int>(e), receiver) > 0.0F) {
                continue;
            }
            ++refused;
            const bool lights = std::ranges::any_of(faces[e].v, [&](const glm::vec3& corner) {
                const glm::dvec3 toLight = glm::normalize(glm::dvec3(corner) - glm::dvec3(receiver.position));
                const double emitted = -glm::dot(glm::dvec3(faces[e].bounds.axis), toLight);
                const double received = glm::dot(glm::dvec3(receiver.normal), toLight);
                const bool faced = (faces[e].bounds.twoSided ? std::abs(emitted) : emitted) > kAngleRounding;
                const bool above = receiver.normal == glm::vec3(0.0F) || (receiver.transmits ? std::abs(received) : received) > kAngleRounding;
                return faced && above;
            });
            lost += lights ? 1 : 0;
        }
    }
    ctx.plan(2);
    PT_EXPECT(ctx, refused > 0, "no emitter was ever refused, so nothing was tested");
    PT_EXPECT(ctx, lost == 0, std::to_string(lost) + " of " + std::to_string(refused) + " refused emitters could light their receiver");
}

// No length is special: a scene scaled by a power of two, exact in floats, keeps every probability bit for bit.
PT_CHECK(odds_do_not_depend_on_scale, Fast, Exact) {
    constexpr int kFaces = 100;
    std::mt19937 rng(17U);
    const std::vector<EmitterBounds> bounds = boundsOf(randomFaces(kFaces, rng));
    const std::vector<LightReceiver> receivers = randomReceivers(200, rng);
    const LightTree tree(bounds);
    const std::array<float, 2> scales = {1.0F / 1024.0F, 1024.0F};
    ctx.plan(static_cast<int>(scales.size()));
    for (const float scale : scales) {
        std::vector<EmitterBounds> scaled = bounds;
        for (EmitterBounds& emitter : scaled) {
            emitter.box = {scale * emitter.box.min, scale * emitter.box.max};
            emitter.energy *= scale * scale;
        }
        const LightTree other(scaled);
        int differing = 0;
        for (LightReceiver receiver : receivers) {
            std::array<float, kFaces> odds{};
            for (int e = 0; e < kFaces; ++e) {
                odds[static_cast<std::size_t>(e)] = tree.probability(e, receiver);
            }
            receiver.position *= scale;
            for (int e = 0; e < kFaces; ++e) {
                differing += other.probability(e, receiver) == odds[static_cast<std::size_t>(e)] ? 0 : 1;
            }
        }
        PT_EXPECT(ctx, differing == 0, std::to_string(differing) + " odds changed at scale " + std::to_string(scale));
    }
}

int depthOf(const LightTree& tree) {
    int deepest = 0;
    for (const LightTree::Node& leaf : tree.nodes()) {
        int depth = 0;
        for (int i = leaf.parent; i >= 0; i = tree.nodes()[static_cast<std::size_t>(i)].parent) {
            ++depth;
        }
        deepest = std::max(deepest, depth);
    }
    return deepest;
}

// No emitters draw nothing, one is certain, and coincident ones share the odds evenly in a tree as shallow as halving makes it.
PT_CHECK(degenerate_sets, Fast, Exact) {
    const LightReceiver receiver{glm::vec3(0.0F), glm::vec3(0.0F, 0.0F, 1.0F), false};
    const EmitterBounds above{{glm::vec3(-0.5F, -0.5F, 2.0F), glm::vec3(0.5F, 0.5F, 2.0F)}, glm::vec3(0.0F, 0.0F, -1.0F), 0.0F, false, 3.0F};
    ctx.plan(6);
    PT_EXPECT(ctx, LightTree().size() == 0 && !LightTree(std::vector<EmitterBounds>{}).pick(receiver, 0.5F), "an empty tree drew an emitter");
    const LightTree one(std::vector{above});
    const std::optional<LightTree::Pick> only = one.pick(receiver, 0.5F);
    PT_EXPECT(ctx, only && only->emitter == 0 && only->probability == 1.0F && one.energyProbability(0) == 1.0F, "one emitter is not certain");
    constexpr int kCopies = 1024;
    const LightTree copies(std::vector<EmitterBounds>(kCopies, above));
    bool even = true;
    for (int e = 0; e < kCopies; ++e) {
        even = even && copies.probability(e, receiver) == 1.0F / kCopies;
    }
    PT_EXPECT(ctx, even, "coincident equal emitters do not share the odds evenly");
    PT_EXPECT(ctx, depthOf(copies) == 10, "1024 coincident emitters make a tree " + std::to_string(depthOf(copies)) + " deep");
    EmitterBounds away = above;
    away.axis = -above.axis;
    PT_EXPECT(ctx, !LightTree(std::vector{away, away}).pick(receiver, 0.5F), "two emitters facing away were drawn from");
    // The draw at either end of [0, 1) lands on an emitter.
    const float last = std::nextafter(1.0F, 0.0F);
    PT_EXPECT(ctx, copies.pick(receiver, 0.0F) && copies.pick(receiver, last), "a draw at an end of the unit interval found no emitter");
}

// The point of the tree: a light a hundred times as bright, near or facing the receiver is the one drawn.
PT_CHECK(brighter_nearer_and_facing_lights_lead, Fast, Exact) {
    const LightReceiver receiver{glm::vec3(0.0F), glm::vec3(0.0F, 0.0F, 1.0F), false};
    const auto lamp = [](const glm::vec3& centre, const glm::vec3& axis, float energy) {
        return EmitterBounds{{centre - glm::vec3(0.01F), centre + glm::vec3(0.01F)}, axis, 0.0F, false, energy};
    };
    const glm::vec3 down(0.0F, 0.0F, -1.0F);
    const glm::vec3 left(-1.0F, 0.0F, 4.0F);
    const glm::vec3 right(1.0F, 0.0F, 4.0F);
    struct Row {
        const char* name;
        EmitterBounds favoured;
        EmitterBounds other;
        float ratio;  // of their far-field irradiance, which these small lamps reach
    };
    const std::array<Row, 3> rows = {{{"bright", lamp(left, down, 100.0F), lamp(right, down, 1.0F), 100.0F},
                                      {"near", lamp(0.25F * left, down, 1.0F), lamp(right, down, 1.0F), 16.0F},
                                      {"facing", lamp(left, down, 1.0F), lamp(right, glm::vec3(-1.0F, 0.0F, 0.0F), 1.0F), 4.0F}}};
    ctx.plan(static_cast<int>(rows.size()));
    for (const Row& row : rows) {
        const LightTree tree(std::vector{row.favoured, row.other});
        const float ratio = tree.probability(0, receiver) / tree.probability(1, receiver);
        // The bound widens each angle by a lamp's radius over its distance, under 0.02, which moves each cosine by less.
        PT_EXPECT(ctx, std::abs((ratio / row.ratio) - 1.0F) < 0.04F,
                  std::string(row.name) + ": drawn " + std::to_string(ratio) + " times as often, for " + std::to_string(row.ratio) + " times the light");
    }
}

}  // namespace

PT_CHECK_MAIN("light_tree")
