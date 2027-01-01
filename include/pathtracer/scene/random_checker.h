#pragma once

#include <cmath>
#include <cstdint>
#include <memory>

#include <glm/glm.hpp>

#include "pathtracer/gfx/hdr_image.h"

namespace pathtracer::scene {

// A checker's bits over the cells its surfaces cover, one texel a cell, MIP-mapped for minified lookups.
struct CheckerCells {
    std::shared_ptr<const pathtracer::gfx::ImageTexture> texture;
    glm::dvec2 first;  // index of the cell at the texture's corner
    glm::dvec2 count;
};

// Random binary checker (Bertrand et al. 2015, PLoS Comput Biol): fair, independent bits on square cells cellSize wide in UV.
struct RandomChecker {
    float cellSize;
    std::uint32_t seed;
    float low = 0.0F;  // value of a 0 bit
    float high = 1.0F;  // value of a 1 bit
    std::shared_ptr<const CheckerCells> cells{};  // null until bindCheckerCells: every lookup is then a point's

    bool operator==(const RandomChecker&) const = default;  // MaterialInput's variant equality, which compares bound materials
};

// pcg3d (Jarzynski & Olano 2020, JCGT 9(3)): transcribed, never derived; their best-ranked 3D-to-3D hash for quality per cost.
[[nodiscard]] inline glm::uvec3 pcg3d(glm::uvec3 v) {
    v = (v * 1664525U) + 1013904223U;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v ^= v >> 16U;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return v;
}

// The bit of the cell at a whole-numbered index.
[[nodiscard]] inline bool checkerBit(const glm::dvec2& cell, std::uint32_t seed) {
    const auto wrapped = [](double coordinate) {
        // Modulo 2^32, the hash's domain: defined for any finite uv / cellSize, negative cells included.
        constexpr double kDomain = 4294967296.0;
        const double index = std::fmod(coordinate, kDomain);
        return static_cast<std::uint32_t>(index < 0.0 ? index + kDomain : index);
    };
    return (pcg3d(glm::uvec3(wrapped(cell.x), wrapped(cell.y), seed)).x >> 31U) != 0U;
}

// low or high at uv, point-sampled; cells are independent, so a UV seam is invisible exactly when it spans a whole number of cells.
[[nodiscard]] inline float randomCheckerAt(const RandomChecker& checker, glm::vec2 uv) {
    return checkerBit(glm::floor(glm::dvec2(uv) / static_cast<double>(checker.cellSize)), checker.seed) ? checker.high : checker.low;
}

// The checker's mean over the footprint; a footprint within one cell reads the point, so a magnified cell keeps its edges.
[[nodiscard]] inline float filteredCheckerAt(const RandomChecker& checker, glm::vec2 uv, const pathtracer::gfx::TextureFootprint& footprint) {
    if (!checker.cells || !(pathtracer::gfx::footprintMajorAxis(footprint, glm::vec2(1.0F / checker.cellSize)) > 1.0F)) {
        return randomCheckerAt(checker, uv);
    }
    const CheckerCells& cells = *checker.cells;
    const glm::dvec2 st = ((glm::dvec2(uv) / static_cast<double>(checker.cellSize)) - cells.first) / cells.count;
    const glm::vec2 scale(1.0 / (static_cast<double>(checker.cellSize) * cells.count));
    const float ones = pathtracer::gfx::sampleCells(*cells.texture, glm::vec2(st), {footprint.dx * scale, footprint.dy * scale});
    return checker.low + (ones * (checker.high - checker.low));
}

}  // namespace pathtracer::scene
