#pragma once

#include <cmath>

#include <glm/glm.hpp>

namespace pathtracer::scene {

// Golden-ratio fractional hues, well spread, in Real: double keeps the fraction of indices past float's 2^23 / 0.618.
template <typename Real>
[[nodiscard]] glm::vec3 goldenRatioHues(Real index) {
    return glm::vec3(std::fmod(index * Real(0.6180339887), Real(1)), std::fmod((index * Real(0.3247179572)) + Real(0.5), Real(1)),
                     std::fmod((index * Real(0.1231234)) + Real(0.25), Real(1)));
}

// Deterministic per-index false colour for ObjectID, in float. Keyed by instanceIndex.
[[nodiscard]] inline glm::vec3 falseColorForId(int id) {
    return goldenRatioHues(static_cast<float>(id));
}

}  // namespace pathtracer::scene
