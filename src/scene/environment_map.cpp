#include "pathtracer/scene/environment_map.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <utility>

#include <glm/gtc/constants.hpp>

#include "pathtracer/scene/lat_long.h"
#include "pathtracer/scene/sampler.h"

namespace pathtracer::scene {

namespace {

// Scene luminance, floored at 0: a negative texel makes the CDF non-monotonic, which invertCdf's search needs.
float luminanceOf(const pathtracer::gfx::HdrImage& image, int x, int y) {
    const Rgb texel(image.rgb((static_cast<std::size_t>(y) * static_cast<std::size_t>(image.width)) + static_cast<std::size_t>(x)));
    return std::max(0.0F, luminance(texel));
}

// The integer texel a direction falls in, plus that row's sin(theta) for the Jacobian, as pdf()'s piecewise-constant cell.
struct EquirectTexel {
    int x;
    int y;
    float sinTheta;
};

// The map's frame is (right, up, forward) = (-X, +Y, +Z): facing +Z with +Y up, -X is on the right, so u never mirrors.
glm::vec3 mapLocalOf(const glm::vec3& direction, const glm::mat3& rotation) {
    // Row-vector product: rotation's transpose, its exact inverse, taking the world direction into the map's frame.
    const glm::vec3 rotated = direction * rotation;
    return {-rotated.x, rotated.y, rotated.z};
}

// mapLocalOf's inverse: map-frame components back to a world direction.
glm::vec3 worldOfMapLocal(const glm::vec3& local, const glm::mat3& rotation) {
    return rotation * glm::vec3(-local.x, local.y, local.z);
}

EquirectTexel equirectTexelOf(int width, int height, const glm::vec3& direction, const glm::mat3& rotation) {
    const glm::vec2 uv = latLongUv(mapLocalOf(direction, rotation));
    return {std::clamp(static_cast<int>(uv.x * static_cast<float>(width)), 0, width - 1),
            std::clamp(static_cast<int>(uv.y * static_cast<float>(height)), 0, height - 1),
            std::max(std::sin(uv.y * glm::pi<float>()), 1e-6F)};
}

pathtracer::gfx::HdrImage skyTexels(const pathtracer::gfx::ImageTexture& texture) {
    std::optional<pathtracer::gfx::HdrImage> texels = pathtracer::gfx::readTexels(texture);
    if (!texels) {
        throw std::runtime_error("EnvironmentMap: the sky's texels could not be read back");
    }
    return std::move(*texels);
}

}  // namespace

EnvironmentMap::EnvironmentMap(std::shared_ptr<const pathtracer::gfx::ImageTexture> texture, std::optional<float> illuminanceLux)
    : texture_(std::move(texture)) {
    const pathtracer::gfx::HdrImage image = skyTexels(*texture_);
    width_ = image.width;
    height_ = image.height;
    const int width = width_;
    const int height = height_;
    marginalCdf_.assign(static_cast<std::size_t>(height) + 1, 0.0F);
    conditionalCdf_.assign(static_cast<std::size_t>(height) * (static_cast<std::size_t>(width) + 1),
                            0.0F);

    float total = 0.0F;
    double upward = 0.0;
    for (int y = 0; y < height; ++y) {
        // Row-centre theta, sin(theta)-weighted so density corrects for the equirect projection's polar over-representation.
        const float theta = glm::pi<float>() * (static_cast<float>(y) + 0.5F) / static_cast<float>(height);
        const float sinTheta = std::max(std::sin(theta), 1e-6F);

        float* row = &conditionalCdf_[static_cast<std::size_t>(y) * (static_cast<std::size_t>(width) + 1)];
        float rowSum = 0.0F;
        double rowLuminance = 0.0;
        for (int x = 0; x < width; ++x) {
            const float luminance = luminanceOf(image, x, y);
            rowSum += luminance * sinTheta;
            rowLuminance += luminance;
            row[x + 1] = rowSum;
        }
        // Each texel's integral of cos(theta) dOmega over the upper hemisphere: (2pi/W) (sin^2 theta1 - sin^2 theta0) / 2, clipped at pi/2.
        const double theta0 = std::min(std::numbers::pi * y / height, std::numbers::pi / 2.0);
        const double theta1 = std::min(std::numbers::pi * (y + 1) / height, std::numbers::pi / 2.0);
        const double sin0 = std::sin(theta0);
        const double sin1 = std::sin(theta1);
        upward += rowLuminance * (std::numbers::pi / width) * ((sin1 * sin1) - (sin0 * sin0));
        if (rowSum > 0.0F) {
            for (int x = 0; x <= width; ++x) {
                row[x] /= rowSum;
            }
        } else {
            // Degenerate (fully black) row -- uniform fallback so later division/inversion stays well-defined.
            for (int x = 0; x <= width; ++x) {
                row[x] = static_cast<float>(x) / static_cast<float>(width);
            }
        }

        total += rowSum;
        marginalCdf_[static_cast<std::size_t>(y) + 1] = total;
    }

    if (total > 0.0F) {
        for (float& v : marginalCdf_) {
            v /= total;
        }
    } else {
        // Degenerate (fully black) map -- uniform fallback, same reasoning as the per-row case above.
        for (int y = 0; y <= height; ++y) {
            marginalCdf_[static_cast<std::size_t>(y)] = static_cast<float>(y) / static_cast<float>(height);
        }
    }
    upwardIlluminance_ = static_cast<float>(upward);
    radianceScale_ = illuminanceLux ? *illuminanceLux / upwardIlluminance_ : 1.0F;
    // total sums luminance sin(theta) over texels of 2 pi^2 / (W H) each in theta and phi.
    const float texelArea = 2.0F * glm::pi<float>() * glm::pi<float>() / (static_cast<float>(width) * static_cast<float>(height));
    sphereIlluminance_ = total * texelArea * radianceScale_;
}

Rgb EnvironmentMap::sampleDirection(const glm::vec3& direction, const glm::mat3& rotation) const {
    return Rgb(pathtracer::gfx::sampleTexture(*texture_, latLongUv(mapLocalOf(direction, rotation)))) * radianceScale_;
}

Rgb EnvironmentMap::sampleDirection(const glm::vec3& direction, const glm::mat2x3& dirFootprint, const glm::mat3& rotation) const {
    const glm::vec3 local = mapLocalOf(direction, rotation);
    // mapLocalOf is linear, so it carries the differential's columns as it carries the direction.
    const glm::mat3x2 uvPerLocal = latLongUvJacobian(local);
    const pathtracer::gfx::TextureFootprint footprint{uvPerLocal * mapLocalOf(dirFootprint[0], rotation),
                                                      uvPerLocal * mapLocalOf(dirFootprint[1], rotation)};
    return Rgb(pathtracer::gfx::sampleTexture(*texture_, latLongUv(local), footprint)) * radianceScale_;
}

EnvironmentMap::EnvSample EnvironmentMap::importanceSampleDirection(glm::vec2 u,
                                                                     const glm::mat3& rotation) const {
    const int width = width_;
    const int height = height_;

    const CdfSample rowSample = invertCdf(marginalCdf_.data(), height, u.x);
    const float v = (static_cast<float>(rowSample.index) + rowSample.fraction) / static_cast<float>(height);

    const float* row =
        &conditionalCdf_[static_cast<std::size_t>(rowSample.index) * (static_cast<std::size_t>(width) + 1)];
    const CdfSample colSample = invertCdf(row, width, u.y);
    const float uCoord = (static_cast<float>(colSample.index) + colSample.fraction) / static_cast<float>(width);

    const glm::vec3 direction = worldOfMapLocal(latLongDirection(glm::vec2(uCoord, v)), rotation);
    const float density = texelPdf(colSample.index, rowSample.index, std::sin(v * glm::pi<float>()));
    return {direction, density, density * sphereIlluminance_};
}

float EnvironmentMap::pdf(const glm::vec3& direction, const glm::mat3& rotation) const {
    const EquirectTexel texel = equirectTexelOf(width_, height_, direction, rotation);
    return texelPdf(texel.x, texel.y, texel.sinTheta);
}

float EnvironmentMap::texelPdf(int x, int y, float sinTheta) const {
    const float* row = &conditionalCdf_[static_cast<std::size_t>(y) * (static_cast<std::size_t>(width_) + 1)];
    const float pdfV = (marginalCdf_[static_cast<std::size_t>(y) + 1] - marginalCdf_[static_cast<std::size_t>(y)]) * static_cast<float>(height_);
    const float pdfU = (row[x + 1] - row[x]) * static_cast<float>(width_);
    const float pdfSolidAngle = (pdfU * pdfV) / std::max(2.0F * glm::pi<float>() * glm::pi<float>() * sinTheta, 1e-6F);
    return std::max(pdfSolidAngle, 1e-8F);
}

}  // namespace pathtracer::scene
