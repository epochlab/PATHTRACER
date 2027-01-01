#pragma once

#include <memory>
#include <optional>
#include <vector>

#include <glm/glm.hpp>

#include "pathtracer/gfx/hdr_image.h"
#include "pathtracer/scene/rgb.h"

namespace pathtracer::scene {

// CPU-resident equirect env map for path-traced miss rays and NEE light sampling.
class EnvironmentMap {
public:
    // Builds the importance-sampling CDFs from the texels; illuminanceLux scales Le to that lux on an upward plane, absent reads cd/m^2.
    explicit EnvironmentMap(std::shared_ptr<const pathtracer::gfx::ImageTexture> texture,
                            std::optional<float> illuminanceLux = std::nullopt);

    // Lux on a +Y-facing plane in the map's frame from the stored texels, exact for piecewise-constant ones: the calibration's divisor.
    [[nodiscard]] float upwardIlluminance() const { return upwardIlluminance_; }

    // Direction -> equirect UV -> filtered lookup. The renderer's only Le: pdf() below is merely its importance.
    [[nodiscard]] Rgb sampleDirection(const glm::vec3& direction, const glm::mat3& rotation = glm::mat3(1.0F)) const;

    // The same lookup filtered over a footprint, dirFootprint's columns the direction's offsets along its two axes, mapped to st.
    [[nodiscard]] Rgb sampleDirection(const glm::vec3& direction, const glm::mat2x3& dirFootprint, const glm::mat3& rotation) const;

    struct EnvSample {
        glm::vec3 direction;
        float pdf;  // solid-angle pdf, > 0
        float luminance;  // the texel's in cd/m^2, read off the pdf: sampleDirection's to within its filter, without its lookup
    };

    // Importance-samples a direction from the map's luminance distribution, for NEE. u is two independent uniforms.
    [[nodiscard]] EnvSample importanceSampleDirection(glm::vec2 u, const glm::mat3& rotation = glm::mat3(1.0F)) const;

    // Solid-angle pdf of importanceSampleDirection() producing this direction, for MIS-weighting a BSDF-sampled environment miss.
    [[nodiscard]] float pdf(const glm::vec3& direction, const glm::mat3& rotation = glm::mat3(1.0F)) const;

private:
    // Solid-angle pdf of texel (x, y) at its sin(theta): pdf_uv / (2 pi^2 sin(theta)), from dw = sin(theta) (pi dv) (2pi du).
    [[nodiscard]] float texelPdf(int x, int y, float sinTheta) const;

    // The CDFs below are built from this texture's finest level, so sampling density matches the radiance returned.
    std::shared_ptr<const pathtracer::gfx::ImageTexture> texture_;
    int width_;
    int height_;
    std::vector<float> marginalCdf_;     // size height+1, marginalCdf_[0]=0, marginalCdf_[height]=1
    std::vector<float> conditionalCdf_;  // size height*(width+1), row-major, each row's slice sums to 1 at its last entry
    float upwardIlluminance_;
    float radianceScale_;  // authored lux over upwardIlluminance_, or 1 uncalibrated: the pdf is scale-invariant, so only Le takes it
    float sphereIlluminance_;  // Le's luminance over the sphere, lux: the ratio of a texel's luminance to its pdf
};

}  // namespace pathtracer::scene
