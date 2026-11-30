#pragma once

#include "pathtracer/debug/aov.h"
#include "pathtracer/debug/denoiser.h"
#include "pathtracer/gfx/hdr_image.h"
#include "pathtracer/scene/thread_pool.h"

namespace pathtracer::debug {

// CPU implementations of the derived AOVs, each a per-texel function of accumulated lanes.

// Scene luminance, one channel.
[[nodiscard]] pathtracer::gfx::HdrImage luminanceAov(const pathtracer::gfx::HdrImage& beauty,
                                                  pathtracer::scene::ThreadPool& threadPool);

// HSV as three channels: hue and saturation normalised to [0,1], value left scene-referred so it is not clamped at white.
[[nodiscard]] pathtracer::gfx::HdrImage hsvAov(const pathtracer::gfx::HdrImage& beauty,
                                            pathtracer::scene::ThreadPool& threadPool);

// Colour SNR from replicated RQMC: mean channel level over the worst channel's standard error, from spread (L'Ecuyer & Lemieux 2002).
[[nodiscard]] pathtracer::gfx::HdrImage snrAov(int width, int height, const float* replicateColour, int replicates, int samples,
                                            pathtracer::scene::ThreadPool& threadPool);

// Everything a BeautyFilter AOV reads, as explicit fields rather than a PathTraceResult, so a validator can build one with no renderer.
struct FilterInput {
    const pathtracer::gfx::HdrImage& beauty;  // published mean radiance, linear scene space, scene-referred and unbounded
    // Per-replicate running RGB means, replicateStride per texel, and the passes averaged in: min(samples, replicates) are populated.
    const float* replicateColour = nullptr;
    int replicates = 1;
    int samples = 0;
    const int* texelSamples = nullptr;  // passes per texel, `samples` wherever adaptive sampling never stopped it
    // Denoised's auxiliary features from Beauty's own samples, and the OIDN filter state reused across calls; Denoised needs all three.
    const pathtracer::gfx::HdrImage* denoiseAlbedo = nullptr;
    const pathtracer::gfx::HdrImage* denoiseNormal = nullptr;
    Denoiser* denoiser = nullptr;
    // Shadow's two accumulated means, the occluded share's numerator and its denominator; Shadow needs both.
    const pathtracer::gfx::HdrImage* shadowLost = nullptr;
    const pathtracer::gfx::HdrImage* shadowUnoccluded = nullptr;
    const pathtracer::gfx::HdrImage* pixelCost = nullptr;  // Pixel Cost's accumulated per-sample time, read with texelSamples
};

// The one dispatch for every BeautyFilter AOV; a non-filter id yields an empty image. No default arm, so a new filter must be routed.
[[nodiscard]] pathtracer::gfx::HdrImage evaluateFilterAov(AovId aov, const FilterInput& input,
                                                       pathtracer::scene::ThreadPool& threadPool);

}  // namespace pathtracer::debug
