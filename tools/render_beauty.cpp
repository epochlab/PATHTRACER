// Headless beauty render for before/after comparison, writing one AOV as PNG.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cctype>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <OpenImageIO/imagebuf.h>
#include <OpenImageIO/imagebufalgo.h>
#include <OpenImageIO/imageio.h>
#include <glm/gtc/matrix_transform.hpp>

#include "pathtracer/api/headless_renderer.h"
#include "pathtracer/debug/aov.h"
#include "pathtracer/debug/bench_log.h"
#include "pathtracer/debug/power_spectrum.h"
#include "pathtracer/debug/render_stats.h"
#include "check.h"
#include "stats.h"
#include "pathtracer/gfx/display_optics.h"
#include "pathtracer/gfx/hdr_image.h"
#include "pathtracer/gfx/ocio_cpu_transform.h"
#include "pathtracer/gfx/ocio_display_transform.h"
#include "pathtracer/scene/camera.h"
#include "pathtracer/scene/cie.h"

namespace {

struct Options {
    std::string scenePath = "scenes/cornell.json";
    std::string outPath;
    std::string comparePath;
    // Linear-light companions to --out/--compare: the PNG path is display-transformed 8-bit, so it clamps the bright high-variance regions.
    std::string outExrPath;
    std::string compareExrPath;
    // Writes every AOV of one frame as a labelled mosaic PNG instead of a single AOV; --out is then not required.
    std::string contactSheetPath;
    // How --compare-exr's error distributes over frequency: a change that rearranges error without reducing it is invisible to RMSE.
    bool errorSpectrum = false;
    // --width/--height/--passes replace profile.json's render.width/height and samplesPerPixel.
    std::optional<int> width;
    std::optional<int> height;
    std::optional<int> passes;
    // The scramble seed is one realization, not a sampler property: two seeds give independent error images with the same expected RMSE.
    std::uint32_t scrambleSeed = 1;
    float exposureEv = 0.0F;  // stops over the camera's own exposure
    // -1 uses the scene's authored environment.lightEnabled; 0/1 override it, so an env-off Cornell capture needs no second scene.json.
    int envLight = -1;
    // Gate modes set a non-zero exit code, which is what makes them ctest entries; the reporting paths above deliberately do not.
    bool assertDeterministic = false;
    // Two independent randomizations of one estimator must agree within their own measured error: no reference image, no tuned threshold.
    bool assertConverged = false;
    // Resolved by --aov. Defaulting to Beauty keeps every existing invocation -- and the bit-identity gate built on them -- unchanged.
    pathtracer::debug::AovId aov = pathtracer::debug::AovId::Beauty;
    // Appends the timing run to this JSON Lines benchmark log (bench_log.h); empty = no log.
    std::string benchLogPath;
    // The profile's camera through the rectilinear lens, so a run need not inherit the profile's projection.
    bool rectilinear = false;
    // Positive: the profile's polynomial fisheye at this focal length, so a capture can place the image circle inside the gate.
    float fisheyeFocalLengthMm = 0.0F;
    // The profile's camera through the 360-degree lat-long lens, which reads no focal length or gate.
    bool omnidirectional = false;
    // The profile's camera through the HEALPix lens at this order, whose film is its own 5 * 2^order square: --width/--height refused.
    std::optional<int> healpixOrder;
    // --square or --hexagonal, else the profile's lattice; --width x --height stays the frame, filled by latticeRows rows.
    std::optional<pathtracer::gfx::PixelLattice> lattice;
    // Positive: each pixel a compound-eye facet of this half-maximum width in degrees; Camera::validate ranges it.
    float acceptanceAngleDegrees = 0.0F;
    // The viewer's bloom and fringe on the picture AOV, both off by default; HeadlessRenderer validates their ranges.
    pathtracer::gfx::DisplayOptics displayOptics;
};

// All AOVs are reachable now HeadlessRenderer drives the G-buffer and filters; names come from pathtracer/debug/aov.h, not restated here.
bool resolveAov(const std::string& requested, Options& options) {
    const pathtracer::debug::AovId aov = pathtracer::debug::aovIdFromName(requested);
    if (aov == pathtracer::debug::AovId::Count) {
        std::cerr << "render_beauty: unknown AOV \"" << requested << "\"; known AOVs are:";
        for (int i = 0; i < static_cast<int>(pathtracer::debug::AovId::Count); ++i) {
            std::cerr << ' ' << pathtracer::debug::kAovNames[i];
        }
        std::cerr << '\n';
        return false;
    }
    options.aov = aov;
    return true;
}

// A PNG's 16-bit codes, every channel, through OIIO's reader: both sides of --compare as stored, not as this process encoded them.
struct Png16 {
    int width = 0;
    int height = 0;
    int channels = 0;
    std::vector<std::uint16_t> codes;
};

std::optional<Png16> readPng16(const std::string& path) {
    const std::unique_ptr<OIIO::ImageInput> input = OIIO::ImageInput::open(path);
    if (!input) {
        std::cerr << "render_beauty: " << OIIO::geterror() << '\n';
        return std::nullopt;
    }
    const OIIO::ImageSpec& spec = input->spec();
    Png16 png{spec.width, spec.height, spec.nchannels, {}};
    png.codes.resize(static_cast<std::size_t>(spec.width) * static_cast<std::size_t>(spec.height) * static_cast<std::size_t>(spec.nchannels));
    if (!input->read_image(0, 0, 0, spec.nchannels, OIIO::TypeUInt16, png.codes.data())) {
        std::cerr << "render_beauty: " << path << ": " << input->geterror() << '\n';
        return std::nullopt;
    }
    return png;
}

// Each octave band's share of total error power.
void reportErrorSpectrum(const pathtracer::gfx::HdrImage& image, const pathtracer::gfx::HdrImage& reference) {
    const auto pixels = static_cast<std::size_t>(image.width) * static_cast<std::size_t>(image.height);
    const glm::vec3& weights = pathtracer::scene::cie::sceneLuminanceWeights();
    std::vector<double> luminanceError(pixels);
    double squaredSum = 0.0;
    for (std::size_t p = 0; p < pixels; ++p) {
        const glm::vec3 delta = image.rgb(p) - reference.rgb(p);
        const double e = glm::dot(glm::dvec3(weights), glm::dvec3(delta));
        luminanceError[p] = e;
        squaredSum += e * e;
    }

    const std::array<double, pathtracer::debug::kSpectrumBands> bands =
        pathtracer::debug::octaveBandPower(luminanceError, image.width, image.height);
    // Bands differ widely in width, so the share relative to white noise is what matters; printed alongside, below 1.0 is blue, above red.
    const std::array<double, pathtracer::debug::kSpectrumBands> white =
        pathtracer::debug::whiteNoiseBandShare(image.width, image.height);
    const double total = std::accumulate(bands.begin(), bands.end(), 0.0);
    std::cout << "render_beauty: error spectrum -- luminance RMS "
              << std::sqrt(squaredSum / static_cast<double>(pixels))
              << ", octave bands (low to high), share of total power and ratio to white noise\n";
    for (int band = pathtracer::debug::kSpectrumBands - 1; band >= 0; --band) {
        const double high = 0.5 / std::exp2(band);
        const double share = bands[static_cast<std::size_t>(band)] / total;
        // A band can hold no lattice points at all below 256 px on an axis, and dividing by its share would print nan.
        const double whiteShare = white[static_cast<std::size_t>(band)];
        std::cout << "  " << std::setw(8) << (high * 0.5) << " - " << std::setw(8) << high << " c/px   "
                  << std::setw(8) << (100.0 * share) << " %";
        if (whiteShare > 0.0) {
            std::cout << "   " << std::setw(7) << (share / whiteShare) << "x white";
        }
        std::cout << "\n";
    }
}

// Everything the timed loop's cost depends on goes in config; output paths and exposure do not, so they never split two comparable runs.
bool appendTimingRecord(const Options& options, const pathtracer::scene::Camera& camera, int argc, char** argv, int passes,
                        const std::string& aovName, const pathtracer::scene::PathTraceSettings& settings,
                        bool envLightEnabled, double gbufferMs, double filterMs, double opticsMs,
                        const std::vector<double>& milliseconds, const std::vector<double>& coreUse,
                        const pathtracer::debug::RayCounts& rays, const pathtracer::gfx::HdrImage& accumulated) {
    // The camera that ran, not the flags: a run without lens or lattice flags takes the profile's.
    const pathtracer::scene::Lens& lens = camera.lens();
    const bool fisheye = lens.projection == pathtracer::scene::LensProjection::FisheyePolynomial;
    pathtracer::debug::BenchRecord record{
        .tool = "render_beauty",
        .argv = std::vector<std::string>(argv, argv + argc),
        .config = {{"scene", options.scenePath},
                   {"width", accumulated.width},
                   {"height", accumulated.height},
                   {"passes", passes},
                   {"seed", options.scrambleSeed},
                   {"aov", aovName},
                   {"env_light", envLightEnabled},
                   {"replicates", settings.replicates},
                   {"adaptive_threshold", settings.adaptive.threshold},
                   {"adaptive_confidence", settings.adaptive.confidence},
                   {"adaptive_min_samples", settings.adaptive.minSamples},
                   {"adaptive_mar_slope", settings.adaptive.marSlope},
                   {"adaptive_dynamic_range", settings.adaptive.dynamicRange},
                   {"denoise_features", settings.denoiseFeatures},
                   {"max_bounces", settings.maxBounces},
                   {"rr_start_bounce", settings.russianRouletteStartBounce},
                   {"ao_max_distance", settings.aoMaxDistance},
                   {"fisheye_focal_length_mm", fisheye ? camera.focalLengthMm() : 0.0F},
                   {"omnidirectional", lens.projection == pathtracer::scene::LensProjection::Omnidirectional},
                   {"bloom_strength", options.displayOptics.bloomStrength},
                   {"aberration", options.displayOptics.aberration}},
        .samples = {milliseconds.empty() ? std::pair<std::string, std::vector<double>>{"gbuffer_ms", {gbufferMs}}
                                          : std::pair<std::string, std::vector<double>>{"pass_ms", milliseconds}},
        .work = {{"rays", {{"primary", rays.primary}, {"bounce", rays.bounce}, {"ao", rays.ao}, {"shadow", rays.shadow}}},
                 {"crc32", pathtracer::debug::floatCrc32(accumulated.texels)}},
    };
    // Absent on the square lattice, so square records stay comparable with logs written before the lattice existed.
    if (camera.pixelLattice() != pathtracer::gfx::PixelLattice::Square) {
        record.config["pixel_lattice"] = pathtracer::gfx::kPixelLatticeNames[static_cast<int>(camera.pixelLattice())];
    }
    // Absent off the healpix lens, for the same reason.
    if (lens.projection == pathtracer::scene::LensProjection::Healpix) {
        record.config["healpix_order"] = lens.healpixOrder;
    }
    // Absent on a camera, for the same reason.
    if (camera.acceptanceAngleDegrees() != 0.0F) {
        record.config["acceptance_angle_deg"] = camera.acceptanceAngleDegrees();
    }
    // Beside pass_ms, one per pass: the share of the pool's cores the trace kept busy.
    if (!coreUse.empty()) {
        record.samples["pass_core_use"] = coreUse;
    }
    // A Beauty filter runs once after the passes, so its wall clock is its own column rather than a pass sample.
    if (filterMs > 0.0) {
        record.samples["filter_ms"] = std::vector<double>{filterMs};
    }
    // The display optics run once after the passes too, so their wall clock is a column of its own.
    if (opticsMs > 0.0) {
        record.samples["optics_ms"] = std::vector<double>{opticsMs};
    }
    return pathtracer::debug::appendBenchRecord(options.benchLogPath, record);
}

bool parseArgs(int argc, char** argv, Options& options) {
    for (int i = 1; i < argc; ++i) {
        const auto needsValue = [&](const char* flag) {
            if (i + 1 < argc) {
                return true;
            }
            std::cerr << "render_beauty: " << flag << " requires a value\n";
            return false;
        };
        if (std::strcmp(argv[i], "--scene") == 0) {
            if (!needsValue("--scene")) { return false; }
            options.scenePath = argv[++i];
        } else if (std::strcmp(argv[i], "--out") == 0) {
            if (!needsValue("--out")) { return false; }
            options.outPath = argv[++i];
        } else if (std::strcmp(argv[i], "--contact-sheet") == 0) {
            if (!needsValue("--contact-sheet")) { return false; }
            options.contactSheetPath = argv[++i];
        } else if (std::strcmp(argv[i], "--compare") == 0) {
            if (!needsValue("--compare")) { return false; }
            options.comparePath = argv[++i];
        } else if (std::strcmp(argv[i], "--out-exr") == 0) {
            if (!needsValue("--out-exr")) { return false; }
            options.outExrPath = argv[++i];
        } else if (std::strcmp(argv[i], "--compare-exr") == 0) {
            if (!needsValue("--compare-exr")) { return false; }
            options.compareExrPath = argv[++i];
        } else if (std::strcmp(argv[i], "--error-spectrum") == 0) {
            options.errorSpectrum = true;
        } else if (std::strcmp(argv[i], "--seed") == 0) {
            if (!needsValue("--seed")) { return false; }
            options.scrambleSeed = static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--passes") == 0) {
            if (!needsValue("--passes")) { return false; }
            options.passes = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--width") == 0) {
            if (!needsValue("--width")) { return false; }
            options.width = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--height") == 0) {
            if (!needsValue("--height")) { return false; }
            options.height = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--exposure") == 0) {
            if (!needsValue("--exposure")) { return false; }
            options.exposureEv = static_cast<float>(std::atof(argv[++i]));
        } else if (std::strcmp(argv[i], "--aov") == 0) {
            if (!needsValue("--aov")) { return false; }
            if (!resolveAov(argv[++i], options)) { return false; }
        } else if (std::strcmp(argv[i], "--assert-deterministic") == 0) {
            options.assertDeterministic = true;
        } else if (std::strcmp(argv[i], "--assert-converged") == 0) {
            options.assertConverged = true;
        } else if (std::strcmp(argv[i], "--bench-log") == 0) {
            if (!needsValue("--bench-log")) { return false; }
            options.benchLogPath = argv[++i];
        } else if (std::strcmp(argv[i], "--fisheye") == 0) {
            if (!needsValue("--fisheye")) { return false; }
            options.fisheyeFocalLengthMm = static_cast<float>(std::atof(argv[++i]));
            if (!(options.fisheyeFocalLengthMm > 0.0F)) {
                std::cerr << "render_beauty: --fisheye expects a positive focal length in mm\n";
                return false;
            }
        } else if (std::strcmp(argv[i], "--rectilinear") == 0) {
            options.rectilinear = true;
        } else if (std::strcmp(argv[i], "--omnidirectional") == 0) {
            options.omnidirectional = true;
        } else if (std::strcmp(argv[i], "--healpix") == 0) {
            if (!needsValue("--healpix")) { return false; }
            options.healpixOrder = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--square") == 0 || std::strcmp(argv[i], "--hexagonal") == 0) {
            if (options.lattice) {
                std::cerr << "render_beauty: --square and --hexagonal each select the lattice; pass one\n";
                return false;
            }
            options.lattice = std::strcmp(argv[i], "--square") == 0 ? pathtracer::gfx::PixelLattice::Square
                                                                     : pathtracer::gfx::PixelLattice::Hexagonal;
        } else if (std::strcmp(argv[i], "--acceptance-angle") == 0) {
            if (!needsValue("--acceptance-angle")) { return false; }
            options.acceptanceAngleDegrees = static_cast<float>(std::atof(argv[++i]));
        } else if (std::strcmp(argv[i], "--bloom") == 0) {
            if (!needsValue("--bloom")) { return false; }
            options.displayOptics.bloomStrength = static_cast<float>(std::atof(argv[++i]));
        } else if (std::strcmp(argv[i], "--aberration") == 0) {
            if (!needsValue("--aberration")) { return false; }
            options.displayOptics.aberration = static_cast<float>(std::atof(argv[++i]));
        } else if (std::strcmp(argv[i], "--env-light") == 0) {
            if (!needsValue("--env-light")) { return false; }
            options.envLight = std::atoi(argv[++i]) != 0 ? 1 : 0;
        } else {
            std::cerr << "render_beauty: unknown argument '" << argv[i]
                      << "'\nusage: render_beauty [--scene scenes/x.json] (--out out.png | --contact-sheet sheet.png) [--out-exr out.exr] [--compare-exr ref.exr] "
                         "[--compare ref.png] [--error-spectrum] [--seed N] [--passes N] [--width W] [--height H] "
                         "[--exposure EV] [--aov name] [--rectilinear | --fisheye FOCAL_MM | --omnidirectional | --healpix ORDER] [--square | --hexagonal] [--acceptance-angle DEG] [--bloom K] [--aberration A] "
                         "[--env-light 0|1] "
                         "[--bench-log log.jsonl] [--assert-deterministic] [--assert-converged]\n";
            return false;
        }
    }
    if (options.outPath.empty() && options.contactSheetPath.empty() && !options.assertDeterministic && !options.assertConverged) {
        std::cerr << "render_beauty: --out or --contact-sheet is required unless running a gate\n";
        return false;
    }
    // The gates return before the timed loop, so a log request alongside one would silently record nothing.
    if (!options.benchLogPath.empty() && (options.assertDeterministic || options.assertConverged)) {
        std::cerr << "render_beauty: --bench-log records the timing path, which the --assert-* gates do not run\n";
        return false;
    }
    // The sheet returns before the timed loop, and its Denoised tile runs a network trained on planar square images.
    if (!options.contactSheetPath.empty() &&
        (!options.benchLogPath.empty() || options.lattice == pathtracer::gfx::PixelLattice::Hexagonal || options.healpixOrder)) {
        std::cerr << "render_beauty: --contact-sheet records no --bench-log and renders every AOV: not --hexagonal, nor --healpix\n";
        return false;
    }
    if (static_cast<int>(options.rectilinear) + static_cast<int>(options.omnidirectional) +
            static_cast<int>(options.fisheyeFocalLengthMm > 0.0F) + static_cast<int>(options.healpixOrder.has_value()) > 1) {
        std::cerr << "render_beauty: --rectilinear, --fisheye, --omnidirectional and --healpix each select the lens; pass one\n";
        return false;
    }
    if (options.healpixOrder && (options.width || options.height)) {
        std::cerr << "render_beauty: the healpix lens traces its own 5 * 2^order square film, so --width and --height cannot take it\n";
        return false;
    }
    if (options.passes.value_or(1) < 1) {
        std::cerr << "render_beauty: --passes must be at least 1\n";
        return false;
    }
    if (options.width.value_or(1) < 1 || options.height.value_or(1) < 1) {
        std::cerr << "render_beauty: --width and --height must be at least 1\n";
        return false;
    }
    if (options.errorSpectrum && options.compareExrPath.empty()) {
        std::cerr << "render_beauty: --error-spectrum needs --compare-exr to have an error to analyse\n";
        return false;
    }
    return true;
}

// presentFrame's display decision, so a PNG and the viewer agree by construction: display RGB, plus straight alpha for a picture AOV.
pathtracer::gfx::HdrImage displayImage(const pathtracer::api::HeadlessRenderer& renderer, pathtracer::debug::AovId aov,
                                       const pathtracer::scene::Camera& camera, float exposureEv, int passes) {
    const pathtracer::gfx::HdrImage& accumulated = renderer.lastImage(aov);
    const int width = accumulated.width;
    const int height = accumulated.height;
    const bool isPicture = pathtracer::debug::aovIsPicture(aov);
    const pathtracer::debug::AovDisplay prepared =
        pathtracer::debug::aovDisplay(aov, accumulated, {passes, renderer.baseSettings().maxBounces, renderer.lastDepthMax()});
    pathtracer::debug::BipolarDisplay display = prepared.affine;
    // The photographic exposure, which only the caller knows: the camera's gain on cd/m^2, trimmed by the exposure stops.
    display.gain *= pathtracer::debug::aovExposureGain(aov, camera.exposureGain() * std::pow(2.0F, exposureEv));
    // The shared encode takes packed RGB, so expand each texel exactly as the viewer's texture swizzle does.
    const pathtracer::gfx::HdrImage& source = prepared.mapped.texels.empty() ? accumulated : prepared.mapped;
    const std::size_t pixels = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    std::vector<float> linearRgb(pixels * 3);
    // Beauty is radiance premultiplied by coverage; PNG stores straight alpha, so it is unassociated here, in linear, before the curve.
    const pathtracer::gfx::HdrImage* alpha = isPicture ? &renderer.lastImage(pathtracer::debug::AovId::Alpha) : nullptr;
    for (std::size_t texel = 0; texel < pixels; ++texel) {
        const float coverage = alpha != nullptr ? alpha->texels[texel] : 1.0F;
        const glm::vec3 rgb = coverage > 0.0F ? source.rgb(texel) / coverage : glm::vec3(0.0F);
        linearRgb[(texel * 3) + 0] = rgb.r;
        linearRgb[(texel * 3) + 1] = rgb.g;
        linearRgb[(texel * 3) + 2] = rgb.b;
    }
    std::vector<float> encoded(linearRgb.size());
    pathtracer::gfx::encodeForDisplay(linearRgb, width, height, display.gain, isPicture, display.offset, std::span<float>(encoded));
    pathtracer::gfx::HdrImage image = pathtracer::gfx::makeImage(width, height, alpha != nullptr ? 4 : 3);
    for (std::size_t texel = 0; texel < pixels; ++texel) {
        float* out = image.texels.data() + (texel * static_cast<std::size_t>(image.channels));
        std::copy_n(encoded.data() + (texel * 3), 3, out);
        if (alpha != nullptr) {
            out[3] = alpha->texels[texel];
        }
    }
    return image;
}

constexpr int kSheetWidth = 4096;
constexpr int kSheetHeight = 2304;
constexpr int kSheetLabelPoints = 20;
constexpr int kSheetLabelMargin = 12;
// A system font, found by OIIO in the platform font directories; the default face is a thin monospace.
constexpr const char* kSheetLabelFont = "Helvetica";

// Rounded edge of cell `index` of `cells` over `extent`, so neighbouring cells abut and sum to exactly the extent.
int cellEdge(int index, int cells, int extent) {
    return ((index * extent) + (cells / 2)) / cells;
}

// Columns so a tile of the frame's aspect fills the canvas: cols / rows = canvas aspect / frame aspect, rounded up to hold every cell.
int sheetColumns(int cells, double frameAspect) {
    constexpr double kCanvasAspect = static_cast<double>(kSheetWidth) / kSheetHeight;
    return static_cast<int>(std::ceil(std::sqrt(static_cast<double>(cells) * kCanvasAspect / frameAspect)));
}

// One frame, every AOV: each through its display mapping, fitted centred in a grid cell with its label top right. Empty cells stay black.
bool writeContactSheet(const pathtracer::api::HeadlessRenderer& renderer, const pathtracer::scene::Camera& camera,
                       float exposureEv, int passes, const std::string& path) {
    OIIO::ImageBuf canvas(OIIO::ImageSpec(kSheetWidth, kSheetHeight, 3, OIIO::TypeFloat));
    if (!OIIO::ImageBufAlgo::zero(canvas)) {
        std::cerr << "render_beauty: " << canvas.geterror() << "\n";
        return false;
    }
    constexpr std::array<float, 3> kLabelColour{1.0F, 1.0F, 1.0F};
    constexpr int kCells = static_cast<int>(pathtracer::debug::AovId::Count);
    const pathtracer::gfx::HdrImage& frame = renderer.lastImage(pathtracer::debug::AovId::Beauty);
    const int columns = sheetColumns(kCells, static_cast<double>(frame.width) / frame.height);
    const int rows = (kCells + columns - 1) / columns;
    for (int index = 0; index < kCells; ++index) {
        const int left = cellEdge(index % columns, columns, kSheetWidth);
        const int right = cellEdge((index % columns) + 1, columns, kSheetWidth);
        const int top = cellEdge(index / columns, rows, kSheetHeight);
        const int bottom = cellEdge((index / columns) + 1, rows, kSheetHeight);
        const pathtracer::gfx::HdrImage image = displayImage(renderer, static_cast<pathtracer::debug::AovId>(index), camera, exposureEv, passes);
        const OIIO::ImageBuf full(OIIO::ImageSpec(image.width, image.height, image.channels, OIIO::TypeFloat),
                                  OIIO::cspan<float>(image.texels));
        // Aspect-preserving fit, so a frame that is not the canvas's aspect is letterboxed rather than stretched.
        const double scale = std::min(static_cast<double>(right - left) / image.width, static_cast<double>(bottom - top) / image.height);
        const int tileWidth = std::max(1, static_cast<int>(std::lround(image.width * scale)));
        const int tileHeight = std::max(1, static_cast<int>(std::lround(image.height * scale)));
        const OIIO::ImageBuf tile =
            OIIO::ImageBufAlgo::resize(full, OIIO::ImageBufAlgo::KWArgs{}, OIIO::ROI(0, tileWidth, 0, tileHeight, 0, 1, 0, 3));
        const int tileLeft = left + ((right - left - tileWidth) / 2);
        const int tileTop = top + ((bottom - top - tileHeight) / 2);
        if (tile.has_error() || !OIIO::ImageBufAlgo::paste(canvas, tileLeft, tileTop, 0, 0, tile) ||
            !OIIO::ImageBufAlgo::render_text(canvas, right - kSheetLabelMargin, top + kSheetLabelMargin, pathtracer::debug::kAovLabels[index],
                                             kSheetLabelPoints, kSheetLabelFont, kLabelColour, OIIO::ImageBufAlgo::TextAlignX::Right,
                                             OIIO::ImageBufAlgo::TextAlignY::Top, 1)) {
            std::cerr << "render_beauty: contact sheet tile " << pathtracer::debug::kAovNames[index] << ": "
                      << (tile.has_error() ? tile.geterror() : canvas.geterror()) << "\n";
            return false;
        }
    }
    pathtracer::gfx::HdrImage sheet = pathtracer::gfx::makeImage(kSheetWidth, kSheetHeight, 3);
    if (!canvas.get_pixels(OIIO::ROI::All(), OIIO::TypeFloat, sheet.texels.data())) {
        std::cerr << "render_beauty: " << canvas.geterror() << "\n";
        return false;
    }
    return pathtracer::gfx::writeDisplayPng(path, sheet);
}

}  // namespace

int main(int argc, char** argv) {
    Options options;
    if (!parseArgs(argc, argv, options)) {
        return EXIT_FAILURE;
    }

    const std::string assetRoot = ASSET_ROOT_DIR;
    std::string error;
    const std::unique_ptr<pathtracer::api::HeadlessRenderer> renderer =
        pathtracer::api::HeadlessRenderer::open(assetRoot, options.scenePath, error);
    if (!renderer) {
        std::cerr << "render_beauty: " << error << "\n";
        return EXIT_FAILURE;
    }

    // Fixed camera from the profile, no controller: what makes two runs comparable is that neither can have been nudged.
    const bool fisheye = options.fisheyeFocalLengthMm > 0.0F;
    const bool compoundEye = options.acceptanceAngleDegrees != 0.0F;
    const bool lensFlag = options.rectilinear || fisheye || options.omnidirectional || options.healpixOrder;
    const pathtracer::scene::Camera camera = lensFlag || options.lattice || compoundEye ? [&] {
        // Rebuilt only for a lens, lattice or acceptance flag; each accessor returns its constructor argument, so the pose carries over.
        const pathtracer::scene::Camera& authored = renderer->defaultCamera();
        pathtracer::scene::Lens lens = authored.lens();
        // The healpix lens's cells are its lattice, so it takes the square one unless --hexagonal asks Camera::validate to refuse it.
        const auto latticeOf = [&](const pathtracer::scene::Lens& chosen) {
            if (options.lattice) {
                return *options.lattice;
            }
            return chosen.projection == pathtracer::scene::LensProjection::Healpix ? pathtracer::gfx::PixelLattice::Square
                                                                                   : authored.pixelLattice();
        };
        if (options.rectilinear) {
            lens.projection = pathtracer::scene::LensProjection::Rectilinear;
        } else if (fisheye) {
            lens.projection = pathtracer::scene::LensProjection::FisheyePolynomial;
        } else if (options.omnidirectional) {
            lens.projection = pathtracer::scene::LensProjection::Omnidirectional;
        } else if (options.healpixOrder) {
            lens.projection = pathtracer::scene::LensProjection::Healpix;
            lens.healpixOrder = *options.healpixOrder;
        }
        return pathtracer::scene::Camera{authored.position(), authored.rotationDegrees(), authored.filmBack(),
                                         fisheye ? options.fisheyeFocalLengthMm : authored.focalLengthMm(), authored.nearClip(),
                                         authored.farClip(), authored.aperture(), authored.shutterSeconds(),
                                         authored.iso(), lens, latticeOf(lens),
                                         compoundEye ? options.acceptanceAngleDegrees : authored.acceptanceAngleDegrees()};
    }() : renderer->defaultCamera();
    std::string invalid;
    if (!camera.validate(invalid)) {
        std::cerr << "render_beauty: " << invalid << "\n";
        return EXIT_FAILURE;
    }
    if (!pathtracer::debug::aovSupportsCamera(options.aov, camera.lens().projection, camera.pixelLattice())) {
        std::cerr << "render_beauty: " << pathtracer::debug::kAovNames[static_cast<int>(options.aov)]
                  << " runs a network trained on planar square images, so this lens or lattice cannot render it\n";
        return EXIT_FAILURE;
    }
    // The octave bands are a square-grid FFT's, which has no meaning over offset rows.
    if (options.errorSpectrum && camera.pixelLattice() != pathtracer::gfx::PixelLattice::Square) {
        std::cerr << "render_beauty: --error-spectrum bands a square grid's spectrum, so the hexagonal lattice cannot take it\n";
        return EXIT_FAILURE;
    }
    const glm::ivec2 frame =
        camera.frameSize(options.width.value_or(renderer->defaultWidth()), options.height.value_or(renderer->defaultHeight()));
    const int width = frame.x;
    const int height = frame.y;
    const int passes = options.passes.value_or(renderer->defaultSamples());
    if (passes < 1) {
        std::cerr << "render_beauty: the profile's samplesPerPixel is 0 (unbounded), so --passes is required\n";
        return EXIT_FAILURE;
    }
    // --env-light overrides the scene's own authored default (-1 = no override).
    const std::optional<bool> envLightOverride =
        options.envLight >= 0 ? std::optional<bool>(options.envLight != 0) : std::nullopt;
    const bool envLightEnabled = envLightOverride.value_or(renderer->defaultEnvLightEnabled());
    if (!options.contactSheetPath.empty()) {
        std::vector<pathtracer::debug::AovId> everyAov;
        for (int i = 0; i < static_cast<int>(pathtracer::debug::AovId::Count); ++i) {
            everyAov.push_back(static_cast<pathtracer::debug::AovId>(i));
        }
        const pathtracer::api::HeadlessRenderer::Request request{
            .camera = camera,
            .width = width,
            .height = height,
            .samples = passes,
            .scrambleSeed = options.scrambleSeed,
            .aovs = everyAov,
            .envLightEnabled = envLightOverride,
            .displayOptics = options.displayOptics,
        };
        if (!renderer->render(request, error) ||
            !writeContactSheet(*renderer, camera, options.exposureEv, passes, options.contactSheetPath)) {
            std::cerr << "render_beauty: " << error << "\n";
            return EXIT_FAILURE;
        }
        std::cout << "render_beauty: wrote " << options.contactSheetPath << " (" << everyAov.size() << " AOVs, " << width << "x"
                  << height << ", " << passes << " passes)\n";
        return EXIT_SUCCESS;
    }
    const std::string aovName = pathtracer::debug::kAovNames[static_cast<int>(options.aov)];
    const bool isPicture = pathtracer::debug::aovIsPicture(options.aov);
    // Alpha shares Beauty's samples and filter, so asking for it with the picture costs one lane and changes no Beauty float.
    const std::vector<pathtracer::debug::AovId> requested =
        isPicture ? std::vector{options.aov, pathtracer::debug::AovId::Alpha} : std::vector{options.aov};

    // One accumulation parameterised by its randomization: the mean of `samples` single-sample passes, as PathTraceDriver does.
    const auto accumulate = [&](std::uint32_t scrambleSeed, int samples) {
        const pathtracer::api::HeadlessRenderer::Request request{
            .camera = camera,
            .width = width,
            .height = height,
            .samples = samples,
            .scrambleSeed = scrambleSeed,
            .aovs = requested,
            .envLightEnabled = envLightOverride,
            .displayOptics = options.displayOptics,
        };
        if (!renderer->render(request, error)) {
            // parseArgs rejects every other fault; the renderer alone ranges the display optics, and names the value it refuses.
            std::cerr << "render_beauty: " << error << "\n";
            std::exit(EXIT_FAILURE);
        }
        return renderer->lastImage(options.aov);
    };

    // --- Determinism gate: same seed, same floats, no statistics.
    if (options.assertDeterministic) {
        const pathtracer::gfx::HdrImage first = accumulate(options.scrambleSeed, passes);
        const pathtracer::gfx::HdrImage second = accumulate(options.scrambleSeed, passes);
        std::size_t differing = 0;
        double worst = 0.0;
        for (std::size_t i = 0; i < first.texels.size(); ++i) {
            if (first.texels[i] != second.texels[i]) {
                ++differing;
                worst = std::max(worst, std::fabs(static_cast<double>(first.texels[i]) -
                                                   static_cast<double>(second.texels[i])));
            }
        }
        if (differing != 0) {
            std::cerr << "render_beauty: FAILED determinism -- " << differing << " of " << first.texels.size()
                      << " floats differ between two runs at the same seed (worst " << worst
                      << "); the render depends on something that is not its inputs\n";
            return EXIT_FAILURE;
        }
        std::cout << "render_beauty: determinism PASSED -- " << first.texels.size()
                  << " floats bit-identical across two runs at seed " << options.scrambleSeed << "\n";
    }

    // --- Convergence gate: R=8 independent sub-renders, buffer-variance estimator.
    if (options.assertConverged) {
        constexpr int kSubRenders = 8;
        const int perSubRender = std::max(1, passes / kSubRenders);
        const auto family = [&](std::uint32_t base) {
            std::vector<pathtracer::gfx::HdrImage> members;
            members.reserve(kSubRenders);
            for (int r = 0; r < kSubRenders; ++r) {
                members.push_back(accumulate(base + static_cast<std::uint32_t>(r), perSubRender));
            }
            return members;
        };
        // Disjoint seed ranges, so no sub-render is shared between the families: sharing one would correlate them and shrink the gap.
        const std::vector<pathtracer::gfx::HdrImage> a = family(options.scrambleSeed);
        const std::vector<pathtracer::gfx::HdrImage> b = family(options.scrambleSeed + 1000U);

        const std::size_t pixels = static_cast<std::size_t>(a.front().width) * static_cast<std::size_t>(a.front().height);
        // Sidak over the pixels examined, so the threshold follows the resolution; luminance, since error visibility is a luminance effect.
        const double perPixelAlpha = tools::stats::sidak(tools::check::kFamilyAlpha, static_cast<int>(pixels));
        double worstZ = 0.0;
        std::size_t worstPixel = 0;
        std::size_t examined = 0;
        std::size_t constantDisagreements = 0;
        for (std::size_t px = 0; px < pixels; ++px) {
            const auto luminance = [&](const pathtracer::gfx::HdrImage& image) {
                const glm::vec3 rgb = image.rgb(px);
                return glm::dot(glm::dvec3(pathtracer::scene::cie::sceneLuminanceWeights()), glm::dvec3(rgb));
            };
            tools::stats::Welford wa;
            tools::stats::Welford wb;
            for (int r = 0; r < kSubRenders; ++r) {
                wa.add(luminance(a[static_cast<std::size_t>(r)]));
                wb.add(luminance(b[static_cast<std::size_t>(r)]));
            }
            const double va = wa.sampleVariance() / kSubRenders;
            const double vb = wb.sampleVariance() / kSubRenders;
            const double combined = va + vb;
            // Zero variance in both families: the z-score is undefined but the verdict is not -- equal constants agree, unequal disagree.
            if (!(combined > 0.0)) {
                constantDisagreements += wa.mean() != wb.mean() ? 1 : 0;
                continue;
            }
            ++examined;
            const double z = std::fabs(wa.mean() - wb.mean()) / std::sqrt(combined);
            if (z > worstZ) {
                worstZ = z;
                worstPixel = px;
            }
        }
        // Hsu's R-1 dof: size <= alpha at every variance ratio between the families (Mickey & Brown 1966), where Welch's dof is liberal.
        const double threshold = tools::stats::studentTTwoSided(perPixelAlpha, kSubRenders - 1);
        if (examined == 0 || constantDisagreements != 0) {
            std::cerr << "render_beauty: FAILED convergence -- " << examined << " pixels had measurable variance and "
                      << constantDisagreements << " zero-variance pixels disagreed between families; a gate that "
                         "examined nothing, or two constant estimates that differ, is not a pass\n";
            return EXIT_FAILURE;
        }
        if (!(worstZ <= threshold)) {
            std::cerr << "render_beauty: FAILED convergence -- worst |z| " << worstZ << " at pixel " << worstPixel
                      << " (" << (worstPixel % static_cast<std::size_t>(width)) << ","
                      << (worstPixel / static_cast<std::size_t>(width)) << ") exceeds " << threshold
                      << " at per-pixel alpha " << perPixelAlpha << " over " << pixels
                      << " pixels; two independent randomizations of the same estimator disagree by more than their "
                         "own measured error\n";
            return EXIT_FAILURE;
        }
        std::cout << "render_beauty: convergence PASSED -- worst |z| " << worstZ << " against " << threshold
                  << " over " << pixels << " pixels (" << kSubRenders << " sub-renders x " << perSubRender
                  << " passes per family)\n";
    }

    if (options.assertDeterministic || options.assertConverged) {
        return EXIT_SUCCESS;  // a gate renders for its verdict, not for an image
    }

    // Per-pass wall clock on the trace only; compare the mean, which holds to ~1% where a pass minimum varies ~12% run to run.
    const pathtracer::gfx::HdrImage accumulated = accumulate(options.scrambleSeed, passes);
    const std::vector<double>& milliseconds = renderer->lastStats().passMilliseconds;

    const pathtracer::api::HeadlessRenderer::RenderStats& stats = renderer->lastStats();
    const pathtracer::debug::RayCounts rays = stats.rays;
    // A G-buffer AOV runs no path-traced passes, so there is no per-pass distribution to report for it.
    if (!milliseconds.empty()) {
        // Adaptive sampling can end the accumulation before passes, so the passes run are the timed ones.
        const std::size_t passesRun = milliseconds.size();
        std::cout << "render_beauty: rays over " << passesRun << " passes -- primary " << rays.primary
                  << ", bounce " << rays.bounce << ", ao " << rays.ao << ", shadow " << rays.shadow << ", total "
                  << rays.total() << "\n";
        const auto [best, worst] = std::minmax_element(milliseconds.begin(), milliseconds.end());
        const double totalMs = std::accumulate(milliseconds.begin(), milliseconds.end(), 0.0);
        std::cout << "render_beauty: best-of-" << passesRun << ": " << *best << " ms/pass  (mean "
                  << totalMs / static_cast<double>(passesRun) << ", worst " << *worst << ", total "
                  << totalMs << ")\n";
        const double coreUse = std::accumulate(stats.passCoreUse.begin(), stats.passCoreUse.end(), 0.0);
        std::cout << "render_beauty: mean core use " << 100.0 * coreUse / static_cast<double>(passesRun) << "%\n";
    }
    if (stats.gbufferMilliseconds > 0.0) {
        std::cout << "render_beauty: G-buffer in " << stats.gbufferMilliseconds << " ms\n";
    }
    if (stats.filterMilliseconds > 0.0) {
        std::cout << "render_beauty: Beauty filter in " << stats.filterMilliseconds << " ms\n";
    }
    if (stats.opticsMilliseconds > 0.0) {
        std::cout << "render_beauty: display optics in " << stats.opticsMilliseconds << " ms\n";
    }
    // Before any output encode, so the record's rusage covers load, build and the timed passes but not PNG/EXR writing.
    if (!options.benchLogPath.empty() &&
        !appendTimingRecord(options, camera, argc, argv, passes, aovName, renderer->baseSettings(),
                            envLightEnabled, stats.gbufferMilliseconds, stats.filterMilliseconds, stats.opticsMilliseconds,
                            milliseconds, stats.passCoreUse, rays, accumulated)) {
        return EXIT_FAILURE;
    }

    if (!options.outExrPath.empty()) {
        const pathtracer::gfx::ImageRole role =
            pathtracer::debug::aovIsColour(options.aov) ? pathtracer::gfx::ImageRole::Colour : pathtracer::gfx::ImageRole::Data;
        if (!pathtracer::gfx::writeExr(options.outExrPath, accumulated, role, camera.pixelLattice())) {
            return EXIT_FAILURE;
        }
        std::cout << "render_beauty: wrote " << options.outExrPath << " (linear " << aovName << ", "
                  << accumulated.width << "x" << accumulated.height << ", " << passes << " passes)\n";
    }

    if (!options.compareExrPath.empty()) {
        const std::optional<pathtracer::gfx::HdrImage> reference = pathtracer::gfx::loadImage(
            options.compareExrPath,
            pathtracer::debug::aovIsColour(options.aov) ? pathtracer::gfx::ImageRole::Colour : pathtracer::gfx::ImageRole::Data);
        if (!reference.has_value()) {
            return EXIT_FAILURE;
        }
        if (reference->width != accumulated.width || reference->height != accumulated.height ||
            reference->channels != accumulated.channels) {
            std::cerr << "render_beauty: --compare-exr image is " << reference->width << "x" << reference->height << "x"
                      << reference->channels << ", this render is " << accumulated.width << "x" << accumulated.height << "x"
                      << accumulated.channels
                      << "\n";
            return EXIT_FAILURE;
        }
        // Absolute RMSE tracks the brightest pixels, relative MSE (Rousselle et al. 2011) dim ones equally; epsilon guards a black pixel.
        constexpr double kRelativeEpsilon = 1e-2;
        double squaredSum = 0.0;
        double relativeSum = 0.0;
        std::size_t counted = 0;
        for (std::size_t i = 0; i < accumulated.texels.size(); ++i) {
            const double delta = static_cast<double>(accumulated.texels[i]) - static_cast<double>(reference->texels[i]);
            const double ref = reference->texels[i];
            squaredSum += delta * delta;
            relativeSum += (delta * delta) / ((ref * ref) + kRelativeEpsilon);
            ++counted;
        }
        const double rmse = std::sqrt(squaredSum / static_cast<double>(counted));
        const double relativeMse = relativeSum / static_cast<double>(counted);
        std::cout << "render_beauty: vs " << options.compareExrPath << " -- linear RMSE " << rmse
                  << ", relMSE " << relativeMse << "\n";
        if (options.errorSpectrum) {
            reportErrorSpectrum(accumulated, *reference);
        }
    }

    const pathtracer::gfx::HdrImage png = displayImage(*renderer, options.aov, camera, options.exposureEv, passes);
    if (!pathtracer::gfx::writeDisplayPng(options.outPath, png)) {
        return EXIT_FAILURE;
    }
    std::cout << "render_beauty: wrote " << options.outPath << " (" << aovName << ", " << png.width
              << "x" << png.height << ", " << passes << " passes)\n";

    if (!options.comparePath.empty()) {
        const std::optional<Png16> written = readPng16(options.outPath);
        const std::optional<Png16> reference = readPng16(options.comparePath);
        if (!written || !reference) {
            return EXIT_FAILURE;
        }
        if (reference->width != written->width || reference->height != written->height || reference->channels != written->channels) {
            std::cerr << "render_beauty: --compare image is " << reference->width << "x" << reference->height << "x"
                      << reference->channels << ", this render is " << written->width << "x" << written->height << "x"
                      << written->channels << "\n";
            return EXIT_FAILURE;
        }
        int maxDelta = 0;
        double squaredSum = 0.0;
        // Signed mean alongside RMS: near-zero mean against non-zero RMS means light moved rather than appeared or vanished.
        double signedSum = 0.0;
        std::size_t differing = 0;
        for (std::size_t i = 0; i < written->codes.size(); ++i) {
            const int signedDelta = static_cast<int>(written->codes[i]) - static_cast<int>(reference->codes[i]);
            const int delta = std::abs(signedDelta);
            maxDelta = std::max(maxDelta, delta);
            squaredSum += static_cast<double>(delta) * delta;
            signedSum += signedDelta;
            differing += delta != 0 ? 1 : 0;
        }
        const double rms = std::sqrt(squaredSum / static_cast<double>(written->codes.size()));
        const double meanSigned = signedSum / static_cast<double>(written->codes.size());
        std::cout << "render_beauty: vs " << options.comparePath << " -- max channel delta " << maxDelta << "/"
                  << std::numeric_limits<std::uint16_t>::max() << ", RMS " << rms << ", mean signed " << meanSigned << ", "
                  << differing << "/" << written->codes.size() << " channels differ\n";
    }
    return EXIT_SUCCESS;
}
