// Correctness gate for the exported C ABI: links only libpathtracer_c and calls nothing but pathtracer_c.h, as a foreign caller does.

#include <algorithm>
#include <array>
#include <limits>
#include <numbers>
#include <numeric>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

#include "check.h"
#include "pathtracer/api/pathtracer_c.h"

extern "C" int ptHeaderAbiVersion(void);

namespace {

constexpr const char* kScene = "scenes/cornell.json";
// Small enough that a full request of every AOV stays a fast check; odd width so no row is a multiple of a vector width.
constexpr int kWidth = 17;
constexpr int kHeight = 9;
constexpr int kErrorCapacity = 512;
// Trailing guard floats per output buffer: a quiet NaN with a payload no renderer computes, compared bit for bit.
constexpr std::size_t kGuardCount = 64;
constexpr std::uint32_t kGuardBits = 0x7FC0BEEFU;
constexpr unsigned char kGuardByte = 0x5A;

// One scene per check, closed on scope exit: pt_renderer_close is the ABI's ownership contract.
struct OpenRenderer {
    PtRenderer* handle = nullptr;
    std::string error;

    OpenRenderer() {
        std::vector<char> err(kErrorCapacity, '\0');
        handle = pt_renderer_open(nullptr, kScene, err.data(), kErrorCapacity);
        error = err.data();
    }
    ~OpenRenderer() { pt_renderer_close(handle); }
    OpenRenderer(const OpenRenderer&) = delete;
    OpenRenderer& operator=(const OpenRenderer&) = delete;
    OpenRenderer(OpenRenderer&&) = delete;
    OpenRenderer& operator=(OpenRenderer&&) = delete;
};

// One AOV's output with kGuardCount guard floats past the extent pt_render may write.
struct GuardedBuffer {
    std::size_t extent;
    std::vector<float> storage;

    explicit GuardedBuffer(std::size_t floats) : extent(floats), storage(floats + kGuardCount, std::bit_cast<float>(kGuardBits)) {}

    [[nodiscard]] bool untouched(std::size_t from) const {
        return std::all_of(storage.begin() + static_cast<std::ptrdiff_t>(from), storage.end(),
                           [](float value) { return std::bit_cast<std::uint32_t>(value) == kGuardBits; });
    }
    [[nodiscard]] bool guardsIntact() const { return untouched(extent); }
    [[nodiscard]] bool allUntouched() const { return untouched(0); }
};

[[nodiscard]] PtRenderRequest makeRequest(const PtRenderer* renderer, const std::vector<int>& aovs, unsigned int seed) {
    PtRenderRequest request{};
    pt_renderer_default_camera(renderer, &request.camera);
    // Square, so every AOV renders, Denoised included, whatever the profile authors.
    request.camera.pixel_lattice = PT_LATTICE_SQUARE;
    request.previous_camera = nullptr;
    request.width = kWidth;
    request.height = kHeight;
    request.samples = 2;
    request.seed = seed;
    request.aovs = aovs.data();
    request.aov_count = static_cast<int>(aovs.size());
    request.show_sky = PT_DEFAULT;
    request.env_light_enabled = PT_DEFAULT;
    return request;
}

// rows is pt_lattice_rows of the request's lattice: kHeight on the square one, which makeRequest sets.
[[nodiscard]] std::vector<GuardedBuffer> makeOutputs(const std::vector<int>& aovs, int rows = kHeight) {
    std::vector<GuardedBuffer> outputs;
    outputs.reserve(aovs.size());
    for (const int aov : aovs) {
        outputs.emplace_back(static_cast<std::size_t>(kWidth) * static_cast<std::size_t>(rows) *
                             static_cast<std::size_t>(pt_aov_channels(aov)));
    }
    return outputs;
}

[[nodiscard]] std::vector<float*> pointersTo(std::vector<GuardedBuffer>& outputs) {
    std::vector<float*> pointers;
    pointers.reserve(outputs.size());
    for (GuardedBuffer& output : outputs) {
        pointers.push_back(output.storage.data());
    }
    return pointers;
}

[[nodiscard]] std::vector<int> everyAov() {
    std::vector<int> aovs(static_cast<std::size_t>(pt_aov_count()));
    for (std::size_t i = 0; i < aovs.size(); ++i) {
        aovs[i] = static_cast<int>(i);
    }
    return aovs;
}

[[nodiscard]] int beautyId() {
    return pt_aov_id("beauty");
}

// The macro a C caller compiles against and the value the loaded library reports must agree, or by-value structs are misread.
PT_CHECK(abi_version_matches_the_c_header, Fast, Exact) {
    ctx.plan(1);
    PT_EXPECT(ctx, pt_abi_version() == ptHeaderAbiVersion(),
              "library reports " + std::to_string(pt_abi_version()) + ", C header carries " + std::to_string(ptHeaderAbiVersion()));
}

// pt_lattice_rows is the frame height on square pixels, the nearest hexagonal row count otherwise, and -1 for an invalid input.
PT_CHECK(lattice_rows_size_the_outputs, Fast, Exact) {
    ctx.plan(3);
    PT_EXPECT(ctx, pt_lattice_rows(PT_LATTICE_SQUARE, kHeight) == kHeight, "square rows are not the frame height");
    PT_EXPECT(ctx, pt_lattice_rows(PT_LATTICE_HEXAGONAL, kHeight) == 10 && pt_lattice_rows(PT_LATTICE_HEXAGONAL, 32) == 37,
              "hexagonal rows are not round(height / (sqrt(3) / 2))");
    PT_EXPECT(ctx, pt_lattice_rows(2, kHeight) == -1 && pt_lattice_rows(PT_LATTICE_SQUARE, 0) == -1,
              "an unknown lattice or a zero height was not refused with -1");
}

// Ids are dense in [0, pt_aov_count): every name resolves back to its id, and anything outside answers with the documented sentinel.
PT_CHECK(aov_table_round_trips, Fast, Exact) {
    ctx.plan(3);
    const int count = pt_aov_count();
    std::string failures;
    for (int aov = 0; aov < count; ++aov) {
        const char* name = pt_aov_name(aov);
        const int channels = pt_aov_channels(aov);
        const int needsSamples = pt_aov_needs_samples(aov);
        if (name == nullptr || pt_aov_id(name) != aov || channels < 1 || channels > 3 || (needsSamples != 0 && needsSamples != 1)) {
            failures += " " + std::to_string(aov);
        }
    }
    PT_EXPECT(ctx, count > 0 && failures.empty(), "ids failing name, round trip, channel or needs-samples:" + failures);
    PT_EXPECT(ctx, pt_aov_name(-1) == nullptr && pt_aov_name(count) == nullptr && pt_aov_channels(-1) == -1 &&
                       pt_aov_channels(count) == -1 && pt_aov_needs_samples(-1) == 0 && pt_aov_needs_samples(count) == 0,
              "an out-of-range id must answer NULL, -1 and 0");
    PT_EXPECT(ctx, pt_aov_id(nullptr) == -1 && pt_aov_id("") == -1 && pt_aov_id("not an aov") == -1,
              "an unknown or null name must answer -1");
}

PT_CHECK(open_reports_null_and_missing_scenes, Fast, Exact) {
    ctx.plan(3);
    std::vector<char> err(kErrorCapacity, '\0');
    PT_EXPECT(ctx, pt_renderer_open(nullptr, nullptr, err.data(), kErrorCapacity) == nullptr && err[0] != '\0',
              "a null scene path must fail with a reason");
    err.assign(kErrorCapacity, '\0');
    PT_EXPECT(ctx, pt_renderer_open(nullptr, "scenes/missing.json", err.data(), kErrorCapacity) == nullptr && err[0] != '\0',
              "a missing scene must fail with a reason");
    PT_EXPECT(ctx, pt_renderer_open(nullptr, "scenes/missing.json", nullptr, 0) == nullptr &&
                       pt_renderer_open(nullptr, "scenes/missing.json", err.data(), 0) == nullptr,
              "a null or zero-capacity error buffer must still fail cleanly");
}

// err_cap bounds every write: the reason is truncated to err_cap - 1 bytes plus its NUL, and nothing past err_cap is touched.
PT_CHECK(error_buffer_is_truncated_and_terminated, Fast, Exact) {
    constexpr std::array<int, 3> kCapacities{1, 2, 8};
    ctx.plan(static_cast<int>(kCapacities.size()));
    for (const int capacity : kCapacities) {
        std::vector<char> err(static_cast<std::size_t>(capacity) + kGuardCount, static_cast<char>(kGuardByte));
        const PtRenderer* renderer = pt_renderer_open(nullptr, nullptr, err.data(), capacity);
        const std::size_t length = std::strlen(err.data());
        const bool guarded = std::all_of(err.begin() + capacity, err.end(),
                                         [](char byte) { return static_cast<unsigned char>(byte) == kGuardByte; });
        PT_EXPECT(ctx, renderer == nullptr && length == static_cast<std::size_t>(capacity - 1) && guarded,
                  "err_cap " + std::to_string(capacity) + ": reason length " + std::to_string(length) +
                      (guarded ? "" : ", wrote past err_cap"));
    }
}

// Every AOV in one request: each buffer is written to exactly width * height * channels floats, all finite, and not one float past.
PT_CHECK(render_writes_exactly_the_declared_extent, Slow, Exact) {
    ctx.plan(3);
    const OpenRenderer renderer;
    if (renderer.handle == nullptr) {
        PT_EXPECT(ctx, false, "scene load failed: " + renderer.error);
        PT_EXPECT(ctx, false, "skipped");
        PT_EXPECT(ctx, false, "skipped");
        return;
    }
    const std::vector<int> aovs = everyAov();
    std::vector<GuardedBuffer> outputs = makeOutputs(aovs);
    const std::vector<float*> pointers = pointersTo(outputs);
    const PtRenderRequest request = makeRequest(renderer.handle, aovs, 1);
    std::vector<char> err(kErrorCapacity, '\0');
    PT_EXPECT(ctx, pt_render(renderer.handle, &request, pointers.data(), err.data(), kErrorCapacity) == PT_OK,
              std::string("render failed: ") + err.data());
    std::string overrun;
    std::string nonFinite;
    const int snr = pt_aov_id("snr");
    for (std::size_t i = 0; i < aovs.size(); ++i) {
        const GuardedBuffer& output = outputs[i];
        if (!output.guardsIntact()) {
            overrun += std::string(" ") + pt_aov_name(aovs[i]);
        }
        // SNR's +inf is replicates agreeing exactly, its true value; the NaN guard still flags an unwritten texel.
        const bool admitsInfinity = aovs[i] == snr;
        if (!std::all_of(output.storage.begin(), output.storage.begin() + static_cast<std::ptrdiff_t>(output.extent),
                         [admitsInfinity](float value) {
                             return std::isfinite(value) || (admitsInfinity && value == std::numeric_limits<float>::infinity());
                         })) {
            nonFinite += std::string(" ") + pt_aov_name(aovs[i]);
        }
    }
    PT_EXPECT(ctx, overrun.empty(), "wrote past the declared extent:" + overrun);
    PT_EXPECT(ctx, nonFinite.empty(), "left a non-finite or unwritten texel:" + nonFinite);
}

// Every planar-film PT_LENS_* value renders finite Beauty and depth through the ABI alone; healpix_render_writes_nested_maps has the last.
PT_CHECK(render_accepts_every_lens_projection, Slow, Exact) {
    constexpr std::array<int, 3> kLenses{PT_LENS_RECTILINEAR, PT_LENS_FISHEYE_POLYNOMIAL, PT_LENS_OMNIDIRECTIONAL};
    ctx.plan(static_cast<int>(kLenses.size()));
    const OpenRenderer renderer;
    if (renderer.handle == nullptr) {
        for (std::size_t i = 0; i < kLenses.size(); ++i) {
            PT_EXPECT(ctx, false, "scene load failed: " + renderer.error);
        }
        return;
    }
    const std::vector<int> aovs{beautyId(), pt_aov_id("depth")};
    for (const int lens : kLenses) {
        std::vector<GuardedBuffer> outputs = makeOutputs(aovs);
        const std::vector<float*> pointers = pointersTo(outputs);
        PtRenderRequest request = makeRequest(renderer.handle, aovs, 1);
        request.camera.lens_projection = lens;
        std::vector<char> err(kErrorCapacity, '\0');
        const bool rendered = pt_render(renderer.handle, &request, pointers.data(), err.data(), kErrorCapacity) == PT_OK;
        const bool finite = std::all_of(outputs.begin(), outputs.end(), [](const GuardedBuffer& b) {
            return b.guardsIntact() && std::all_of(b.storage.begin(), b.storage.begin() + static_cast<std::ptrdiff_t>(b.extent),
                                                   [](float value) { return std::isfinite(value); });
        });
        PT_EXPECT(ctx, rendered && finite,
                  "lens_projection " + std::to_string(lens) + ": " + (rendered ? "non-finite output" : err.data()));
    }
}

// The healpix lens sizes its own film and writes 12 * 4^order cells in NESTED order: the healpix AOV's map is then its own index.
PT_CHECK(healpix_render_writes_nested_maps, Slow, Exact) {
    constexpr int kOrder = 2;
    ctx.plan(4);
    const OpenRenderer renderer;
    if (renderer.handle == nullptr) {
        for (int i = 0; i < 4; ++i) {
            PT_EXPECT(ctx, false, "scene load failed: " + renderer.error);
        }
        return;
    }
    const int cells = pt_healpix_cells(kOrder);
    const std::vector<int> aovs{beautyId(), pt_aov_id("depth"), pt_aov_id("healpix")};
    std::vector<GuardedBuffer> outputs;
    for (const int aov : aovs) {
        outputs.emplace_back(static_cast<std::size_t>(cells) * static_cast<std::size_t>(pt_aov_channels(aov)));
    }
    const std::vector<float*> pointers = pointersTo(outputs);
    PtRenderRequest request = makeRequest(renderer.handle, aovs, 1);
    request.camera.lens_projection = PT_LENS_HEALPIX;
    request.camera.healpix_order = kOrder;
    request.width = PT_DEFAULT;
    request.height = PT_DEFAULT;
    std::vector<char> err(kErrorCapacity, '\0');
    PT_EXPECT(ctx, pt_render(renderer.handle, &request, pointers.data(), err.data(), kErrorCapacity) == PT_OK,
              std::string("healpix render failed: ") + err.data());
    PT_EXPECT(ctx, std::all_of(outputs.begin(), outputs.end(), [](const GuardedBuffer& b) { return b.guardsIntact(); }),
              "wrote past cells * channels floats");
    PT_EXPECT(ctx, std::all_of(outputs[0].storage.begin(), outputs[0].storage.begin() + static_cast<std::ptrdiff_t>(outputs[0].extent),
                               [](float value) { return std::isfinite(value); }),
              "a beauty cell is non-finite or unwritten");
    bool identity = true;
    for (int cell = 0; cell < cells; ++cell) {
        identity = identity && outputs[2].storage[static_cast<std::size_t>(cell)] == static_cast<float>(cell);
    }
    PT_EXPECT(ctx, identity, "row p of the healpix map is not cell p, so the outputs are not in NESTED order");
}

// pt_healpix_cells sizes the maps, -1 outside [0, 10]; pt_healpix_directions writes unit vectors and refuses a bad order unwritten.
PT_CHECK(healpix_cells_and_directions, Fast, Exact) {
    ctx.plan(3);
    PT_EXPECT(ctx, pt_healpix_cells(0) == 12 && pt_healpix_cells(3) == 768 && pt_healpix_cells(10) == 12582912,
              "pt_healpix_cells is not 12 * 4^order");
    PT_EXPECT(ctx, pt_healpix_cells(-1) == -1 && pt_healpix_cells(11) == -1, "an order outside [0, 10] was not refused with -1");
    constexpr int kOrder = 3;
    GuardedBuffer directions(static_cast<std::size_t>(3 * pt_healpix_cells(kOrder)));
    std::vector<char> err(kErrorCapacity, '\0');
    bool unit = pt_healpix_directions(kOrder, directions.storage.data(), err.data(), kErrorCapacity) == PT_OK && directions.guardsIntact();
    for (std::size_t i = 0; unit && i < directions.extent; i += 3) {
        const float* d = directions.storage.data() + i;
        unit = std::abs(std::hypot(d[0], d[1], d[2]) - 1.0F) <= 4.0F * std::numeric_limits<float>::epsilon();
    }
    GuardedBuffer untouched(3);
    const bool refused = pt_healpix_directions(11, untouched.storage.data(), err.data(), kErrorCapacity) == PT_ERROR &&
                         pt_healpix_directions(kOrder, nullptr, err.data(), kErrorCapacity) == PT_ERROR && untouched.allUntouched();
    PT_EXPECT(ctx, unit && refused, std::string("directions are not unit vectors, or a bad call wrote: ") + err.data());
}

// Both PT_LATTICE_* values decode and render finite Beauty and depth through the ABI.
PT_CHECK(render_accepts_every_pixel_lattice, Slow, Exact) {
    constexpr std::array<int, 2> kLattices{PT_LATTICE_SQUARE, PT_LATTICE_HEXAGONAL};
    ctx.plan(static_cast<int>(kLattices.size()));
    const OpenRenderer renderer;
    if (renderer.handle == nullptr) {
        for (std::size_t i = 0; i < kLattices.size(); ++i) {
            PT_EXPECT(ctx, false, "scene load failed: " + renderer.error);
        }
        return;
    }
    const std::vector<int> aovs{beautyId(), pt_aov_id("depth")};
    for (const int lattice : kLattices) {
        // Every float of width x pt_lattice_rows written and no guard touched: the hexagonal frame's 10 rows, exactly.
        std::vector<GuardedBuffer> outputs = makeOutputs(aovs, pt_lattice_rows(lattice, kHeight));
        const std::vector<float*> pointers = pointersTo(outputs);
        PtRenderRequest request = makeRequest(renderer.handle, aovs, 1);
        request.camera.pixel_lattice = lattice;
        std::vector<char> err(kErrorCapacity, '\0');
        const bool rendered = pt_render(renderer.handle, &request, pointers.data(), err.data(), kErrorCapacity) == PT_OK;
        const bool finite = std::all_of(outputs.begin(), outputs.end(), [](const GuardedBuffer& b) {
            return b.guardsIntact() && std::all_of(b.storage.begin(), b.storage.begin() + static_cast<std::ptrdiff_t>(b.extent),
                                                   [](float value) { return std::isfinite(value); });
        });
        PT_EXPECT(ctx, rendered && finite,
                  "pixel_lattice " + std::to_string(lattice) + ": " + (rendered ? "non-finite output" : err.data()));
    }
}

// A rejected request returns PT_ERROR naming its field and writes no output float, so a caller's buffers stay what it put there.
PT_CHECK(render_rejects_invalid_requests_without_writing, Slow, Exact) {
    struct Case {
        const char* label;
        const char* reasonFragment;
        void (*mutate)(PtRenderRequest&, std::vector<float*>&);
    };
    // Static, so a captureless mutation can point the request at them; cornell has one light, so one triple is the full array.
    static const std::array<float, 3> kNanRotation{0.0F, std::numeric_limits<float>::quiet_NaN(), 0.0F};
    static const std::array<float, 3> kInfRotation{std::numeric_limits<float>::infinity(), 0.0F, 0.0F};
    // At 10 K Planck's law underflows at every visible wavelength: no luminance to normalise the light by.
    static const std::array<float, 1> kZeroKelvin{0.0F};
    static const std::array<float, 1> kColdKelvin{10.0F};
    // Denoised in Beauty's three-channel slot, so the request's buffers fit it: refused for its square-trained network before any write.
    static const std::array<int, 2> kDenoisedAovs{pt_aov_id("denoised"), pt_aov_id("depth")};
    const std::array<Case, 23> cases{{
        {"aov_count 0", "no AOVs", [](PtRenderRequest& r, std::vector<float*>&) { r.aov_count = 0; }},
        {"null aovs", "no AOVs", [](PtRenderRequest& r, std::vector<float*>&) { r.aovs = nullptr; }},
        {"show_sky 2", "show_sky", [](PtRenderRequest& r, std::vector<float*>&) { r.show_sky = 2; }},
        {"env_light_enabled 2", "env_light_enabled", [](PtRenderRequest& r, std::vector<float*>&) { r.env_light_enabled = 2; }},
        {"lens_projection 7", "lens_projection", [](PtRenderRequest& r, std::vector<float*>&) { r.camera.lens_projection = 7; }},
        {"lens_projection one past the last", "lens_projection",
         [](PtRenderRequest& r, std::vector<float*>&) { r.camera.lens_projection = PT_LENS_HEALPIX + 1; }},
        {"pixel_lattice 2", "pixel_lattice", [](PtRenderRequest& r, std::vector<float*>&) { r.camera.pixel_lattice = 2; }},
        {"acceptance_angle_degrees -1", "acceptance angle", [](PtRenderRequest& r, std::vector<float*>&) { r.camera.acceptance_angle_degrees = -1.0F; }},
        {"acceptance_angle_degrees 361", "acceptance angle", [](PtRenderRequest& r, std::vector<float*>&) { r.camera.acceptance_angle_degrees = 361.0F; }},
        {"hexagonal denoised", "trained on planar square images",
         [](PtRenderRequest& r, std::vector<float*>&) {
             r.camera.pixel_lattice = PT_LATTICE_HEXAGONAL;
             r.aovs = kDenoisedAovs.data();
         }},
        {"healpix with a width", "PT_DEFAULT", [](PtRenderRequest& r, std::vector<float*>&) { r.camera.lens_projection = PT_LENS_HEALPIX; }},
        {"healpix order 11", "HEALPix order",
         [](PtRenderRequest& r, std::vector<float*>&) {
             r.camera.lens_projection = PT_LENS_HEALPIX;
             r.camera.healpix_order = 11;
             r.width = r.height = PT_DEFAULT;
         }},
        {"healpix hexagonal", "must be square",
         [](PtRenderRequest& r, std::vector<float*>&) {
             r.camera.lens_projection = PT_LENS_HEALPIX;
             r.camera.pixel_lattice = PT_LATTICE_HEXAGONAL;
             r.width = r.height = PT_DEFAULT;
         }},
        {"healpix denoised", "HEALPix lens",
         [](PtRenderRequest& r, std::vector<float*>&) {
             r.camera.lens_projection = PT_LENS_HEALPIX;
             r.width = r.height = PT_DEFAULT;
             r.aovs = kDenoisedAovs.data();
         }},
        {"healpix bloom", "bloom and aberration",
         [](PtRenderRequest& r, std::vector<float*>&) {
             r.camera.lens_projection = PT_LENS_HEALPIX;
             r.width = r.height = PT_DEFAULT;
             r.bloom_strength = 0.5F;
         }},
        {"null out[1]", "output buffer 1", [](PtRenderRequest&, std::vector<float*>& p) { p[1] = nullptr; }},
        {"width 0", "resolution", [](PtRenderRequest& r, std::vector<float*>&) { r.width = 0; }},
        {"samples 0", "samples", [](PtRenderRequest& r, std::vector<float*>&) { r.samples = 0; }},
        {"NaN root rotation", "root rotation",
         [](PtRenderRequest& r, std::vector<float*>&) { r.root_rotation_degrees = kNanRotation.data(); }},
        {"infinite light rotation", "light rotation",
         [](PtRenderRequest& r, std::vector<float*>&) { r.light_rotation_degrees = kInfRotation.data(); }},
        {"zero light kelvin", "light kelvin",
         [](PtRenderRequest& r, std::vector<float*>&) { r.light_temperature_kelvin = kZeroKelvin.data(); }},
        {"light kelvin without visible luminance", "radiates no luminance",
         [](PtRenderRequest& r, std::vector<float*>&) { r.light_temperature_kelvin = kColdKelvin.data(); }},
        {"NaN environment rotation", "environment rotation",
         [](PtRenderRequest& r, std::vector<float*>&) { r.env_rotation_degrees[1] = std::numeric_limits<float>::quiet_NaN(); }},
    }};
    ctx.plan(static_cast<int>(cases.size()) + 2);
    const OpenRenderer renderer;
    if (renderer.handle == nullptr) {
        for (std::size_t i = 0; i < cases.size() + 2; ++i) {
            PT_EXPECT(ctx, false, "scene load failed: " + renderer.error);
        }
        return;
    }
    const std::vector<int> aovs{beautyId(), pt_aov_id("depth")};
    for (const Case& testCase : cases) {
        std::vector<GuardedBuffer> outputs = makeOutputs(aovs);
        std::vector<float*> pointers = pointersTo(outputs);
        PtRenderRequest request = makeRequest(renderer.handle, aovs, 1);
        testCase.mutate(request, pointers);
        std::vector<char> err(kErrorCapacity, '\0');
        const int status = pt_render(renderer.handle, &request, pointers.data(), err.data(), kErrorCapacity);
        const bool named = err[0] != '\0' && std::string_view(err.data()).find(testCase.reasonFragment) != std::string_view::npos;
        const bool untouched = std::all_of(outputs.begin(), outputs.end(), [](const GuardedBuffer& b) { return b.allUntouched(); });
        PT_EXPECT(ctx, status == PT_ERROR && named && untouched,
                  std::string(testCase.label) + ": status " + std::to_string(status) + ", reason '" + err.data() + "'" +
                      (untouched ? "" : ", wrote an output"));
    }
    const std::vector<int> beauty{beautyId()};
    std::vector<GuardedBuffer> outputs = makeOutputs(beauty);
    const std::vector<float*> pointers = pointersTo(outputs);
    const PtRenderRequest request = makeRequest(renderer.handle, beauty, 1);
    std::vector<char> err(kErrorCapacity, '\0');
    PT_EXPECT(ctx, pt_render(nullptr, &request, pointers.data(), err.data(), kErrorCapacity) == PT_ERROR && err[0] != '\0',
              "a null renderer must fail with a reason");
    err.assign(kErrorCapacity, '\0');
    PT_EXPECT(ctx, pt_render(renderer.handle, nullptr, pointers.data(), err.data(), kErrorCapacity) == PT_ERROR &&
                       pt_render(renderer.handle, &request, nullptr, err.data(), kErrorCapacity) == PT_ERROR && err[0] != '\0',
              "a null request or output array must fail with a reason");
}

// The authored pose reads back through the ABI, and passing it explicitly renders exactly what NULL renders; the environment turns.
PT_CHECK(pose_defaults_round_trip_through_the_abi, Slow, Exact) {
    ctx.plan(4);
    const OpenRenderer renderer;
    if (renderer.handle == nullptr) {
        for (int i = 0; i < 4; ++i) {
            PT_EXPECT(ctx, false, "scene load failed: " + renderer.error);
        }
        return;
    }
    const int lights = pt_renderer_light_count(renderer.handle);
    std::array<float, 3> root{};
    pt_renderer_default_root_rotation(renderer.handle, root.data());
    GuardedBuffer lightRotations(3 * static_cast<std::size_t>(lights));
    pt_renderer_default_light_rotations(renderer.handle, lightRotations.storage.data());
    // cornell.json authors its root unrotated and its one ceiling light at [-90, 0, 0].
    constexpr std::array<float, 3> kAuthoredRoot{0.0F, 0.0F, 0.0F};
    constexpr std::array<float, 3> kAuthoredLight{-90.0F, 0.0F, 0.0F};
    PT_EXPECT(ctx, lights == 1 && root == kAuthoredRoot && lightRotations.guardsIntact() &&
                       std::equal(kAuthoredLight.begin(), kAuthoredLight.end(), lightRotations.storage.begin()),
              "cornell's authored pose did not read back as one light, root [0, 0, 0] and light [-90, 0, 0]");

    const std::vector<int> beauty{beautyId()};
    const auto render = [&](const float* rootRotation, const float* lightRotation, float envYaw) {
        std::vector<GuardedBuffer> outputs = makeOutputs(beauty);
        const std::vector<float*> pointers = pointersTo(outputs);
        PtRenderRequest request = makeRequest(renderer.handle, beauty, 1);
        request.show_sky = 1;
        request.root_rotation_degrees = rootRotation;
        request.light_rotation_degrees = lightRotation;
        request.env_rotation_degrees[1] = envYaw;
        // The written extent only: the guard floats are a NaN pattern, which no float comparison calls equal to itself.
        const GuardedBuffer& written = outputs.front();
        return pt_render(renderer.handle, &request, pointers.data(), nullptr, 0) == PT_OK
                   ? std::vector<float>(written.storage.begin(), written.storage.begin() + static_cast<std::ptrdiff_t>(written.extent))
                   : std::vector<float>{};
    };
    const std::vector<float> authored = render(nullptr, nullptr, 0.0F);
    PT_EXPECT(ctx, !authored.empty(), "the authored render failed");
    PT_EXPECT(ctx, render(root.data(), lightRotations.storage.data(), 0.0F) == authored,
              "the authored pose passed explicitly differs from NULL");
    PT_EXPECT(ctx, render(nullptr, nullptr, 180.0F) != authored, "an environment turned half a turn changed nothing");
}

// An override is per request: a kelvin render recolours the light, and the next NULL request renders the authored colour bit for bit.
PT_CHECK(light_temperature_is_per_request, Slow, Exact) {
    ctx.plan(3);
    const OpenRenderer renderer;
    if (renderer.handle == nullptr) {
        for (int i = 0; i < 3; ++i) {
            PT_EXPECT(ctx, false, "scene load failed: " + renderer.error);
        }
        return;
    }
    const std::vector<int> beauty{beautyId()};
    const auto render = [&](const float* kelvin) {
        std::vector<GuardedBuffer> outputs = makeOutputs(beauty);
        const std::vector<float*> pointers = pointersTo(outputs);
        PtRenderRequest request = makeRequest(renderer.handle, beauty, 1);
        request.light_temperature_kelvin = kelvin;
        const GuardedBuffer& written = outputs.front();
        return pt_render(renderer.handle, &request, pointers.data(), nullptr, 0) == PT_OK
                   ? std::vector<float>(written.storage.begin(), written.storage.begin() + static_cast<std::ptrdiff_t>(written.extent))
                   : std::vector<float>{};
    };
    // cornell's one light is authored as LED-B3 (4103 K), so a 2856 K override differs from it.
    constexpr std::array<float, 1> kTungsten{2856.0F};
    const std::vector<float> authored = render(nullptr);
    const std::vector<float> tungsten = render(kTungsten.data());
    PT_EXPECT(ctx, !authored.empty() && !tungsten.empty(), "a render failed");
    PT_EXPECT(ctx, tungsten != authored, "a 2856 K override changed nothing");
    PT_EXPECT(ctx, render(nullptr) == authored, "NULL after an override did not restore the authored render");
}

// The seed is the sampler's scramble: the same request reproduces bit for bit, and another seed draws another estimate.
PT_CHECK(render_is_deterministic_and_seed_sensitive, Slow, Exact) {
    ctx.plan(2);
    const OpenRenderer renderer;
    if (renderer.handle == nullptr) {
        PT_EXPECT(ctx, false, "scene load failed: " + renderer.error);
        PT_EXPECT(ctx, false, "skipped");
        return;
    }
    const std::vector<int> beauty{beautyId()};
    int failedRenders = 0;
    const auto render = [&](unsigned int seed) {
        std::vector<GuardedBuffer> outputs = makeOutputs(beauty);
        const std::vector<float*> pointers = pointersTo(outputs);
        const PtRenderRequest request = makeRequest(renderer.handle, beauty, seed);
        failedRenders += pt_render(renderer.handle, &request, pointers.data(), nullptr, 0) == PT_OK ? 0 : 1;
        return outputs.front().storage;
    };
    const std::vector<float> first = render(1);
    const std::vector<float> repeat = render(1);
    PT_EXPECT(ctx, failedRenders == 0 && std::memcmp(first.data(), repeat.data(), first.size() * sizeof(float)) == 0,
              "the same seed must render and reproduce every float");
    PT_EXPECT(ctx, std::memcmp(first.data(), render(2).data(), first.size() * sizeof(float)) != 0,
              "a different seed must change the estimate");
}

// Every byte in [first, last) equals value.
[[nodiscard]] bool allBytes(std::vector<unsigned char>::const_iterator first, std::vector<unsigned char>::const_iterator last,
                            unsigned char value) {
    return std::all_of(first, last, [value](unsigned char byte) { return byte == value; });
}

// Writes exactly w*h*3 bytes, clamps both ends exactly, and rejects null buffers and empty extents without writing.
PT_CHECK(display_encode_boundary, Fast, Exact) {
    ctx.plan(4);
    constexpr int kW = 5;
    constexpr int kH = 3;
    constexpr auto kBytes = static_cast<std::ptrdiff_t>(kW * kH * 3);
    // Beyond the dither's one-code-value amplitude on either side, so the clamp alone decides the code.
    std::vector<float> rgb(static_cast<std::size_t>(kBytes), 4.0F);
    std::fill(rgb.begin(), rgb.begin() + (kBytes / 2), -1.0F);
    std::vector<unsigned char> out(static_cast<std::size_t>(kBytes) + kGuardCount, kGuardByte);
    std::vector<char> err(kErrorCapacity, '\0');
    PT_EXPECT(ctx, pt_display_encode(rgb.data(), kW, kH, nullptr, 0.0F, 0, out.data(), err.data(), kErrorCapacity) == PT_OK,
              std::string("encode failed: ") + err.data());
    PT_EXPECT(ctx, allBytes(out.begin(), out.begin() + (kBytes / 2), 0) && allBytes(out.begin() + (kBytes / 2), out.begin() + kBytes, 255),
              "-1 must encode to 0 and 4 to 255 exactly");
    PT_EXPECT(ctx, allBytes(out.begin() + kBytes, out.end(), kGuardByte), "wrote past width * height * 3 bytes");
    std::vector<unsigned char> untouched(static_cast<std::size_t>(kBytes), kGuardByte);
    const auto encode = [&](const float* in, int width, int height, unsigned char* to) {
        return pt_display_encode(in, width, height, nullptr, 0.0F, 1, to, err.data(), kErrorCapacity);
    };
    const bool rejected = encode(nullptr, kW, kH, untouched.data()) == PT_ERROR && encode(rgb.data(), kW, kH, nullptr) == PT_ERROR &&
                          encode(rgb.data(), 0, kH, untouched.data()) == PT_ERROR &&
                          encode(rgb.data(), kW, -1, untouched.data()) == PT_ERROR;
    PT_EXPECT(ctx, rejected && allBytes(untouched.begin(), untouched.end(), kGuardByte),
              "null buffers and non-positive extents must fail without writing");
}

// A camera's exposure gain times 2^ev is render_beauty's product: its bytes are a NULL-camera encode of the image pre-multiplied by it.
PT_CHECK(display_encode_applies_the_camera_exposure, Fast, Exact) {
    ctx.plan(4);
    constexpr int kW = 8;
    constexpr int kH = 2;
    constexpr std::size_t kCount = static_cast<std::size_t>(kW * kH * 3);
    PtCamera camera{};
    camera.film_back_mm[0] = 36.0F;
    camera.film_back_mm[1] = 24.0F;
    camera.focal_length_mm = 50.0F;
    camera.near_clip = 0.01F;
    camera.far_clip = 100.0F;
    camera.aperture = 2.8F;
    camera.shutter_seconds = 0.008F;
    camera.iso = 400.0F;
    camera.fisheye_field_of_view_degrees = 180.0F;
    // Luminances spanning the exposure's range, in cd/m^2: the camera brings each into display range.
    std::vector<float> rgb(kCount);
    for (std::size_t i = 0; i < kCount; ++i) {
        rgb[i] = 5.0F * static_cast<float>(i);
    }
    const float gain = pt_exposure_gain(camera.aperture, camera.shutter_seconds, camera.iso) * 2.0F;
    std::vector<float> premultiplied(kCount);
    std::transform(rgb.begin(), rgb.end(), premultiplied.begin(), [gain](float value) { return value * gain; });
    std::vector<unsigned char> exposed(kCount);
    std::vector<unsigned char> reference(kCount);
    std::vector<char> err(kErrorCapacity, '\0');
    const bool encoded = pt_display_encode(rgb.data(), kW, kH, &camera, 1.0F, 1, exposed.data(), err.data(), kErrorCapacity) == PT_OK &&
                         pt_display_encode(premultiplied.data(), kW, kH, nullptr, 0.0F, 1, reference.data(), err.data(),
                                           kErrorCapacity) == PT_OK;
    PT_EXPECT(ctx, encoded && exposed == reference, std::string("the camera's exposure is not the gain times 2^ev: ") + err.data());
    PtCamera invalid = camera;
    invalid.aperture = std::numeric_limits<float>::quiet_NaN();
    std::vector<unsigned char> untouched(kCount, kGuardByte);
    const bool rejected =
        pt_display_encode(rgb.data(), kW, kH, &invalid, 0.0F, 1, untouched.data(), err.data(), kErrorCapacity) == PT_ERROR;
    PT_EXPECT(ctx, rejected && std::string_view(err.data()).find("aperture") != std::string_view::npos &&
                       allBytes(untouched.begin(), untouched.end(), kGuardByte),
              std::string("an invalid camera must fail by name without writing: ") + err.data());
    // f/16, 1/128 s, ISO 100 is EV100 15 exactly, and a K = 12.5 meter reads 4096 cd/m^2 there.
    PT_EXPECT(ctx, pt_ev100(16.0F, 1.0F / 128.0F, 100.0F) == 15.0F && pt_meter_ev100(4096.0F) == 15.0F,
              "pt_ev100 or pt_meter_ev100 misses sunny 16's EV100 15");
    // PhysLight's pi t S / (C N^2) at C = 312.5 (Langlands and Fascione, v1.3 eq 2.7).
    const double expected = std::numbers::pi * 0.008 * 400.0 / (312.5 * 2.8 * 2.8);
    PT_EXPECT(ctx, std::abs(pt_exposure_gain(2.8F, 0.008F, 400.0F) - expected) <= 4e-6 * expected,
              "pt_exposure_gain at f/2.8, 1/125 s, ISO 400 departs from pi t S / (C N^2)");
}

// One texel per square pixel copies through exactly and no further; null buffers, empty extents and unknown lattices write nothing.
PT_CHECK(lattice_preview_boundary, Fast, Exact) {
    ctx.plan(3);
    constexpr int kW = 5;
    constexpr int kH = 3;
    constexpr int kC = 2;
    constexpr auto kFloats = static_cast<std::size_t>(kW * kH * kC);
    std::vector<float> image(kFloats);
    std::iota(image.begin(), image.end(), 0.0F);
    const PtCamera camera{};
    PtCamera triangular{};
    triangular.pixel_lattice = 2;
    std::vector<char> err(kErrorCapacity, '\0');
    const auto preview = [&](const float* in, int width, const PtCamera* view, float* to) {
        return pt_lattice_preview(in, width, kH, kC, view, kW, kH, to, err.data(), kErrorCapacity);
    };
    GuardedBuffer out(kFloats);
    const bool copied = preview(image.data(), kW, &camera, out.storage.data()) == PT_OK &&
                        std::equal(image.begin(), image.end(), out.storage.begin());
    PT_EXPECT(ctx, copied, std::string("a square preview at one texel per pixel must be the image: ") + err.data());
    PT_EXPECT(ctx, out.guardsIntact(), "wrote past out_width * out_height * channels floats");
    GuardedBuffer untouched(kFloats);
    float* to = untouched.storage.data();
    const bool rejected = preview(nullptr, kW, &camera, to) == PT_ERROR && preview(image.data(), kW, nullptr, to) == PT_ERROR &&
                          preview(image.data(), kW, &camera, nullptr) == PT_ERROR && preview(image.data(), 0, &camera, to) == PT_ERROR &&
                          preview(image.data(), kW, &triangular, to) == PT_ERROR;
    PT_EXPECT(ctx, rejected && untouched.allUntouched(), "null buffers, empty extents and unknown lattices must fail without writing");
}

// Every handle-taking query is defined on NULL, so a caller's failed open never turns a cleanup path into a crash.
PT_CHECK(close_and_queries_accept_null, Fast, Exact) {
    ctx.plan(3);
    pt_renderer_close(nullptr);
    PtCamera camera{};
    camera.focal_length_mm = 1.0F;
    pt_renderer_default_camera(nullptr, &camera);
    PT_EXPECT(ctx, camera.focal_length_mm == 1.0F, "a null renderer must leave the camera untouched");
    PT_EXPECT(ctx, pt_renderer_default_width(nullptr) == 0 && pt_renderer_default_height(nullptr) == 0,
              "a null renderer has no size");
    PT_EXPECT(ctx, pt_renderer_default_samples(nullptr) == 0 && pt_renderer_default_bloom_strength(nullptr) == 0.0F,
              "a null renderer has no sampling or bloom default");
}

}  // namespace

PT_CHECK_MAIN("c_abi")
