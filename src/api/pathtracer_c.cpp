#include "pathtracer/api/pathtracer_c.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <glm/glm.hpp>
#include <glm/gtc/type_ptr.hpp>

#include "pathtracer/api/headless_renderer.h"
#include "pathtracer/debug/aov.h"
#include "pathtracer/gfx/ocio_cpu_transform.h"
#include "pathtracer/gfx/pixel_lattice.h"
#include "pathtracer/scene/healpix.h"
#include "pathtracer/scene/lens.h"

namespace {

using pathtracer::api::HeadlessRenderer;
using pathtracer::debug::AovId;

// Every entry point is noexcept at the boundary: an exception crossing into ctypes is UB, so each is caught and reported through err.
void writeError(char* err, int errCap, const std::string& message) {
    if (err == nullptr || errCap <= 0) {
        return;
    }
    const auto length = std::min(message.size(), static_cast<std::size_t>(errCap - 1));
    std::memcpy(err, message.data(), length);
    err[length] = '\0';
}

[[nodiscard]] bool validAov(int aov) {
    return aov >= 0 && aov < static_cast<int>(AovId::Count);
}

// A boundary value, so anything outside the three the ABI defines is rejected rather than coerced to on or off.
[[nodiscard]] bool toOptionalBool(int triState, const char* field, std::optional<bool>& out, std::string& error) {
    if (triState == PT_DEFAULT) { out = std::nullopt; return true; }
    if (triState == 0 || triState == 1) { out = triState != 0; return true; }
    error = std::string(field) + " must be PT_DEFAULT, 0 or 1, got " + std::to_string(triState);
    return false;
}

// Decode only: an unknown projection or lattice has no enum to coerce to; ranges are Camera::validate's, run by HeadlessRenderer::render.
[[nodiscard]] std::optional<pathtracer::scene::Camera> toCamera(const PtCamera& camera, std::string& error) {
    pathtracer::scene::Lens lens;
    if (camera.lens_projection == PT_LENS_RECTILINEAR) {
        lens.projection = pathtracer::scene::LensProjection::Rectilinear;
    } else if (camera.lens_projection == PT_LENS_FISHEYE_POLYNOMIAL) {
        lens.projection = pathtracer::scene::LensProjection::FisheyePolynomial;
    } else if (camera.lens_projection == PT_LENS_OMNIDIRECTIONAL) {
        lens.projection = pathtracer::scene::LensProjection::Omnidirectional;
    } else if (camera.lens_projection == PT_LENS_HEALPIX) {
        lens.projection = pathtracer::scene::LensProjection::Healpix;
    } else {
        error = "lens_projection must be PT_LENS_RECTILINEAR, PT_LENS_FISHEYE_POLYNOMIAL, PT_LENS_OMNIDIRECTIONAL or PT_LENS_HEALPIX, got " +
                std::to_string(camera.lens_projection);
        return std::nullopt;
    }
    lens.healpixOrder = camera.healpix_order;
    for (std::size_t i = 0; i < lens.radialCoefficients.size(); ++i) {
        lens.radialCoefficients[i] = camera.fisheye_coefficients[i];
    }
    lens.maxFieldOfViewDegrees = camera.fisheye_field_of_view_degrees;
    pathtracer::gfx::PixelLattice lattice{};
    if (camera.pixel_lattice == PT_LATTICE_SQUARE) {
        lattice = pathtracer::gfx::PixelLattice::Square;
    } else if (camera.pixel_lattice == PT_LATTICE_HEXAGONAL) {
        lattice = pathtracer::gfx::PixelLattice::Hexagonal;
    } else {
        error = "pixel_lattice must be PT_LATTICE_SQUARE or PT_LATTICE_HEXAGONAL, got " + std::to_string(camera.pixel_lattice);
        return std::nullopt;
    }
    return pathtracer::scene::Camera{
        glm::make_vec3(camera.position),
        glm::make_vec3(camera.rotation_degrees),
        pathtracer::scene::Camera::FilmBack{camera.film_back_mm[0], camera.film_back_mm[1]},
        camera.focal_length_mm,
        camera.near_clip,
        camera.far_clip,
        camera.aperture,
        camera.shutter_seconds,
        camera.iso,
        lens,
        lattice,
        camera.acceptance_angle_degrees};
}

// NULL keeps the authored lights, so it decodes to nullopt; otherwise one XYZ triple per scene light, in scene order.
[[nodiscard]] std::optional<std::vector<glm::vec3>> toLightRotations(const float* xyz, std::size_t lightCount) {
    if (xyz == nullptr) {
        return std::nullopt;
    }
    std::vector<glm::vec3> rotations;
    rotations.reserve(lightCount);
    for (std::size_t i = 0; i < lightCount; ++i) {
        rotations.push_back(glm::make_vec3(xyz + (3 * i)));
    }
    return rotations;
}

[[nodiscard]] std::optional<std::vector<AovId>> toAovs(const PtRenderRequest& request, std::string& error) {
    if (request.aovs == nullptr || request.aov_count <= 0) {
        error = "no AOVs requested";
        return std::nullopt;
    }
    std::vector<AovId> aovs;
    aovs.reserve(static_cast<std::size_t>(request.aov_count));
    for (int i = 0; i < request.aov_count; ++i) {
        if (!validAov(request.aovs[i])) {
            error = "AOV id " + std::to_string(request.aovs[i]) + " is out of range";
            return std::nullopt;
        }
        aovs.push_back(static_cast<AovId>(request.aovs[i]));
    }
    return aovs;
}

// The healpix lens's frame is its own film, so the caller names none and this boundary sizes it once the order is in range.
[[nodiscard]] std::optional<glm::ivec2> toFrame(const PtRenderRequest& request, const pathtracer::scene::Camera& camera,
                                                std::string& error) {
    const glm::ivec2 frame(request.width, request.height);
    if (camera.lens().projection != pathtracer::scene::LensProjection::Healpix) {
        return frame;
    }
    if (frame != glm::ivec2(PT_DEFAULT)) {
        error = "width and height must be PT_DEFAULT under PT_LENS_HEALPIX, whose film its order sizes";
        return std::nullopt;
    }
    if (!camera.validate(error)) {
        return std::nullopt;
    }
    return camera.frameSize(frame.x, frame.y);
}

// The request decoded in ABI order, error naming the first bad field; every range follows in render(), after every decode.
[[nodiscard]] std::optional<HeadlessRenderer::Request> decodeRequest(const PtRenderRequest& request, float* const* out,
                                                                     std::size_t lightCount, std::string& error) {
    std::optional<std::vector<AovId>> aovs = toAovs(request, error);
    if (!aovs.has_value()) {
        return std::nullopt;
    }
    std::optional<bool> envLightEnabled;
    std::optional<bool> showSky;
    if (!toOptionalBool(request.env_light_enabled, "env_light_enabled", envLightEnabled, error) ||
        !toOptionalBool(request.show_sky, "show_sky", showSky, error)) {
        return std::nullopt;
    }
    const std::optional<pathtracer::scene::Camera> camera = toCamera(request.camera, error);
    if (!camera.has_value()) {
        return std::nullopt;
    }
    std::optional<pathtracer::scene::Camera> previousCamera;
    if (request.previous_camera != nullptr) {
        previousCamera = toCamera(*request.previous_camera, error);
        if (!previousCamera.has_value()) {
            error = "previous_camera: " + error;
            return std::nullopt;
        }
    }
    for (int i = 0; i < request.aov_count; ++i) {
        if (out[i] == nullptr) {
            error = "output buffer " + std::to_string(i) + " is null";
            return std::nullopt;
        }
    }
    const std::optional<glm::ivec2> frame = toFrame(request, *camera, error);
    if (!frame.has_value()) {
        return std::nullopt;
    }
    return HeadlessRenderer::Request{
        .camera = *camera,
        .previousCamera = previousCamera,
        .width = frame->x,
        .height = frame->y,
        .samples = request.samples,
        .scrambleSeed = request.seed,
        .aovs = std::move(*aovs),
        .envLightEnabled = envLightEnabled,
        .showSky = showSky,
        .rootRotationDegrees = request.root_rotation_degrees != nullptr
                                   ? std::optional(glm::make_vec3(request.root_rotation_degrees))
                                   : std::nullopt,
        .lightRotationsDegrees = toLightRotations(request.light_rotation_degrees, lightCount),
        .lightKelvins = request.light_temperature_kelvin != nullptr
                            ? std::optional(std::vector<float>(request.light_temperature_kelvin, request.light_temperature_kelvin + lightCount))
                            : std::nullopt,
        .envRotationDegrees = glm::make_vec3(request.env_rotation_degrees),
        .displayOptics = {.aberration = request.aberration, .bloomStrength = request.bloom_strength},
    };
}

}  // namespace

extern "C" {

PtRenderer* pt_renderer_open(const char* asset_root, const char* scene_path, char* err, int err_cap) {
    try {
        if (scene_path == nullptr) {
            writeError(err, err_cap, "scene_path is null");
            return nullptr;
        }
        const std::string assetRoot = asset_root != nullptr ? asset_root : ASSET_ROOT_DIR;
        std::string error;
        std::unique_ptr<HeadlessRenderer> renderer = HeadlessRenderer::open(assetRoot, scene_path, error);
        if (!renderer) {
            writeError(err, err_cap, error);
            return nullptr;
        }
        return reinterpret_cast<PtRenderer*>(renderer.release());
    } catch (const std::exception& e) {
        writeError(err, err_cap, e.what());
        return nullptr;
    } catch (...) {
        writeError(err, err_cap, "unknown error opening scene");
        return nullptr;
    }
}

void pt_renderer_close(PtRenderer* renderer) {
    // Raw delete is the C ABI's ownership contract: pt_renderer_open released a unique_ptr into the caller's hands.

    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory)
    delete reinterpret_cast<HeadlessRenderer*>(renderer);
}

int pt_aov_count(void) { return static_cast<int>(AovId::Count); }

const char* pt_aov_name(int aov) {
    return validAov(aov) ? pathtracer::debug::kAovNames[aov] : nullptr;
}

int pt_aov_id(const char* name) {
    if (name == nullptr) {
        return -1;
    }
    const AovId aov = pathtracer::debug::aovIdFromName(name);
    return aov == AovId::Count ? -1 : static_cast<int>(aov);
}

int pt_aov_channels(int aov) {
    return validAov(aov) ? pathtracer::debug::aovChannels(static_cast<AovId>(aov)) : -1;
}

int pt_aov_needs_samples(int aov) {
    return validAov(aov) && pathtracer::debug::aovNeedsLightTransport(static_cast<AovId>(aov)) ? 1 : 0;
}

void pt_renderer_default_camera(const PtRenderer* renderer, PtCamera* out) {
    if (renderer == nullptr || out == nullptr) {
        return;
    }
    const pathtracer::scene::Camera& camera =
        reinterpret_cast<const HeadlessRenderer*>(renderer)->defaultCamera();
    const glm::vec3 position = camera.position();
    const pathtracer::scene::Camera::FilmBack filmBack = camera.filmBack();
    out->position[0] = position.x;
    out->position[1] = position.y;
    out->position[2] = position.z;
    const glm::vec3 rotation = camera.rotationDegrees();
    std::copy_n(glm::value_ptr(rotation), 3, out->rotation_degrees);
    out->film_back_mm[0] = filmBack.widthMm;
    out->film_back_mm[1] = filmBack.heightMm;
    out->focal_length_mm = camera.focalLengthMm();
    out->near_clip = camera.nearClip();
    out->far_clip = camera.farClip();
    out->aperture = camera.aperture();
    out->shutter_seconds = camera.shutterSeconds();
    out->iso = camera.iso();
    const pathtracer::scene::Lens lens = camera.lens();
    // The outbound write is a cast, so the ABI's constants and the enum are asserted equal rather than re-mapped by hand.
    static_assert(static_cast<int>(pathtracer::scene::LensProjection::Rectilinear) == PT_LENS_RECTILINEAR &&
                      static_cast<int>(pathtracer::scene::LensProjection::FisheyePolynomial) == PT_LENS_FISHEYE_POLYNOMIAL &&
                      static_cast<int>(pathtracer::scene::LensProjection::Omnidirectional) == PT_LENS_OMNIDIRECTIONAL &&
                      static_cast<int>(pathtracer::scene::LensProjection::Healpix) == PT_LENS_HEALPIX,
                  "PT_LENS_* must stay index-parallel with LensProjection");
    out->lens_projection = static_cast<int>(lens.projection);
    for (std::size_t i = 0; i < lens.radialCoefficients.size(); ++i) {
        out->fisheye_coefficients[i] = lens.radialCoefficients[i];
    }
    out->fisheye_field_of_view_degrees = lens.maxFieldOfViewDegrees;
    out->healpix_order = lens.healpixOrder;
    static_assert(static_cast<int>(pathtracer::gfx::PixelLattice::Square) == PT_LATTICE_SQUARE &&
                      static_cast<int>(pathtracer::gfx::PixelLattice::Hexagonal) == PT_LATTICE_HEXAGONAL,
                  "PT_LATTICE_* must stay index-parallel with PixelLattice");
    out->pixel_lattice = static_cast<int>(camera.pixelLattice());
    out->acceptance_angle_degrees = camera.acceptanceAngleDegrees();
}

int pt_abi_version(void) {
    return PT_ABI_VERSION;
}

int pt_lattice_rows(int pixel_lattice, int height) {
    if ((pixel_lattice != PT_LATTICE_SQUARE && pixel_lattice != PT_LATTICE_HEXAGONAL) || height < 1) {
        return -1;
    }
    return pathtracer::gfx::latticeRows(static_cast<pathtracer::gfx::PixelLattice>(pixel_lattice), height);
}

int pt_renderer_default_width(const PtRenderer* renderer) {
    return renderer == nullptr ? 0 : reinterpret_cast<const HeadlessRenderer*>(renderer)->defaultWidth();
}

int pt_renderer_default_height(const PtRenderer* renderer) {
    return renderer == nullptr ? 0 : reinterpret_cast<const HeadlessRenderer*>(renderer)->defaultHeight();
}

int pt_renderer_default_samples(const PtRenderer* renderer) {
    return renderer == nullptr ? 0 : reinterpret_cast<const HeadlessRenderer*>(renderer)->defaultSamples();
}

float pt_renderer_default_bloom_strength(const PtRenderer* renderer) {
    return renderer == nullptr ? 0.0F : reinterpret_cast<const HeadlessRenderer*>(renderer)->defaultBloomStrength();
}

int pt_renderer_light_count(const PtRenderer* renderer) {
    return renderer == nullptr ? 0 : static_cast<int>(reinterpret_cast<const HeadlessRenderer*>(renderer)->scene().lights.size());
}

void pt_renderer_default_root_rotation(const PtRenderer* renderer, float* out) {
    if (renderer == nullptr || out == nullptr) {
        return;
    }
    const glm::vec3& rotation = reinterpret_cast<const HeadlessRenderer*>(renderer)->scene().model.rotation;
    std::copy_n(glm::value_ptr(rotation), 3, out);
}

void pt_renderer_default_light_rotations(const PtRenderer* renderer, float* out) {
    if (renderer == nullptr || out == nullptr) {
        return;
    }
    for (const pathtracer::config::LightConfig& light : reinterpret_cast<const HeadlessRenderer*>(renderer)->scene().lights) {
        out = std::copy_n(glm::value_ptr(light.rotation), 3, out);
    }
}

int pt_render(PtRenderer* renderer, const PtRenderRequest* request, float* const* out, char* err,
              int err_cap) {
    try {
        if (renderer == nullptr || request == nullptr || out == nullptr) {
            writeError(err, err_cap, "null renderer, request or output");
            return PT_ERROR;
        }
        std::string error;
        auto* const headless = reinterpret_cast<HeadlessRenderer*>(renderer);
        const std::optional<HeadlessRenderer::Request> internal =
            decodeRequest(*request, out, headless->scene().lights.size(), error);
        if (!internal.has_value()) {
            writeError(err, err_cap, error);
            return PT_ERROR;
        }
        const std::span<float* const> outputs(out, static_cast<std::size_t>(request->aov_count));
        if (!headless->render(*internal, outputs, error)) {
            writeError(err, err_cap, error);
            return PT_ERROR;
        }
        return PT_OK;
    } catch (const std::exception& e) {
        writeError(err, err_cap, e.what());
        return PT_ERROR;
    } catch (...) {
        writeError(err, err_cap, "unknown error during render");
        return PT_ERROR;
    }
}

int pt_display_encode(const float* rgb, int width, int height, const PtCamera* camera, float exposure_ev, int display_transform,
                      unsigned char* out, char* err, int err_cap) {
    try {
        if (rgb == nullptr || out == nullptr) {
            writeError(err, err_cap, "null input or output buffer");
            return PT_ERROR;
        }
        if (width <= 0 || height <= 0) {
            writeError(err, err_cap, "resolution must be positive");
            return PT_ERROR;
        }
        float cameraGain = 1.0F;
        if (camera != nullptr) {
            std::string error;
            const auto decoded = toCamera(*camera, error);
            if (!decoded || !decoded->validate(error)) {
                writeError(err, err_cap, "camera: " + error);
                return PT_ERROR;
            }
            cameraGain = decoded->exposureGain();
        }
        const auto count = static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3;
        // Caller-driven with no AOV context, so the map stays a scalar photographic gain with no offset: render_beauty's product.
        pathtracer::gfx::encodeForDisplay(std::span<const float>(rgb, count), width, height, glm::vec3(cameraGain * std::pow(2.0F, exposure_ev)),
                                          display_transform != 0, glm::vec3(0.0F), std::span<unsigned char>(out, count));
        return PT_OK;
    } catch (const std::exception& e) {
        writeError(err, err_cap, e.what());
        return PT_ERROR;
    } catch (...) {
        writeError(err, err_cap, "unknown error during display encode");
        return PT_ERROR;
    }
}

float pt_exposure_gain(float aperture, float shutter_seconds, float iso) {
    return pathtracer::scene::Camera::exposureGain(aperture, shutter_seconds, iso);
}

float pt_ev100(float aperture, float shutter_seconds, float iso) {
    return pathtracer::scene::Camera::ev100(aperture, shutter_seconds, iso);
}

float pt_meter_ev100(float luminance) {
    return pathtracer::scene::Camera::meterEv100(luminance);
}

int pt_lattice_preview(const float* image, int width, int height, int channels, const PtCamera* camera, int out_width,
                       int out_height, float* out, char* err, int err_cap) {
    try {
        if (image == nullptr || camera == nullptr || out == nullptr) {
            writeError(err, err_cap, "null image, camera or output buffer");
            return PT_ERROR;
        }
        if (width <= 0 || height <= 0 || channels <= 0 || out_width <= 0 || out_height <= 0) {
            writeError(err, err_cap, "extents and channel count must be positive");
            return PT_ERROR;
        }
        std::string error;
        const auto decoded = toCamera(*camera, error);
        if (!decoded) {
            writeError(err, err_cap, error);
            return PT_ERROR;
        }
        const auto lattice = decoded->pixelLattice();
        const bool wraps = pathtracer::scene::wrapsHorizontally(decoded->lens().projection);
        const glm::vec2 filmPerTexel = pathtracer::gfx::frameExtent(lattice, width, height) / glm::vec2(out_width, out_height);
        const auto stride = static_cast<std::size_t>(channels);
        const auto columns = static_cast<std::size_t>(width);
        float* to = out;
        for (int y = 0; y < out_height; ++y) {
            for (int x = 0; x < out_width; ++x, to += stride) {
                const glm::vec2 film = (glm::vec2(static_cast<float>(x), static_cast<float>(y)) + 0.5F) * filmPerTexel;
                const glm::ivec2 pixel = pathtracer::gfx::nearestPixel(lattice, film, width, height, wraps);
                const std::size_t source = (static_cast<std::size_t>(pixel.y) * columns) + static_cast<std::size_t>(pixel.x);
                std::copy_n(image + (source * stride), stride, to);
            }
        }
        return PT_OK;
    } catch (const std::exception& e) {
        writeError(err, err_cap, e.what());
        return PT_ERROR;
    } catch (...) {
        writeError(err, err_cap, "unknown error during lattice preview");
        return PT_ERROR;
    }
}

int pt_healpix_cells(int order) {
    return order < 0 || order > pathtracer::scene::kMaxHealpixOrder ? -1 : pathtracer::scene::healpixCells(order);
}

int pt_healpix_directions(int order, float* out, char* err, int err_cap) {
    try {
        if (out == nullptr) {
            writeError(err, err_cap, "null output buffer");
            return PT_ERROR;
        }
        const int cells = pt_healpix_cells(order);
        if (cells < 0) {
            writeError(err, err_cap, "order must lie in [0, " + std::to_string(pathtracer::scene::kMaxHealpixOrder) + "], got " +
                                         std::to_string(order));
            return PT_ERROR;
        }
        const pathtracer::scene::HealpixGrid grid(order);
        for (int cell = 0; cell < cells; ++cell) {
            const glm::vec3 centre = grid.centre(cell);
            out = std::copy_n(glm::value_ptr(centre), 3, out);
        }
        return PT_OK;
    } catch (const std::exception& e) {
        writeError(err, err_cap, e.what());
        return PT_ERROR;
    } catch (...) {
        writeError(err, err_cap, "unknown error listing HEALPix directions");
        return PT_ERROR;
    }
}

}  // extern "C"
