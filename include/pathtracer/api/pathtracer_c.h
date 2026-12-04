#ifndef PATHTRACER_API_PATHTRACER_C_H
#define PATHTRACER_API_PATHTRACER_C_H

/* Flat C ABI over headless_renderer.h. One PtRenderer per thread, never shared; the caller allocates all output buffers and frees none. */

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque scene handle: one loaded scene, its BVH, its thread pool and its reusable framebuffers. */
typedef struct PtRenderer PtRenderer;

#define PT_OK 0
#define PT_ERROR 1
/* PtCamera is passed by value, so a caller built against a different layout must be caught rather than reading the fields as garbage. */
#define PT_ABI_VERSION 16
/* Lens projections, PtCamera.lens_projection: the pinhole, Kannala & Brandt's polynomial fisheye, the lat-long, and HEALPix. */
#define PT_LENS_RECTILINEAR 0
#define PT_LENS_FISHEYE_POLYNOMIAL 1
#define PT_LENS_OMNIDIRECTIONAL 2
#define PT_LENS_HEALPIX 3
/* PtCamera.pixel_lattice: pixel (x, y) at (x+0.5, y+0.5), or hexagonal (x+0.25+0.5*(y&1), (y+0.5)*sqrt(3)/2) column pitches. */
#define PT_LATTICE_SQUARE 0
#define PT_LATTICE_HEXAGONAL 1
/* Tri-state sentinel for the optional request fields: defer to the default rather than forcing on or off. Any other value is rejected. */
#define PT_DEFAULT (-1)

/* Loads scene_path and config/profile.json under asset_root (NULL: the build's); NULL on failure, reason in err to err_cap. */
PtRenderer* pt_renderer_open(const char* asset_root, const char* scene_path, char* err, int err_cap);
void pt_renderer_close(PtRenderer* renderer);

/* The AOV table, exposed so a caller never hardcodes a parallel copy of it. Ids are dense in [0, pt_aov_count). */
int pt_aov_count(void);
const char* pt_aov_name(int aov);
/* Exact, as pt_aov_name spells it: "bounceCount" resolves, "bounce-count" does not. -1 if unknown. */
int pt_aov_id(const char* name);
/* Channels the AOV carries, what pt_render writes per texel: 1 for depth or a scalar filter, 2 for UV or motion, 3 for radiance. */
int pt_aov_channels(int aov);
/* Non-zero if this AOV needs light transport, so a caller can tell which requests the `samples` field affects. */
int pt_aov_needs_samples(int aov);

/* PT_ABI_VERSION this library was built with: a caller compares it to its own header's and refuses to call on a mismatch. */
int pt_abi_version(void);

/* Rows of a PT_LATTICE_* lattice filling a frame height column pitches tall, pt_render's output rows; -1 if either is invalid. */
int pt_lattice_rows(int pixel_lattice, int height);

/* Pose, lens, exposure, lattice; aperture/shutter_seconds/iso set pt_display_encode's exposure (no depth of field). Ranges named. */
typedef struct {
    float position[3]; /* finite */
    float rotation_degrees[3]; /* finite; XYZ degrees as Rz*Ry*Rx, scene.json's convention, so -Z forward at rest */
    float film_back_mm[2]; /* sensor gate width, height; finite, > 0 */
    float focal_length_mm; /* finite, > 0 */
    /* 0 < near_clip < far_clip, near_clip finite; far_clip may be +inf, the unbounded ray. */
    float near_clip;
    float far_clip;
    float aperture; /* f-number; aperture, shutter_seconds and iso each finite, > 0, with a finite EV100 and display gain */
    float shutter_seconds;
    float iso;
    /* PT_LENS_*. Every AOV but denoised renders under every projection; G-buffer depth is distance along the primary ray. */
    int lens_projection;
    /* k1..k4 of r(theta) = focal_length_mm * (theta + k1*t^3 + k2*t^5 + k3*t^7 + k4*t^9), as OpenCV `fisheye` reports them. */
    float fisheye_coefficients[4];
    /* Full angle across the image circle; half it is the polynomial's domain. Must lie in (0, 360] whichever projection is selected. */
    float fisheye_field_of_view_degrees;
    /* PT_LATTICE_*. Hexagonal refuses denoised: OIDN is trained on square images. PT_LENS_HEALPIX takes square only. */
    int pixel_lattice;
    /* A compound-eye facet's full width at half maximum in [0, 360] degrees, replacing the film filter; 0 is the camera's filter. */
    float acceptance_angle_degrees;
    /* HEALPix order in [0, 10], Nside = 2^order, read whichever lens is selected: the healpix AOV's grid, and PT_LENS_HEALPIX's cells. */
    int healpix_order;
} PtCamera;

/* The profile's authored camera, image size, samplesPerPixel and bloomStrength -- the defaults a caller overrides one field at a time. */
void pt_renderer_default_camera(const PtRenderer* renderer, PtCamera* out);
int pt_renderer_default_width(const PtRenderer* renderer);
int pt_renderer_default_height(const PtRenderer* renderer);
int pt_renderer_default_samples(const PtRenderer* renderer);
float pt_renderer_default_bloom_strength(const PtRenderer* renderer);

/* Every light in the scene, any shape, 3 floats each in light_rotation_degrees. Every rotation is XYZ degrees as Rz*Ry*Rx, X first. */
int pt_renderer_light_count(const PtRenderer* renderer);
/* scene.json's authored model.rotation into out[3], the root pose a NULL root_rotation_degrees keeps. */
void pt_renderer_default_root_rotation(const PtRenderer* renderer, float* out);
/* scene.json's authored lights[i].rotation into out[3 * pt_renderer_light_count], in scene order. */
void pt_renderer_default_light_rotations(const PtRenderer* renderer, float* out);

typedef struct {
    PtCamera camera;
    /* The view motionVector measures motion from, either lens; NULL is camera itself, so motion reads exactly zero. */
    const PtCamera* previous_camera;
    /* The frame in column pitches, outputs pt_lattice_rows(lattice, height) rows; PT_DEFAULT both under PT_LENS_HEALPIX, its own film. */
    int width;
    int height;
    /* Path-traced passes at one sample each, averaged. Ignored by a request whose AOVs are all G-buffer-backed. */
    int samples;
    /* Fixes the sampler's scramble. The same seed and request reproduce the same floats exactly. */
    unsigned int seed;
    const int* aovs;
    int aov_count;
    /* Tri-state, PT_DEFAULT hides the sky: whether a camera miss returns environment radiance. Primary miss only; it unlights nothing. */
    int show_sky;
    /* Tri-state, PT_DEFAULT keeping the scene's authored environment.lightEnabled: whether the environment is a light at all. */
    int env_light_enabled;
    /* NULL keeps the authored model.rotation, else 3 floats. The lights turn with the root; a changed pose rebuilds the BVH. */
    const float* root_rotation_degrees;
    /* NULL keeps every authored lights[i].rotation, else 3 * pt_renderer_light_count floats, each light under the root. */
    const float* light_rotation_degrees;
    /* NULL keeps every authored light spectrum, else pt_renderer_light_count kelvin, each on that light's illuminant locus. */
    const float* light_temperature_kelvin;
    /* The environment map to world, background and lighting alike; all zero is the map unrotated. */
    float env_rotation_degrees[3];
    /* The viewer's glare on beauty and denoised, 0 = off: the fraction in [0, 1] its PSF scatters, on either lattice. */
    float bloom_strength;
    /* The viewer's colour fringe on beauty and denoised, 0 = off: R and B read at 1 -/+ aberration film scale, in [0, 1). */
    float aberration;
} PtRenderRequest;

/* Renders every AOV into out, parallel to aovs: width * rows * channels floats row-major; PT_LENS_HEALPIX's cells * channels NESTED. */
int pt_render(PtRenderer* renderer, const PtRenderRequest* request, float* const* out, char* err, int err_cap);

/* Linear cd/m^2 to 8-bit sRGB, the viewer's chain: gain is camera's exposure (1 if NULL) times 2^exposure_ev. Buffers hold w*h*3. */
int pt_display_encode(const float* rgb, int width, int height, const PtCamera* camera, float exposure_ev, int display_transform,
                      unsigned char* out, char* err, int err_cap);

/* PhysLight's display gain on luminance in cd/m^2, the viewer's exposure: pi t S / (C N^2), C = 312.5 (Langlands and Fascione v1.3). */
float pt_exposure_gain(float aperture, float shutter_seconds, float iso);
/* log2(aperture^2 / shutter_seconds * 100 / iso), the exposure value at ISO 100. */
float pt_ev100(float aperture, float shutter_seconds, float iso);
/* A reflected spot meter's EV100 for a luminance in cd/m^2 (ISO 2720, K = 12.5): equal to pt_ev100 where that exposure meters it. */
float pt_meter_ev100(float luminance);

/* Draws a w*h*channels image's cells over camera's frame onto out_w*out_h*channels, each texel its nearest pixel, as the viewer does. */
int pt_lattice_preview(const float* image, int width, int height, int channels, const PtCamera* camera, int out_width,
                       int out_height, float* out, char* err, int err_cap);

/* Cells of a HEALPix order, 12 * 4^order, the rows pt_render writes under PT_LENS_HEALPIX; -1 outside [0, 10]. */
int pt_healpix_cells(int order);
/* Unit centre directions of the 12 * 4^order NESTED cells into out[3 * cells], camera frame (right, up, forward), as pt_render maps. */
int pt_healpix_directions(int order, float* out, char* err, int err_cap);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif  /* PATHTRACER_API_PATHTRACER_C_H */
