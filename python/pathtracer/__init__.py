"""Headless access to the PATHTRACER renderer, returning AOVs as numpy arrays.

    >>> from pathtracer import Renderer
    >>> renderer = Renderer("scenes/cornell.json")
    >>> frame = renderer.render(width=256, height=256, samples=64, aovs=("beauty", "depth", "normal"))
    >>> frame["beauty"].shape
    (256, 256, 3)

Values are scene-referred linear, unclamped, with no display transform applied: what a model should train on, not
what a monitor should show. Radiance AOVs are photometric, their luminance in cd/m^2. The viewer's lens optics, bloom and
colour fringing, are off unless ``render`` asks for them. Pass one through ``display_encode(image, camera=...)`` for a
picture that matches the viewer, or use ``render_beauty --out`` to write one from the CLI. ``meter_ev100`` reads a luminance
as a spot meter would. ``lattice_preview`` draws a hexagonal render's cells as the viewer does. The ``"healpix"`` lens returns
HEALPix maps in NESTED order, which healpy reads directly; ``healpix_directions`` gives their cells' camera-frame centres.

Arrays are C-contiguous float32, so ``torch.from_numpy(frame["beauty"])`` shares memory with no copy, leaving one
explicit ``.to(device)``.
"""

from __future__ import annotations

import ctypes
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from . import _ffi

__all__ = [
    "AOVS",
    "Camera",
    "Renderer",
    "aov_channels",
    "aov_needs_samples",
    "display_encode",
    "healpix_directions",
    "lattice_preview",
    "meter_ev100",
]

_LIB = _ffi.load_library()

#: Every AOV the renderer can produce, in its own order. Read from the library, so Python cannot hold a stale copy.
AOVS: tuple[str, ...] = tuple(
    _LIB.pt_aov_name(index).decode() for index in range(_LIB.pt_aov_count())
)


def _aov_id(name: str) -> int:
    # int() rather than a cast: ctypes types every foreign return as Any, and _ffi's restype is what makes this an int.
    identifier = int(_LIB.pt_aov_id(name.encode()))
    if identifier < 0:
        raise ValueError(f"unknown AOV {name!r}; known AOVs are: {', '.join(AOVS)}")
    return identifier


def _float_array(values: Sequence[float] | Sequence[Sequence[float]], shape: tuple[int, ...], name: str) -> np.ndarray:
    array = np.ascontiguousarray(values, dtype=np.float32)
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {array.shape}")
    return array


def aov_channels(name: str) -> int:
    """Channels this AOV carries: 1 for a depth or filter response, 2 for UV and motion, 3 for radiance and vectors."""
    return int(_LIB.pt_aov_channels(_aov_id(name)))


def aov_needs_samples(name: str) -> bool:
    """Whether ``samples`` affects this AOV.

    False for the 14 primary-hit AOVs one pixel-centre camera ray each resolves; those are essentially free and
    converge immediately, so raising ``samples`` for them only wastes time.
    """
    return bool(_LIB.pt_aov_needs_samples(_aov_id(name)))


def display_encode(
    image: np.ndarray, *, camera: Camera | None = None, exposure_ev: float = 0.0, display_transform: bool = True
) -> np.ndarray:
    """Scene-referred linear RGB to display-referred 8-bit sRGB, the viewer's own chain.

    Applies exposure, the OCIO display transform the window and ``render_beauty`` both use, triangular-PDF dither,
    then quantises. Takes ``(height, width, 3)`` float32 and returns ``(height, width, 3)`` uint8, ready for
    ``imshow`` or a PNG write.

    The gain is ``camera.exposure_gain * 2**exposure_ev``: pass the render's camera to expose its cd/m^2 as the viewer
    does, ``exposure_ev`` trimming in stops. Without a camera the gain is ``2**exposure_ev`` on the raw values.

    Pass ``display_transform=False`` for a data AOV such as depth or normal, whose raw range is not
    display-referred; exposure and the quantise still apply.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"display_encode takes (height, width, 3), got {image.shape}")
    height, width = image.shape[0], image.shape[1]
    if height < 1 or width < 1:
        raise ValueError(f"resolution must be positive, got {width}x{height}")
    # A caller may pass a slice or a non-float32 AOV, and the ABI reads raw float32; this is the one copy that costs.
    source = np.ascontiguousarray(image, dtype=np.float32)
    out = np.empty((height, width, 3), dtype=np.uint8)

    error = _ffi.make_error_buffer()
    if _LIB.pt_display_encode(
        source.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        width,
        height,
        None if camera is None else ctypes.byref(camera._to_struct()),
        exposure_ev,
        1 if display_transform else 0,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)),
        error,
        len(error),
    ) != 0:
        raise RuntimeError(error.value.decode())
    return out


def meter_ev100(luminance: float) -> float:
    """A reflected spot meter's EV100 for a luminance in cd/m^2: ``log2(luminance * 100 / K)``, K = 12.5 (ISO 2720).

    Compare it with ``Camera.ev100``: equal where the camera is set as a meter reading that surface would set it.
    """
    return float(_LIB.pt_meter_ev100(luminance))


def lattice_preview(image: np.ndarray, camera: Camera, *, scale: int = 8) -> np.ndarray:
    """A render drawn as its pixels' cells over ``camera``'s frame: hexagons on the hexagonal lattice, squares on the square.

    ``image`` is ``(height, width, channels)`` from ``render`` with ``camera``. Each output texel takes the pixel whose centre is
    nearest, columns wrapping where the lens does, exactly as the viewer draws: ``scale`` texels span one column pitch, so the
    result is ``(round(height * row_pitch * scale), width * scale, channels)`` float32, ``row_pitch`` being ``sqrt(3) / 2`` when
    hexagonal and 1 when square. ``imshow`` the result, or ``display_encode`` it, rather than the raw array, whose offset rows
    ``imshow`` cannot know about.
    """
    if camera.lens == "healpix":
        raise ValueError("a healpix render is a NESTED HEALPix map, not a lattice: draw it with healpy, e.g. mollview(map, nest=True)")
    if image.ndim != 3:
        raise ValueError(f"lattice_preview takes (height, width, channels), got {image.shape}")
    # display_encode's uint8 codes would come back as float32 0-255, which imshow clips to white: encode the preview instead.
    if not np.issubdtype(image.dtype, np.floating):
        raise TypeError(f"lattice_preview takes the float render, got {image.dtype}; display_encode its result instead")
    if scale < 1:
        raise ValueError(f"scale must be at least 1, got {scale}")
    struct = camera._to_struct()
    height, width, channels = image.shape
    row_pitch = math.sqrt(3.0) / 2.0 if camera.pixel_lattice == "hexagonal" else 1.0
    out_height, out_width = round(height * row_pitch * scale), width * scale
    source = np.ascontiguousarray(image, dtype=np.float32)
    out = np.empty((out_height, out_width, channels), dtype=np.float32)

    error = _ffi.make_error_buffer()
    if _LIB.pt_lattice_preview(
        source.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        width,
        height,
        channels,
        ctypes.byref(struct),
        out_width,
        out_height,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        error,
        len(error),
    ) != 0:
        raise RuntimeError(error.value.decode())
    return out


def healpix_directions(order: int) -> np.ndarray:
    """Unit centre direction of every cell at HEALPix ``order``, shape ``(12 * 4**order, 3)`` float32 in NESTED order.

    Directions are in the camera frame ``(right, up, forward)`` the ``"healpix"`` lens and ``healpixCell`` number cells in,
    so a world direction ``d`` is ``(d @ right, d @ up, d @ forward)`` with the camera's axes. healpy's ``pix2vec`` gives the
    same cells in HEALPix's own frame, ``(x, y, z) = (-forward, -right, up)``.
    """
    cells = _LIB.pt_healpix_cells(order)
    if cells < 0:
        raise ValueError(f"order must lie in [0, 10], got {order}")
    out = np.empty((cells, 3), dtype=np.float32)
    error = _ffi.make_error_buffer()
    if _LIB.pt_healpix_directions(order, out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), error, len(error)) != 0:
        raise RuntimeError(error.value.decode())
    return out


# Index-parallel with PT_LENS_* in pathtracer_c.h and LensProjection in scene/lens.h: the projection names Camera.lens accepts.
LENS_PROJECTIONS = ("rectilinear", "fisheye_polynomial", "omnidirectional", "healpix")

# Index-parallel with PT_LATTICE_* in pathtracer_c.h and PixelLattice in gfx/pixel_lattice.h: the names Camera.pixel_lattice accepts.
PIXEL_LATTICES = ("square", "hexagonal")


@dataclass(frozen=True)
class Camera:
    """Pose, lens, exposure and pixel lattice.

    ``aperture``, ``shutter_seconds`` and ``iso`` set the photographic exposure, which ``display_encode(camera=)`` applies:
    ``exposure_gain`` is PhysLight's gain on luminance in cd/m^2, pi t S / (C N^2) with C = 312.5, the viewer's own, and ``ev100``
    the exposure value at ISO 100. No projection produces depth of field, and ``aperture`` is not a lens radius.

    ``lens`` selects the projection: ``"rectilinear"`` is the pinhole, ``"fisheye_polynomial"`` is
    Kannala & Brandt's ``r(theta) = focal_length_mm * (theta + k1*theta**3 + k2*theta**5 + k3*theta**7 + k4*theta**9)``,
    whose coefficients are an OpenCV ``fisheye`` / COLMAP ``OPENCV_FISHEYE`` calibration's ``k1..k4`` unscaled. Only the
    radial geometry transfers: one focal length means ``fx == fy``, and the principal point is the sensor centre, so a
    calibrated camera's pixel grid is not reproduced. ``fisheye_field_of_view_degrees`` is the full angle across the
    image circle; samples outside the circle are black, and an ``r(theta)`` that is not provably monotone over it is
    rejected. The image circle's radius is ``focal_length_mm * theta_d(theta_max)``, so short focal lengths are what make the
    projection visible and a circle inside the gate leaves the corners black.

    ``"omnidirectional"`` images the whole sphere as a lat-long, the environment map's own chart on the camera frame: column
    ``x`` is longitude ``pi * (2 * (x + 0.5) / width - 1)`` turning right from the view direction, row ``y`` colatitude
    ``pi * (y + 0.5) / height`` from up, so straight behind is the left and right edges, which are one seam. Focal length, film
    back and the fisheye fields play no part; ``width = 2 * height`` gives square angular pixels.

    ``"healpix"`` images the whole sphere on HEALPix (Gorski et al. 2005), the official HEALPix C++ library's grid: 12 base
    faces of ``Nside**2`` equal-area cells, ``Nside = 2**healpix_order``, so ``12 * 4**healpix_order`` cells. Its north pole is
    the camera's up and ``phi = pi`` its view direction, rising to the right. Each pixel is one cell's average radiance, a box
    over the cell, and ``render`` returns every AOV as a map of shape ``(cells, channels)`` in NESTED order: cell ``p``'s four
    children are ``4p .. 4p + 3``, so ``map.reshape(-1, 4, channels).mean(axis=1)`` is the next coarser order exactly, and
    healpy's NESTED functions (``ud_grade``, ``get_all_neighbours``, ``mollview``) take the map as it is. The lens refuses the
    hexagonal lattice, ``denoised``, bloom and aberration, none of which has a version on the sphere. ``healpix_order`` in
    ``[0, 10]`` is read under every lens, as the grid the ``healpixCell`` AOV numbers each pixel's ray on.

    ``pixel_lattice`` places the pixels. ``"square"`` centres pixel ``(x, y)`` at ``(x + 0.5, y + 0.5)``. ``"hexagonal"`` is a
    sensor of regular hexagons in offset rows, every neighbour one pitch away: pixel ``(x, y)`` is centred at
    ``(x + 0.25 + 0.5 * (y % 2), (y + 0.5) * sqrt(3) / 2)`` column pitches, so odd rows sit half a pitch right of even ones and
    ``render``'s ``width`` by ``height`` frame is filled by ``round(height / (sqrt(3) / 2))`` rows: both lattices see one field
    of view. The arrays keep shape ``(rows, width, channels)``; this field is the layout's only record. A written EXR carries it
    as ``pathtracer:pixelLattice`` with ``PixelAspectRatio`` ``2 / sqrt(3)``.
    The hexagonal lattice refuses ``denoised``: OIDN is trained on square images.

    ``acceptance_angle_degrees`` makes each pixel a compound-eye facet: above 0 it is the full width at half maximum, in
    ``[0, 360]``, of the facet's angular sensitivity, a von Mises-Fisher lobe about the pixel centre's ray that replaces the film
    filter. Beauty and its lanes integrate the lobe; the G-buffer AOVs stay on the centre ray. 0 is the camera's own filter.

    Every AOV renders under every lens but ``denoised`` under ``"healpix"``; G-buffer ``depth`` is the distance along the primary
    ray, the one depth a fisheye past 90 degrees or a spherical lens still defines.

    ``rotation`` is XYZ degrees applied as ``Rz @ Ry @ Rx``, X first about fixed world axes, as scene.json's
    ``rotation`` keys: at rest the camera looks down -Z with +Y up, ``x`` pitches, ``y`` yaws to the left and ``z`` rolls. Any
    finite triple is a pose, straight up and upside down included.

    ``render`` raises ``RuntimeError`` naming the first invalid field: a non-finite pose, clips other than
    ``0 < near_clip < far_clip`` (``far_clip`` may be ``math.inf``), or any other scalar that is not finite and positive.

    Immutable, so an override is a ``dataclasses.replace`` of ``Renderer.default_camera`` rather than a mutation
    that could leak between renders.
    """

    position: tuple[float, float, float]
    rotation: tuple[float, float, float]
    film_back_mm: tuple[float, float]
    focal_length_mm: float
    near_clip: float
    far_clip: float
    aperture: float
    shutter_seconds: float
    iso: float
    lens: str = "rectilinear"
    fisheye_coefficients: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    fisheye_field_of_view_degrees: float = 180.0
    pixel_lattice: str = "square"
    acceptance_angle_degrees: float = 0.0
    healpix_order: int = 0

    @property
    def exposure_gain(self) -> float:
        """Display gain on luminance in cd/m^2: a grey card lit at ``312.5 aperture^2 / (shutter_seconds iso)`` lx reads its albedo."""
        return float(_LIB.pt_exposure_gain(self.aperture, self.shutter_seconds, self.iso))

    @property
    def ev100(self) -> float:
        """``log2(aperture**2 / shutter_seconds * 100 / iso)``, the exposure value at ISO 100."""
        return float(_LIB.pt_ev100(self.aperture, self.shutter_seconds, self.iso))

    @classmethod
    def _from_struct(cls, struct: _ffi.PtCamera) -> Camera:
        return cls(
            position=(struct.position[0], struct.position[1], struct.position[2]),
            rotation=(struct.rotation_degrees[0], struct.rotation_degrees[1], struct.rotation_degrees[2]),
            film_back_mm=(struct.film_back_mm[0], struct.film_back_mm[1]),
            focal_length_mm=struct.focal_length_mm,
            near_clip=struct.near_clip,
            far_clip=struct.far_clip,
            aperture=struct.aperture,
            shutter_seconds=struct.shutter_seconds,
            iso=struct.iso,
            lens=LENS_PROJECTIONS[struct.lens_projection],
            fisheye_coefficients=tuple(struct.fisheye_coefficients),
            fisheye_field_of_view_degrees=struct.fisheye_field_of_view_degrees,
            pixel_lattice=PIXEL_LATTICES[struct.pixel_lattice],
            acceptance_angle_degrees=struct.acceptance_angle_degrees,
            healpix_order=struct.healpix_order,
        )

    def _to_struct(self) -> _ffi.PtCamera:
        struct = _ffi.PtCamera()
        struct.position = (ctypes.c_float * 3)(*self.position)
        struct.rotation_degrees = (ctypes.c_float * 3)(*self.rotation)
        struct.film_back_mm = (ctypes.c_float * 2)(*self.film_back_mm)
        struct.focal_length_mm = self.focal_length_mm
        struct.near_clip = self.near_clip
        struct.far_clip = self.far_clip
        struct.aperture = self.aperture
        struct.shutter_seconds = self.shutter_seconds
        struct.iso = self.iso
        # Raised here rather than at the ABI, so a typo never reaches a by-value struct field that only takes an int.
        if self.lens not in LENS_PROJECTIONS:
            raise ValueError(f"lens must be one of {LENS_PROJECTIONS}, got {self.lens!r}")
        struct.lens_projection = LENS_PROJECTIONS.index(self.lens)
        struct.fisheye_coefficients = (ctypes.c_float * 4)(*self.fisheye_coefficients)
        struct.fisheye_field_of_view_degrees = self.fisheye_field_of_view_degrees
        if self.pixel_lattice not in PIXEL_LATTICES:
            raise ValueError(f"pixel_lattice must be one of {PIXEL_LATTICES}, got {self.pixel_lattice!r}")
        struct.pixel_lattice = PIXEL_LATTICES.index(self.pixel_lattice)
        struct.acceptance_angle_degrees = self.acceptance_angle_degrees
        struct.healpix_order = self.healpix_order
        return struct


class Renderer:
    """One loaded scene, rendered as many times as you like.

    Loading builds the BVH, the environment-map CDFs and the thread pool, so construct once and call ``render``
    repeatedly rather than reconstructing per frame.
    """

    def __init__(self, scene_path: str, asset_root: str | None = None) -> None:
        """Defaults (size, samples, camera) come from ``config/profile.json`` under ``asset_root``, the build's when omitted."""
        error = _ffi.make_error_buffer()
        handle = _LIB.pt_renderer_open(
            asset_root.encode() if asset_root is not None else None,
            scene_path.encode(),
            error,
            len(error),
        )
        if not handle:
            raise RuntimeError(error.value.decode())
        self._handle = handle

    def close(self) -> None:
        """Releases the scene, its BVH and its thread pool. Idempotent."""
        handle, self._handle = getattr(self, "_handle", None), None
        if handle:
            _LIB.pt_renderer_close(handle)

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> Renderer:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @property
    def default_camera(self) -> Camera:
        """The profile's authored camera, the starting point for an override."""
        struct = _ffi.PtCamera()
        _LIB.pt_renderer_default_camera(self._handle, ctypes.byref(struct))
        return Camera._from_struct(struct)

    @property
    def default_resolution(self) -> tuple[int, int]:
        return (_LIB.pt_renderer_default_width(self._handle), _LIB.pt_renderer_default_height(self._handle))

    @property
    def default_samples(self) -> int:
        """The profile's ``pathTracer.samplesPerPixel``, the viewer's finished frame and ``render(samples=None)``; 0 is unbounded."""
        return _LIB.pt_renderer_default_samples(self._handle)

    @property
    def default_bloom_strength(self) -> float:
        """The profile's ``render.bloomStrength``: the glare ``render(bloom_strength=None)`` takes."""
        return float(_LIB.pt_renderer_default_bloom_strength(self._handle))

    @property
    def default_root_rotation(self) -> tuple[float, float, float]:
        """scene.json's ``model.rotation`` in XYZ degrees: the pose ``render(root_rotation=None)`` keeps."""
        out = (ctypes.c_float * 3)()
        _LIB.pt_renderer_default_root_rotation(self._handle, out)
        return (out[0], out[1], out[2])

    @property
    def default_light_rotations(self) -> tuple[tuple[float, float, float], ...]:
        """Each scene.json ``lights[i].rotation`` in XYZ degrees, in scene order: one entry per light."""
        count = _LIB.pt_renderer_light_count(self._handle)
        out = (ctypes.c_float * (3 * count))()
        _LIB.pt_renderer_default_light_rotations(self._handle, out)
        return tuple((out[3 * i], out[3 * i + 1], out[3 * i + 2]) for i in range(count))

    def render(
        self,
        *,
        aovs: Iterable[str] = ("beauty",),
        width: int | None = None,
        height: int | None = None,
        samples: int | None = None,
        seed: int = 1,
        camera: Camera | None = None,
        previous_camera: Camera | None = None,
        show_sky: bool | None = None,
        env_light_enabled: bool | None = None,
        root_rotation: Sequence[float] | None = None,
        light_rotations: Sequence[Sequence[float]] | None = None,
        light_kelvins: Sequence[float] | None = None,
        env_rotation: Sequence[float] = (0.0, 0.0, 0.0),
        bloom_strength: float | None = None,
        aberration: float = 0.0,
    ) -> Mapping[str, np.ndarray]:
        """Renders the requested AOVs and returns them keyed by the names given.

        Each producer runs at most once per call, so asking for several AOVs together costs far less than asking for
        them separately: the 14 path-traced lanes share one sample set, the 14 G-buffer lanes share one set of
        pixel-centre rays, and the Beauty filters share the one accumulated Beauty.

        ``samples`` is samples per pixel, one per pass; ``None`` is the profile's ``samplesPerPixel``, the viewer's finished frame.
        The sampler's scramble is fixed by ``seed`` and its sequence index advances per pass, so the same arguments always
        reproduce the same floats exactly.

        ``show_sky`` decides whether a camera ray that hits nothing returns environment radiance. It gates the
        primary miss only -- indirect bounces and next-event estimation sample the environment either way -- so
        turning it off blackens the background without unlighting the scene. ``None`` hides it, as the viewer does.

        ``env_light_enabled`` decides whether the environment is in the light set at all, which does change the
        lighting. ``None`` keeps the scene's authored ``environment.lightEnabled``.

        ``previous_camera`` is the view ``motionVector`` measures from: ``(dx, dy)`` in column pitches of this frame, the
        displacement ``x_now - x_previous`` of the point seen at each pixel centre, zero where the previous view has no
        image of it. ``None`` is ``camera`` itself, so the motion is exactly zero. Only the camera moves it, never a pose.

        ``root_rotation``, ``light_rotations`` and ``env_rotation`` are XYZ degrees applied as ``Rz @ Ry @ Rx``, so X
        first about fixed world axes: the convention of scene.json's ``rotation`` keys. ``root_rotation`` replaces
        ``model.rotation`` and turns the lights with the model; ``light_rotations`` replaces each light's own, under the
        root, one per entry of ``default_light_rotations``. ``None`` keeps the authored pose. A pose that differs from the
        previous render's reloads the glTF and rebuilds the BVH, so batch renders by pose rather than alternating poses.
        ``env_rotation`` turns the environment map, background and lighting alike; zero is the map unrotated.

        ``light_kelvins`` replaces each light's lamp, one kelvin per light in scene order, with its illuminant's spectrum at
        unit luminance: a blackbody, or CIE daylight for a light authored ``"illuminant": "daylight"``. Each light keeps its
        filter and authored luminance. A kelvin outside the illuminant's domain, or one that radiates no visible light through
        the light's filter, is refused.
        ``None`` keeps the authored spectra.
        Only the lights' radiance changes, so it never rebuilds the BVH. The environment keeps its measured colour.

        ``bloom_strength`` and ``aberration`` are the viewer's lens optics, applied in scene-linear to
        ``beauty`` and ``denoised`` only, after every filter has read the clean beauty; data AOVs are never touched. The result
        is the viewer's frame at one texel per pixel: ``(1 - k) * fringed + k * glare`` with ``k = bloom_strength``.
        ``bloom_strength`` in ``[0, 1]`` is the fraction of energy a glare PSF scatters, ``None`` being the profile's
        ``bloomStrength``: an equal-weight Gaussian pyramid whose octaves reach the frame,
        so it falls off as ``1 / r**2``; the hexagonal lattice builds it by Loop subdivision of its own cells.
        ``aberration`` in ``[0, 1)`` reads red at the film point scaled ``1 - aberration`` about the frame centre and blue at
        ``1 + aberration``, each from its nearest pixel; green stays. On the lat-long both wrap across the seam.

        ``width`` by ``height`` is the frame in column pitches, the field of view on either lattice. Returns arrays of shape
        ``(rows, width, channels)``, float32, row 0 at the top: ``rows`` is ``height`` on the square lattice and
        ``round(height / (sqrt(3) / 2))`` on the hexagonal one, whose rows are ``sqrt(3) / 2`` pitches apart. The ``"healpix"``
        lens sizes its own film from ``healpix_order``, so it takes neither and returns NESTED maps of shape ``(cells, channels)``.
        """
        names = tuple(aovs)
        if not names:
            raise ValueError("at least one AOV is required")
        if samples is None:
            samples = self.default_samples
            if samples == 0:
                raise ValueError("the profile's samplesPerPixel is 0 (unbounded), so render needs an explicit samples")
        if samples < 1:
            raise ValueError(f"samples must be at least 1, got {samples}")

        camera_struct = (camera if camera is not None else self.default_camera)._to_struct()
        healpix = camera_struct.lens_projection == LENS_PROJECTIONS.index("healpix")
        if healpix:
            if width is not None or height is not None:
                raise ValueError("the healpix lens renders its own film, sized by healpix_order, so width and height must be None")
            cells = _LIB.pt_healpix_cells(camera_struct.healpix_order)
            if cells < 0:
                raise ValueError(f"healpix_order must lie in [0, 10], got {camera_struct.healpix_order}")
            width = height = _ffi.PT_DEFAULT
        else:
            default_width, default_height = self.default_resolution
            width = default_width if width is None else width
            height = default_height if height is None else height
            if width < 1 or height < 1:
                raise ValueError(f"resolution must be positive, got {width}x{height}")

        # Shape-checked here: the ABI reads 3 floats per pointer, and 3 or 1 per light, with no length to check against.
        root = None if root_rotation is None else _float_array(root_rotation, (3,), "root_rotation")
        count = _LIB.pt_renderer_light_count(self._handle)
        lights = None if light_rotations is None else _float_array(light_rotations, (count, 3), "light_rotations")
        kelvin = None if light_kelvins is None else _float_array(light_kelvins, (count,), "light_kelvins")
        env = _float_array(env_rotation, (3,), "env_rotation")

        identifiers = [_aov_id(name) for name in names]
        shape = (cells,) if healpix else (_LIB.pt_lattice_rows(camera_struct.pixel_lattice, height), width)
        # numpy owns every byte, so nothing is freed across the ABI and the arrays outlive the call without a copy.
        buffers = [np.empty((*shape, _LIB.pt_aov_channels(identifier)), dtype=np.float32) for identifier in identifiers]
        pointers = (ctypes.POINTER(ctypes.c_float) * len(buffers))(
            *(buffer.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for buffer in buffers)
        )

        request = _ffi.PtRenderRequest()
        request.camera = camera_struct
        if previous_camera is not None:
            request.previous_camera = ctypes.pointer(previous_camera._to_struct())
        request.width = width
        request.height = height
        request.samples = samples
        request.seed = seed
        request.aovs = (ctypes.c_int * len(identifiers))(*identifiers)
        request.aov_count = len(identifiers)
        request.show_sky = _ffi.PT_DEFAULT if show_sky is None else int(show_sky)
        request.env_light_enabled = _ffi.PT_DEFAULT if env_light_enabled is None else int(env_light_enabled)
        if root is not None:
            request.root_rotation_degrees = root.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        if lights is not None:
            request.light_rotation_degrees = lights.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        if kelvin is not None:
            request.light_temperature_kelvin = kelvin.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        request.env_rotation_degrees = (ctypes.c_float * 3)(*env)
        request.bloom_strength = self.default_bloom_strength if bloom_strength is None else bloom_strength
        request.aberration = aberration

        error = _ffi.make_error_buffer()
        if _LIB.pt_render(self._handle, ctypes.byref(request), pointers, error, len(error)) != 0:
            raise RuntimeError(error.value.decode())
        return dict(zip(names, buffers, strict=True))
