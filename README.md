# PBR Spectral Pathtracer

*A physically-based spectral, unidirectional Monte Carlo path tracer with progressive sampling: hero-wavelength transport projected to ACEScg, Embree-accelerated, stochastic BSDF combined with environment and area-light NEE via MIS over a per-path vertex graph, behind a thin OpenGL display/HUD layer.*

![Sample](sample.png)

## Build

C++20, built with CMake. Currently developed against macOS only. Needs Xcode, [Homebrew](https://brew.sh) and Conda.

```
./install.sh
```

| Option | Effect |
| --- | --- |
| `--minimal` | Skips the model `utah.json` and `cloud.json` |
| `--test` | Runs the test suite after the build |

## Run

```
./build/pathtracer [-scene path/to/scene.json] [-size WxH] [-spp N]
```

Scenes are in [`assets/scenes/`](assets/scenes):

| Scene | Shows |
| --- | --- |
| `cornell.json` | Cornell box with a chrome and a glass sphere (default) |
| `macbeth.json` | Colour chart |
| `utah.json` | Utah Teapot, 2026 version, in clay |
| `cloud.json` | Walt Disney Animation Studios cloud, quarter resolution |

### Remote viewing

Enable Screen Sharing on the remote Mac (System Settings > General > Sharing), then tunnel it over SSH:

```
ssh -L 5901:localhost:5900 user@<this-mac>
```

## Controls

| Input | Action |
| --- | --- |
| `W` / `S` | Fly forward / back |
| `A` / `D` | Fly left / right |
| `Q` / `E` | Fly down / up |
| LMB drag | Orbit about the surface under the view centre |
| `0` | Reset camera to the profile's pose |
| `L` | Cycle viewer LUT: sRGB -> Rec.709 -> Raw |
| `R` / `G` / `B` | Isolate a channel; the active one again clears it |
| `I` | Invert the display |
| `H` | Toggle the HUD |
| `Cmd` + `-` / `=` | Zoom the image out / in by powers of two; it opens fitted to the window and never zooms past fit |
| `Esc` | Quit |

## Python

`conda activate pt` first.

```python
from pathtracer import Renderer

renderer = Renderer("scenes/cornell.json")
frame = renderer.render(aovs=("beauty", "depth"), width=128, height=64, samples=8, seed=1)

frame["beauty"]
frame["depth"]
```

## Credits

- [Utah Teapot](https://graphics.cs.utah.edu/teapot/), developed at the University of Utah; 2026 version by Cem Yuksel. Converted
  to glTF by the build, its triangle density and scale set by `utahMesh` in [`profile.json`](assets/config/profile.json).
- [Cloud data set](https://disneyanimation.com/resources/clouds/), © 2017 Disney Enterprises, Inc.,
  [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).

## Roadmap

| Area | Item | Detail | Complexity | ETA | Status |
| --- | --- | --- | --- | --- | --- |
| Performance | Many-light sampling | Lights are picked at random. A light tree (Conty Estevez and Kulla 2018) picks by power, distance and facing, glowing surfaces too. | high | 6 h | ready |
| Performance | Resampled light sampling | One light is drawn per shadow ray. Draws several from the light tree and keeps one by its unshadowed light (Talbot 2005; Bitterli et al. 2020), unbiased. Waits for many-light sampling. | medium | 2 h | blocked |
| Geometry | Scene graph and instancing | Every copy of an object is stored in full. Stores each mesh once and places copies by transform in a hierarchy (Embree). | high | 5 h | ready |
| Performance | Minification filtering | Distant textures sparkle and show moiré. Mipmaps picked by ray footprint, EWA filtered after shading by one stochastic texel (Pharr et al. 2024), LEAN normal maps, filtered checker. | high | 3 h | ready |
| Performance | Majorant grid | Regular tracking steps through every voxel, 76% of time on the cloud. Delta and ratio tracking over a coarse grid of density bounds (Novák et al. 2014; Kutz et al. 2017) skip empty space, unbiased. | medium | 3 h | ready |
| Volume | Rayleigh scattering | Haze scatters all colours equally. Rayleigh scattering makes blue scatter far more than red, for clear air and thin haze. | medium | 1 h | ready |
| Performance | Equi-angular sampling | Fog near small lights is noisy. Equi-angular sampling (Kulla and Fajardo 2011) puts samples where the ray passes the light. | medium | 2 h | ready |
| Volume | Thin emissive media | Glowing volumes emit only where light scatters, so flames and glows are noisy. Adds emission along the ray (Simon et al. 2017). | medium | 2 h | ready |
| Performance | Dwivedi subsurface walks | Light inside skin or wax wanders slowly to the surface. Dwivedi walks (Křivánek and d'Eon 2014) steer it out with less noise. | medium | 2 h | ready |
| Camera | Spectral sensor response | Renders are projected to ACEScg by the CIE 1931 observer, so no camera or eye response exists. Projects each hero wavelength through per-channel sensitivity spectra into photon catches: camera raw, human cones (Stockman and Sharpe 2000), bee and fly opsins; insect UV needs the 360 nm floor lowered to 300 nm. | high | 5 h | ready |
| Camera | Sensor noise model | Images are noise-free. Adds shot, read and dark noise and quantisation per the EMVA 1288 sensor standard, on the spectral sensor response's photon catches. Waits for spectral sensor response. | medium | 2 h | blocked |
| Texture | Metameric pairs | Adds patch pairs with different spectra that match in colour under one light but not others, for colour constancy tests. | medium | 1 h | ready |
| Camera | Lens model | Lenses are distortion-free and renders cannot be aligned with calibrated camera images. Adds principal point, anamorphic squeeze (Kannala and Brandt 2006) and barrel or pincushion distortion (Brown 1966). | high | 3 h | ready |
| Camera | Multi-viewpoint compound eyes | Compound-eye facets share one viewpoint. Gives each its own position, direction and acceptance (Millward et al. 2022). | high | 3 h | ready |
| Light | IES profiles | Lights shine equally in all directions. Loads measured beam shapes from IES LM-63 files, scaled to the light's lumens. | medium | 1 h | ready |
| Light | Image-textured area lights | Area lights emit one flat colour. Plays an image across the light, sampled by brightness, for screens and stimulus displays. | medium | 2 h | ready |
| Light | Spectral sun and sky | Outdoor light comes only from image files. Computes the sun and sky spectrum from sun height, haze and ground albedo with a fitted atmosphere (Wilkie et al. 2021; Vévoda et al. 2022), sampled by brightness. | medium | 3 h | ready |
| Material | Measured materials | Every material is a formula and skin is RGB subsurface. Adds lab-measured BRDFs (Dupuy and Jakob 2018), spectral, sampled from the measured table; water, kaolinite clay and marble from published measurements, with the shipped silver, copper and aluminium n,k as material files; and spectral skin layers set by melanin and blood (Donner and Jensen 2006), checked on measured spectra. | high | 6 h | ready |
| Light | Polarised light | Light carries no polarisation, so the sky pattern bees and flies navigate by is missing. Carries Stokes vectors through Mueller matrices at each scattering, from the sky model's polarisation. Waits for spectral sun and sky. | high | 8 h | blocked |
| Geometry | OpenUSD scenes | Reads OpenUSD, the industry scene format: meshes, transforms, instances, lights and OpenPBR materials. Waits for scene graph. | high | 6 h | blocked |
| Geometry | Subdivision surfaces | Coarse meshes render faceted. Smooths them at load with OpenSubdiv, following USD's subdivision settings. Waits for OpenUSD. | high | 2 h | blocked |
| Geometry | Displacement and dicing | Displacement only bends normals, so silhouettes stay smooth. Dices surfaces into tiny displaced polygons. Waits for subdivision. | high | 6 h | blocked |
| Geometry | Geometry motion vectors | Moving objects read as still in motion vectors. Tracks each hit to its position last frame. Waits for OpenUSD. | medium | 2 h | blocked |
| Output | Upscaling | Outputs a larger image from a smaller render, spatial or temporal (Xiao et al. 2020). Never replaces the converged Beauty. | medium | 3 h | ready |
| Performance | Manifold solve cost | Manifold next event estimation costs 3.2x per pass on choppy water, 60% in Newton trials that find and count solutions. Specular polynomials (Fan et al. 2024) find every solution of a short chain in closed form, no trials, unbiased. | high | 6 h | ready |
| Sampling | Bidirectional paths | Paths start only at the camera, so caustics are slow. Also traces from lights and joins both (Veach and Guibas 1995), for caustics off rough or textured surfaces that manifold next event estimation's casters exclude. | high | 8 h | ready |
