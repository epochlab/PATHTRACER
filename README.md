# PBR Spectral Pathtracer

*A physically-based spectral, unidirectional Monte Carlo path tracer with progressive sampling: hero-wavelength transport projected to ACEScg, Embree-accelerated, stochastic BSDF combined with environment and area-light NEE via MIS over a per-path vertex graph, behind a thin OpenGL display/HUD layer.*

![Sample](sample.png)

## Build

C++20, built with CMake. Currently developed against macOS only. Needs [Xcode](https://developer.apple.com/xcode/), [Homebrew](https://brew.sh) and [Conda](https://docs.conda.io/projects/conda/en/latest/user-guide/install/index.html).

```
./install.sh
```

| Option | Result |
| --- | --- |
| `--minimal` | Skip downloading the [Utah Teapot](https://graphics.cs.utah.edu/teapot/), [WDAS Cloud](https://disneyanimation.com/resources/clouds/) and [Stanford Dragon](https://graphics.stanford.edu/data/3Dscanrep/) (Stanford Computer Graphics Laboratory) assets |
| `--test` | Run the test suite after the build |

## Run

```
./build/pathtracer [-scene path/to/scene.json] [-size WxH] [-spp N]
```

## Controls

| Input | Action |
| --- | --- |
| `W` / `S` | Fly forward / back |
| `A` / `D` | Fly left / right |
| `Q` / `E` | Fly down / up |
| LMB drag | Orbit about the surface under the view centre |
| `0` | Reset camera |
| `L` | Cycle viewer LUT: sRGB -> Rec.709 -> Raw |
| `R` / `G` / `B` | Isolate channel |
| `I` | Invert display |
| `H` | Toggle HUD |
| `Cmd` + `-` / `=` | Zoom the image out / in |
| `Esc` | Quit |

## Python

```python
from pathtracer import Renderer

renderer = Renderer("scenes/cornell.json")
frame = renderer.render(aovs=("beauty", "depth"), width=128, height=64, samples=8, seed=1)

frame["beauty"]
frame["depth"]
```

## Roadmap

| Area | Item | Detail | Complexity | ETA | Status |
| --- | --- | --- | --- | --- | --- |
| Performance | Lights through glossy skins | Wax and skin under small lamps are noisy: a walk finds the lamp only by chance as it leaves through the glossy surface. Connects each scattering to the lights through that surface with manifold next event estimation (Hanika et al. 2015). | high | 6 h | ready |
| Texture | Metameric pairs | Adds patch pairs with different spectra that match in colour under one light but not others, for colour constancy tests. | medium | 1 h | ready |
| Performance | Majorant grid | Regular tracking steps through every voxel, 76% of time on the cloud. Delta and ratio tracking over a coarse grid of density bounds (Novák et al. 2014; Kutz et al. 2017) skip empty space, unbiased. | medium | 3 h | ready |
| Light | Spectral sun and sky | Outdoor light comes only from image files. Computes the sun and sky spectrum from sun height, haze and ground albedo with a fitted atmosphere (Wilkie et al. 2021; Vévoda et al. 2022), sampled by brightness. | medium | 3 h | ready |
| Performance | Equi-angular sampling | Fog near small lights is noisy. Equi-angular sampling (Kulla and Fajardo 2011) puts samples where the ray passes the light. | medium | 2 h | ready |
| Volume | Rayleigh scattering | Haze scatters all colours equally. Rayleigh scattering makes blue scatter far more than red, for clear air and thin haze. | medium | 1 h | ready |
| Camera | Depth of field | Everything is in focus: the aperture only sets exposure. Samples a thin lens at the authored f-number and focus distance (Cook et al. 1984), so wide apertures blur what is out of focus. | medium | 2 h | ready |
| Camera | Lens model | Lenses are distortion-free and renders cannot be aligned with calibrated camera images. Adds principal point, anamorphic squeeze (Kannala and Brandt 2006) and barrel or pincushion distortion (Brown 1966). | high | 3 h | ready |
| Light | Ultraviolet and infrared | Light stops at 360 and 830 nm. Widens transport to 300-1000 nm, with measured spectra where RGB colours and image skies say nothing. Infrared and ultraviolet images wait for spectral sensor response. | high | 3 h | ready |
| Camera | Spectral sensor response | Renders are projected to ACEScg by the CIE 1931 observer, so no camera or eye response exists. Projects each hero wavelength through per-channel sensitivity spectra into photon catches: camera raw, human cones (Stockman and Sharpe 2000), bee and fly opsins; insect UV needs the 360 nm floor lowered to 300 nm. | high | 5 h | ready |
| Material | Fluorescence | No material turns ultraviolet or blue light into a longer wavelength, as highlighter ink, white paper and leaves do. Adds measured absorption and emission to hero wavelengths (Mojzík et al. 2018). Waits for ultraviolet and infrared. | high | 6 h | blocked |
| Light | IES profiles | Lights shine equally in all directions. Loads measured beam shapes from IES LM-63 files, scaled to the light's lumens. | medium | 1 h | ready |
| Light | Image-textured area lights | Area lights emit one flat colour. Plays an image across the light, sampled by brightness, for screens and stimulus displays. | medium | 2 h | ready |
| Material | Measured materials | Every material is a formula and skin is RGB subsurface. Adds lab-measured BRDFs (Dupuy and Jakob 2018), spectral, sampled from the measured table; water, kaolinite clay and marble from published measurements, with the shipped silver, copper and aluminium n,k as material files; and spectral skin layers set by melanin and blood (Donner and Jensen 2006), checked on measured spectra. | high | 6 h | ready |
| Geometry | OpenUSD scenes | Reads OpenUSD, the industry scene format: meshes, transforms, instances, lights and OpenPBR materials. | high | 6 h | ready |
| Geometry | Geometry motion vectors | Moving objects read as still in motion vectors. Tracks each hit to its position last frame. Waits for OpenUSD. | medium | 2 h | blocked |
| Camera | Motion blur | Moving objects and cameras render frozen: the shutter only sets exposure. Samples a time in the shutter interval per path (Cook et al. 1984), through Embree's motion blur. Waits for OpenUSD, which brings moving geometry. | high | 4 h | blocked |
| Geometry | Subdivision surfaces | Coarse meshes render faceted. Smooths them at load with OpenSubdiv, following USD's subdivision settings. Waits for OpenUSD. | high | 2 h | blocked |
| Geometry | Displacement and dicing | Displacement only bends normals, so silhouettes stay smooth. Dices surfaces into tiny displaced polygons. Waits for subdivision. | high | 6 h | blocked |
| Performance | Manifold solve cost | Manifold next event estimation costs 3.2x per pass on choppy water, 60% in Newton trials that find and count solutions. Specular polynomials (Fan et al. 2024) find every solution of a short chain in closed form, no trials, unbiased. | high | 6 h | ready |
| Sampling | Bidirectional paths | Paths start only at the camera, so caustics are slow. Also traces from lights and joins both (Veach and Guibas 1995), for caustics off rough or textured surfaces that manifold next event estimation's casters exclude. | high | 8 h | ready |

## Deferred

| Area | Item | Detail | Complexity | ETA | Status |
| --- | --- | --- | --- | --- | --- |
| Camera | Sensor noise model | Images are noise-free. Adds shot, read and dark noise and quantisation per the EMVA 1288 sensor standard, on the spectral sensor response's photon catches. Waits for spectral sensor response. | medium | 2 h | blocked |
| Camera | Multi-viewpoint compound eyes | Compound-eye facets share one viewpoint. Gives each its own position, direction and acceptance (Millward et al. 2022). | high | 3 h | ready |
| Light | Polarised light | Light carries no polarisation, so the sky pattern bees and flies navigate by is missing. Carries Stokes vectors through Mueller matrices at each scattering, from the sky model's polarisation. Waits for spectral sun and sky. | high | 8 h | blocked |
| Performance | Minified roughness and normals | Distant roughness, normal and bump maps sparkle at low sample counts. Averaging them before shading is biased: LEAN (Olano and Baker 2010) with GGX missed by up to a third in brightness, and MIP-mapped roughness is biased too. Needs a lobe that fits the filtered slopes. | high | 3 h | ready |
| Volume | Thin emissive media | Glowing volumes emit only where light scatters, so flames and glows are noisy. Adds emission along the ray (Simon et al. 2017). | medium | 2 h | ready |
| Output | Upscaling | Outputs a larger image from a smaller render, spatial or temporal (Xiao et al. 2020). Never replaces the converged Beauty. | medium | 3 h | ready |
