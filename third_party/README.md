# Third-party dependencies

Vendored here rather than resolved by a package manager, so a checkout builds without a fetch step.

**The rule:** a single-header library is copied in as that one file; a multi-file library is a git submodule.
Copying a header is the whole dependency and a submodule for one file is pure plumbing, but copying a source
tree means hand-tracking upstream, which a submodule pin does for free. That is why imgui, MikkTSpace (a `.c` plus its
`.h`), openpbr-bsdf, Open PGL and OpenImageIO are the entries in `.gitmodules`.

| Library | Version | Upstream | Vendored as | Licence |
|---|---|---|---|---|
| cgltf | 1.15 | https://github.com/jkuhlmann/cgltf | `cgltf/cgltf.h`, single header | MIT |
| nlohmann/json | 3.11.3 | https://github.com/nlohmann/json | `nlohmann/json.hpp`, single header | MIT |
| Dear ImGui | v1.92.9 (`01380c5`) | https://github.com/ocornut/imgui | submodule, `shallow = true` | MIT |
| MikkTSpace | 1.0 (`3e895b4`) | https://github.com/mmikk/MikkTSpace | submodule, `shallow = true` | zlib |
| ltc-sheen | `9262411` | https://github.com/tizian/ltc-sheen | `ltc-sheen/ltc_table_sheen_volume.cpp`, one data file, unmodified | Apache-2.0 |
| openpbr-bsdf | `c91aad1` | https://github.com/adobe/openpbr-bsdf | submodule, `shallow = true`; validator-only | Apache-2.0 |
| Open PGL | v0.7.1 (`5c50cd7`) | https://github.com/OpenPathGuidingLibrary/openpgl | submodule, `shallow = true`; built static | Apache-2.0 |
| OpenImageIO | v3.2.3.0 (`3b65ccf`) | https://github.com/AcademySoftwareFoundation/OpenImageIO | submodule, `shallow = true`; built static | Apache-2.0 |

Versions are read from the sources themselves: `cgltf.h`'s banner comment, `json.hpp`'s
`NLOHMANN_JSON_VERSION_*` macros, the imgui submodule's tag, and `mikktspace.h`'s `Version:` line plus the pinned commit. Update a single-header library by replacing
the file and editing the row above; update a submodule with `git submodule update --remote third_party/<name>`.

Only six of imgui's sources are compiled (`imgui{,_draw,_tables,_widgets}.cpp` plus the GLFW and OpenGL3
backends); the rest of the submodule tree is unused.

Build-system dependencies resolved externally, not vendored: Embree 4, OpenEXR, Imath, OpenColorIO,
Open Image Denoise 2, OpenVDB 13 with NanoVDB, HEALPix C++ 3.83, GLFW 3.5, GLEW, glm, OpenGL, zlib.

HEALPix C++ (Gorski et al. 2005; https://healpix.sourceforge.io) is the healpix lens's grid: its `Healpix_Base` numbers, centres
and bounds the cells. Homebrew's `healpix` installs it with a `healpix_cxx` pkg-config file, which `CMakeLists.txt` reads; it is linked
privately into `pathtracer_core`, so only `src/scene/healpix.cpp` sees its headers. It is licensed under the GNU GPL, version 2 or
later, so a distributed binary of this renderer is a GPL work. The Python examples read the maps with healpy, also GPL.

OpenVDB reads `.vdb` density grids, and its NanoVDB headers hold them for tracing. OpenVDB installs a `FindOpenVDB.cmake`
module beside its library rather than a package config, so `CMakeLists.txt` finds `libopenvdb` first and loads the module
from there. That also keeps out an OpenVDB bundled with another application, such as Houdini's `libopenvdb_sesi`.

ltc-sheen supplies the 32x32 LTC coefficient table of Zeltner, Burley and Chiang 2022 (`fitting/python/data/`), the fit to
the volumetric SGGX sheen OpenPBR's fuzz specifies; `src/scene/fuzz.cpp` compiles it as published through a two-name shim.

openpbr-bsdf is Adobe's OpenPBR 1.1.1 BSDF, a numerical oracle and never linked into the renderer: only
`tools/openpbr_reference_validate.cpp` and `tools/openpbr_reference_report.cpp` include it, as a SYSTEM include path.

Open PGL (Academy Software Foundation; Intel until 2026) is path guiding's radiance field: parallax-aware von Mises-Fisher mixtures in a
kd-tree (Ruppert, Herholz and Lensch 2020), the line of Vorba et al. 2014 that Manuka cites for its guiding. Not in Homebrew, so
`CMakeLists.txt` builds it with `add_subdirectory(... EXCLUDE_FROM_ALL SYSTEM)` as a static library, NEON on Apple silicon, against
the TBB Embree already uses; it is linked privately into `pathtracer_core`, so only `src/scene` sees its headers.

OpenImageIO (Academy Software Foundation) reads the EXR textures and skies and writes EXR and PNG. It is vendored because packaged
builds link LibRaw, a RAW camera decoder this renderer never uses, which links the LLVM OpenMP runtime (`libomp`); PyTorch's wheels
bundle their own `libomp`, and a process holding both segfaults in the runtime's fork barrier. `CMakeLists.txt` configures, builds and
installs it at configure time into `build/openimageio` as its own project, since as a subdirectory its `${CMAKE_SOURCE_DIR}/src/include`
resolves into this tree, then imports it through its own package config. It is static, without tools, tests, docs, Python or Qt,
and without the optional codecs: LibRaw, FFmpeg, GIF, HEIF, JPEG XL, WebP, JPEG 2000, OpenJPH, OpenVDB, Ptex, DICOM, OpenCV, UltraHDR
and TBB. PNG and Freetype (`render_beauty`'s contact-sheet labels) stay, beside its required OpenEXR, OpenColorIO, libtiff, libjpeg,
zlib, fmt and robin-map. `pathtracer_core` links it first, so its headers precede `/opt/homebrew/include`, where a packaged
OpenImageIO would shadow them.

Licence texts for the vendored libraries are in `NOTICE`; the Apache-2.0 texts are `ltc-sheen/LICENSE`, `openpbr-bsdf/LICENSE`,
`openpgl/LICENSE.txt` and `openimageio/LICENSE.md`.
