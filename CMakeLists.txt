cmake_minimum_required(VERSION 3.25)
project(Pathtracer LANGUAGES C CXX OBJCXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Single-config generators default to unoptimized if CMAKE_BUILD_TYPE is unset: measured 1.1s Release vs 47s+ (5M-triangle glTF load).
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Checked before anything reads one: an empty submodule otherwise fails as a missing CMakeLists.txt or header far from the cause.
foreach(source imgui/imgui.cpp mikktspace/mikktspace.c openimageio/CMakeLists.txt openpbr-bsdf/openpbr.h openpgl/CMakeLists.txt)
    if(NOT EXISTS ${CMAKE_SOURCE_DIR}/third_party/${source})
        message(FATAL_ERROR "third_party/${source} is missing, run: git submodule update --init --recursive")
    endif()
endforeach()

find_package(OpenGL REQUIRED)
find_package(glfw3 3.5 REQUIRED)
find_package(GLEW REQUIRED)
# Homebrew's glew config links OpenGL.framework by absolute path; a foreign SDK in -F shadows this build's own system frameworks.
set_property(TARGET GLEW::GLEW PROPERTY INTERFACE_LINK_LIBRARIES OpenGL::GL)
find_package(glm REQUIRED)
find_package(Imath REQUIRED)
find_package(OpenEXR REQUIRED)
find_package(OpenColorIO REQUIRED)
find_package(embree 4 CONFIG REQUIRED)
# The Denoised AOV's CPU denoiser; private to pathtracer_core, so no OIDN header reaches a consumer.
find_package(OpenImageDenoise 2 CONFIG REQUIRED)
# Path guiding's radiance field (Open PGL, ASWF), vendored at v0.7.1: static and private to pathtracer_core; its TBB is Embree's.
set(OPENPGL_BUILD_STATIC ON CACHE BOOL "Open PGL as a static library" FORCE)
# Open PGL asks for CMake 3.5's policies, deprecated; 3.12's also honour the TBB_ROOT it is given (CMP0074). This subdirectory alone.
set(CMAKE_POLICY_VERSION_MINIMUM 3.12)
add_subdirectory(third_party/openpgl EXCLUDE_FROM_ALL SYSTEM)
unset(CMAKE_POLICY_VERSION_MINIMUM)
# OpenImageIO v3.2.3.0 minus LibRaw (its libomp collides with torch's), its own project: as a subdirectory its include path breaks.
set(OIIO_SOURCE_DIR ${CMAKE_SOURCE_DIR}/third_party/openimageio)
set(OIIO_PREFIX ${CMAKE_BINARY_DIR}/openimageio)
# Its project() line carries the version, so a submodule bump reconfigures and rebuilds it.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${OIIO_SOURCE_DIR}/CMakeLists.txt)
# Codecs the renderer never uses (it reads EXR, writes EXR and PNG); Freetype stays for render_beauty's render_text.
set(OIIO_DISABLED LibRaw FFmpeg GIF Libheif JXL WebP OpenJPEG openjph OpenVDB Ptex DCMTK OpenCV libuhdr TBB)
list(TRANSFORM OIIO_DISABLED REPLACE "(.+)" "-DENABLE_\\1=OFF")
execute_process(COMMAND ${CMAKE_COMMAND} -S ${OIIO_SOURCE_DIR} -B ${OIIO_PREFIX}-build -G ${CMAKE_GENERATOR}
                        -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE} -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
                        -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER} -DCMAKE_OSX_SYSROOT=${CMAKE_OSX_SYSROOT}
                        "-DCMAKE_OSX_ARCHITECTURES=${CMAKE_OSX_ARCHITECTURES}" -DCMAKE_OSX_DEPLOYMENT_TARGET=${CMAKE_OSX_DEPLOYMENT_TARGET}
                        "-DCMAKE_PREFIX_PATH=${CMAKE_PREFIX_PATH}" -DCMAKE_INSTALL_PREFIX=${OIIO_PREFIX} -DCMAKE_INSTALL_MESSAGE=LAZY
                        -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DOIIO_BUILD_TOOLS=OFF -DOIIO_BUILD_TESTS=OFF
                        -DBUILD_TESTING=OFF -DUSE_PYTHON=OFF -DUSE_QT=OFF -DBUILD_DOCS=OFF -DINSTALL_DOCS=OFF -DINSTALL_FONTS=OFF
                        ${OIIO_DISABLED}
                OUTPUT_QUIET COMMAND_ERROR_IS_FATAL ANY)
cmake_host_system_information(RESULT OIIO_JOBS QUERY NUMBER_OF_LOGICAL_CORES)
# --config picks Release under a multi-config generator (Xcode), which has no CMAKE_BUILD_TYPE; single-config builds ignore it.
execute_process(COMMAND ${CMAKE_COMMAND} --build ${OIIO_PREFIX}-build --target install --config Release --parallel ${OIIO_JOBS}
                COMMAND_ERROR_IS_FATAL ANY)
# OIIO's static export links tsl::robin_map (header-only) but its package config omits the find_dependency for it.
find_package(tsl-robin-map CONFIG REQUIRED)
# OIIO compiles its own namespaced pugixml, yet that config also links any packaged one it finds: an unused dylib.
set(CMAKE_DISABLE_FIND_PACKAGE_pugixml ON)
find_package(OpenImageIO CONFIG REQUIRED PATHS ${OIIO_PREFIX} NO_DEFAULT_PATH)
unset(CMAKE_DISABLE_FIND_PACKAGE_pugixml)
# bench_log's floatCrc32 only. Not a new dependency: OpenImageIO already links zlib, so naming it makes the direct use explicit.
find_package(ZLIB REQUIRED)
# Boost.Math, header-only: ellint_3 for the disk light's spherical-ellipse sampler; nee_validate's Gauss-Kronrod oracle reuses it.
find_package(Boost 1.66 CONFIG REQUIRED COMPONENTS headers)
# OpenVDB installs a Find module beside its library, not a package config; finding libopenvdb first rules out Houdini's _sesi build.
find_library(OPENVDB_LIBRARY_FILE openvdb REQUIRED)
get_filename_component(OPENVDB_LIBRARY_DIR ${OPENVDB_LIBRARY_FILE} DIRECTORY)
list(APPEND CMAKE_MODULE_PATH ${OPENVDB_LIBRARY_DIR}/cmake/OpenVDB)
# FindOpenVDB sets a policy version older than CMP0167: NEW finds Boost by Boost's own config, CMake's FindBoost being removed.
set(CMAKE_POLICY_DEFAULT_CMP0167 NEW)

# Last of the packages: that directory also holds Find modules for OpenEXR and TBB, which must not shadow the configs found above.
find_package(OpenVDB 13 REQUIRED COMPONENTS openvdb nanovdb)

# Static-analysis gate on every build: -Wall -Wextra -Werror, clang-tidy per compile (non-fatal), cppcheck as its own target.
find_program(CLANG_TIDY_EXE NAMES clang-tidy)
if(CLANG_TIDY_EXE)
    # Homebrew's clang-tidy parses with the compiler's SDK and its libc++: Homebrew's own libc++ breaks on newer SDKs (27.2's float.h).
    set(MACOS_SDK_PATH ${CMAKE_OSX_SYSROOT})
    if(NOT MACOS_SDK_PATH)
        execute_process(COMMAND xcrun --show-sdk-path
                         OUTPUT_VARIABLE MACOS_SDK_PATH
                         OUTPUT_STRIP_TRAILING_WHITESPACE)
    endif()
    set(CLANG_TIDY_COMMAND ${CLANG_TIDY_EXE}
        --extra-arg=-isysroot --extra-arg=${MACOS_SDK_PATH} --extra-arg=-stdlib++-isystem --extra-arg=${MACOS_SDK_PATH}/usr/include/c++/v1)
endif()

# Every first-party target's compile flags in one place. NATIVE/IPO/TIDY are opt-in.
function(pathtracer_target_defaults target)
    cmake_parse_arguments(ARG "NATIVE;IPO;TIDY" "" "" ${ARGN})
    target_compile_options(${target} PRIVATE -Wall -Wextra -Werror -Wunused-member-function -Wunused-template)
    if(ARG_NATIVE)
        target_compile_options(${target} PRIVATE -march=native)
    endif()
    if(ARG_IPO AND IPO_SUPPORTED)
        set_target_properties(${target} PROPERTIES INTERPROCEDURAL_OPTIMIZATION TRUE)
    endif()
    if(ARG_TIDY AND CLANG_TIDY_EXE)
        set_target_properties(${target} PROPERTIES CXX_CLANG_TIDY "${CLANG_TIDY_COMMAND}")
    endif()
endfunction()

include(CheckIPOSupported)
check_ipo_supported(RESULT IPO_SUPPORTED)

# Build provenance for the startup spec block, at build time not configure time: the SHA keys benchmark-log records.
find_package(Git QUIET)
set(PATHTRACER_GENERATED_DIR ${CMAKE_BINARY_DIR}/generated)
add_custom_target(pathtracer_git_sha ALL
    COMMAND ${CMAKE_COMMAND} -DSOURCE_DIR=${CMAKE_SOURCE_DIR} -DOUTPUT=${PATHTRACER_GENERATED_DIR}/pathtracer_git_sha.h
            -DGIT_EXECUTABLE=${GIT_EXECUTABLE} -P ${CMAKE_SOURCE_DIR}/cmake/GitSha.cmake
    BYPRODUCTS ${PATHTRACER_GENERATED_DIR}/pathtracer_git_sha.h
    COMMENT "Stamping git SHA")
# Compile-time half of BuildInfo, $<CONFIG> for multi-config correctness. Hardcodes -march=native: a target that differs must not use it.
set(PATHTRACER_PROVENANCE_DEFINITIONS PATHTRACER_BUILD_TYPE="$<CONFIG>" PATHTRACER_MARCH="native" PATHTRACER_IPO=$<BOOL:${IPO_SUPPORTED}>)

find_program(CPPCHECK_EXE NAMES cppcheck)
if(CPPCHECK_EXE)
    cmake_host_system_information(RESULT CPPCHECK_JOBS QUERY NUMBER_OF_LOGICAL_CORES)
    add_custom_target(cppcheck
        COMMAND ${CPPCHECK_EXE} -j ${CPPCHECK_JOBS} --enable=warning,style,performance --std=c++20
                --suppress=missingInclude
                --suppressions-list=${CMAKE_SOURCE_DIR}/.cppcheck-suppressions
                -I ${CMAKE_SOURCE_DIR}/include
                ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tools
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        COMMENT "cppcheck over src/ and tools/")
endif()

# The comment budget: one line per comment, 140 columns, over every first-party source.
find_package(Python3 3.11 REQUIRED COMPONENTS Interpreter)
add_custom_target(comment_lint
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/comment_lint.py
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    COMMENT "comment budget over C++, GLSL, CMake, Python and the tool configs")

# Opt-in, default off: the pathtracer parses external glTF/JSON/EXR, where memory-safety tooling earns its keep.
option(PATHTRACER_SANITIZE "Build with AddressSanitizer + UndefinedBehaviorSanitizer" OFF)
if(PATHTRACER_SANITIZE)
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address,undefined)
endif()

set(IMGUI_DIR ${CMAKE_SOURCE_DIR}/third_party/imgui)

set(IMGUI_SOURCES
    ${IMGUI_DIR}/imgui.cpp
    ${IMGUI_DIR}/imgui_draw.cpp
    ${IMGUI_DIR}/imgui_tables.cpp
    ${IMGUI_DIR}/imgui_widgets.cpp
    ${IMGUI_DIR}/backends/imgui_impl_glfw.cpp
    ${IMGUI_DIR}/backends/imgui_impl_opengl3.cpp)

set(CGLTF_DIR ${CMAKE_SOURCE_DIR}/third_party/cgltf)
set(MIKKTSPACE_DIR ${CMAKE_SOURCE_DIR}/third_party/mikktspace)
set(JSON_DIR ${CMAKE_SOURCE_DIR}/third_party)

# Vendored, not ours to fix. OBJECT libraries since CXX_CLANG_TIDY is target-level only; kept separate so headless targets skip imgui.
add_library(vendored_cgltf OBJECT src/scene/cgltf_impl.cpp)
target_include_directories(vendored_cgltf PRIVATE ${CGLTF_DIR})
target_compile_options(vendored_cgltf PRIVATE -w)

add_library(vendored_mikktspace OBJECT ${MIKKTSPACE_DIR}/mikktspace.c)
target_compile_options(vendored_mikktspace PRIVATE -w)

add_library(vendored_imgui OBJECT ${IMGUI_SOURCES})
target_include_directories(vendored_imgui PRIVATE ${IMGUI_DIR} ${IMGUI_DIR}/backends)
target_link_libraries(vendored_imgui PRIVATE glfw)
target_compile_options(vendored_imgui PRIVATE -w)

# Colorimetry for pathtracer_core and rgb_spectrum_table. No -march=native or IPO: albedo_table's committed output must reproduce.
add_library(pathtracer_cie OBJECT src/scene/cie.cpp)
target_include_directories(pathtracer_cie PUBLIC include)
pathtracer_target_defaults(pathtracer_cie)
target_link_libraries(pathtracer_cie PRIVATE glm::glm)

# Jakob & Hanika 2019's RGB-to-spectrum table, fitted to this colorimetry at build time: 9.4 MB of floats, #embed-ed, not committed.
add_executable(rgb_spectrum_table tools/rgb_spectrum_table.cpp $<TARGET_OBJECTS:pathtracer_cie>)
target_include_directories(rgb_spectrum_table PRIVATE include tools)
pathtracer_target_defaults(rgb_spectrum_table)
target_link_libraries(rgb_spectrum_table PRIVATE glm::glm)
set(PATHTRACER_RGB_SPECTRUM_TABLE ${PATHTRACER_GENERATED_DIR}/rgb_spectrum.bin)
add_custom_command(OUTPUT ${PATHTRACER_RGB_SPECTRUM_TABLE} COMMAND rgb_spectrum_table ${PATHTRACER_RGB_SPECTRUM_TABLE}
                   DEPENDS rgb_spectrum_table VERBATIM)
# #embed searches --embed-dir, not -I (Clang 19+).
set_source_files_properties(src/scene/rgb_spectrum_data.cpp PROPERTIES OBJECT_DEPENDS "${PATHTRACER_RGB_SPECTRUM_TABLE}"
                            COMPILE_OPTIONS "--embed-dir=${PATHTRACER_GENERATED_DIR}")

# The renderer proper: every source that includes no GL, GLFW or imgui header, which is what lets tools/ and the C ABI link it.
add_library(pathtracer_core STATIC
    src/config/hud_config.cpp
    src/config/profile_config.cpp
    src/config/scene_config.cpp
    src/config/spectral_data.cpp
    src/debug/aov.cpp
    src/debug/aov_filters.cpp
    src/debug/bench_log.cpp
    src/debug/denoiser.cpp
    src/debug/frame_stats.cpp
    src/debug/histogram_curve.cpp
    src/debug/host_info.cpp
    src/debug/memory_tracker.cpp
    src/debug/power_spectrum.cpp
    src/debug/frame_profile.cpp
    src/debug/profiler.cpp
    src/gfx/display_optics.cpp
    src/gfx/hdr_image.cpp
    src/gfx/ocio_cpu_transform.cpp
    src/gfx/viewport.cpp
    src/scene/bsdf.cpp
    src/scene/camera.cpp
    src/scene/embree_accel.cpp
    src/scene/eon.cpp
    src/scene/environment_map.cpp
    src/scene/fuzz.cpp
    src/scene/gbuffer_shading.cpp
    src/scene/gltf_loader.cpp
    src/scene/lens.cpp
    src/scene/light.cpp
    src/scene/light_tree.cpp
    src/scene/manifold.cpp
    src/scene/material_binding.cpp
    src/scene/measured.cpp
    src/scene/medium.cpp
    src/scene/microfacet.cpp
    src/scene/path_trace_driver.cpp
    src/scene/path_guide.cpp
    src/scene/path_tracer.cpp
    src/scene/gbuffer.cpp
    src/scene/ray_types.cpp
    src/scene/rgb_spectrum_data.cpp
    src/scene/sampler.cpp
    src/scene/shading_scene.cpp
    src/scene/smith_walk.cpp
    src/scene/spectrum.cpp
    src/scene/thin_film.cpp
    src/scene/thread_pool.cpp
    src/scene/transport.cpp
    src/scene/volume.cpp
    src/api/headless_renderer.cpp
    $<TARGET_OBJECTS:pathtracer_cie>
    $<TARGET_OBJECTS:vendored_cgltf>
    $<TARGET_OBJECTS:vendored_mikktspace>)
# include/ and the json headers are PUBLIC because every consumer includes them; cgltf, MikkTSpace and the SHA header are internal.
target_include_directories(pathtracer_core PUBLIC include ${JSON_DIR})
target_include_directories(pathtracer_core PRIVATE ${CGLTF_DIR} ${MIKKTSPACE_DIR} ${CMAKE_SOURCE_DIR}/third_party/ltc-sheen ${PATHTRACER_GENERATED_DIR})
add_dependencies(pathtracer_core pathtracer_git_sha)
target_compile_definitions(pathtracer_core PRIVATE ${PATHTRACER_PROVENANCE_DEFINITIONS})
# glm gates gtx behind this; scene/rotation.h needs gtx/euler_angles' extractEulerAngleZYX, the inverse of its Rz * Ry * Rx.
target_compile_definitions(pathtracer_core PUBLIC GLM_ENABLE_EXPERIMENTAL)
pathtracer_target_defaults(pathtracer_core NATIVE IPO TIDY)
# OIIO first: its include dir then precedes /opt/homebrew/include, where a packaged OIIO's headers would shadow the vendored ones.
target_link_libraries(pathtracer_core PUBLIC OpenImageIO::OpenImageIO glm::glm embree OpenColorIO::OpenColorIO ZLIB::ZLIB)
target_link_libraries(pathtracer_core PRIVATE OpenImageDenoise openpgl Boost::headers)
# VDB density grids, read with OpenVDB and traced as NanoVDB; private like OIDN, behind volume.h's opaque VolumeSet.
target_link_libraries(pathtracer_core PRIVATE OpenVDB::openvdb OpenVDB::nanovdb)
# Enables NanoVDB's OpenVDB source-grid adaptor, which createNanoGrid needs to convert an openvdb::FloatGrid.
target_compile_definitions(pathtracer_core PRIVATE NANOVDB_USE_OPENVDB)

# The C ABI a foreign runtime binds to via ctypes. Shared, not static: it is dlopen'd, not linked.
add_library(pathtracer_c SHARED src/api/pathtracer_c.cpp)
target_compile_definitions(pathtracer_c PRIVATE ASSET_ROOT_DIR="${CMAKE_SOURCE_DIR}/assets")
pathtracer_target_defaults(pathtracer_c NATIVE IPO TIDY)
target_link_libraries(pathtracer_c PRIVATE pathtracer_core)

# The viewer's display path, GL without imgui: shared by the GUI and the GL display checks, so a test draws exactly what the viewer does.
add_library(pathtracer_gl STATIC
    src/gfx/gl_debug.cpp
    src/gfx/shader_program.cpp
    src/gfx/texture.cpp
    src/gfx/bloom_pass.cpp
    src/gfx/post_process_pass.cpp
    src/gfx/ocio_display_transform.cpp
    src/debug/histogram.cpp)
target_compile_definitions(pathtracer_gl PUBLIC GL_SILENCE_DEPRECATION)
target_compile_definitions(pathtracer_gl PRIVATE ASSET_ROOT_DIR="${CMAKE_SOURCE_DIR}/assets")
pathtracer_target_defaults(pathtracer_gl NATIVE IPO TIDY)
target_link_libraries(pathtracer_gl PUBLIC pathtracer_core glfw GLEW::GLEW OpenGL::GL)

# The GUI application: main.cpp plus the sources that touch GLFW windows or imgui. Everything else comes from pathtracer_gl and core.
add_executable(pathtracer
    src/main.cpp
    src/platform/window.cpp
    src/platform/display_link.mm
    src/platform/window_menu.mm
    src/scene/debug_camera_controller.cpp
    src/debug/gpu_timer.cpp
    src/debug/hud_overlay.cpp
    src/debug/perf_monitor_window.cpp
    src/debug/system_info.cpp
    src/debug/spec_report.cpp
    $<TARGET_OBJECTS:vendored_imgui>)
target_include_directories(pathtracer PRIVATE ${IMGUI_DIR} ${IMGUI_DIR}/backends)
target_compile_definitions(pathtracer PRIVATE ASSET_ROOT_DIR="${CMAKE_SOURCE_DIR}/assets")
# IPO is a free codegen speedup for the path tracer's hot loop (ray traversal, BSDF eval), no behaviour or quality change.
pathtracer_target_defaults(pathtracer NATIVE IPO TIDY)
target_link_libraries(pathtracer PRIVATE pathtracer_gl "-framework AppKit" "-framework QuartzCore")
set_source_files_properties(src/platform/display_link.mm src/platform/window_menu.mm PROPERTIES COMPILE_OPTIONS -fobjc-arc)

# Offline generator for display_dither_mask.inc: it produces a committed artifact rather than checking one, so it stays out of ctest.
add_executable(bluenoise_mask tools/bluenoise_mask.cpp)
pathtracer_target_defaults(bluenoise_mask NATIVE IPO)
target_link_libraries(bluenoise_mask PRIVATE pathtracer_core)

# Generator for assets/textures/macbeth.exr, macbeth.json's emission chart: a regenerable (gitignored) asset, written by every build.
add_executable(colorchecker_texture tools/colorchecker_texture.cpp)
target_compile_definitions(colorchecker_texture PRIVATE ASSET_ROOT_DIR="${CMAKE_SOURCE_DIR}/assets")
pathtracer_target_defaults(colorchecker_texture)
target_link_libraries(colorchecker_texture PRIVATE pathtracer_core)
set(PATHTRACER_MACBETH_TEXTURE ${CMAKE_SOURCE_DIR}/assets/textures/macbeth.exr)
add_custom_command(OUTPUT ${PATHTRACER_MACBETH_TEXTURE} COMMAND colorchecker_texture --out ${PATHTRACER_MACBETH_TEXTURE}
                   DEPENDS colorchecker_texture ${CMAKE_SOURCE_DIR}/assets/spectra/colorchecker_babelcolor_average.csv VERBATIM)

# Generator for assets/spectra/metamers.csv, the chart metamers.json lights twice: regenerable and gitignored likewise.
add_executable(metamer_chart tools/metamer_chart.cpp)
target_include_directories(metamer_chart PRIVATE tools)
target_compile_definitions(metamer_chart PRIVATE ASSET_ROOT_DIR="${CMAKE_SOURCE_DIR}/assets")
pathtracer_target_defaults(metamer_chart)
target_link_libraries(metamer_chart PRIVATE pathtracer_core)
set(PATHTRACER_METAMERS ${CMAKE_SOURCE_DIR}/assets/spectra/metamers.csv)
add_custom_command(OUTPUT ${PATHTRACER_METAMERS} COMMAND metamer_chart --out ${PATHTRACER_METAMERS}
                   DEPENDS metamer_chart ${CMAKE_SOURCE_DIR}/assets/spectra/colorchecker_babelcolor_average.csv VERBATIM)

# Generator for the torus io_validate measures generated tangents against, sized by geometry.json's tangentMesh; gitignored likewise.
add_executable(tangent_mesh tools/tangent_mesh.cpp)
target_include_directories(tangent_mesh PRIVATE tools ${JSON_DIR})
target_compile_definitions(tangent_mesh PRIVATE ASSET_ROOT_DIR="${CMAKE_SOURCE_DIR}/assets")
pathtracer_target_defaults(tangent_mesh)
target_link_libraries(tangent_mesh PRIVATE glm::glm)
set(PATHTRACER_TANGENT_MESH ${CMAKE_SOURCE_DIR}/assets/geometry/tangent/tangent_v001)
add_custom_command(OUTPUT ${PATHTRACER_TANGENT_MESH}.gltf ${PATHTRACER_TANGENT_MESH}.bin
                   COMMAND tangent_mesh --out ${PATHTRACER_TANGENT_MESH}.gltf
                   DEPENDS tangent_mesh ${CMAKE_SOURCE_DIR}/assets/config/geometry.json VERBATIM)

# Generator for the basic shapes primitives.json copies, cut as geometry.json's primitivesMesh says; gitignored likewise.
add_executable(primitives_mesh tools/primitives_mesh.cpp)
target_include_directories(primitives_mesh PRIVATE tools ${JSON_DIR})
target_compile_definitions(primitives_mesh PRIVATE ASSET_ROOT_DIR="${CMAKE_SOURCE_DIR}/assets")
pathtracer_target_defaults(primitives_mesh)
target_link_libraries(primitives_mesh PRIVATE glm::glm)
set(PATHTRACER_PRIMITIVES_MESH ${CMAKE_SOURCE_DIR}/assets/geometry/primitives/primitives_v001)
add_custom_command(OUTPUT ${PATHTRACER_PRIMITIVES_MESH}.gltf ${PATHTRACER_PRIMITIVES_MESH}.bin
                   COMMAND primitives_mesh --out ${PATHTRACER_PRIMITIVES_MESH}.gltf
                   DEPENDS primitives_mesh ${CMAKE_SOURCE_DIR}/assets/config/geometry.json VERBATIM)

option(PATHTRACER_FETCH_ASSETS "Download the geometry the utah, cloud and dragon scenes render" ON)
if(PATHTRACER_FETCH_ASSETS)
    # Third-party geometry, gitignored: fetched on the first build, each file held to the SHA-256 pinned in the script.
    set(PATHTRACER_FETCH_ASSET ${CMAKE_SOURCE_DIR}/tools/fetch_asset.py)
    set(PATHTRACER_CLOUD ${CMAKE_SOURCE_DIR}/assets/geometry/cloud/wdas_cloud_quarter.vdb)
    add_custom_command(OUTPUT ${PATHTRACER_CLOUD}
                       COMMAND ${Python3_EXECUTABLE} ${PATHTRACER_FETCH_ASSET} wdas_cloud_quarter --out ${PATHTRACER_CLOUD}
                       DEPENDS ${PATHTRACER_FETCH_ASSET} COMMENT "Fetching the WDAS cloud (47 MB)" VERBATIM)
    set(PATHTRACER_UTAH_GENERATOR ${PATHTRACER_GENERATED_DIR}/teapot_generator.wasm)
    add_custom_command(OUTPUT ${PATHTRACER_UTAH_GENERATOR}
                       COMMAND ${Python3_EXECUTABLE} ${PATHTRACER_FETCH_ASSET} utah_generator --out ${PATHTRACER_UTAH_GENERATOR}
                       DEPENDS ${PATHTRACER_FETCH_ASSET} COMMENT "Fetching the Utah Teapot generator" VERBATIM)

    # The generator's 2026 teapot as glTF, sized by geometry.json's utahMesh. JavaScriptCore is macOS's own WebAssembly runtime.
    add_executable(utah_mesh tools/utah_mesh.cpp)
    target_include_directories(utah_mesh PRIVATE tools ${JSON_DIR})
    target_compile_definitions(utah_mesh PRIVATE ASSET_ROOT_DIR="${CMAKE_SOURCE_DIR}/assets")
    pathtracer_target_defaults(utah_mesh)
    target_link_libraries(utah_mesh PRIVATE glm::glm "-framework JavaScriptCore")
    set(PATHTRACER_UTAH_MESH ${CMAKE_SOURCE_DIR}/assets/geometry/utah/utah_2026)
    add_custom_command(OUTPUT ${PATHTRACER_UTAH_MESH}.gltf ${PATHTRACER_UTAH_MESH}.bin
                       COMMAND utah_mesh --generator ${PATHTRACER_UTAH_GENERATOR} --out ${PATHTRACER_UTAH_MESH}.gltf
                       DEPENDS utah_mesh ${PATHTRACER_UTAH_GENERATOR} ${CMAKE_SOURCE_DIR}/assets/config/geometry.json VERBATIM)
    set(PATHTRACER_DRAGON_SCAN ${PATHTRACER_GENERATED_DIR}/dragon_vrip.ply)
    add_custom_command(OUTPUT ${PATHTRACER_DRAGON_SCAN}
                       COMMAND ${Python3_EXECUTABLE} ${PATHTRACER_FETCH_ASSET} stanford_dragon --out ${PATHTRACER_DRAGON_SCAN}
                       DEPENDS ${PATHTRACER_FETCH_ASSET} COMMENT "Fetching the Stanford Dragon" VERBATIM)

    # The Stanford Dragon as glTF: every scanned vertex and triangle, plus the normals the scan lacks.
    add_executable(dragon_mesh tools/dragon_mesh.cpp)
    target_include_directories(dragon_mesh PRIVATE tools ${JSON_DIR})
    pathtracer_target_defaults(dragon_mesh)
    target_link_libraries(dragon_mesh PRIVATE glm::glm)
    set(PATHTRACER_DRAGON_MESH ${CMAKE_SOURCE_DIR}/assets/geometry/dragon/dragon)
    add_custom_command(OUTPUT ${PATHTRACER_DRAGON_MESH}.gltf ${PATHTRACER_DRAGON_MESH}.bin
                       COMMAND dragon_mesh --scan ${PATHTRACER_DRAGON_SCAN} --out ${PATHTRACER_DRAGON_MESH}.gltf
                       DEPENDS dragon_mesh ${PATHTRACER_DRAGON_SCAN} VERBATIM)
    set(PATHTRACER_FETCHED_GEOMETRY ${PATHTRACER_CLOUD} ${PATHTRACER_UTAH_MESH}.gltf ${PATHTRACER_DRAGON_MESH}.gltf)
endif()
add_custom_target(generated_assets ALL DEPENDS ${PATHTRACER_MACBETH_TEXTURE} ${PATHTRACER_METAMERS} ${PATHTRACER_TANGENT_MESH}.gltf
                                               ${PATHTRACER_PRIMITIVES_MESH}.gltf ${PATHTRACER_FETCHED_GEOMETRY})

# Offline generator for albedo_table.inc. Built without -march=native or IPO: its output is committed source and must reproduce exactly.
add_executable(albedo_table tools/albedo_table.cpp)
target_include_directories(albedo_table PRIVATE include tools)
pathtracer_target_defaults(albedo_table)
target_link_libraries(albedo_table PRIVATE glm::glm)

# Shared validator harness (check.h, stats.h), depending on nothing but glm so the light validators need not link Embree or OIIO.
add_library(pathtracer_check OBJECT tools/check.cpp)
target_include_directories(pathtracer_check PUBLIC tools)
pathtracer_target_defaults(pathtracer_check NATIVE)
target_link_libraries(pathtracer_check PRIVATE glm::glm)

# Guards the harness's own invariants (NaN rejection, name-derived seeds): a broken assert macro would report success.
add_executable(check_selftest tools/check_selftest.cpp $<TARGET_OBJECTS:pathtracer_check>)
target_include_directories(check_selftest PRIVATE tools)
pathtracer_target_defaults(check_selftest NATIVE)
target_link_libraries(check_selftest PRIVATE glm::glm)

# A harness binary: tools/<target>.cpp, SOURCES and the check harness, native IPO codegen, linking LINK; ASSETS names assets/ for it.
function(pathtracer_add_check target)
    cmake_parse_arguments(ARG "ASSETS" "LINK" "SOURCES" ${ARGN})
    add_executable(${target} tools/${target}.cpp ${ARG_SOURCES} $<TARGET_OBJECTS:pathtracer_check>)
    target_include_directories(${target} PRIVATE tools)
    pathtracer_target_defaults(${target} NATIVE IPO)
    target_link_libraries(${target} PRIVATE ${ARG_LINK})
    if(ARG_ASSETS)
        target_compile_definitions(${target} PRIVATE ASSET_ROOT_DIR="${CMAKE_SOURCE_DIR}/assets")
    endif()
endfunction()

# Every validator links pathtracer_core and pathtracer_check; what each asserts is documented at the top of its own tools/*.cpp.
foreach(validator embree_validate bsdf_validate sampler_validate nee_validate light_tree_validate gbuffer_validate driver_validate
                  display_validate filter_validate camera_validate)
    pathtracer_add_check(${validator} LINK pathtracer_core)
endforeach()
# integrator_validate and io_validate resolve real assets/ files against named instances -- the materialOverrides path.
pathtracer_add_check(integrator_validate LINK pathtracer_core ASSETS)
pathtracer_add_check(io_validate LINK pathtracer_core ASSETS)
target_compile_definitions(io_validate PRIVATE DRAGON_SCAN="${PATHTRACER_GENERATED_DIR}/dragon_vrip.ply")
# Traces copies against their triangles, and measures the shapes and the scene primitives_mesh's settings make.
pathtracer_add_check(instance_validate LINK pathtracer_core ASSETS)
add_dependencies(instance_validate generated_assets)
add_dependencies(io_validate generated_assets)

# Volumes, plus the shipped cloud against the placement its scene authors.
pathtracer_add_check(volume_validate LINK pathtracer_core ASSETS)
add_dependencies(volume_validate generated_assets)

# The viewer's GL display path run in a hidden context against the CPU encode; each check skips where no context can be created.
pathtracer_add_check(display_gl_validate LINK pathtracer_gl)

target_link_libraries(nee_validate PRIVATE Boost::headers)
# camera_validate drives the viewer's orbit controller too; its fly input reads a Window, so that TU and GLFW link without a window.
target_sources(camera_validate PRIVATE src/scene/debug_camera_controller.cpp src/platform/window.cpp)
target_link_libraries(camera_validate PRIVATE glfw)
# volume_validate writes its grids as .vdb files with OpenVDB, so they reach the renderer through the one loading path a scene uses.
target_include_directories(volume_validate PRIVATE src/scene)
target_link_libraries(volume_validate PRIVATE OpenVDB::openvdb)

# Adobe's openpbr-bsdf as a numerical oracle: its headers reach this validator alone, never pathtracer_core; src/scene for the slab API.
pathtracer_add_check(openpbr_reference_validate LINK pathtracer_core)
target_include_directories(openpbr_reference_validate PRIVATE src/scene)
target_include_directories(openpbr_reference_validate SYSTEM PRIVATE third_party/openpbr-bsdf)
# Its companion report, Markdown on stdout for results/: where Adobe departs by design, measured rather than asserted.
add_executable(openpbr_reference_report tools/openpbr_reference_report.cpp)
target_include_directories(openpbr_reference_report PRIVATE tools src/scene)
target_include_directories(openpbr_reference_report SYSTEM PRIVATE third_party/openpbr-bsdf)
pathtracer_target_defaults(openpbr_reference_report NATIVE IPO)
target_link_libraries(openpbr_reference_report PRIVATE pathtracer_core)

# CIE 1931 module and measured spectral data, checked end to end against the Fresnel and spectra the renderer shades with.
pathtracer_add_check(colour_validate LINK pathtracer_core ASSETS)
add_dependencies(colour_validate generated_assets)

# The headless render path through HeadlessRenderer: producer dispatch, per-AOV channel counts, agreement with renderPathTraced.
pathtracer_add_check(api_validate LINK pathtracer_core ASSETS)

# The exported C ABI as a foreign caller sees it: links only the shared library, and compiles pathtracer_c.h as strict ISO C11.
add_executable(c_abi_validate tools/c_abi_validate.cpp tools/c_abi_header.c $<TARGET_OBJECTS:pathtracer_check>)
target_include_directories(c_abi_validate PRIVATE include tools)
set_target_properties(c_abi_validate PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
set_source_files_properties(tools/c_abi_header.c PROPERTIES COMPILE_OPTIONS "-pedantic-errors")
pathtracer_target_defaults(c_abi_validate NATIVE)
target_link_libraries(c_abi_validate PRIVATE pathtracer_c)

# Headless before/after comparison renders. Not a correctness gate: its output is a picture, and a full render outlasts any validator.
pathtracer_add_check(render_beauty LINK pathtracer_core ASSETS)

# Timing harness, not a correctness gate, so it stays out of the add_test loop. Same flags as the validators, timing the shipped codegen.
add_executable(gbuffer_bench tools/gbuffer_bench.cpp)
target_compile_definitions(gbuffer_bench PRIVATE ASSET_ROOT_DIR="${CMAKE_SOURCE_DIR}/assets")
pathtracer_target_defaults(gbuffer_bench NATIVE IPO)
target_link_libraries(gbuffer_bench PRIVATE pathtracer_core)

# Benchmark-log analysis and randomized interleaved A/B runner. Not a gate: its verdict is a confidence interval for a human.
add_executable(bench_compare tools/bench_compare.cpp)
target_include_directories(bench_compare PRIVATE include tools ${JSON_DIR})
pathtracer_target_defaults(bench_compare)


# All correctness tools run under `ctest --test-dir build`; previously buildable but unrun unless someone invoked them by hand.
enable_testing()

# Concurrent checks would each size a pool to hardware_concurrency(), so each declares PROCESSORS for ctest's job pool.
include(ProcessorCount)
ProcessorCount(PATHTRACER_HOST_PROCESSORS)
if(PATHTRACER_HOST_PROCESSORS EQUAL 0)
    set(PATHTRACER_HOST_PROCESSORS 1)
endif()
math(EXPR PATHTRACER_TEST_THREADS "${PATHTRACER_HOST_PROCESSORS} / 4")
if(PATHTRACER_TEST_THREADS LESS 1)
    set(PATHTRACER_TEST_THREADS 1)
endif()

include(${CMAKE_SOURCE_DIR}/cmake/PathtracerChecks.cmake)

# Image-level gates needing the real scene, glTF and material stack. Small and short: a gate that takes minutes stops being run.
add_test(NAME image.determinism
         COMMAND render_beauty --scene scenes/cornell.json --width 48 --height 36 --passes 8
                 --assert-deterministic)
set_tests_properties(image.determinism PROPERTIES LABELS "image;fast;exact" TIMEOUT 300)

# A G-buffer AOV runs no path-traced passes; reducing over that empty set segfaulted until the reporting learned to say so.
add_test(NAME image.gbuffer_aov
         COMMAND render_beauty --scene scenes/cornell.json --width 48 --height 36 --passes 4
                 --aov depth --out gbuffer_aov.png)
set_tests_properties(image.gbuffer_aov PROPERTIES LABELS "image;fast;exact" TIMEOUT 300)

# The same lane through a fisheye whose image circle sits inside the gate: every G-buffer AOV renders under either projection.
add_test(NAME image.gbuffer_aov_fisheye
         COMMAND render_beauty --scene scenes/cornell.json --width 48 --height 36 --passes 4
                 --aov depth --fisheye 4 --out gbuffer_aov_fisheye.png)
set_tests_properties(image.gbuffer_aov_fisheye PROPERTIES LABELS "image;fast;exact" TIMEOUT 300)

# The same lane through the lat-long: its pole rows give the overlays the most anisotropic ray differential any lens produces.
add_test(NAME image.gbuffer_aov_omnidirectional
         COMMAND render_beauty --scene scenes/cornell.json --width 48 --height 24 --passes 4
                 --aov depth --omnidirectional --out gbuffer_aov_omnidirectional.png)
set_tests_properties(image.gbuffer_aov_omnidirectional PROPERTIES LABELS "image;fast;exact" TIMEOUT 300)

# The mosaic path: every AOV through its display mapping into the 4096x2304 grid, exit code the verdict.
add_test(NAME image.contact_sheet
         COMMAND render_beauty --scene scenes/cornell.json --width 48 --height 27 --passes 4
                 --rectilinear --square --contact-sheet contact_sheet.png)
set_tests_properties(image.contact_sheet PROPERTIES LABELS "image;fast;exact" TIMEOUT 300)

add_test(NAME image.convergence
         COMMAND render_beauty --scene scenes/cornell.json --width 48 --height 36 --passes 64
                 --assert-converged)
set_tests_properties(image.convergence PROPERTIES LABELS "image;slow;statistical" TIMEOUT 900
                     PROCESSORS ${PATHTRACER_TEST_THREADS})

# The generated assets end to end through the scenes that use them, and the fetched ones where they ship.
set(PATHTRACER_GENERATED_SCENES primitives metamers)
if(PATHTRACER_FETCH_ASSETS)
    list(APPEND PATHTRACER_GENERATED_SCENES utah cloud dragon)
endif()
foreach(scene IN LISTS PATHTRACER_GENERATED_SCENES)
    add_test(NAME image.scene_${scene}
             COMMAND render_beauty --scene scenes/${scene}.json --width 48 --height 27 --passes 4 --out scene_${scene}.png)
    set_tests_properties(image.scene_${scene} PROPERTIES LABELS "image;fast;exact" TIMEOUT 300)
endforeach()

# The comment budget is a gate, not a report, so it runs with the rest; its own lexer is tested separately.
add_test(NAME style.comment_budget
         COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/comment_lint.py
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
set_tests_properties(style.comment_budget PROPERTIES LABELS "style;fast;exact" TIMEOUT 120)

add_test(NAME style.comment_lint_selftest
         COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/test_comment_lint.py
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
set_tests_properties(style.comment_lint_selftest PROPERTIES LABELS "style;fast;exact" TIMEOUT 120)

# The build's downloader, against a loopback server.
add_test(NAME build.fetch_asset COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/test_fetch_asset.py)
set_tests_properties(build.fetch_asset PROPERTIES LABELS "build;fast;exact" TIMEOUT 120)

# Every module the binding suite imports, OpenEXR included: without it the CLI parity test skips and the gate passes empty.
execute_process(COMMAND ${Python3_EXECUTABLE} -c "import pytest, numpy, OpenEXR, Imath"
                RESULT_VARIABLE PATHTRACER_PYTEST_MISSING OUTPUT_QUIET ERROR_QUIET)
if(PATHTRACER_PYTEST_MISSING)
    message(STATUS "api.python not registered: ${Python3_EXECUTABLE} lacks pytest, numpy, OpenEXR or Imath")
else()
    # The library and CLI under test are this build's, wherever it lives, not the source tree's default build/.
    add_test(NAME api.python
             COMMAND ${Python3_EXECUTABLE} -m pytest -q -rs python/tests
             WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    set_tests_properties(api.python PROPERTIES LABELS "api;fast;exact" TIMEOUT 300
                         PROCESSORS ${PATHTRACER_TEST_THREADS}
                         ENVIRONMENT "PATHTRACER_LIB=$<TARGET_FILE:pathtracer_c>;PATHTRACER_RENDER_BEAUTY=$<TARGET_FILE:render_beauty>")
endif()

# Migrated to tools/check.h: one ctest entry per check, discovered from the binary itself.
pathtracer_discover_checks(check_selftest)
pathtracer_discover_checks(sampler_validate)
pathtracer_discover_checks(embree_validate)
pathtracer_discover_checks(gbuffer_validate)
pathtracer_discover_checks(nee_validate)
pathtracer_discover_checks(light_tree_validate)
pathtracer_discover_checks(integrator_validate)
pathtracer_discover_checks(bsdf_validate)
pathtracer_discover_checks(driver_validate)
pathtracer_discover_checks(io_validate)
pathtracer_discover_checks(instance_validate)
pathtracer_discover_checks(display_validate)
pathtracer_discover_checks(display_gl_validate)
pathtracer_discover_checks(colour_validate)
pathtracer_discover_checks(api_validate)
pathtracer_discover_checks(c_abi_validate)
pathtracer_discover_checks(filter_validate)
pathtracer_discover_checks(camera_validate)
pathtracer_discover_checks(volume_validate)
pathtracer_discover_checks(openpbr_reference_validate)

