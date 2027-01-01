// Converts the 2026 Utah Teapot to glTF by running the official page's WebAssembly generator in the system's JavaScriptCore.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <JavaScriptCore/JavaScriptCore.h>
#include <glm/glm.hpp>

#include "gltf_writer.h"
#include "utah_mesh.h"

namespace {

// Calls the generator as the page's viewer does; slice() copies each array out of WebAssembly memory. An unlisted import is an error.
constexpr const char* kGenerate = R"js((function (bytes, resolution) {
    const module = new WebAssembly.Module(bytes);
    const imports = {};
    for (const { module: space, name } of WebAssembly.Module.imports(module)) {
        (imports[space] ??= {})[name] = () => { throw new Error(`the generator called ${name}`); };
    }
    let api;
    imports.env._emscripten_memcpy_js = (to, from, count) => { new Uint8Array(api.memory.buffer).copyWithin(to, from, from + count); };
    imports.env.emscripten_resize_heap = (size) => {
        const pageBytes = 65536;
        api.memory.grow(Math.ceil(((size >>> 0) - api.memory.buffer.byteLength) / pageBytes));
        return 1;
    };
    api = new WebAssembly.Instance(module, imports).exports;
    api.emscripten_stack_init();
    api.__wasm_call_ctors();

    const parts = 0b1111;  // handle, spout, lid and body
    const roundBottom = 3 << 4;
    const yukselInterior = 3 << 6;
    const shape = 0b11111 << 8;  // Blinn's scale, circular, trimmed, chamfered and curvature continuous
    const injectiveLayout = 2 << 14;
    const weld = 0b111 << 20;  // share a vertex only where normal and texture coordinate agree too
    const symmetricTriangles = 1 << 24;
    const bothSides = 0b11 << 26;
    const version2026 = parts | roundBottom | yukselInterior | shape | injectiveLayout | weld | symmetricTriangles | bothSides;
    const everyPatch = -1;
    api.tmesh_generate(version2026, resolution, everyPatch);
    return [new Float32Array(api.memory.buffer, api.tmesh_verts(), 8 * api.tmesh_numverts()).slice(),
            new Int32Array(api.memory.buffer, api.tmesh_faces(), 3 * api.tmesh_numfaces()).slice()];
}))js";

// The generator's interleaved vertex, z-up.
struct SourceVertex {
    std::array<float, 3> position;
    std::array<float, 3> normal;
    std::array<float, 2> uv;
};

using Context = std::unique_ptr<std::remove_pointer_t<JSGlobalContextRef>, decltype(&JSGlobalContextRelease)>;
using String = std::unique_ptr<std::remove_pointer_t<JSStringRef>, decltype(&JSStringRelease)>;

String makeString(const char* text) {
    return {JSStringCreateWithUTF8CString(text), &JSStringRelease};
}

// Every JavaScriptCore call reports through an exception slot; a filled one becomes a C++ exception carrying its message.
void throwIfRaised(JSContextRef context, JSValueRef raised) {
    if (raised == nullptr) {
        return;
    }
    const String text{JSValueToStringCopy(context, raised, nullptr), &JSStringRelease};
    std::string message(JSStringGetMaximumUTF8CStringSize(text.get()), '\0');
    message.resize(JSStringGetUTF8CString(text.get(), message.data(), message.size()) - 1);
    throw std::runtime_error(message);
}

// Element `index` of the generator's result, copied out as T.
template <typename T>
std::vector<T> takeArray(JSContextRef context, JSObjectRef result, unsigned int index) {
    JSValueRef raised = nullptr;
    JSValueRef element = JSObjectGetPropertyAtIndex(context, result, index, &raised);
    throwIfRaised(context, raised);
    JSObjectRef array = JSValueToObject(context, element, &raised);
    throwIfRaised(context, raised);
    const std::size_t bytes = JSObjectGetTypedArrayByteLength(context, array, &raised);
    throwIfRaised(context, raised);
    const void* data = JSObjectGetTypedArrayBytesPtr(context, array, &raised);
    throwIfRaised(context, raised);
    std::vector<T> values(bytes / sizeof(T));
    std::memcpy(values.data(), data, bytes);
    return values;
}

tools::GltfPrimitive generate(const std::filesystem::path& generator, int resolution) {
    std::ifstream file;
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.open(generator, std::ios::binary);
    std::vector<char> module{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};

    const Context context{JSGlobalContextCreate(nullptr), &JSGlobalContextRelease};
    JSValueRef raised = nullptr;
    JSValueRef function = JSEvaluateScript(context.get(), makeString(kGenerate).get(), nullptr, nullptr, 1, &raised);
    throwIfRaised(context.get(), raised);
    JSObjectRef bytes = JSObjectMakeTypedArrayWithBytesNoCopy(context.get(), kJSTypedArrayTypeUint8Array, module.data(), module.size(),
                                                              nullptr, nullptr, &raised);
    throwIfRaised(context.get(), raised);
    const std::array<JSValueRef, 2> arguments{bytes, JSValueMakeNumber(context.get(), resolution)};
    JSObjectRef callable = JSValueToObject(context.get(), function, &raised);
    throwIfRaised(context.get(), raised);
    JSValueRef returned = JSObjectCallAsFunction(context.get(), callable, nullptr, arguments.size(), arguments.data(), &raised);
    throwIfRaised(context.get(), raised);
    JSObjectRef result = JSValueToObject(context.get(), returned, &raised);
    throwIfRaised(context.get(), raised);
    const auto vertices = takeArray<SourceVertex>(context.get(), result, 0);
    const auto indices = takeArray<int>(context.get(), result, 1);

    float extent = 0.0F;
    for (const SourceVertex& vertex : vertices) {
        for (const float coordinate : vertex.position) {
            extent = std::max(extent, std::abs(coordinate));
        }
    }
    // Patches meeting on the symmetry plane evaluate its zero to differing rounding residue, which would leave the surface open there.
    const float rounding = extent * std::numeric_limits<float>::epsilon();
    const auto settle = [rounding](float coordinate) { return std::abs(coordinate) <= rounding ? 0.0F : coordinate; };

    tools::GltfPrimitive mesh;
    mesh.positions.reserve(vertices.size());
    mesh.normals.reserve(vertices.size());
    mesh.uvs.reserve(vertices.size());
    for (const SourceVertex& vertex : vertices) {
        // A quarter turn about x takes z-up to glTF's y-up and keeps the winding; glTF's v runs down the image.
        mesh.positions.emplace_back(settle(vertex.position[0]), settle(vertex.position[2]), settle(-vertex.position[1]));
        mesh.normals.emplace_back(vertex.normal[0], vertex.normal[2], -vertex.normal[1]);
        mesh.uvs.emplace_back(vertex.uv[0], 1.0F - vertex.uv[1]);
    }
    mesh.indices.assign(indices.begin(), indices.end());
    return mesh;
}

}  // namespace

int main(int argc, char** argv) {
    const std::span<char*> args(argv, static_cast<std::size_t>(argc));
    if (args.size() != 5 || std::strcmp(args[1], "--generator") != 0 || std::strcmp(args[3], "--out") != 0) {
        std::cerr << "usage: utah_mesh --generator teapot_generator.wasm --out PATH.gltf\n";
        return EXIT_FAILURE;
    }
    try {
        const std::filesystem::path outPath = args[4];
        const tools::utah::Settings settings = tools::utah::settings(std::filesystem::path(ASSET_ROOT_DIR) / "config/geometry.json");
        const tools::GltfPrimitive mesh = generate(args[2], settings.resolution);
        std::filesystem::create_directories(outPath.parent_path());
        tools::writeGltf(outPath, {mesh}, {glm::vec3(settings.metresPerUnit)});
        std::cout << "utah_mesh: wrote " << outPath.string() << " (" << mesh.indices.size() / 3 << " triangles)\n";
    } catch (const std::exception& e) {
        std::cerr << "utah_mesh: " << e.what() << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
