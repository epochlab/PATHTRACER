#include "pathtracer/scene/gltf_loader.h"

#include <cgltf.h>
#include <mikktspace.h>

#include <algorithm>
#include <cstddef>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <glm/gtc/type_ptr.hpp>

#include "pathtracer/gfx/ocio_cpu_transform.h"
#include "shading_math.h"

namespace pathtracer::scene {

namespace {

glm::mat4 localNodeTransform(const cgltf_node* node) {
    if (node->has_matrix) {
        return glm::make_mat4(node->matrix);
    }
    float local[16];
    cgltf_node_transform_local(node, local);
    return glm::make_mat4(local);
}

// POSITION is the one attribute glTF 2.0 requires; every other accessor is nullptr when the primitive omits it.
struct AttributeAccessors {
    const cgltf_accessor* position;
    const cgltf_accessor* normal;   // nullptr means flat normals, which glTF 2.0 3.7.2.1 says clients MUST compute
    const cgltf_accessor* uv;       // TEXCOORD_0; nullptr means uv 0, so textures read one texel and MikkTSpace has no chart
    const cgltf_accessor* tangent;  // nullptr means generated: MikkTSpace with uv, else a basis about the normal
    const cgltf_accessor* color;    // COLOR_0; nullptr means "no vertex colour"
};

// Locates POSITION plus the optional NORMAL, TEXCOORD_0, TANGENT and COLOR_0; nullopt for no POSITION or a sparse accessor.
std::optional<AttributeAccessors> findAttributeAccessors(const cgltf_primitive& prim) {
    AttributeAccessors acc{nullptr, nullptr, nullptr, nullptr, nullptr};
    for (cgltf_size ai = 0; ai < prim.attributes_count; ++ai) {
        const cgltf_attribute& attr = prim.attributes[ai];
        if (attr.type == cgltf_attribute_type_position) {
            acc.position = attr.data;
        } else if (attr.type == cgltf_attribute_type_normal) {
            acc.normal = attr.data;
        } else if (attr.type == cgltf_attribute_type_texcoord && attr.index == 0) {
            acc.uv = attr.data;
        } else if (attr.type == cgltf_attribute_type_tangent) {
            acc.tangent = attr.data;
        } else if (attr.type == cgltf_attribute_type_color && attr.index == 0) {
            acc.color = attr.data;
        }
    }
    if (acc.position == nullptr) {
        std::cerr << "loadGltf: primitive missing POSITION\n";
        return std::nullopt;
    }
    const auto sparse = [](const cgltf_accessor* accessor) { return accessor != nullptr && accessor->is_sparse; };
    if (sparse(acc.position) || sparse(acc.normal) || sparse(acc.uv) || sparse(acc.tangent) || sparse(acc.color)) {
        std::cerr << "loadGltf: sparse accessors are not supported\n";
        return std::nullopt;
    }
    return acc;
}

std::vector<ShadingVertex> readVertices(const AttributeAccessors& acc) {
    std::vector<ShadingVertex> vertices(acc.position->count, ShadingVertex{});
    for (cgltf_size vi = 0; vi < acc.position->count; ++vi) {
        ShadingVertex& v = vertices[vi];
        cgltf_accessor_read_float(acc.position, vi, &v.position.x, 3);
        if (acc.normal != nullptr) {
            cgltf_accessor_read_float(acc.normal, vi, &v.normal.x, 3);
        }
        // No V flip: glTF's v=0-at-top already matches loadExr's row-0-at-top convention.
        if (acc.uv != nullptr) {
            cgltf_accessor_read_float(acc.uv, vi, &v.uv.x, 2);
        }
        if (acc.tangent != nullptr) {
            cgltf_accessor_read_float(acc.tangent, vi, &v.tangent.x, 4);
        }
        if (acc.color != nullptr) {
        // COLOR_0 may be VEC3 or VEC4 and cgltf defaults no 4th component, so the read is sized to the accessor; alpha is dropped.
            float raw[4] = {1.0F, 1.0F, 1.0F, 1.0F};
            cgltf_accessor_read_float(acc.color, vi, raw, cgltf_num_components(acc.color->type));
            v.colour = Rgb(raw[0], raw[1], raw[2]);
        }
    }
    if (acc.color != nullptr && !vertices.empty()) {
        // glTF's COLOR_0 is linear BT.709; the scene space holds ACEScg, so the colours convert once here.
        std::vector<glm::vec3> colours(vertices.size());
        std::ranges::transform(vertices, colours.begin(), [](const ShadingVertex& v) { return v.colour.vec3(); });
        pathtracer::gfx::convertToSceneSpace({glm::value_ptr(colours.front()), colours.size() * 3}, pathtracer::gfx::kOcioLinearRec709);
        for (std::size_t vi = 0; vi < vertices.size(); ++vi) {
            vertices[vi].colour = Rgb(colours[vi]);
        }
    }
    return vertices;
}

// Rejects a sparse index accessor for the same reason; a missing one means the implied 0..vertexCount-1 (glTF 2.0 3.7.2.1).
std::optional<std::vector<unsigned int>> readIndices(const cgltf_accessor* indicesAcc, cgltf_size vertexCount) {
    if (indicesAcc == nullptr) {
        std::vector<unsigned int> indices(vertexCount);
        std::iota(indices.begin(), indices.end(), 0U);
        return indices;
    }
    if (indicesAcc->is_sparse) {
        std::cerr << "loadGltf: sparse accessors are not supported\n";
        return std::nullopt;
    }
    std::vector<unsigned int> indices(indicesAcc->count);
    for (cgltf_size ii = 0; ii < indicesAcc->count; ++ii) {
        indices[ii] = static_cast<unsigned int>(cgltf_accessor_read_index(indicesAcc, ii));
    }
    return indices;
}

// glTF 2.0 3.7.2.1's flat normals: each corner unwelded and given its face's cross(e1, e2), the authored winding's front.
void generateFlatNormals(std::vector<ShadingVertex>& vertices, std::vector<unsigned int>& indices) {
    std::vector<ShadingVertex> corners(indices.size());
    std::transform(indices.begin(), indices.end(), corners.begin(), [&](unsigned int index) { return vertices[index]; });
    std::iota(indices.begin(), indices.end(), 0U);
    for (std::size_t i = 0; i + 2 < corners.size(); i += 3) {
        const glm::vec3 normal =
            glm::normalize(glm::cross(corners[i + 1].position - corners[i].position, corners[i + 2].position - corners[i].position));
        corners[i].normal = corners[i + 1].normal = corners[i + 2].normal = normal;
    }
    vertices = std::move(corners);
}

// No uv is no tangent-space chart for MikkTSpace to follow: any basis about the normal is then as valid, so Duff et al. 2017's.
void generateBasisTangents(std::vector<ShadingVertex>& vertices) {
    for (ShadingVertex& v : vertices) {
        v.tangent = glm::vec4(glm::transpose(toFrameAbout(v.normal))[0], 1.0F);
    }
}

// The corner a MikkTSpace callback names: the context's user data is the unwelded corner list, three corners per face.
ShadingVertex& cornerOf(const SMikkTSpaceContext* context, int face, int vert) {
    auto& corners = *static_cast<std::vector<ShadingVertex>*>(context->m_pUserData);
    return corners[(3 * static_cast<std::size_t>(face)) + static_cast<std::size_t>(vert)];
}

// MikkTSpace (Mikkelsen 2008), the reference bakers use; it welds by value itself and returns one tangent per corner, so corners unweld.
bool generateTangents(std::vector<ShadingVertex>& vertices, std::vector<unsigned int>& indices) {
    std::vector<ShadingVertex> corners(indices.size());
    std::transform(indices.begin(), indices.end(), corners.begin(), [&](unsigned int index) { return vertices[index]; });
    std::iota(indices.begin(), indices.end(), 0U);

    SMikkTSpaceInterface callbacks{};
    callbacks.m_getNumFaces = [](const SMikkTSpaceContext* context) {
        return static_cast<int>(static_cast<std::vector<ShadingVertex>*>(context->m_pUserData)->size() / 3);
    };
    callbacks.m_getNumVerticesOfFace = [](const SMikkTSpaceContext* /*context*/, int /*face*/) { return 3; };
    callbacks.m_getPosition = [](const SMikkTSpaceContext* context, float out[], int face, int vert) {
        std::copy_n(&cornerOf(context, face, vert).position.x, 3, out);
    };
    callbacks.m_getNormal = [](const SMikkTSpaceContext* context, float out[], int face, int vert) {
        std::copy_n(&cornerOf(context, face, vert).normal.x, 3, out);
    };
    callbacks.m_getTexCoord = [](const SMikkTSpaceContext* context, float out[], int face, int vert) {
        std::copy_n(&cornerOf(context, face, vert).uv.x, 2, out);
    };
    // glTF v runs down the image while tangent-space +y is image-up (glTF 2.0 3.9.3), so glTF's w is MikkTSpace's sign negated.
    callbacks.m_setTSpaceBasic = [](const SMikkTSpaceContext* context, const float tangent[], float sign, int face, int vert) {
        cornerOf(context, face, vert).tangent = glm::vec4(tangent[0], tangent[1], tangent[2], -sign);
    };
    const SMikkTSpaceContext context{&callbacks, &corners};
    if (genTangSpaceDefault(&context) == 0) {
        std::cerr << "loadGltf: MikkTSpace tangent generation failed\n";
        return false;
    }
    vertices = std::move(corners);
    return true;
}

// Expands a strip or fan to a list in glTF 2.0 3.7.2.1's per-triangle vertex order, which is what fixes each face's winding.
std::vector<unsigned int> toTriangleList(std::vector<unsigned int> indices, cgltf_primitive_type type) {
    if (type == cgltf_primitive_type_triangles) {
        return indices;
    }
    const std::size_t triangleCount = indices.size() < 3 ? 0 : indices.size() - 2;
    std::vector<unsigned int> list;
    list.reserve(3 * triangleCount);
    if (type == cgltf_primitive_type_triangle_strip) {
        for (std::size_t i = 0; i < triangleCount; ++i) {
            list.insert(list.end(), {indices[i], indices[i + 1 + (i % 2)], indices[i + 2 - (i % 2)]});
        }
    } else {
        for (std::size_t i = 0; i < triangleCount; ++i) {
            list.insert(list.end(), {indices[i + 1], indices[i + 2], indices[0]});
        }
    }
    return list;
}

// True for the triangle topologies; points and lines have no area, so no ray can hit them and they carry no surface.
bool isSurface(cgltf_primitive_type type) {
    return type == cgltf_primitive_type_triangles || type == cgltf_primitive_type_triangle_strip ||
           type == cgltf_primitive_type_triangle_fan;
}

// Reads one triangle-topology primitive in its own space, failing with nullopt rather than defaulting geometry it cannot read.
std::optional<SharedMesh> loadPrimitive(const cgltf_primitive& prim, bool vertexColor) {
    std::optional<AttributeAccessors> acc = findAttributeAccessors(prim);
    if (!acc.has_value()) {
        return std::nullopt;
    }
    if (!vertexColor) {
        acc->color = nullptr;
    }
    std::optional<std::vector<unsigned int>> stream = readIndices(prim.indices, acc->position->count);
    if (!stream.has_value()) {
        return std::nullopt;
    }
    std::vector<unsigned int> indices = toTriangleList(std::move(*stream), prim.type);
    std::vector<ShadingVertex> vertices = readVertices(*acc);
    if (acc->normal == nullptr) {
        generateFlatNormals(vertices, indices);
    }
    // Object space and authored winding, as a baker sees the mesh: MikkTSpace reads orientation from each face's UV-area sign.
    if (acc->tangent == nullptr) {
        if (acc->uv == nullptr) {
            generateBasisTangents(vertices);
        } else if (!generateTangents(vertices, indices)) {
            return std::nullopt;
        }
    }
    std::vector<glm::uvec3> triangles;
    triangles.reserve(indices.size() / 3);
    for (std::size_t i = 0; i + 2 < indices.size(); i += 3) {
        triangles.emplace_back(indices[i], indices[i + 1], indices[i + 2]);
    }
    return SharedMesh(std::move(vertices), std::move(triangles));
}

// Writes the mesh out in world space.
void bake(const SharedMesh& mesh, const Placement& placement, int instanceIndex, LoadedModel& model) {
    for (std::size_t t = 0; t < mesh.triangles.size(); ++t) {
        const ShadingTriangle& tri = model.triangles.world.emplace_back(placedTriangle(mesh, t, placement, instanceIndex));
        // EmbreeAccel's flat soup from the corners just baked, rather than transforming every position a second time.
        model.worldTriangles.push_back(Triangle{tri.v0.position, tri.v1.position, tri.v2.position});
    }
}

// A mesh the node walk reached, to draw under `world` as the instances `name`.
struct PlacedMesh {
    const cgltf_mesh* mesh;
    glm::mat4 world;
    std::string name;
};

// Hard cap on node-graph recursion. glTF node hierarchies are untrusted and cgltf_validate checks neither cycles nor depth.
constexpr int kMaxNodeDepth = 256;

// A node hierarchy is a tree, so recursion is its structure; the depth cap above is what makes it safe on untrusted input.

// NOLINTNEXTLINE(misc-no-recursion)
bool walkNode(const cgltf_node* node, const glm::mat4& parentTransform, const std::string* name, std::vector<PlacedMesh>& placed, int depth = 0) {
    if (depth >= kMaxNodeDepth) {
        std::cerr << "loadGltf: node hierarchy exceeds max depth " << kMaxNodeDepth
                   << " (cyclic or pathologically nested)\n";
        return false;
    }
    const glm::mat4 world = parentTransform * localNodeTransform(node);
    if (node->mesh != nullptr) {
        placed.push_back({node->mesh, world, name != nullptr ? *name : node->name != nullptr ? node->name : ""});
    }
    return std::all_of(node->children, node->children + node->children_count,
                       // NOLINTNEXTLINE(misc-no-recursion)
                       [&](const cgltf_node* child) { return walkNode(child, world, name, placed, depth + 1); });
}

// Every mesh to draw: the file's own scene under root, or only the copies asked for.
std::optional<std::vector<PlacedMesh>> placedMeshes(const cgltf_data& data, const glm::mat4& root,
                                                    const std::optional<std::vector<NodeCopy>>& copies) {
    std::vector<PlacedMesh> placed;
    if (copies) {
        std::map<std::string_view, const cgltf_node*> named;  // nullptr under a name several nodes share
        for (const cgltf_node& node : std::span(data.nodes, data.nodes_count)) {
            if (node.name != nullptr && !named.emplace(node.name, &node).second) {
                named[node.name] = nullptr;
            }
        }
        for (const NodeCopy& copy : *copies) {
            const auto node = named.find(copy.node);
            if (node == named.end() || node->second == nullptr) {
                std::cerr << "loadGltf: " << (node == named.end() ? "no glTF node is" : "several glTF nodes are") << " named '" << copy.node << "'\n";
                return std::nullopt;
            }
            if (!walkNode(node->second, root * copy.transform, &copy.name, placed)) {
                return std::nullopt;
            }
        }
        return placed;
    }
    if (data.scene == nullptr) {
        return placed;
    }
    for (const cgltf_node* node : std::span(data.scene->nodes, data.scene->nodes_count)) {
        if (!walkNode(node, root, nullptr, placed)) {
            return std::nullopt;
        }
    }
    return placed;
}

// A mesh's place in the model: its surface primitives as read, and the first one's index into meshes once a copy is drawn.
struct ReadMesh {
    std::vector<std::shared_ptr<const SharedMesh>> primitives;
    int firstShared = -1;
    int uses = 0;
};

std::optional<std::vector<std::shared_ptr<const SharedMesh>>> readMesh(const cgltf_mesh& mesh, const std::string& name, bool vertexColor) {
    std::vector<std::shared_ptr<const SharedMesh>> primitives;
    for (const cgltf_primitive& prim : std::span(mesh.primitives, mesh.primitives_count)) {
        if (!isSurface(prim.type)) {
            std::cerr << "loadGltf: skipping a point or line primitive on node '" << name << "'\n";
            continue;
        }
        std::optional<SharedMesh> read = loadPrimitive(prim, vertexColor);
        if (!read) {
            return std::nullopt;
        }
        primitives.push_back(std::make_shared<const SharedMesh>(std::move(*read)));
    }
    return primitives;
}

// One MeshInstance per primitive of each placed mesh, in order; materials stay neutral until the scene binds them by name.
bool addInstances(const std::vector<PlacedMesh>& placed, bool vertexColor, LoadedModel& model) {
    std::map<const cgltf_mesh*, ReadMesh> read;
    for (const PlacedMesh& place : placed) {
        ++read[place.mesh].uses;
    }
    for (const PlacedMesh& place : placed) {
        ReadMesh& mesh = read.at(place.mesh);
        if (mesh.primitives.empty()) {
            std::optional<std::vector<std::shared_ptr<const SharedMesh>>> primitives = readMesh(*place.mesh, place.name, vertexColor);
            if (!primitives) {
                return false;
            }
            mesh.primitives = std::move(*primitives);
        }
        // A matrix with no usable inverse, such as a zero scale hiding a node, cannot carry a ray: its flattened faces are baked.
        std::optional<MeshCopy> copy = mesh.uses > 1 ? makeCopy(0, 0, place.world) : std::nullopt;
        const Placement placement = copy ? copy->placement : Placement(place.world);
        if (copy && mesh.firstShared < 0) {
            mesh.firstShared = static_cast<int>(model.triangles.meshes.size());
            model.triangles.meshes.insert(model.triangles.meshes.end(), mesh.primitives.begin(), mesh.primitives.end());
        }
        for (std::size_t p = 0; p < mesh.primitives.size(); ++p) {
            const int instanceIndex = static_cast<int>(model.instances.size());
            model.instances.push_back(MeshInstance{Material{}, place.world, place.name});
            if (copy) {
                copy->mesh = mesh.firstShared + static_cast<int>(p);
                copy->instanceIndex = instanceIndex;
                model.triangles.copies.push_back(*copy);
            } else {
                bake(*mesh.primitives[p], placement, instanceIndex, model);
            }
        }
        // Written out and not needed again, so not held until the file ends.
        if (mesh.uses == 1) {
            mesh.primitives.clear();
        }
    }
    return true;
}

}  // namespace

std::optional<LoadedModel> loadGltf(const std::string& path, const glm::mat4& rootTransform, bool vertexColor,
                                    const std::optional<std::vector<NodeCopy>>& placed) {
    const cgltf_options options{};
    cgltf_data* data = nullptr;

    if (cgltf_parse_file(&options, path.c_str(), &data) != cgltf_result_success) {
        std::cerr << "loadGltf: failed to parse " << path << '\n';
        return std::nullopt;
    }
    if (cgltf_load_buffers(&options, data, path.c_str()) != cgltf_result_success) {
        std::cerr << "loadGltf: failed to load buffers for " << path << '\n';
        cgltf_free(data);
        return std::nullopt;
    }
    if (cgltf_validate(data) != cgltf_result_success) {
        std::cerr << "loadGltf: validation failed for " << path << '\n';
        cgltf_free(data);
        return std::nullopt;
    }

    LoadedModel model;
    const std::optional<std::vector<PlacedMesh>> meshes = placedMeshes(*data, rootTransform, placed);
    const bool ok = meshes && addInstances(*meshes, vertexColor, model);

    cgltf_free(data);

    if (!ok || model.instances.empty()) {
        std::cerr << "loadGltf: no renderable primitives found in " << path << '\n';
        return std::nullopt;
    }
    return model;
}

void appendModel(LoadedModel& model, LoadedModel other) {
    const int firstInstance = static_cast<int>(model.instances.size());
    const int firstMesh = static_cast<int>(model.triangles.meshes.size());
    for (ShadingTriangle& triangle : other.triangles.world) {
        triangle.instanceIndex += firstInstance;
    }
    for (MeshCopy& copy : other.triangles.copies) {
        copy.instanceIndex += firstInstance;
        copy.mesh += firstMesh;
    }
    const auto append = [](auto& to, auto& from) {
        if (to.empty()) {
            to = std::move(from);
            return;
        }
        to.insert(to.end(), std::make_move_iterator(from.begin()), std::make_move_iterator(from.end()));
    };
    append(model.instances, other.instances);
    append(model.worldTriangles, other.worldTriangles);
    append(model.triangles.world, other.triangles.world);
    append(model.triangles.meshes, other.triangles.meshes);
    append(model.triangles.copies, other.triangles.copies);
}

void appendLightGeometry(LoadedModel& model, const std::vector<AreaLight>& lights, std::vector<int>& instanceLightIndex) {
    for (std::size_t i = 0; i < lights.size(); ++i) {
        const int instanceIndex = static_cast<int>(model.instances.size());
        // The surface an emitter shades with is its emitting one: flat, and of no material, as an emitter has no BSDF.
        const auto appendTriangle = [&](const Triangle& tri, const glm::vec3& normal, const glm::vec4& tangent, glm::vec2 uv0, glm::vec2 uv1,
                                        glm::vec2 uv2) {
            model.worldTriangles.push_back(tri);
            model.triangles.world.push_back(ShadingTriangle{ShadingVertex{tri.v0, normal, uv0, tangent}, ShadingVertex{tri.v1, normal, uv1, tangent},
                                                             ShadingVertex{tri.v2, normal, uv2, tangent}, instanceIndex});
        };
        const char* kind = std::visit(
            [&](const auto& light) {
                using Light = std::decay_t<decltype(light)>;
                if constexpr (std::is_same_v<Light, QuadLight>) {
                    const glm::vec4 tangent(glm::normalize(light.edge0), 1.0F);
                    // Corners p00/p10/p01/p11 split along the p00-p11 diagonal, both wound so cross(v1-v0, v2-v0) reproduces `normal`.
                    const glm::vec3 p00 = light.origin;
                    const glm::vec3 p10 = light.origin + light.edge0;
                    const glm::vec3 p01 = light.origin + light.edge1;
                    const glm::vec3 p11 = light.origin + light.edge0 + light.edge1;
                    appendTriangle(Triangle{p00, p10, p11}, light.normal, tangent, glm::vec2(0.0F, 0.0F), glm::vec2(1.0F, 0.0F), glm::vec2(1.0F, 1.0F));
                    appendTriangle(Triangle{p00, p11, p01}, light.normal, tangent, glm::vec2(0.0F, 0.0F), glm::vec2(1.0F, 1.0F), glm::vec2(0.0F, 1.0F));
                    return "__quadLight";
                } else if constexpr (std::is_same_v<Light, MeshLight>) {
                    for (const Triangle& tri : light.triangles) {
                        const glm::vec3 normal = glm::normalize(glm::cross(tri.v1 - tri.v0, tri.v2 - tri.v0));
                        // No authored uv to follow, so any basis about the face normal serves, as the loader's own fallback.
                        const glm::vec4 tangent(glm::transpose(toFrameAbout(normal))[0], 1.0F);
                        appendTriangle(tri, normal, tangent, glm::vec2(0.0F), glm::vec2(0.0F), glm::vec2(0.0F));
                    }
                    return "__meshLight";
                } else {
                    constexpr bool kDisc = std::is_same_v<Light, DiskLight>;
                    model.shapes.push_back(AnalyticShape{kDisc ? AnalyticShape::Kind::Disc : AnalyticShape::Kind::Sphere, light.centre, light.radius,
                                                         light.frame, instanceIndex});
                    return kDisc ? "__diskLight" : "__sphereLight";
                }
            },
            lights[i]);
        model.instances.push_back(MeshInstance{Material{}, glm::mat4(1.0F), kind + std::to_string(i)});
        instanceLightIndex.push_back(static_cast<int>(i));
    }
}

}  // namespace pathtracer::scene
