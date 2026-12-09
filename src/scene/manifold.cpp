#include "manifold.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "pathtracer/scene/fresnel_dielectric.h"
#include "pathtracer/scene/gbuffer_shading.h"
#include "pathtracer/scene/shading_scene.h"
#include "shading_math.h"

namespace pathtracer::scene {

namespace {

// Newton's step tolerance macheps^(2/3) (Dennis and Schnabel 1996 sec. 7.2): past it a float iterate moves by rounding alone.
const float kTolerance = std::pow(std::numeric_limits<float>::epsilon(), 2.0F / 3.0F);
// The solver's iteration budget, as Zeltner et al. 2020 run theirs.
constexpr int kMaxIterations = 20;

// A scalar and its derivatives along the walk's two direction parameters: forward-mode differentiation, exact through every transfer.
struct JetF {
    float v;
    glm::vec2 d;
};

// A vector and its derivatives along the same two parameters, one column each.
struct Jet {
    glm::vec3 v;
    glm::mat2x3 d;
};

float valueOf(const JetF& x) { return x.v; }
JetF operator-(float a, const JetF& b) { return {a - b.v, -b.d}; }
JetF operator-(const JetF& a, const JetF& b) { return {a.v - b.v, a.d - b.d}; }
JetF operator+(float a, const JetF& b) { return {a + b.v, b.d}; }
JetF operator*(const JetF& a, const JetF& b) { return {a.v * b.v, (a.d * b.v) + (a.v * b.d)}; }
JetF operator*(float a, const JetF& b) { return {a * b.v, a * b.d}; }
JetF operator/(const JetF& a, const JetF& b) { return {a.v / b.v, ((a.d * b.v) - (a.v * b.d)) / (b.v * b.v)}; }
JetF sqrt(const JetF& a) {
    const float root = std::sqrt(a.v);
    return {root, a.d / (2.0F * root)};
}

Jet constant(const glm::vec3& v) { return {v, glm::mat2x3(0.0F)}; }
Jet operator+(const Jet& a, const Jet& b) { return {a.v + b.v, a.d + b.d}; }
Jet operator-(const Jet& a, const Jet& b) { return {a.v - b.v, a.d - b.d}; }
Jet operator-(const Jet& a) { return {-a.v, -a.d}; }
Jet operator*(float s, const Jet& a) { return {s * a.v, s * a.d}; }
Jet operator*(const JetF& s, const Jet& a) { return {s.v * a.v, glm::mat2x3((s.d.x * a.v) + (s.v * a.d[0]), (s.d.y * a.v) + (s.v * a.d[1]))}; }
Jet operator*(const JetF& s, const glm::vec3& a) { return {s.v * a, glm::mat2x3(s.d.x * a, s.d.y * a)}; }
JetF dot(const Jet& a, const Jet& b) {
    return {glm::dot(a.v, b.v), {glm::dot(a.d[0], b.v) + glm::dot(a.v, b.d[0]), glm::dot(a.d[1], b.v) + glm::dot(a.v, b.d[1])}};
}
JetF dot(const Jet& a, const glm::vec3& b) { return {glm::dot(a.v, b), {glm::dot(a.d[0], b), glm::dot(a.d[1], b)}}; }
Jet normalize(const Jet& a) {
    const float length = glm::length(a.v);
    const glm::vec3 n = a.v / length;
    const auto across = [&](const glm::vec3& d) { return (d - (glm::dot(n, d) * n)) / length; };
    return {n, glm::mat2x3(across(a.d[0]), across(a.d[1]))};
}

// |det| of a jet's derivative columns read in the plane of the frame's first two rows: the map's area or solid-angle scale.
float planarScale(const glm::mat2x3& d, const glm::mat3& frame) {
    return std::abs((glm::dot(d[0], frame[0]) * glm::dot(d[1], frame[1])) - (glm::dot(d[1], frame[0]) * glm::dot(d[0], frame[1])));
}

using Vertex = ManifoldScratch::Vertex;

// The chain's last vertex and the direction leaving it toward the light, as jets of the start's direction.
struct Endpoint {
    Jet position;
    Jet direction;
    float typeOdds;  // the odds seeding draws the chain's reflect and refract sides, each by its Fresnel at the chain's own geometry
};

// A caster triangle met by a jet ray: the hit, its barycentrics, its shading normal as every hit adapts it, and its plane's normal.
struct Meeting {
    Jet position;
    JetF u;
    JetF v;
    Jet normal;
    glm::vec3 geoNormal;
};

// Igehy 1999's transfer onto the triangle's plane, then interpolateShading's normal and viewAdaptedNormal, all differentiated.
Meeting meet(const Jet& origin, const Jet& dir, const ShadingTriangle& tri) {
    const glm::vec3 geoNormal = geometricNormalOf(tri);
    const glm::vec3 e1 = tri.v1.position - tri.v0.position;
    const glm::vec3 e2 = tri.v2.position - tri.v0.position;
    // The dual basis of (e1, e2) in the plane: p - p0 = u e1 + v e2 reads u = (p - p0).c1, v = (p - p0).c2.
    const glm::vec3 a = glm::cross(e2, geoNormal);
    const glm::vec3 b = glm::cross(geoNormal, e1);
    const JetF t = dot(constant(tri.v0.position) - origin, geoNormal) / dot(dir, geoNormal);
    const Jet position = origin + (t * dir);
    const Jet local = position - constant(tri.v0.position);
    const JetF u = dot(local, a / glm::dot(e1, a));
    const JetF v = dot(local, b / glm::dot(e2, b));
    const Jet blended = ((1.0F - u - v) * tri.v0.normal) + (u * tri.v1.normal) + (v * tri.v2.normal);
    return {position, u, v, viewAdaptedNormal(normalize(blended), geoNormal, -dir), geoNormal};
}

// The mirror of dir off normal, or Snell's refraction at eta = etaI/etaT on dir's side as the closure bends it; nullopt past TIR.
std::optional<Jet> bend(const Jet& dir, const Jet& normal, bool refract, float eta) {
    const Jet wo = -dir;
    const JetF cosRaw = dot(wo, normal);
    const float side = cosRaw.v >= 0.0F ? 1.0F : -1.0F;
    const Jet facing = side * normal;
    const JetF cosI = side * cosRaw;
    if (!refract) {
        return ((2.0F * cosI) * facing) - wo;
    }
    // cos2Transmitted's form, (1 - eta^2) + eta^2 cos^2, never forming 1 - cos^2.
    const JetF cos2T = (1.0F - (eta * eta)) + ((eta * eta) * (cosI * cosI));
    if (!(cos2T.v > 0.0F)) {
        return std::nullopt;
    }
    return (-eta * wo) + (((eta * cosI) - sqrt(cos2T)) * facing);
}

// The next surface a chain can meet along ray, past pass-through instances; nullopt at an opaque surface, a light's shape or nothing.
std::optional<Hit> nextCaster(Ray ray, const PassThroughScene& scene, const CasterSet& casters, std::uint64_t& shadowRays) {
    while (const std::optional<Hit> hit = scene.accel.intersect(ray)) {
        if (hit->shape >= 0) {
            return std::nullopt;
        }
        const auto instance = static_cast<std::size_t>(scene.shadingTriangles[static_cast<std::size_t>(hit->triangleIndex)].instanceIndex);
        if (casters.isCaster[instance] != 0) {
            return hit;
        }
        if (scene.mayPassThrough[instance] == 0) {
            return std::nullopt;
        }
        ray.tMin = std::nextafter(hit->t, std::numeric_limits<float>::infinity());
        ++shadowRays;
    }
    return std::nullopt;
}

// A crossing at a bulk boundary leaves the interior the stack holds for its instance, or enters entry's.
void cross(std::vector<MediumEntry>& stack, const MediumEntry& entry) {
    const auto inside = std::find_if(stack.begin(), stack.end(), [&](const MediumEntry& e) { return e.instance == entry.instance; });
    if (inside != stack.end()) {
        stack.erase(inside);
    } else {
        stack.push_back(entry);
    }
}

// The straight segment from the start toward the light, unnormalised: the line seed and the seed test both aim along it.
glm::vec3 towardLight(const ManifoldStart& start, const LightPoint& light) {
    return light.lightIndex >= 0 ? light.point - start.position : light.direction;
}

// Where a ray from the start along d spawns: off its surface on d's side, or at the volume point.
glm::vec3 startOrigin(const ManifoldStart& start, const glm::vec3& d) {
    return start.triangle != nullptr ? spawnOrigin(*start.triangle, start.u, start.v, start.geoNormal, glm::dot(d, start.geoNormal) > 0.0F)
                                     : start.position;
}

// The walk's fixed inputs and its medium scratch; the start's side of the first segment follows its direction.
struct Walker {
    const ManifoldContext& context;
    const ManifoldStart& start;
    const std::vector<MediumEntry>& media;
    std::vector<MediumEntry>& stack;
    std::optional<int> lane;
    int maxVertices;
    pathtracer::debug::RayCounts& rays;

    const ShadingTriangle& triangle(int index) const { return context.scene.shadingTriangles[static_cast<std::size_t>(index)]; }

    std::optional<float> heroNm() const { return lane ? std::optional(context.lambda.nm[*lane]) : std::nullopt; }

    // The stack as the first segment leaves the start along d: across a bulk start's own boundary its interior is crossed.
    void beginMedia(const glm::vec3& d) {
        stack.assign(media.begin(), media.end());
        if (start.crossing && (glm::dot(d, start.geoNormal) > 0.0F) != start.woAbove) {
            cross(stack, *start.crossing);
        }
    }

    Ray firstRay(const glm::vec3& d) const { return {startOrigin(start, d), d, 0.0F, std::numeric_limits<float>::max()}; }

    // Traces from the start along d0: seeding (topology nullptr) draws each vertex's type by Fresnel; a step keeps topology's types.
    std::optional<Endpoint> trace(const glm::vec3& d0, std::vector<Vertex>& vertices, const std::vector<Vertex>* topology, Sampler* seed) {
        beginMedia(d0);
        const glm::mat3 across = glm::transpose(toFrameAbout(d0));
        Jet origin = constant(start.position);
        Jet dir{d0, glm::mat2x3(across[0], across[1])};
        Ray ray = firstRay(d0);
        float typeOdds = 1.0F;
        const std::optional<float> hero = heroNm();
        vertices.clear();
        const int count = topology != nullptr ? static_cast<int>(topology->size()) : maxVertices;
        for (int i = 0; i < count; ++i) {
            ++rays.shadow;
            const std::optional<Hit> hit = nextCaster(ray, context.scene, context.casters, rays.shadow);
            if (!hit) {
                if (topology != nullptr) {
                    return std::nullopt;
                }
                break;
            }
            const ShadingTriangle& tri = triangle(hit->triangleIndex);
            const int instance = tri.instanceIndex;
            if (topology != nullptr && instance != triangle((*topology)[static_cast<std::size_t>(i)].triangle).instanceIndex) {
                return std::nullopt;
            }
            const Meeting at = meet(origin, dir, tri);
            const auto caster = static_cast<std::size_t>(instance);
            const float ior = refractiveRatio(context.casters.index[caster], context.casters.specularWeight[caster], hero,
                                              indexOf(enclosingMedium(stack, instance), hero));
            // Entering from the normal's side bends by 1/ior, leaving by ior: the closure's etaI/etaT.
            const bool above = dot(-dir, at.normal).v >= 0.0F;
            const float eta = above ? 1.0F / ior : ior;
            // Refraction's odds: the dielectric's share of transmission by Fresnel, so a seed meets each side as light does.
            const float cosI = std::abs(glm::dot(-dir.v, at.normal.v));
            const float refractOdds = (1.0F - context.casters.metalness[caster]) *
                                      (1.0F - fresnelDielectric(cosI, above ? 1.0F : ior, above ? ior : 1.0F));
            const bool refract = topology != nullptr ? (*topology)[static_cast<std::size_t>(i)].refract : seed->next1D() < refractOdds;
            typeOdds *= refract ? refractOdds : 1.0F - refractOdds;
            const std::optional<Jet> bent = bend(dir, at.normal, refract, eta);
            if (!bent) {
                return std::nullopt;
            }
            if (refract) {
                cross(stack, {instance, HomogeneousMedium{}, context.casters.index[caster]});
            }
            vertices.push_back({hit->triangleIndex, at.u.v, at.v.v, refract});
            origin = at.position;
            dir = *bent;
            ray = {spawnOrigin(tri, at.u.v, at.v.v, at.geoNormal, glm::dot(dir.v, at.geoNormal) > 0.0F), dir.v, 0.0F,
                   std::numeric_limits<float>::max()};
        }
        if (vertices.empty()) {
            return std::nullopt;
        }
        return Endpoint{origin, dir, typeOdds};
    }
};

// The unit direction the chain must leave toward the light, as a jet: an area point's moves with the last vertex, the sky's is fixed.
Jet targetOf(const Endpoint& end, const LightPoint& light) {
    return light.lightIndex >= 0 ? normalize(constant(light.point) - end.position) : constant(light.direction);
}

// The gap between the leaving direction and the target, 0 only on a solution and 2 when they oppose, with its exact Jacobian.
struct Residual {
    glm::vec3 gap;
    glm::mat2x3 jacobian;
    float error;  // |gap|, the merit every step must reduce
};

Residual residualOf(const Endpoint& end, const LightPoint& light) {
    const Jet gap = end.direction - targetOf(end, light);
    return {gap.v, gap.d, glm::length(gap.v)};
}

// A converged chain: its start direction, its end, and how far its start direction may lie from the true root at the tolerance.
struct Solution {
    glm::vec3 d0;
    Endpoint end;
    float radius;  // tolerance / sigma_min(J): the root's uncertainty in start direction, so two solves of one root lie within both radii
};

// The smallest singular value of the 3x2 Jacobian, from J^T J's smaller eigenvalue.
float smallestSingularValue(const glm::mat2x3& jacobian) {
    const glm::mat2 normal = glm::transpose(jacobian) * jacobian;
    const float half = 0.5F * (normal[0][0] + normal[1][1]);
    const float spread = std::sqrt(std::max(0.0F, (half * half) - glm::determinant(normal)));
    return std::sqrt(std::max(0.0F, half - spread));
}

// Newton on the start's direction, Hanika et al. 2015's step control as SMS runs it: each attempt one iteration, halving on a failure.
std::optional<Solution> solve(Walker& walker, const LightPoint& light, glm::vec3 d0, Endpoint end, std::vector<Vertex>& vertices,
                              std::vector<Vertex>& step) {
    Residual residual = residualOf(end, light);
    // The step's scale persists: doubled up to a full step on a success, halved on a failure, as SMS's solver (Zeltner et al. 2020).
    float scale = 1.0F;
    for (int iteration = 0; iteration < kMaxIterations; ++iteration) {
        if (residual.error <= kTolerance) {
            const float sigma = smallestSingularValue(residual.jacobian);
            return sigma > 0.0F ? std::optional(Solution{d0, end, kTolerance / sigma}) : std::nullopt;
        }
        // Gauss-Newton on the 3-vector gap: the normal equations J^T J delta = -J^T gap, exact at a zero-residual root.
        const glm::mat2 normal = glm::transpose(residual.jacobian) * residual.jacobian;
        if (!(glm::determinant(normal) > 0.0F)) {
            return std::nullopt;
        }
        const glm::vec2 delta = -(glm::inverse(normal) * (glm::transpose(residual.jacobian) * residual.gap));
        // Dennis and Schnabel's minimum step: once the turn is below tolerance, no iterate can improve on this one.
        if (scale * glm::length(delta) < kTolerance) {
            return std::nullopt;
        }
        const glm::mat3 across = glm::transpose(toFrameAbout(d0));
        const glm::vec3 candidate = glm::normalize(d0 + (scale * ((delta.x * across[0]) + (delta.y * across[1]))));
        const std::optional<Endpoint> moved = walker.trace(candidate, step, &vertices, nullptr);
        const std::optional<Residual> next = moved ? std::optional(residualOf(*moved, light)) : std::nullopt;
        if (next && next->error < residual.error) {
            d0 = candidate;
            end = *moved;
            residual = *next;
            std::swap(vertices, step);
            scale = std::min(1.0F, 2.0F * scale);
        } else {
            scale *= 0.5F;
        }
    }
    return std::nullopt;
}

// One SMS trial: Hesterberg's even mixture of the straight line, an isotropic direction (near casters) and a caster point (far ones).
std::optional<Solution> trial(Walker& walker, const LightPoint& light, Sampler& sampler, std::vector<Vertex>& vertices,
                              std::vector<Vertex>& step) {
    glm::vec3 toward;
    const float component = 3.0F * sampler.next1D();
    if (component < 1.0F) {
        toward = towardLight(walker.start, light);
    } else if (component < 2.0F) {
        toward = uniformSphere(sampler.next2D());
    } else {
        const CasterSet& casters = walker.context.casters;
        const auto index = invertCdf(casters.areaCdf.data(), static_cast<int>(casters.triangles.size()), sampler.next1D()).index;
        const ShadingTriangle& tri = walker.triangle(casters.triangles[static_cast<std::size_t>(index)]);
        // sqrt(u) folds the unit square onto the triangle uniformly by area (PBR 4e SampleUniformTriangle's older map).
        const glm::vec2 u = sampler.next2D();
        const float root = std::sqrt(u.x);
        const glm::vec3 seed = ((1.0F - root) * tri.v0.position) + ((root * (1.0F - u.y)) * tri.v1.position) + ((root * u.y) * tri.v2.position);
        toward = seed - walker.start.position;
    }
    const float length = glm::length(toward);
    if (!(length > 0.0F)) {
        return std::nullopt;
    }
    const glm::vec3 d0 = toward / length;
    const std::optional<Endpoint> end = walker.trace(d0, vertices, nullptr, &sampler);
    return end ? solve(walker, light, d0, *end, vertices, step) : std::nullopt;
}

// One root twice: the same casters and sides, start directions within both solves' uncertainty; a root on an edge may name either face.
bool sameSolution(const Walker& walker, const Solution& a, const std::vector<Vertex>& aVertices, const Solution& b,
                  const std::vector<Vertex>& bVertices) {
    return aVertices.size() == bVertices.size() &&
           std::equal(aVertices.begin(), aVertices.end(), bVertices.begin(),
                      [&](const Vertex& x, const Vertex& y) {
                          return x.refract == y.refract && walker.triangle(x.triangle).instanceIndex == walker.triangle(y.triangle).instanceIndex;
                      }) &&
           angleBetween(a.d0, b.d0) <= a.radius + b.radius;
}

// The generalised geometric term dw/dA (Jakob and Marschner 2012): the start's solid angle per unit light area, or per sky steradian.
float generalisedGeometry(const Endpoint& end, const LightPoint& light) {
    if (light.lightIndex < 0) {
        return 1.0F / planarScale(end.direction.d, glm::transpose(toFrameAbout(end.direction.v)));
    }
    const JetF t = dot(constant(light.point) - end.position, light.normal) / dot(end.direction, light.normal);
    const Jet onLight = end.position + (t * end.direction);
    return 1.0F / planarScale(onLight.d, glm::transpose(toFrameAbout(light.normal)));
}

// A shadow ray between two chain points through the stack's top medium, its transmittance by transmittanceAlong.
SampledSpectrum segment(Walker& walker, const glm::vec3& origin, const glm::vec3& dir, float distance) {
    const MediumEntry* here = walker.stack.empty() ? nullptr : &walker.stack.back();
    const ShadowMedium in{here != nullptr ? &here->medium : nullptr, indexOf(here, walker.heroNm())};
    ++walker.rays.shadow;
    return transmittanceAlong(Ray{origin, dir, 0.0F, distance * (1.0F - kShadowDistanceEpsilon)}, walker.context.scene, walker.context.lambda,
                              walker.lane, in, walker.rays.shadow, walker.context.tag);
}

// A solved chain's light at the start, and what its MIS weight against BSDF sampling needs.
struct ChainLight {
    SampledSpectrum radiance;  // each segment's transmittance, each vertex's closure delta and Le; no geometric term
    float geometry;            // dw/dA, or dw per sky steradian
    float odds;                // the odds BSDF sampling draws each vertex's delta side
    bool refracts;             // a vertex refracts, so the path is the Refraction bucket's
};

ChainLight evaluate(Walker& walker, const std::vector<Vertex>& chain, const Endpoint& end, const LightPoint& light, const glm::vec3& d0) {
    const ManifoldContext& context = walker.context;
    walker.beginMedia(d0);
    ChainLight result{SampledSpectrum(1.0F), generalisedGeometry(end, light), 1.0F, false};
    SampledSpectrum& radiance = result.radiance;
    const std::optional<float> hero = walker.heroNm();
    const auto shadingAt = [&](const Vertex& vertex) { return interpolateShading(walker.triangle(vertex.triangle), vertex.u, vertex.v); };
    glm::vec3 previous = walker.start.position;
    glm::vec3 origin = startOrigin(walker.start, d0);
    ShadingVertex shading = shadingAt(chain.front());
    for (std::size_t i = 0; i < chain.size(); ++i) {
        const Vertex& vertex = chain[i];
        const ShadingTriangle& tri = walker.triangle(vertex.triangle);
        const glm::vec3 toVertex = shading.position - origin;
        const float distance = glm::length(toVertex);
        radiance *= segment(walker, origin, toVertex / distance, distance);
        if (isBlack(radiance)) {
            return result;
        }
        const glm::vec3 wo = glm::normalize(previous - shading.position);
        const glm::vec3 geoNormal = geometricNormalOf(tri);
        shading.normal = viewAdaptedNormal(shading.normal, geoNormal, wo);
        const Material& material = context.scene.instances[static_cast<std::size_t>(tri.instanceIndex)].material;
        const OpenPbrInputs<Spectral> inputs = toSpectral(resolveInputs(material, shading.uv, {}, shading.colour), context.lambda);
        const ShadingFrame frame = buildShadingFrame(tri, shading, material.geometryNormal);
        const float ambientIor = indexOf(enclosingMedium(walker.stack, tri.instanceIndex), hero);
        const BsdfClosure closure = closureAt(material, tri, shading, inputs, frame, wo, context.lambda, walker.lane, ambientIor).facet;
        radiance *= deltaValue(closure, vertex.refract);
        result.odds *= deltaOdds(closure, vertex.refract);
        result.refracts = result.refracts || vertex.refract;
        if (vertex.refract) {
            cross(walker.stack, {tri.instanceIndex, interiorMedium(inputs), bulkIndexOf(inputs)});
        }
        const bool last = i + 1 == chain.size();
        const ShadingVertex next = last ? ShadingVertex{} : shadingAt(chain[i + 1]);
        const glm::vec3 leaving = last ? end.direction.v : glm::normalize(next.position - shading.position);
        previous = shading.position;
        origin = spawnOrigin(tri, vertex.u, vertex.v, geoNormal, glm::dot(leaving, geoNormal) > 0.0F);
        shading = next;
    }
    if (light.lightIndex < 0) {
        radiance *= segment(walker, origin, end.direction.v, std::numeric_limits<float>::max()) *
                    context.lights.environmentRadiance(end.direction.v, context.lambda);
        return result;
    }
    const glm::vec3 toLight = light.point - origin;
    const float distance = glm::length(toLight);
    const glm::vec3 dir = toLight / distance;
    radiance *= segment(walker, origin, dir, distance) * context.lights.radianceToward(light.lightIndex, dir, light.normal, context.lambda);
    return result;
}

// Kay and Kajiya's slabs: whether the segment from origin along 1 / inverse to reach crosses box.
bool crosses(const AabbBounds& box, const glm::vec3& origin, const glm::vec3& inverse, float reach) {
    const glm::vec3 t0 = (box.min - origin) * inverse;
    const glm::vec3 t1 = (box.max - origin) * inverse;
    const glm::vec3 near = glm::min(t0, t1);
    const glm::vec3 far = glm::max(t0, t1);
    return std::max({near.x, near.y, near.z, 0.0F}) <= std::min({far.x, far.y, far.z, reach});
}

}  // namespace

CasterSet buildCasterSet(const std::vector<ShadingTriangle>& triangles, const std::vector<MeshInstance>& instances) {
    CasterSet casters;
    casters.isCaster.resize(instances.size());
    casters.index.resize(instances.size());
    casters.specularWeight.resize(instances.size());
    casters.metalness.resize(instances.size());
    for (std::size_t i = 0; i < instances.size(); ++i) {
        if (!instances[i].caster) {
            continue;
        }
        const Material& material = instances[i].material;
        casters.isCaster[i] = 1;
        casters.index[i] = {std::get<float>(material.specularIor), std::get<float>(material.transmissionDispersionAbbeNumber),
                            std::get<float>(material.transmissionDispersionScale), material.measured.specularIor};
        casters.specularWeight[i] = std::get<float>(material.specularWeight);
        casters.metalness[i] = std::get<float>(material.baseMetalness);
        casters.dispersive = casters.dispersive || (casters.metalness[i] < 1.0F && disperses(casters.index[i]));
    }
    // Summed in double so the running total does not swamp a small face's area in a large mesh.
    std::vector<double> running{0.0};
    for (std::size_t t = 0; t < triangles.size(); ++t) {
        const ShadingTriangle& tri = triangles[t];
        if (casters.isCaster[static_cast<std::size_t>(tri.instanceIndex)] == 0) {
            continue;
        }
        casters.triangles.push_back(static_cast<int>(t));
        const glm::dvec3 cross = glm::cross(glm::dvec3(tri.v1.position - tri.v0.position), glm::dvec3(tri.v2.position - tri.v0.position));
        running.push_back(running.back() + (0.5 * glm::length(cross)));
    }
    // Casters of no area offer no point to seed on or reach: none, so no vertex walks.
    if (!(running.back() > 0.0)) {
        casters.triangles.clear();
        return casters;
    }
    const std::vector<AabbBounds> boxes = computeInstanceBounds(triangles, static_cast<int>(instances.size()));
    for (std::size_t i = 0; i < instances.size(); ++i) {
        if (casters.isCaster[i] != 0 && !isEmpty(boxes[i])) {
            casters.bounds.push_back(boxes[i]);
        }
    }
    casters.areaCdf.reserve(running.size());
    for (const double knot : running) {
        casters.areaCdf.push_back(static_cast<float>(knot / running.back()));
    }
    return casters;
}

bool throughCaster(const ManifoldContext& context, const ManifoldStart& start, const LightPoint& light, pathtracer::debug::RayCounts& rays) {
    const pathtracer::debug::ProfileScope scope(context.tag, pathtracer::debug::Zone::ManifoldCasterTest);
    const glm::vec3 toward = towardLight(start, light);
    const float length = glm::length(toward);
    if (!(length > 0.0F)) {
        return false;
    }
    const glm::vec3 dir = toward / length;
    const glm::vec3 origin = startOrigin(start, dir);
    const glm::vec3 inverse = 1.0F / dir;
    const float reach = light.lightIndex >= 0 ? glm::length(light.point - origin) * (1.0F - kShadowDistanceEpsilon) : std::numeric_limits<float>::max();
    // The boxes are exact bounds, so a segment clear of them all meets no caster and needs no ray.
    if (std::none_of(context.casters.bounds.begin(), context.casters.bounds.end(),
                     [&](const AabbBounds& box) { return crosses(box, origin, inverse, reach); })) {
        return false;
    }
    ++rays.shadow;
    const std::optional<Hit> hit = context.scene.accel.intersect(Ray{origin, dir, 0.0F, reach});
    return hit && hit->shape < 0 &&
           context.casters.isCaster[static_cast<std::size_t>(context.scene.shadingTriangles[static_cast<std::size_t>(hit->triangleIndex)].instanceIndex)] != 0;
}

std::optional<ManifoldLight> sampleManifoldLight(const ManifoldContext& context, const ManifoldStart& start, const std::vector<MediumEntry>& media,
                                                 int maxVertices, const SampledSpectrum& throughput, std::optional<int> heroLane,
                                                 Sampler& sampler, ManifoldScratch& scratch, pathtracer::debug::RayCounts& rays) {
    const std::optional<LightPoint> light = context.lights.sampleSurface(sampler);
    if (!light || !throughCaster(context, start, *light, rays)) {
        return std::nullopt;
    }
    // A dispersive chain bends at one wavelength: the lane is drawn by throughput, the one-sample estimator the path's own commit uses.
    std::optional<int> lane = heroLane;
    float laneWeight = 1.0F;
    if (!lane && context.casters.dispersive) {
        const float sum = channelSum(throughput);
        if (!(sum > 0.0F)) {
            return std::nullopt;
        }
        lane = drawLane(throughput, sampler.next1D() * sum);
        laneWeight = sum / throughput[*lane];
    }
    Walker walker{context, start, media, scratch.media, lane, maxVertices, rays};
    using pathtracer::debug::Zone;
    const std::optional<Solution> solution = pathtracer::debug::profiled(
        context.tag, Zone::ManifoldFirstSolution, [&] { return trial(walker, *light, sampler, scratch.solution, scratch.step); });
    if (!solution) {
        return std::nullopt;
    }
    const ChainLight chain = pathtracer::debug::profiled(
        context.tag, Zone::ManifoldChainLight, [&] { return evaluate(walker, scratch.solution, solution->end, *light, solution->d0); });
    SampledSpectrum radiance = chain.radiance * chain.geometry;
    // A caustic fold's determinant is 0, its density infinite on a set of measure zero: no finite estimate exists there.
    if (isBlack(radiance) || !std::isfinite(channelSum(radiance))) {
        return std::nullopt;
    }
    // SMS's Bernoulli trials (Zeltner et al. 2020 sec. 4.3): the count of fresh trials until this solution recurs is 1/p unbiasedly.
    int trials = 1;
    const pathtracer::debug::ProfileScope trialScope(context.tag, Zone::ManifoldTrials);
    for (std::optional<Solution> again = trial(walker, *light, sampler, scratch.trial, scratch.step);
         !again || !sameSolution(walker, *solution, scratch.solution, *again, scratch.trial); again = trial(walker, *light, sampler, scratch.trial, scratch.step)) {
        ++trials;
    }
    radiance *= static_cast<float>(trials) / light->pdf;
    if (lane && !heroLane) {
        SampledSpectrum committed(0.0F);
        committed.lanes[*lane] = radiance[*lane] * laneWeight;
        radiance = committed;
    }
    // MIS reads the walk's density with its seed's type odds: a chain seeds seldom draw, as many internal reflections, is BSDF sampling's.
    return ManifoldLight{solution->d0, radiance, light->pdf / chain.geometry * solution->end.typeOdds, chain.odds, chain.refracts};
}

float manifoldDensity(const ManifoldContext& context, const ManifoldStart& start, const std::vector<MediumEntry>& media,
                      const std::vector<ManifoldScratch::Vertex>& chain, const glm::vec3& d0, const LightPoint& reached, std::optional<int> lane,
                      ManifoldScratch& scratch, pathtracer::debug::RayCounts& rays) {
    const pathtracer::debug::ProfileScope scope(context.tag, pathtracer::debug::Zone::ManifoldDensity);
    Walker walker{context, start, media, scratch.media, lane, static_cast<int>(chain.size()), rays};
    const std::optional<Endpoint> end = walker.trace(d0, scratch.step, &chain, nullptr);
    if (!end) {
        return 0.0F;
    }
    const float pdf = reached.lightIndex >= 0 ? context.lights.pdfSurface(reached.lightIndex) : context.lights.pdfEnvironment(reached.direction);
    // A degenerate map (a fold, or an exit grazing the light) has no finite estimate in the walk, which drops it: its density is 0.
    const float geometry = generalisedGeometry(*end, reached);
    return std::isfinite(geometry) ? pdf / geometry * end->typeOdds : 0.0F;
}

}  // namespace pathtracer::scene
