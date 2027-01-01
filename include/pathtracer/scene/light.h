#pragma once

#include <optional>
#include <variant>
#include <vector>

#include <glm/glm.hpp>

#include "pathtracer/scene/environment_map.h"
#include "pathtracer/scene/light_tree.h"
#include "pathtracer/scene/ray_types.h"
#include "pathtracer/scene/shading_scene.h"
#include "pathtracer/scene/spectrum.h"
#include "pathtracer/scene/sampler.h"

namespace pathtracer::scene {

struct MeshInstance;

// Rectangular emitter, perpendicular edges from origin, emitting along normalize(cross(edge0, edge1)). Back face dark unless twoSided.
struct QuadLight {
    QuadLight(glm::vec3 origin, glm::vec3 edge0, glm::vec3 edge1, EmissionSpectrum radiance, bool twoSided = false)
        : origin(origin), edge0(edge0), edge1(edge1), radiance(radiance), twoSided(twoSided),
          normal(glm::normalize(glm::cross(edge0, edge1))) {}

    glm::vec3 origin;
    glm::vec3 edge0;
    glm::vec3 edge1;
    EmissionSpectrum radiance;  // constant Le over the emitting face, its spectrum at the light's luminance
    bool twoSided;
    // Derived from edge0/edge1 once here, not per query: every NEE sample of the quad reads it.
    glm::vec3 normal;
};

// Urena, Fajardo & King (EGSR 2013), as given in PBRT 4th ed. 12.5.3: an exact constant-pdf solid-angle sampler for a rectangle.
struct SphericalRectangle {
    glm::vec3 referencePoint;
    glm::vec3 x, y, z;  // local orthonormal frame, z chosen so the reference point has z0 < 0
    float z0;
    float x0, x1, y0, y1;
    float b0, b1;
    float k;
    float solidAngle;  // steradians subtended by the rectangle at referencePoint; pdf = 1/solidAngle

    // u in [0,1)^2 -> a world-space point on the rectangle, uniform in solid angle as seen from referencePoint.
    [[nodiscard]] glm::vec3 sample(glm::vec2 u) const;
};

// nullopt iff the rectangle subtends no solid angle at referencePoint: degenerate edges, or referencePoint in the rectangle's plane.
[[nodiscard]] std::optional<SphericalRectangle> buildSphericalRectangle(const QuadLight& quad,
                                                                         const glm::vec3& referencePoint);

// Circular emitter of `radius` about centre in the plane of frame[0], frame[1], emitting along frame[2]; back dark unless twoSided.
struct DiskLight {
    glm::vec3 centre;
    glm::mat3 frame;  // orthonormal columns tangent, bitangent, emitting normal: the placed local +X, -Y and -Z, as a quad's edges
    float radius;
    EmissionSpectrum radiance;  // constant Le over the emitting face, its spectrum at the light's luminance
    bool twoSided;
};

// Spherical emitter, Le leaving every point outward: closed, so a point inside sees only its dark inner face and is never lit by it.
struct SphereLight {
    glm::vec3 centre;
    glm::mat3 frame;  // the placed local axes, orienting only the surface's uv: the emission itself has no direction to turn
    float radius;
    EmissionSpectrum radiance;
};

// A triangle soup emitting along each face's cross(v1 - v0, v2 - v0), back faces dark unless twoSided; NEE picks a face by the light tree.
struct MeshLight {
    MeshLight(std::vector<Triangle> triangles, EmissionSpectrum radiance, bool twoSided);

    std::vector<Triangle> triangles;
    float area;  // sum over triangles; > 0 is the caller's to ensure
    EmissionSpectrum radiance;
    bool twoSided;
};

// Every light shape with a surface, so every one is hittable; point, spot and distant lights have none and are absent.
using AreaLight = std::variant<QuadLight, DiskLight, SphereLight, MeshLight>;

// pi A sides: a Lambertian emitter's flux per unit radiance (A one face's world area; a sphere's one side is its outside).
[[nodiscard]] float fluxPerRadiance(const AreaLight& light);

// Guillen et al. (EGSR 2017) radial map: an exact constant-pdf solid-angle sampler for a disk, the cone it subtends being elliptic.
struct SphericalEllipse {
    glm::vec3 referencePoint;
    glm::vec3 x, y, z;  // z the cone's axis (the ellipse's centre), x along the larger semi-arc alpha, y along beta
    glm::vec3 planeNormal;  // unit disk normal facing away from referencePoint, so the disk lies at planeDistance along it
    float planeDistance;
    double a, b;          // sin(alpha) >= sin(beta), the semi-axes of the ellipse projected along z (paper Fig. 5)
    double tangentRatio;  // a_t / b_t = tan(alpha) / tan(beta)
    double piScale;       // b (1 - a^2) / (a sqrt(1 - b^2)), eq. 19's factor on Pi
    double characteristic;  // n = (a^2 - b^2) / (a^2 (1 - b^2)), eq. 20
    double modulus;         // k = sqrt(m), m = (a^2 - b^2) / (1 - b^2), eq. 20
    double quadrantSolidAngle;  // Omega_r(pi/2)
    float solidAngle;           // 4 Omega_r(pi/2) steradians; pdf = 1/solidAngle

    // u in [0,1)^2 -> a world-space point on the disk, uniform in solid angle as seen from referencePoint.
    [[nodiscard]] glm::vec3 sample(glm::vec2 u) const;
};

// nullopt iff the disk subtends no solid angle at referencePoint: a zero radius, or referencePoint in the disk's plane.
[[nodiscard]] std::optional<SphericalEllipse> buildSphericalEllipse(const DiskLight& disk, const glm::vec3& referencePoint);

// What one leaf of the light tree stands for: a quad, disk or sphere light whole, or one triangle of a mesh light or glowing surface.
struct Emitter {
    int light;     // the area light it is, or is a face of; -1 for a surface that glows by its material
    TriangleRef triangle;  // unset for a light that is one leaf
};

// Every emitter NEE can draw and the tree that picks among them, built once materials and textures are bound.
struct EmitterSet {
    std::vector<Emitter> emitters;
    std::vector<int> ofLight;     // per area light its emitter, -1 for a mesh light, whose faces ofTriangle names
    std::vector<int> ofTriangle;  // per world-space triangle its emitter, -1 where it emits nothing, then per triangle of each glowing copy
    std::vector<int> ofCopy;  // per mesh copy where its triangles start in ofTriangle, -1 where it emits nothing
    LightTree tree;

    // The emitter a triangle is, or -1.
    [[nodiscard]] int at(TriangleRef ref) const {
        const int first = ref.copy < 0 ? 0 : ofCopy[static_cast<std::size_t>(ref.copy)];
        return first < 0 ? -1 : ofTriangle[static_cast<std::size_t>(first) + static_cast<std::size_t>(ref.index)];
    }
};

// instanceLightIndex as appendLightGeometry fills it. A face of no area or no mean emission is left to BSDF sampling.
[[nodiscard]] EmitterSet buildEmitterSet(const std::vector<AreaLight>& lights, const SceneTriangles& triangles,
                                         const std::vector<MeshInstance>& instances, const std::vector<int>& instanceLightIndex);

// The scene a LightSet draws from, by reference: each must outlive it.
struct EmittingScene {
    const std::vector<AreaLight>& lights;
    const SceneTriangles& triangles;
    const std::vector<MeshInstance>& instances;
    const EmitterSet& emitters;
};

struct LightSample {
    glm::vec3 direction;  // unit, from the shading point toward the light
    SampledSpectrum estimate;  // Le from there at the path's lanes, 0 on a dark face; the sky's only its texel's luminance as white
    float pdf;            // solid-angle density of `direction`, INCLUDING the light-selection probability; > 0
    float distance;       // Euclidean distance to the sampled point; FLT_MAX for the environment
};

// A point drawn on a light by area, or the environment's direction: what a manifold walk aims its specular chain at.
struct LightPoint {
    int emitter = -1;  // index into EmitterSet::emitters, or -1 for the environment
    glm::vec3 point{0.0F};  // on the light's surface; unused for the environment
    glm::vec3 normal{0.0F};  // the surface's geometric normal at point
    glm::vec2 uv{0.0F};  // a triangle's barycentrics there, as Hit's u and v
    glm::vec3 direction{0.0F};  // the environment's: unit, toward it
    float pdf = 0.0F;  // per m^2 of light area, or per steradian for the environment, INCLUDING the light-selection probability
};

// The lights NEE can sample in one pass: the environment (or none, per the HUD toggle), and the emitters, picked by their tree.
class LightSet {
public:
    // environment == nullptr excludes it entirely. envRotationDegrees turns the map to world by rotationXyz.
    LightSet(const EnvironmentMap* environment, const glm::vec3& envRotationDegrees, float envExposure, const EmittingScene& scene);

    [[nodiscard]] const EmitterSet& emitters() const { return scene_.emitters; }

    // The hero-wavelength density: the sensor's mixed with the area lights' spectral flux, so line spectra are drawn where they emit.
    [[nodiscard]] const WavelengthPdf& wavelengthPdf() const { return wavelengthPdf_; }

    // How many lights a pick chooses between, the sky one of them: at 1 its draw decides nothing.
    [[nodiscard]] int choices() const { return (environment_ != nullptr ? 1 : 0) + scene_.emitters.tree.size(); }

    // A light by uPick in [0, 1), then a point on it by u; nullopt where there is none or the one picked cannot light the receiver.
    [[nodiscard]] std::optional<LightSample> sample(const LightReceiver& receiver, float uPick, glm::vec2 u,
                                                    const SampledWavelengths& lambda) const;

    // Le arriving from a sample's direction: its estimate, but for the sky's, whose filtered lookup only the sample kept need pay for.
    [[nodiscard]] SampledSpectrum radianceOf(const LightSample& sample, const SampledWavelengths& lambda) const;

    // An emitter picked by energy, then a point uniform by area over all its surface, or the sky by its luminance; nullopt iff empty.
    [[nodiscard]] std::optional<LightPoint> sampleSurface(Sampler& sampler) const;

    // sampleSurface's density per m^2 on `emitter`, selection included; the sky's is pdfEnvironment.
    [[nodiscard]] float pdfSurface(int emitter) const;

    // MIS pdf of a BSDF-sampled ray having reached the environment in `dir` -- 0 if the environment is excluded from the set.
    [[nodiscard]] float pdfEnvironment(const glm::vec3& dir) const;

    // MIS pdf of a BSDF-sampled ray from the receiver that hit `emitter` at `point`, whose geometric normal there is `normal`.
    [[nodiscard]] float pdfEmitter(int emitter, const LightReceiver& receiver, const glm::vec3& point, const glm::vec3& normal) const;

    // Le back along `direction`, a ray from the viewer toward the light, off a surface of geometric normal `normal`: 0 on a dark back face.
    [[nodiscard]] SampledSpectrum radianceToward(int lightIndex, const glm::vec3& direction, const glm::vec3& normal,
                                                 const SampledWavelengths& lambda) const;

    // The same toward a point sampleSurface drew on an emitter; a glowing surface's through its layers and its opacity there.
    [[nodiscard]] SampledSpectrum radianceFrom(const LightPoint& light, const glm::vec3& direction, const SampledWavelengths& lambda) const;

    // Radiance from the environment toward `direction`, 0 if excluded. The one Le in the renderer: NEE and the miss path share it.
    [[nodiscard]] SampledSpectrum environmentRadiance(const glm::vec3& direction, const SampledWavelengths& lambda) const;

    // The same Le filtered over a camera ray's footprint, dirFootprint's columns the direction's offsets along its two axes.
    [[nodiscard]] SampledSpectrum environmentRadiance(const glm::vec3& direction, const glm::mat2x3& dirFootprint,
                                                      const SampledWavelengths& lambda) const;

private:
    const EnvironmentMap* environment_;
    glm::mat3 envRotation_;  // map to world, built once per LightSet, i.e. once per pass, rather than per environment query
    float envExposure_;
    EmittingScene scene_;
    float environmentShare_;  // the odds a pick takes the environment: even with the emitters' tree, 1 or 0 where either is absent
    WavelengthPdf wavelengthPdf_;
};

}  // namespace pathtracer::scene
