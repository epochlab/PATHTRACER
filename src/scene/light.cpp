#include "pathtracer/scene/light.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <type_traits>
#include <utility>

#include <boost/math/special_functions/ellint_3.hpp>
#include <glm/gtc/constants.hpp>

#include "pathtracer/scene/gbuffer_shading.h"
#include "pathtracer/scene/gltf_loader.h"
#include "pathtracer/scene/rotation.h"
#include "shading_math.h"

namespace pathtracer::scene {

namespace {

// Urena et al. 2013's local frame at referencePoint: unit edges x, y, normal z with z0 < 0, and the rectangle's extents in it.
std::optional<SphericalRectangle> sphericalRectangleFrame(const QuadLight& quad, const glm::vec3& referencePoint) {
    const float exl = glm::length(quad.edge0);
    const float eyl = glm::length(quad.edge1);
    if (!(exl > 0.0F) || !(eyl > 0.0F)) {
        return std::nullopt;
    }
    const glm::vec3 x = quad.edge0 / exl;
    const glm::vec3 y = quad.edge1 / eyl;
    glm::vec3 z = glm::cross(x, y);
    const float zLen = glm::length(z);
    if (!(zLen > 0.0F)) {
        return std::nullopt;  // edge0 parallel to edge1 -- degenerate quad
    }
    z /= zLen;

    // Rectangle-corner-to-referencePoint vector in world space; the local frame's origin is referencePoint (Urena's "o").
    const glm::vec3 d = quad.origin - referencePoint;
    float z0 = glm::dot(d, z);
    glm::vec3 zFrame = z;
    if (z0 > 0.0F) {
        // Keep z0 negative whichever way the quad's normal points: a numerical convention of the parametrization, not a front-face test.
        zFrame = -z;
        z0 = -z0;
    }
    if (!(z0 < 0.0F)) {
        return std::nullopt;  // referencePoint lies in the rectangle's own plane -- zero measure
    }

    const float x0 = glm::dot(d, x);
    const float y0 = glm::dot(d, y);
    return SphericalRectangle{referencePoint, x, y, zFrame, z0, x0, x0 + exl, y0, y0 + eyl, 0.0F, 0.0F, 0.0F, 0.0F};
}

// Van Oosterom & Strackee 1983: a triangle's tan(Omega/2) = |a.(b x c)| / (abc + (a.b)c + (a.c)b + (b.c)a), corners a, b, c unnormalised.
float triangleSolidAngle(const glm::vec3& a, const glm::vec3& b, const glm::vec3& c, float tripleProduct) {
    const float la = glm::length(a);
    const float lb = glm::length(b);
    const float lc = glm::length(c);
    const float denominator = (la * lb * lc) + (glm::dot(a, b) * lc) + (glm::dot(a, c) * lb) + (glm::dot(b, c) * la);
    return 2.0F * std::atan2(tripleProduct, denominator);
}

// The spherical quadrilateral's edge-plane normals and interior angles, giving sample()'s b0, b1 and k, and its solid angle.
void sphericalRectangleAngles(SphericalRectangle& rect) {
    // Vectors from referencePoint to the four corners, in the local (x, y, zFrame) frame.
    const glm::vec3 v00(rect.x0, rect.y0, rect.z0);
    const glm::vec3 v01(rect.x0, rect.y1, rect.z0);
    const glm::vec3 v10(rect.x1, rect.y0, rect.z0);
    const glm::vec3 v11(rect.x1, rect.y1, rect.z0);
    const glm::vec3 n0 = glm::normalize(glm::cross(v00, v10));
    const glm::vec3 n2 = glm::normalize(glm::cross(v11, v01));
    const glm::vec3 n3 = glm::normalize(glm::cross(v01, v00));

    // Internal angles at the two vertices sample()'s k needs (gamma_i, paper notation).
    const float g2 = angleBetween(-n2, n3);
    const float g3 = angleBetween(-n3, n0);

    rect.b0 = n0.z;
    rect.b1 = n2.z;
    rect.k = (2.0F * glm::pi<float>()) - g2 - g3;
    // Two triangles, each triple product z0 dx dy from the edges: Girard's angle sum minus 2 pi cancels to 1e-4 for a light 0.2 wide at 4.
    const float tripleProduct = std::abs(rect.z0) * (rect.x1 - rect.x0) * (rect.y1 - rect.y0);
    rect.solidAngle = triangleSolidAngle(v00, v10, v11, tripleProduct) + triangleSolidAngle(v00, v11, v01, tripleProduct);
}

// The cone a sphere subtends at a point, PBR 4e 6.2.4: sin^2(theta_max) = r^2/d^2, and 1 - cos(theta_max) as sin^2/(1 + cos).
struct SphereCone {
    float sin2ThetaMax;
    float oneMinusCosThetaMax;  // the cap's solid angle over 2 pi, cancellation-free so no small-angle branch is needed
};

// nullopt iff the sphere subtends no solid angle at p: p on or inside it, or so far that sin^2(theta_max) underflows.
std::optional<SphereCone> sphereCone(const SphereLight& sphere, const glm::vec3& p) {
    const glm::vec3 toCentre = sphere.centre - p;
    const float sin2ThetaMax = (sphere.radius * sphere.radius) / glm::dot(toCentre, toCentre);
    if (!(sin2ThetaMax < 1.0F) || !(sin2ThetaMax > 0.0F)) {
        return std::nullopt;
    }
    return SphereCone{sin2ThetaMax, sin2ThetaMax / (1.0F + std::sqrt(1.0F - sin2ThetaMax))};
}

// A point on an area light with its geometric normal, before selection and Le.
struct AreaSample {
    glm::vec3 point;
    glm::vec3 normal;
    float inversePdf;  // 1 / solid-angle pdf at the shading point: a constant-pdf sampler's solid angle, or a triangle's cos A / d^2
};

std::optional<AreaSample> sampleLight(const QuadLight& quad, const glm::vec3& p, glm::vec2 u) {
    const std::optional<SphericalRectangle> rect = buildSphericalRectangle(quad, p);
    if (!rect.has_value()) {
        return std::nullopt;
    }
    return AreaSample{rect->sample(u), quad.normal, rect->solidAngle};
}

std::optional<AreaSample> sampleLight(const DiskLight& disk, const glm::vec3& p, glm::vec2 u) {
    const std::optional<SphericalEllipse> ellipse = buildSphericalEllipse(disk, p);
    if (!ellipse.has_value()) {
        return std::nullopt;
    }
    return AreaSample{ellipse->sample(u), disk.frame[2], ellipse->solidAngle};
}

// PBR 4e 6.2.4: theta uniform in the cone's solid angle about the centre direction, then the near intersection by the law of cosines.
std::optional<AreaSample> sampleLight(const SphereLight& sphere, const glm::vec3& p, glm::vec2 u) {
    const std::optional<SphereCone> cone = sphereCone(sphere, p);
    if (!cone.has_value()) {
        return std::nullopt;
    }
    const float oneMinusCosTheta = u.x * cone->oneMinusCosThetaMax;
    const float cosTheta = 1.0F - oneMinusCosTheta;
    const float sin2Theta = oneMinusCosTheta * (2.0F - oneMinusCosTheta);
    const float cosAlpha = (sin2Theta / std::sqrt(cone->sin2ThetaMax)) +
                           (cosTheta * std::sqrt(std::max(0.0F, 1.0F - (sin2Theta / cone->sin2ThetaMax))));
    const float sinAlpha = std::sqrt(std::max(0.0F, 1.0F - (cosAlpha * cosAlpha)));
    const float phi = glm::two_pi<float>() * u.y;
    // alpha is the angle at the centre from the direction back toward p, so the frame's z is -wc.
    const glm::vec3 towardP = glm::normalize(p - sphere.centre);
    const glm::vec3 normal = glm::transpose(toFrameAbout(towardP)) * glm::vec3(sinAlpha * std::cos(phi), sinAlpha * std::sin(phi), cosAlpha);
    return AreaSample{sphere.centre + (sphere.radius * normal), normal, glm::two_pi<float>() * cone->oneMinusCosThetaMax};
}

// A triangle's cos A / d^2 at the point toPoint away, cos = |toPoint . n| / d: NEE and the emitter hit share this one expression.
float triangleInversePdf(const glm::vec3& toPoint, const glm::vec3& normal, float area) {
    const float distance2 = glm::dot(toPoint, toPoint);
    return std::abs(glm::dot(toPoint, normal)) * area / (distance2 * std::sqrt(distance2));
}

float triangleArea(const ShadingTriangle& tri) {
    return 0.5F * glm::length(glm::cross(tri.v1.position - tri.v0.position, tri.v2.position - tri.v0.position));
}

// Heitz 2019's low-distortion map from the square to a triangle, uniform by area (PBR 4e SampleUniformTriangle), as Hit's u and v.
glm::vec2 uniformTriangle(glm::vec2 u) {
    glm::vec2 b;
    if (u.x < u.y) {
        b.x = 0.5F * u.x;
        b.y = u.y - b.x;
    } else {
        b.y = 0.5F * u.y;
        b.x = u.x - b.y;
    }
    return b;
}

glm::vec3 pointOn(const ShadingTriangle& tri, glm::vec2 uv) {
    return ((1.0F - uv.x - uv.y) * tri.v0.position) + (uv.x * tri.v1.position) + (uv.y * tri.v2.position);
}

// The radial map's quadrant area Omega_r(phi) (Guillen et al. 2017 eq. 19), phi in [0, pi/2] from the major axis, in double.
double quadrantArea(const SphericalEllipse& ellipse, double phi) {
    // eq. 20's tangent-ellipse angle: atan2 keeps it exact at phi = pi/2, where tan(phi) diverges.
    const double tangentAngle = std::atan2(ellipse.tangentRatio * std::sin(phi), std::cos(phi));
    return phi - (ellipse.piScale * boost::math::ellint_3(ellipse.modulus, ellipse.characteristic, tangentAngle));
}

// h_r(phi) = sqrt(1 - r(phi)^2) (eq. 17), r(phi) = ab / sqrt(a^2 sin^2 + b^2 cos^2) the projected ellipse's radius (eq. 18).
double boundaryAltitude(const SphericalEllipse& ellipse, double phi) {
    const double sinPhi = std::sin(phi);
    const double cosPhi = std::cos(phi);
    const double ab = ellipse.a * ellipse.b;
    const double radius2 = (ab * ab) / ((ellipse.a * ellipse.a * sinPhi * sinPhi) + (ellipse.b * ellipse.b * cosPhi * cosPhi));
    return std::sqrt(1.0 - radius2);
}

// eq. 21's root: Newton on Omega_r, whose derivative 1 - h_r is positive, bisecting whenever a step leaves the bracket.
double solveAzimuth(const SphericalEllipse& ellipse, double target) {
    // A unit direction's components resolve no finer than one float ulp at 1, so a root nearer than that is the root.
    constexpr double kTolerance = std::numeric_limits<float>::epsilon();
    double lo = 0.0;
    double hi = 0.5 * std::numbers::pi;
    // The tangent ellipse's own inverse, its sector area linear in eq. 20's angle: exact for a round cone and as the cone shrinks.
    const double parametric = hi * target / ellipse.quadrantSolidAngle;
    double phi = std::atan2(std::sin(parametric), ellipse.tangentRatio * std::cos(parametric));
    for (;;) {
        const double residual = quadrantArea(ellipse, phi) - target;
        (residual < 0.0 ? lo : hi) = phi;
        double next = phi - (residual / (1.0 - boundaryAltitude(ellipse, phi)));
        if (!(next > lo && next < hi)) {
            next = 0.5 * (lo + hi);
        }
        if (std::abs(next - phi) <= kTolerance) {
            return next;
        }
        phi = next;
    }
}

// The elliptic cone a disk subtends, unordered: its axis and its semi-arcs in and across the symmetry plane (paper Sec. 3, Fig. 2).
struct EllipseCone {
    glm::vec3 axis;     // the bisector of the rim's two generators in the symmetry plane: the spherical ellipse's centre
    glm::vec3 inPlane;  // unit, in the symmetry plane and normal to the axis
    glm::vec3 across;   // unit, normal to the symmetry plane
    double inPlaneArc;
    double acrossArc;
    glm::vec3 planeNormal;  // the disk's normal turned to face away from the reference point
    float planeDistance;
};

// nullopt iff the disk has no radius or the point lies in its plane.
std::optional<EllipseCone> ellipseCone(const DiskLight& disk, const glm::vec3& referencePoint) {
    const glm::vec3& normal = disk.frame[2];
    const glm::vec3 toCentre = disk.centre - referencePoint;
    const float height = glm::dot(toCentre, normal);
    if (!(disk.radius > 0.0F) || height == 0.0F) {
        return std::nullopt;
    }
    // Frame (u, v, w) at the point: w faces the disk, u lies in the symmetry plane of the normal and the centre, v across it.
    const glm::vec3 w = height > 0.0F ? normal : -normal;
    const glm::vec3 offset = toCentre - (height * normal);
    const float offsetLength = glm::length(offset);
    // On the disk's axis every plane through it is a symmetry plane, so any in-plane u serves.
    const glm::vec3 u = offsetLength > 0.0F ? offset / offsetLength : disk.frame[0];
    // The rim's generators in the symmetry plane as (u, w) pairs, in double: the arcs feed elliptic integrals that amplify error.
    const double h = std::abs(static_cast<double>(height));
    const double rho = offsetLength;
    const double r = disk.radius;
    const glm::dvec2 g0 = glm::normalize(glm::dvec2(rho + r, h));
    const glm::dvec2 g1 = glm::normalize(glm::dvec2(rho - r, h));
    const glm::dvec2 axis = glm::normalize(g0 + g1);
    // Across the plane: the chord through the axis's foot on the disk, parallel to v, half-length s at distance h / axis.w.
    const double foot = h * axis.x / axis.y;
    const double halfChord = std::sqrt(std::max(0.0, (r * r) - ((foot - rho) * (foot - rho))));
    return EllipseCone{(static_cast<float>(axis.x) * u) + (static_cast<float>(axis.y) * w),
                       (static_cast<float>(axis.y) * u) - (static_cast<float>(axis.x) * w),
                       glm::cross(w, u),
                       0.5 * std::atan2(std::abs((g0.x * g1.y) - (g0.y * g1.x)), glm::dot(g0, g1)),
                       std::atan2(halfChord, h / axis.y),
                       w,
                       std::abs(height)};
}

// Le toward `direction` off a surface of normal `normal`: a ray toward the light opposes the front face's normal; a sphere has no back.
template <typename Light>
SampledSpectrum emittedToward(const Light& light, const glm::vec3& direction, const glm::vec3& normal, const SampledWavelengths& lambda) {
    if constexpr (!std::is_same_v<Light, SphereLight>) {
        if (light.twoSided) {
            return light.radiance(lambda);
        }
    }
    return glm::dot(direction, normal) < 0.0F ? light.radiance(lambda) : SampledSpectrum(0.0F);
}

}  // namespace

std::optional<SphericalRectangle> buildSphericalRectangle(const QuadLight& quad,
                                                            const glm::vec3& referencePoint) {
    std::optional<SphericalRectangle> rect = sphericalRectangleFrame(quad, referencePoint);
    if (!rect) {
        return std::nullopt;
    }
    sphericalRectangleAngles(*rect);
    if (!(rect->solidAngle > 0.0F) || !std::isfinite(rect->solidAngle)) {
        return std::nullopt;
    }
    return rect;
}

glm::vec3 SphericalRectangle::sample(glm::vec2 u) const {
    // Urena/Fajardo/King 2013's closed-form CDF inversion; au/fu/cu/xu/hv/yv keep the paper's own names, not renamed here.
    const float au = (u.x * solidAngle) + k;
    const float fu = ((std::cos(au) * b0) - b1) / std::sin(au);
    float cu = std::copysign(1.0F / std::sqrt((fu * fu) + (b0 * b0)), fu);
    cu = glm::clamp(cu, -1.0F, 1.0F);

    const float xu = glm::clamp(-(cu * z0) / std::sqrt(std::max(1.0F - (cu * cu), 0.0F)), x0, x1);
    const float d = std::sqrt((xu * xu) + (z0 * z0));
    const float h0 = y0 / std::sqrt((d * d) + (y0 * y0));
    const float h1 = y1 / std::sqrt((d * d) + (y1 * y1));
    const float hv = h0 + (u.y * (h1 - h0));
    const float hv2 = hv * hv;
    const float yv = hv2 < (1.0F - 1e-6F) ? (hv * d) / std::sqrt(1.0F - hv2) : y1;

    return referencePoint + (xu * x) + (yv * y) + (z0 * z);
}

std::optional<SphericalEllipse> buildSphericalEllipse(const DiskLight& disk, const glm::vec3& referencePoint) {
    const std::optional<EllipseCone> cone = ellipseCone(disk, referencePoint);
    if (!cone.has_value()) {
        return std::nullopt;
    }
    const bool inPlaneMajor = cone->inPlaneArc >= cone->acrossArc;
    const double alpha = inPlaneMajor ? cone->inPlaneArc : cone->acrossArc;
    const double beta = inPlaneMajor ? cone->acrossArc : cone->inPlaneArc;
    SphericalEllipse ellipse{};
    ellipse.referencePoint = referencePoint;
    ellipse.x = inPlaneMajor ? cone->inPlane : cone->across;
    ellipse.y = glm::cross(cone->axis, ellipse.x);
    ellipse.z = cone->axis;
    ellipse.planeNormal = cone->planeNormal;
    ellipse.planeDistance = cone->planeDistance;
    ellipse.a = std::sin(alpha);
    ellipse.b = std::sin(beta);
    const double cosAlpha = std::cos(alpha);
    const double cosBeta = std::cos(beta);
    // a^2 - b^2 as sin(alpha - beta) sin(alpha + beta): exact where the ellipse is nearly round and the plain difference cancels.
    const double axisGap = std::sin(alpha - beta) * std::sin(alpha + beta);
    ellipse.tangentRatio = (ellipse.a * cosBeta) / (cosAlpha * ellipse.b);
    ellipse.piScale = (ellipse.b * cosAlpha * cosAlpha) / (ellipse.a * cosBeta);
    ellipse.characteristic = axisGap / (ellipse.a * ellipse.a * cosBeta * cosBeta);
    ellipse.modulus = std::sqrt(axisGap) / cosBeta;
    // n reaches 1, where Pi diverges, only as beta does: the disk seen edge-on, zero solid angle.
    if (!(ellipse.b > 0.0) || !(ellipse.characteristic < 1.0)) {
        return std::nullopt;
    }
    ellipse.quadrantSolidAngle =
        (0.5 * std::numbers::pi) - (ellipse.piScale * boost::math::ellint_3(ellipse.modulus, ellipse.characteristic));
    ellipse.solidAngle = static_cast<float>(4.0 * ellipse.quadrantSolidAngle);
    if (!(ellipse.solidAngle > 0.0F) || !std::isfinite(ellipse.solidAngle)) {
        return std::nullopt;
    }
    return ellipse;
}

glm::vec3 SphericalEllipse::sample(glm::vec2 u) const {
    // The four quadrants mirror one another (paper Sec. 3.3): u.x picks one, reversed in odd quadrants so the map stays continuous.
    const float scaled = 4.0F * u.x;
    const int quadrant = std::min(3, static_cast<int>(scaled));
    const double within = static_cast<double>(scaled) - quadrant;
    const double phi = solveAzimuth(*this, (quadrant % 2 == 0 ? within : 1.0 - within) * quadrantSolidAngle);
    // eq. 22: altitude uniform on the cylinder between the boundary and the pole, which Archimedes' hat-box makes uniform in area.
    const double altitude = ((1.0 - u.y) * boundaryAltitude(*this, phi)) + u.y;
    const double ring = std::sqrt((1.0 - altitude) * (1.0 + altitude));
    const float signX = quadrant == 1 || quadrant == 2 ? -1.0F : 1.0F;
    const float signY = quadrant >= 2 ? -1.0F : 1.0F;
    const glm::vec3 direction = (signX * static_cast<float>(ring * std::cos(phi)) * x) + (signY * static_cast<float>(ring * std::sin(phi)) * y) +
                                (static_cast<float>(altitude) * z);
    // Back-projected onto the disk's plane along the sampled direction, which lies inside the cone and so faces the plane.
    return referencePoint + ((planeDistance / glm::dot(direction, planeNormal)) * direction);
}

MeshLight::MeshLight(std::vector<Triangle> triangles, EmissionSpectrum radiance, bool twoSided)
    : triangles(std::move(triangles)), area(0.0F), radiance(radiance), twoSided(twoSided) {
    // Summed in double so the running total does not swamp a small face's area in a large mesh.
    double total = 0.0;
    for (const Triangle& tri : this->triangles) {
        total += 0.5 * glm::length(glm::dvec3(glm::cross(tri.v1 - tri.v0, tri.v2 - tri.v0)));
    }
    area = static_cast<float>(total);
}

namespace {

// Each shape's whole surface area, one side of a sheet.
float areaOf(const QuadLight& quad) { return glm::length(glm::cross(quad.edge0, quad.edge1)); }
float areaOf(const DiskLight& disk) { return glm::pi<float>() * disk.radius * disk.radius; }
float areaOf(const SphereLight& sphere) { return 4.0F * glm::pi<float>() * sphere.radius * sphere.radius; }
float areaOf(const MeshLight& mesh) { return mesh.area; }

}  // namespace

float fluxPerRadiance(const AreaLight& light) {
    return std::visit(
        [](const auto& emitter) {
            if constexpr (std::is_same_v<std::decay_t<decltype(emitter)>, SphereLight>) {
                return glm::pi<float>() * areaOf(emitter);
            } else {
                return glm::pi<float>() * areaOf(emitter) * (emitter.twoSided ? 2.0F : 1.0F);
            }
        },
        light);
}

namespace {

// The area lights' spectral radiant flux at the CIE samples, sum of L(lambda) pi A sides: what they emit, wavelength by wavelength.
cie::Spectrum spectralFlux(const std::vector<AreaLight>& lights) {
    cie::Spectrum flux{};
    for (const AreaLight& light : lights) {
        const float k = fluxPerRadiance(light);
        const auto& radiance = std::visit([](const auto& emitter) -> const EmissionSpectrum& { return emitter.radiance; }, light).samples();
        for (std::size_t i = 0; i < flux.size(); ++i) {
            flux[i] += static_cast<double>(k) * static_cast<double>(radiance[i]);
        }
    }
    return flux;
}

// A point uniform by area over the whole light, with its geometric normal: what a specular chain may reach, seen or not from p.
struct SurfacePoint {
    glm::vec3 point;
    glm::vec3 normal;
};

SurfacePoint surfacePoint(const QuadLight& quad, glm::vec2 u) { return {quad.origin + (u.x * quad.edge0) + (u.y * quad.edge1), quad.normal}; }

// r = R sqrt(u) is uniform in area on the disk.
SurfacePoint surfacePoint(const DiskLight& disk, glm::vec2 u) {
    const float r = disk.radius * std::sqrt(u.x);
    const float phi = glm::two_pi<float>() * u.y;
    return {disk.centre + (r * ((std::cos(phi) * disk.frame[0]) + (std::sin(phi) * disk.frame[1]))), disk.frame[2]};
}

SurfacePoint surfacePoint(const SphereLight& sphere, glm::vec2 u) {
    const glm::vec3 normal = uniformSphere(u);
    return {sphere.centre + (sphere.radius * normal), normal};
}

// Moves light to a point uniform by area on the triangle.
void drawOnTriangle(LightPoint& light, const ShadingTriangle& tri, glm::vec2 u) {
    light.uv = uniformTriangle(u);
    light.point = pointOn(tri, light.uv);
    light.normal = geometricNormalOf(tri);
}

// A light that is one leaf, as the tree bounds it. Its peak intensity is luminance times the area it shows: a sphere's is its disc.
EmitterBounds boundsOf(const QuadLight& quad) {
    const glm::vec3 corner = quad.origin + quad.edge0 + quad.edge1;
    const glm::vec3 a = quad.origin + quad.edge0;
    const glm::vec3 b = quad.origin + quad.edge1;
    return {{glm::min(glm::min(quad.origin, corner), glm::min(a, b)), glm::max(glm::max(quad.origin, corner), glm::max(a, b))},
            quad.normal, 0.0F, quad.twoSided, quad.radiance.luminance() * areaOf(quad)};
}

EmitterBounds boundsOf(const DiskLight& disk) {
    // A disc of normal n reaches R sqrt(1 - n_i^2) along axis i.
    const glm::vec3& n = disk.frame[2];
    const glm::vec3 reach = disk.radius * glm::sqrt(glm::max(glm::vec3(1.0F) - (n * n), glm::vec3(0.0F)));
    return {{disk.centre - reach, disk.centre + reach}, n, 0.0F, disk.twoSided, disk.radiance.luminance() * areaOf(disk)};
}

EmitterBounds boundsOf(const SphereLight& sphere) {
    return {{sphere.centre - sphere.radius, sphere.centre + sphere.radius}, sphere.frame[2], glm::pi<float>(), false,
            sphere.radiance.luminance() * glm::pi<float>() * sphere.radius * sphere.radius};
}

EmitterBounds boundsOf(const ShadingTriangle& tri, bool twoSided, float luminance) {
    return {{glm::min(tri.v0.position, glm::min(tri.v1.position, tri.v2.position)),
             glm::max(tri.v0.position, glm::max(tri.v1.position, tri.v2.position))},
            geometricNormalOf(tri), 0.0F, twoSided, luminance * triangleArea(tri)};
}

}  // namespace

EmitterSet buildEmitterSet(const std::vector<AreaLight>& lights, const SceneTriangles& triangles,
                           const std::vector<MeshInstance>& instances, const std::vector<int>& instanceLightIndex) {
    EmitterSet set;
    std::vector<EmitterBounds> bounds;
    const auto add = [&](const Emitter& emitter, const EmitterBounds& bound) {
        // Also false for the NaN of a face too thin to have a normal.
        if (!(bound.energy > 0.0F)) {
            return -1;
        }
        set.emitters.push_back(emitter);
        bounds.push_back(bound);
        return static_cast<int>(bounds.size()) - 1;
    };
    set.ofLight.reserve(lights.size());
    for (std::size_t i = 0; i < lights.size(); ++i) {
        set.ofLight.push_back(std::visit(
            [&](const auto& light) {
                if constexpr (std::is_same_v<std::decay_t<decltype(light)>, MeshLight>) {
                    return -1;
                } else {
                    return add({static_cast<int>(i), {}}, boundsOf(light));
                }
            },
            lights[i]));
    }
    const auto emitterOf = [&](TriangleRef ref, const ShadingTriangle& tri) {
        const auto instance = static_cast<std::size_t>(tri.instanceIndex);
        const int light = instanceLightIndex[instance];
        if (light < 0) {
            const Material& material = instances[instance].material;
            return add({-1, ref}, boundsOf(tri, material.geometryThinWalled, meanEmittedLuminance(material, tri)));
        }
        if (const auto* mesh = std::get_if<MeshLight>(&lights[static_cast<std::size_t>(light)])) {
            return add({light, ref}, boundsOf(tri, mesh->twoSided, mesh->radiance.luminance()));
        }
        return set.ofLight[static_cast<std::size_t>(light)];
    };
    set.ofTriangle.reserve(triangles.world.size());
    for (std::size_t t = 0; t < triangles.world.size(); ++t) {
        set.ofTriangle.push_back(emitterOf({static_cast<int>(t)}, triangles.world[t]));
    }
    set.ofCopy.reserve(triangles.copies.size());
    for (std::size_t c = 0; c < triangles.copies.size(); ++c) {
        const MeshCopy& copy = triangles.copies[c];
        // A surface whose luminance input is a constant 0 glows nowhere, so its copies cost no walk over their mesh.
        const float* luminance = std::get_if<float>(&instances[static_cast<std::size_t>(copy.instanceIndex)].material.emissionLuminance);
        if (luminance != nullptr && *luminance == 0.0F) {
            set.ofCopy.push_back(-1);
            continue;
        }
        set.ofCopy.push_back(static_cast<int>(set.ofTriangle.size()));
        const auto count = static_cast<int>(triangles.meshes[static_cast<std::size_t>(copy.mesh)]->triangles.size());
        for (int t = 0; t < count; ++t) {
            const TriangleRef ref{t, static_cast<int>(c)};
            set.ofTriangle.push_back(emitterOf(ref, triangles.at(ref)));
        }
    }
    set.tree = LightTree(bounds);
    return set;
}

LightSet::LightSet(const EnvironmentMap* environment, const glm::vec3& envRotationDegrees, float envExposure, const EmittingScene& scene)
    : environment_(environment),
      envRotation_(rotationXyz(envRotationDegrees)),
      envExposure_(envExposure),
      scene_(scene),
      environmentShare_(environment == nullptr ? 0.0F : scene.emitters.emitters.empty() ? 1.0F : 0.5F),
      wavelengthPdf_(emitterWavelengthPdf(spectralFlux(scene.lights))) {}

// The map's scene RGB in cd/m^2 is an emitter's colour, upsampled against D65 so a neutral texel radiates the scene white.
SampledSpectrum LightSet::environmentRadiance(const glm::vec3& direction, const SampledWavelengths& lambda) const {
    if (environment_ == nullptr) {
        return SampledSpectrum(0.0F);
    }
    return illuminantSpectrum(environment_->sampleDirection(direction, envRotation_) * envExposure_, lambda);
}

SampledSpectrum LightSet::environmentRadiance(const glm::vec3& direction, const glm::mat2x3& dirFootprint,
                                              const SampledWavelengths& lambda) const {
    if (environment_ == nullptr) {
        return SampledSpectrum(0.0F);
    }
    return illuminantSpectrum(environment_->sampleDirection(direction, dirFootprint, envRotation_) * envExposure_, lambda);
}

float LightSet::pdfEnvironment(const glm::vec3& dir) const {
    return environment_ != nullptr ? environment_->pdf(dir, envRotation_) * environmentShare_ : 0.0F;
}

SampledSpectrum LightSet::radianceToward(int lightIndex, const glm::vec3& direction, const glm::vec3& normal,
                                         const SampledWavelengths& lambda) const {
    return std::visit([&](const auto& light) { return emittedToward(light, direction, normal, lambda); },
                      scene_.lights[static_cast<std::size_t>(lightIndex)]);
}

SampledSpectrum LightSet::radianceFrom(const LightPoint& light, const glm::vec3& direction, const SampledWavelengths& lambda) const {
    const Emitter& emitter = scene_.emitters.emitters[static_cast<std::size_t>(light.emitter)];
    if (emitter.light >= 0) {
        return radianceToward(emitter.light, direction, light.normal, lambda);
    }
    // Read at a point, as a bounce that MIS weighs against this reads it: strategies MIS blends must share one integrand.
    const SurfaceTriangle tri = scene_.triangles.at(emitter.triangle);
    const Material& material = scene_.instances[static_cast<std::size_t>(tri.instanceIndex)].material;
    ShadingVertex shading = interpolateShading(tri, light.uv.x, light.uv.y);
    shading.normal = viewAdaptedNormal(shading.normal, light.normal, -direction);
    return opacityAt(material, shading.uv, {}) * emittedRadiance(material, tri, shading, -direction, {}, lambda);
}

float LightSet::pdfEmitter(int emitter, const LightReceiver& receiver, const glm::vec3& point, const glm::vec3& normal) const {
    const float selectionPdf = (1.0F - environmentShare_) * scene_.emitters.tree.probability(emitter, receiver);
    if (!(selectionPdf > 0.0F)) {
        return 0.0F;
    }
    const Emitter& hit = scene_.emitters.emitters[static_cast<std::size_t>(emitter)];
    const glm::vec3& p = receiver.position;
    // The hit is presumed, so each shape's density at p is its sampler's: constant over the solid angle, or area-converted for a triangle.
    const auto inversePdf = [&] {
        if (hit.triangle.index >= 0) {
            return triangleInversePdf(point - p, normal, triangleArea(scene_.triangles.at(hit.triangle)));
        }
        const AreaLight& light = scene_.lights[static_cast<std::size_t>(hit.light)];
        if (const auto* quad = std::get_if<QuadLight>(&light)) {
            const std::optional<SphericalRectangle> rect = buildSphericalRectangle(*quad, p);
            return rect.has_value() ? rect->solidAngle : 0.0F;
        }
        if (const auto* disk = std::get_if<DiskLight>(&light)) {
            const std::optional<SphericalEllipse> ellipse = buildSphericalEllipse(*disk, p);
            return ellipse.has_value() ? ellipse->solidAngle : 0.0F;
        }
        const std::optional<SphereCone> cone = sphereCone(std::get<SphereLight>(light), p);
        return cone.has_value() ? glm::two_pi<float>() * cone->oneMinusCosThetaMax : 0.0F;
    }();
    return inversePdf > 0.0F ? selectionPdf / inversePdf : 0.0F;
}

std::optional<LightSample> LightSet::sample(const LightReceiver& receiver, float uPick, glm::vec2 u, const SampledWavelengths& lambda) const {
    if (uPick < environmentShare_) {
        const EnvironmentMap::EnvSample envSample = environment_->importanceSampleDirection(u, envRotation_);
        return LightSample{envSample.direction, envSample.luminance * lambda.white, envSample.pdf * environmentShare_,
                           std::numeric_limits<float>::max()};
    }
    const std::optional<LightTree::Pick> pick = scene_.emitters.tree.pick(receiver, (uPick - environmentShare_) / (1.0F - environmentShare_));
    if (!pick) {
        return std::nullopt;
    }
    const glm::vec3& p = receiver.position;
    const Emitter& emitter = scene_.emitters.emitters[static_cast<std::size_t>(pick->emitter)];
    LightPoint light{.emitter = pick->emitter};
    float inversePdf = 0.0F;
    if (emitter.triangle.index >= 0) {
        const SurfaceTriangle tri = scene_.triangles.at(emitter.triangle);
        drawOnTriangle(light, tri, u);
        inversePdf = triangleInversePdf(light.point - p, light.normal, triangleArea(tri));
    } else {
        const std::optional<AreaSample> area = std::visit(
            [&](const auto& shape) -> std::optional<AreaSample> {
                // A mesh light is its faces' leaves, never one of its own.
                if constexpr (std::is_same_v<std::decay_t<decltype(shape)>, MeshLight>) {
                    return std::nullopt;
                } else {
                    return sampleLight(shape, p, u);
                }
            },
            scene_.lights[static_cast<std::size_t>(emitter.light)]);
        if (!area) {
            return std::nullopt;
        }
        light.point = area->point;
        light.normal = area->normal;
        inversePdf = area->inversePdf;
    }
    const glm::vec3 toLight = light.point - p;
    const float distance = glm::length(toLight);
    // Edge-on, a triangle subtends no solid angle: its density there is infinite and its contribution zero.
    if (!(inversePdf > 0.0F) || !(distance > 0.0F)) {
        return std::nullopt;
    }
    const glm::vec3 direction = toLight / distance;
    return LightSample{direction, radianceFrom(light, direction, lambda), ((1.0F - environmentShare_) * pick->probability) / inversePdf, distance};
}

SampledSpectrum LightSet::radianceOf(const LightSample& sample, const SampledWavelengths& lambda) const {
    // The miss path's lookup, not the nearest texel: MIS weights sum to 1 across strategies, so both must evaluate one Le.
    return sample.distance == std::numeric_limits<float>::max() ? environmentRadiance(sample.direction, lambda) : sample.estimate;
}

std::optional<LightPoint> LightSet::sampleSurface(Sampler& sampler) const {
    const LightTree& tree = scene_.emitters.tree;
    if (environment_ == nullptr && tree.size() == 0) {
        return std::nullopt;
    }
    const float uPick = sampler.next1D();
    const glm::vec2 u = sampler.next2D();
    if (uPick < environmentShare_) {
        const EnvironmentMap::EnvSample envSample = environment_->importanceSampleDirection(u, envRotation_);
        return LightPoint{.direction = envSample.direction, .pdf = envSample.pdf * environmentShare_};
    }
    const int index = tree.pickByEnergy((uPick - environmentShare_) / (1.0F - environmentShare_));
    const Emitter& emitter = scene_.emitters.emitters[static_cast<std::size_t>(index)];
    LightPoint light{.emitter = index, .pdf = pdfSurface(index)};
    if (emitter.triangle.index >= 0) {
        drawOnTriangle(light, scene_.triangles.at(emitter.triangle), u);
        return light;
    }
    const SurfacePoint surface = std::visit(
        [&](const auto& shape) -> SurfacePoint {
            if constexpr (std::is_same_v<std::decay_t<decltype(shape)>, MeshLight>) {
                return {};
            } else {
                return surfacePoint(shape, u);
            }
        },
        scene_.lights[static_cast<std::size_t>(emitter.light)]);
    light.point = surface.point;
    light.normal = surface.normal;
    return light;
}

float LightSet::pdfSurface(int emitter) const {
    const Emitter& drawn = scene_.emitters.emitters[static_cast<std::size_t>(emitter)];
    const float area = drawn.triangle.index >= 0
                           ? triangleArea(scene_.triangles.at(drawn.triangle))
                           : std::visit([](const auto& light) { return areaOf(light); }, scene_.lights[static_cast<std::size_t>(drawn.light)]);
    return (1.0F - environmentShare_) * scene_.emitters.tree.energyProbability(emitter) / area;
}

}  // namespace pathtracer::scene
