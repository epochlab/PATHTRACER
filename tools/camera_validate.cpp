// Correctness gate for the camera's projections (pinhole, Kannala-Brandt fisheye, lat-long) and the film's pixel lattices.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <numbers>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include "check.h"
#include "stats.h"
#include "pathtracer/debug/hud_overlay.h"
#include "pathtracer/gfx/pixel_lattice.h"
#include "pathtracer/scene/camera.h"
#include "pathtracer/scene/debug_camera_controller.h"
#include "pathtracer/scene/healpix.h"
#include "pathtracer/scene/lens.h"
#include "pathtracer/scene/path_tracer.h"
#include "pathtracer/scene/rotation.h"

namespace {

using pathtracer::scene::Camera;
using pathtracer::scene::kannalaBrandtIsInvertible;
using pathtracer::scene::kannalaBrandtRadius;
using pathtracer::scene::kannalaBrandtRadiusSlope;
using pathtracer::scene::kannalaBrandtTheta;
using pathtracer::scene::Lens;
using pathtracer::scene::LensProjection;
using pathtracer::scene::maxThetaRadians;
using pathtracer::scene::Ray;

constexpr float kEps = std::numeric_limits<float>::epsilon();
constexpr float kAspect = 16.0F / 9.0F;
constexpr Camera::FilmBack kFullFrame{36.0F, 24.0F};

// Normalize plus a tan and an atan is about a dozen rounded operations, each at most half an ulp: a 16-ulp relative budget bounds them all.
constexpr float kClosedFormUlps = 16.0F;

// theta_d is six rounded Horner operations, so its float value carries at most this many ulps before the inverse maps it to an angle.
constexpr float kRadiusEvalUlps = 6.0F;

// Bracket width kannalaBrandtTheta stops at, in ulps of the answer; the inverse cannot be asserted tighter than its own stopping rule.
constexpr float kBracketUlps = 4.0F;

// Degree-9 Taylor of equisolid angle 2*sin(theta/2) = theta - theta^3/24 + theta^5/1920 - theta^7/322560 + theta^9/92897280.
constexpr std::array<float, 4> kEquisolidTaylor{-1.0F / 24.0F, 1.0F / 1920.0F, -1.0F / 322560.0F,
                                                 1.0F / 92897280.0F};
// 2*tan(theta/2) = theta + theta^3/12 + theta^5/120 + 17*theta^7/20160 + 31*theta^9/362880 (stereographic).
constexpr std::array<float, 4> kStereographicTaylor{1.0F / 12.0F, 1.0F / 120.0F, 17.0F / 20160.0F,
                                                     31.0F / 362880.0F};
// sin(theta) = theta - theta^3/6 + theta^5/120 - theta^7/5040 + theta^9/362880 (orthographic), monotone only below pi/2.
constexpr std::array<float, 4> kOrthographicTaylor{-1.0F / 6.0F, 1.0F / 120.0F, -1.0F / 5040.0F,
                                                    1.0F / 362880.0F};

// The constructor's arguments as one value with valid defaults, so a validation row varies exactly one of them.
struct CameraArgs {
    glm::vec3 position{0.0F};
    glm::vec3 rotationDegrees{0.0F};
    Camera::FilmBack filmBack = kFullFrame;
    float focalLengthMm = 35.0F;
    float nearClip = 0.01F;
    float farClip = 100.0F;
    float aperture = 2.8F;
    float shutterSeconds = 0.008F;
    float iso = 400.0F;
    Lens lens{};
    pathtracer::gfx::PixelLattice pixelLattice = pathtracer::gfx::PixelLattice::Square;
    float acceptanceAngleDegrees = 0.0F;

    [[nodiscard]] Camera build() const {
        return Camera{position, rotationDegrees, filmBack, focalLengthMm, nearClip, farClip, aperture,
                      shutterSeconds, iso, lens, pixelLattice, acceptanceAngleDegrees};
    }
};

Camera makeCamera(float focalLengthMm, Lens lens) {
    return CameraArgs{.focalLengthMm = focalLengthMm, .lens = lens}.build();
}

Lens fisheye(const std::array<float, 4>& coefficients, float fieldOfViewDegrees) {
    return Lens{LensProjection::FisheyePolynomial, coefficients, fieldOfViewDegrees};
}

constexpr Lens kOmnidirectional{LensProjection::Omnidirectional};

Lens healpixLens(int order) {
    Lens lens{LensProjection::Healpix};
    lens.healpixOrder = order;
    return lens;
}

// Gorski 2005 eqs 17-18 continued to face points, in double: base-face rows and phases, independent of the library's tables.
constexpr std::array<int, 12> kFaceRing{2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4};
constexpr std::array<int, 12> kFacePhase{1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7};

// A face point's camera-frame direction: HEALPix (x, y, z) to (right, up, forward) = (-y, z, -x), phi = pi straight ahead.
glm::dvec3 healpixDirectionDouble(int face, double x, double y) {
    const double ring = kFaceRing[static_cast<std::size_t>(face)] - x - y;
    double rings = 1.0;
    double z = (2.0 - ring) * 2.0 / 3.0;
    if (ring < 1.0 || ring > 3.0) {
        rings = ring < 1.0 ? ring : 4.0 - ring;
        z = std::copysign(1.0 - (rings * rings / 3.0), 2.0 - ring);
    }
    const double phi = rings > 0.0 ? 0.25 * std::numbers::pi * (kFacePhase[static_cast<std::size_t>(face)] * rings + x - y) / rings : 0.0;
    const double sine = std::sqrt((1.0 - z) * (1.0 + z));
    return {-sine * std::sin(phi), z, -sine * std::cos(phi)};
}

// The staircase (Calabretta & Roukema 2007, Fig. 2) read back from NDC: the face under a film point, or nullopt in a gap.
struct HealpixFacePoint {
    int face;
    double x;
    double y;
    bool cap;
};

std::optional<HealpixFacePoint> healpixFacePoint(double ndcX, double ndcY) {
    const double filmX = 2.5 * (ndcX + 1.0);
    const double filmY = 2.5 * (1.0 - ndcY);
    const int column = static_cast<int>(std::floor(filmX));
    const int row = static_cast<int>(std::floor(filmY));
    int face = -1;
    if (column >= 0 && column < 4) {
        face = row == column ? 4 + column : row == column + 1 ? 8 + column : face;
    }
    if (row >= 0 && row < 4 && column == row + 1) {
        face = row;
    }
    if (face < 0) {
        return std::nullopt;
    }
    const double x = filmX - column;
    const double y = 1.0 - (filmY - row);
    const double ring = kFaceRing[static_cast<std::size_t>(face)] - x - y;
    return HealpixFacePoint{face, x, y, ring < 1.0 || ring > 3.0};
}

// Rounding budget of a lat-long direction whose trig arguments reach `angle`: the closed form's ulps, scaled by the argument's magnitude.
float latLongBudget(float angle) {
    return kClosedFormUlps * kEps * std::max(angle, 1.0F);
}

// Forward-error budget on the inverse: the bracket it stops at, plus theta_d's own evaluation error divided through by the local slope.
float thetaTolerance(const std::array<float, 4>& k, float theta, float thetaMax) {
    const float radius = kannalaBrandtRadius(k, theta);
    const float slope = kannalaBrandtRadiusSlope(k, theta);
    return (kBracketUlps * kEps * thetaMax) + ((kRadiusEvalUlps * kEps * std::max(radius, 1.0F)) / slope);
}

// atan2 of the perpendicular against the axial component: acos(dot) loses half its digits near zero, where these angles live.
float angleBetween(const glm::vec3& a, const glm::vec3& b) {
    return std::atan2(glm::length(glm::cross(a, b)), glm::dot(a, b));
}

// Independent of the library: bisection on theta_d alone, which is a Horner evaluation and cannot share the inverse's logic.
float bisectTheta(const std::array<float, 4>& k, float radius, float thetaMax) {
    float lo = 0.0F;
    float hi = thetaMax;
    for (int i = 0; i < 80; ++i) {
        const float mid = 0.5F * (lo + hi);
        if (kannalaBrandtRadius(k, mid) < radius) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return 0.5F * (lo + hi);
}

}  // namespace

// The projection's closed form, from a basis built by glm rotations rather than the camera's own Euler formula.
PT_CHECK(rectilinear_primary_rays_match_the_closed_form, Fast, Exact) {
    ctx.plan(5);
    constexpr float kFocalMm = 35.0F;
    const Camera camera = makeCamera(kFocalMm, Lens{});
    const std::optional<Ray> centre = camera.primaryRay(camera.viewBasis(kAspect), 0.0F, 0.0F);
    PT_EXPECT(ctx, centre.has_value() && centre->dir == camera.forward(),
              "the optical axis must be the camera's forward direction bitwise");

    // A real lens and gate fix the half-angles: atan(h/2f) vertically, atan(aspect*h/2f) horizontally.
    const float expectedUp = std::atan(kFullFrame.heightMm / (2.0F * kFocalMm));
    const float expectedRight = std::atan((kAspect * kFullFrame.heightMm) / (2.0F * kFocalMm));
    const glm::vec3 forward = camera.forward();
    const std::array<std::pair<glm::vec2, float>, 4> cases{{{{0.0F, 1.0F}, expectedUp},
                                                             {{0.0F, -1.0F}, expectedUp},
                                                             {{1.0F, 0.0F}, expectedRight},
                                                             {{-1.0F, 0.0F}, expectedRight}}};
    for (const auto& [ndc, expected] : cases) {
        const std::optional<Ray> ray = camera.primaryRay(camera.viewBasis(kAspect), ndc.x, ndc.y);
        const float angle = angleBetween(ray->dir, forward);
        PT_EXPECT(ctx, ray.has_value() && std::abs(angle - expected) <= kClosedFormUlps * kEps * expected,
                  "ndc (" + std::to_string(ndc.x) + ", " + std::to_string(ndc.y) + ") subtends " +
                      std::to_string(angle) + ", expected " + std::to_string(expected));
    }
}

// All coefficients zero is the equidistant family exactly, r = f*theta, which is the one case with a closed-form inverse.
PT_CHECK(kannala_brandt_reduces_to_equidistant, Fast, Exact) {
    ctx.plan(3);
    constexpr float kFocalMm = 12.0F;
    constexpr float kFovDegrees = 180.0F;
    const std::array<float, 4> k{};
    const float thetaMax = 0.5F * glm::radians(kFovDegrees);

    int inverseMismatches = 0;
    constexpr int kSamples = 4096;
    for (int i = 0; i <= kSamples; ++i) {
        const float radius = thetaMax * (static_cast<float>(i) / static_cast<float>(kSamples));
        // The seed is the radius itself, so the residual is zero on the first iteration and the inverse returns it unrounded.
        if (kannalaBrandtTheta(k, radius, thetaMax) != radius) {
            ++inverseMismatches;
        }
    }
    PT_EXPECT(ctx, inverseMismatches == 0,
              std::to_string(inverseMismatches) + " of " + std::to_string(kSamples + 1) +
                  " equidistant inversions were not bitwise the radius");

    const Camera camera = makeCamera(kFocalMm, fisheye(k, kFovDegrees));
    const Camera::ViewBasis basis = camera.viewBasis(kAspect);
    int angleMismatches = 0;
    int imaged = 0;
    constexpr int kGrid = 129;
    for (int iy = 0; iy < kGrid; ++iy) {
        for (int ix = 0; ix < kGrid; ++ix) {
            const float ndcX = ((static_cast<float>(ix) / static_cast<float>(kGrid - 1)) * 2.0F) - 1.0F;
            const float ndcY = ((static_cast<float>(iy) / static_cast<float>(kGrid - 1)) * 2.0F) - 1.0F;
            const std::optional<Ray> ray = camera.primaryRay(basis, ndcX, ndcY);
            if (!ray.has_value()) {
                continue;
            }
            ++imaged;
            const float radiusMm = std::hypot(ndcX * basis.halfWidthMm, ndcY * basis.halfHeightMm);
            const float expected = radiusMm / kFocalMm;
            const float angle = angleBetween(ray->dir, basis.forward);
            // Absolute below one radian: the equidistant angle is exact in theory, so the budget is the ndc arithmetic's rounding.
            if (std::abs(angle - expected) > kClosedFormUlps * kEps * std::max(expected, 1.0F)) {
                ++angleMismatches;
            }
        }
    }
    PT_EXPECT(ctx, imaged > 0, "no ndc sample on the grid was imaged at all");
    PT_EXPECT(ctx, angleMismatches == 0,
              std::to_string(angleMismatches) + " of " + std::to_string(imaged) +
                  " equidistant rays departed from r = f*theta");
}

// The inverse against a bisection oracle on the forward polynomial, over the three classic families' Taylor coefficients.
PT_CHECK(kannala_brandt_inverse_round_trips, Fast, Exact) {
    ctx.plan(4);
    const std::array<std::pair<const char*, std::array<float, 4>>, 4> lenses{
        {{"equidistant", std::array<float, 4>{}},
         {"equisolid", kEquisolidTaylor},
         {"stereographic", kStereographicTaylor},
         {"orthographic", kOrthographicTaylor}}};
    // Orthographic's sin(theta) turns over at pi/2, so its domain is the quarter circle; the rest hold across a 180-degree circle.
    constexpr float kHalfPi = 0.5F * std::numbers::pi_v<float>;
    for (const auto& [name, k] : lenses) {
        const float thetaMax = (name == std::string("orthographic")) ? kHalfPi * 0.99F : kHalfPi;
        int mismatches = 0;
        constexpr int kSamples = 8192;
        for (int i = 0; i <= kSamples; ++i) {
            const float theta = thetaMax * (static_cast<float>(i) / static_cast<float>(kSamples));
            const float radius = kannalaBrandtRadius(k, theta);
            const float recovered = kannalaBrandtTheta(k, radius, thetaMax);
            if (std::abs(recovered - theta) > thetaTolerance(k, theta, thetaMax)) {
                ++mismatches;
            }
            if (std::abs(recovered - bisectTheta(k, radius, thetaMax)) > thetaTolerance(k, theta, thetaMax)) {
                ++mismatches;
            }
        }
        PT_EXPECT(ctx, mismatches == 0,
                  std::string(name) + ": " + std::to_string(mismatches) +
                      " inversions left the derived forward-error bound");
    }
}

// The monotonicity gate against a slope whose root is known exactly by construction, plus one-sided soundness over random coefficients.
PT_CHECK(kannala_brandt_monotonicity_gate_is_conservative, Fast, Exact) {
    ctx.plan(4);
    // theta_d' = 1 + 3*k1*u with k1 = -1/(3*u0) is exactly 1 - u/u0, so the slope vanishes at theta = sqrt(u0) and nowhere before.
    constexpr float kRootTheta = 1.0F;
    const std::array<float, 4> constructed{-1.0F / (3.0F * kRootTheta * kRootTheta), 0.0F, 0.0F, 0.0F};
    PT_EXPECT(ctx, kannalaBrandtIsInvertible(constructed, kRootTheta * 0.95F),
              "a domain inside the known root must be accepted");
    PT_EXPECT(ctx, !kannalaBrandtIsInvertible(constructed, kRootTheta * 1.05F),
              "a domain past the known root must be rejected");
    // The exact orthographic family turns over at pi/2, and its Taylor polynomial inherits that: the gate must see it.
    PT_EXPECT(ctx, !kannalaBrandtIsInvertible(kOrthographicTaylor, std::numbers::pi_v<float>),
              "orthographic coefficients over a full 360-degree circle must be rejected");

    std::mt19937 rng(static_cast<std::uint32_t>(ctx.subSeed("random-coefficients")));
    std::uniform_real_distribution<float> coefficient(-0.5F, 0.5F);
    int unsound = 0;
    constexpr int kLenses = 2048;
    for (int lens = 0; lens < kLenses; ++lens) {
        const std::array<float, 4> k{coefficient(rng), coefficient(rng), coefficient(rng), coefficient(rng)};
        const float thetaMax = 0.5F * std::numbers::pi_v<float>;
        bool sweepFoundNonPositive = false;
        constexpr int kSweep = 4096;
        for (int i = 0; i <= kSweep; ++i) {
            const float theta = thetaMax * (static_cast<float>(i) / static_cast<float>(kSweep));
            sweepFoundNonPositive = sweepFoundNonPositive || kannalaBrandtRadiusSlope(k, theta) <= 0.0F;
        }
        // One-sided: the gate may reject a lens the sweep found nothing wrong with, but never accept one the sweep disproved.
        if (sweepFoundNonPositive && kannalaBrandtIsInvertible(k, thetaMax)) {
            ++unsound;
        }
    }
    PT_EXPECT(ctx, unsound == 0,
              std::to_string(unsound) + " of " + std::to_string(kLenses) +
                  " random lenses were accepted although their slope vanished");
}

// The test projects a known direction forward through the model; primaryRay must invert it. Forward here, inverse in the library.
PT_CHECK(fisheye_direction_inverts_the_forward_model, Fast, Exact) {
    ctx.plan(2);
    constexpr float kFocalMm = 10.0F;
    constexpr float kFovDegrees = 180.0F;
    const Camera camera = makeCamera(kFocalMm, fisheye(kEquisolidTaylor, kFovDegrees));
    const Camera::ViewBasis basis = camera.viewBasis(kAspect);
    std::mt19937 rng(static_cast<std::uint32_t>(ctx.subSeed("directions")));
    std::uniform_real_distribution<float> unit(0.0F, 1.0F);

    int tested = 0;
    int mismatches = 0;
    constexpr int kDirections = 20000;
    for (int i = 0; i < kDirections; ++i) {
        // Uniform in theta rather than in solid angle: it spreads the sweep evenly across the image radius and keeps theta exact.
        const float theta = unit(rng) * basis.maxThetaRadians;
        const float cosTheta = std::cos(theta);
        const float phi = 2.0F * std::numbers::pi_v<float> * unit(rng);
        const glm::vec3 direction = glm::normalize((cosTheta * basis.forward) +
                                                   (std::sin(theta) * ((std::cos(phi) * basis.right) +
                                                                        (std::sin(phi) * basis.up))));
        const float radiusMm = kFocalMm * kannalaBrandtRadius(kEquisolidTaylor, theta);
        const float ndcX = (radiusMm * std::cos(phi)) / basis.halfWidthMm;
        const float ndcY = (radiusMm * std::sin(phi)) / basis.halfHeightMm;
        if (std::abs(ndcX) > 1.0F || std::abs(ndcY) > 1.0F) {
            continue;
        }
        ++tested;
        const std::optional<Ray> ray = camera.primaryRay(basis, ndcX, ndcY);
        if (!ray.has_value()) {
            ++mismatches;
            continue;
        }
        const float angleError = angleBetween(ray->dir, direction);
        // The angle is recovered through the inverse, so the budget is the inverse's own bound plus the ndc round trip's rounding.
        if (angleError > thetaTolerance(kEquisolidTaylor, theta, basis.maxThetaRadians) +
                             (kClosedFormUlps * kEps * std::max(theta, 1.0F))) {
            ++mismatches;
        }
    }
    PT_EXPECT(ctx, tested > kDirections / 4, "too few directions landed inside the frame to be a sweep");
    PT_EXPECT(ctx, mismatches == 0,
              std::to_string(mismatches) + " of " + std::to_string(tested) +
                  " directions were not recovered from their projected sensor point");
}

// The image circle is a property of the lens against the gate: it either falls inside the frame, leaving black corners, or covers it.
PT_CHECK(fisheye_image_circle_bounds_the_frame, Fast, Exact) {
    ctx.plan(6);
    constexpr float kFovDegrees = 180.0F;
    const Lens lens = fisheye(kEquisolidTaylor, kFovDegrees);
    const float thetaMax = 0.5F * glm::radians(kFovDegrees);
    const float cornerMm = std::hypot(kAspect * 0.5F * kFullFrame.heightMm, 0.5F * kFullFrame.heightMm);
    // r_max = f*theta_d(thetaMax) scales with focal length, so a long focal length puts the circle outside the gate and a short one inside.
    const float circleFocalMm = (0.5F * cornerMm) / kannalaBrandtRadius(lens.radialCoefficients, thetaMax);
    const float fullFrameFocalMm = (2.0F * cornerMm) / kannalaBrandtRadius(lens.radialCoefficients, thetaMax);

    const Camera circular = makeCamera(circleFocalMm, lens);
    const Camera::ViewBasis circularBasis = circular.viewBasis(kAspect);
    const Camera full = makeCamera(fullFrameFocalMm, lens);
    const Camera::ViewBasis fullBasis = full.viewBasis(kAspect);

    PT_EXPECT(ctx, circular.primaryRay(circularBasis, 0.0F, 0.0F).has_value(),
              "the optical axis must image whatever the circle's size");
    int corneredRays = 0;
    int fullCornerRays = 0;
    const std::array<glm::vec2, 4> corners{{{1.0F, 1.0F}, {-1.0F, 1.0F}, {1.0F, -1.0F}, {-1.0F, -1.0F}}};
    for (const glm::vec2& corner : corners) {
        corneredRays += circular.primaryRay(circularBasis, corner.x, corner.y).has_value() ? 1 : 0;
        fullCornerRays += full.primaryRay(fullBasis, corner.x, corner.y).has_value() ? 1 : 0;
    }
    PT_EXPECT(ctx, corneredRays == 0, "a circle inside the gate must leave all four corners unimaged");
    PT_EXPECT(ctx, fullCornerRays == 4, "a circle past the gate's corners must image all four of them");

    int outsidePredicateErrors = 0;
    int angleOverruns = 0;
    int nonMonotoneAzimuths = 0;
    constexpr int kGrid = 257;
    for (int iy = 0; iy < kGrid; ++iy) {
        bool imagedLast = true;
        for (int ix = 0; ix < kGrid; ++ix) {
            const float ndcX = ((static_cast<float>(ix) / static_cast<float>(kGrid - 1)) * 2.0F) - 1.0F;
            const float ndcY = ((static_cast<float>(iy) / static_cast<float>(kGrid - 1)) * 2.0F) - 1.0F;
            const std::optional<Ray> ray = circular.primaryRay(circularBasis, ndcX, ndcY);
            const float radiusMm = std::hypot(ndcX * circularBasis.halfWidthMm, ndcY * circularBasis.halfHeightMm);
            if (ray.has_value() != (radiusMm <= circularBasis.maxRadiusMm)) {
                ++outsidePredicateErrors;
            }
            if (ray.has_value()) {
                const float angle = angleBetween(ray->dir, circularBasis.forward);
                angleOverruns += angle > thetaMax + (kClosedFormUlps * kEps * thetaMax) ? 1 : 0;
                // Along a row the radius falls then rises, so an imaged sample after a gap would mean the unimaged set is not a disc.
                nonMonotoneAzimuths += (!imagedLast && ndcX > 0.0F) ? 1 : 0;
            }
            imagedLast = ray.has_value();
        }
    }
    PT_EXPECT(ctx, outsidePredicateErrors == 0,
              std::to_string(outsidePredicateErrors) + " samples disagreed with the image-circle radius test");
    PT_EXPECT(ctx, angleOverruns == 0, std::to_string(angleOverruns) + " imaged rays exceeded thetaMax");
    PT_EXPECT(ctx, nonMonotoneAzimuths == 0,
              std::to_string(nonMonotoneAzimuths) + " imaged samples followed an unimaged one across a row");
}

// ndc is longitude pi*x and latitude pi*y/2 on the camera frame: the axes land on forward, behind, right and the poles.
PT_CHECK(omnidirectional_primary_rays_match_the_closed_form, Fast, Exact) {
    const Camera camera{glm::vec3(0.0F), glm::vec3(-21.0F, 37.0F, 0.0F), kFullFrame, 35.0F, 0.01F, 100.0F, 2.8F, 0.008F, 400.0F,
                        kOmnidirectional};
    const Camera::ViewBasis basis = camera.viewBasis(2.0F);
    const glm::vec3 diagonal = glm::normalize(basis.right + basis.up);
    const std::array<std::pair<glm::vec2, glm::vec3>, 8> cases{{{{0.0F, 0.0F}, basis.forward},
                                                                 {{1.0F, 0.0F}, -basis.forward},
                                                                 {{-1.0F, 0.0F}, -basis.forward},
                                                                 {{0.5F, 0.0F}, basis.right},
                                                                 {{-0.5F, 0.0F}, -basis.right},
                                                                 {{0.0F, 1.0F}, basis.up},
                                                                 {{0.0F, -1.0F}, -basis.up},
                                                                 {{0.5F, 0.5F}, diagonal}}};
    ctx.plan(static_cast<int>(cases.size()) + 1);
    for (const auto& [ndc, expected] : cases) {
        const std::optional<Ray> ray = camera.primaryRay(basis, ndc.x, ndc.y);
        const float angle = ray ? angleBetween(ray->dir, expected) : std::numbers::pi_v<float>;
        PT_EXPECT(ctx, ray.has_value() && angle <= latLongBudget(std::numbers::pi_v<float>),
                  "ndc (" + std::to_string(ndc.x) + ", " + std::to_string(ndc.y) + ") is " + std::to_string(angle) + " rad off");
    }
    PT_EXPECT(ctx, camera.verticalAngularExtentRadians() == std::numbers::pi_v<float>,
              "the lat-long's vertical extent must be pi, pole to pole, whatever the gate and focal length");
}

// Filter-sampled film positions cross the seam: ndcX and ndcX +/- 2 are one longitude, so one ray to the arguments' rounding.
PT_CHECK(omnidirectional_rays_are_periodic_in_longitude, Fast, Exact) {
    ctx.plan(1);
    const Camera camera{glm::vec3(0.0F), glm::vec3(-21.0F, 37.0F, 0.0F), kFullFrame, 35.0F, 0.01F, 100.0F, 2.8F, 0.008F, 400.0F,
                        kOmnidirectional};
    const Camera::ViewBasis basis = camera.viewBasis(2.0F);
    constexpr int kGrid = 33;
    int mismatches = 0;
    for (int iy = 0; iy < kGrid; ++iy) {
        for (int ix = 0; ix < kGrid; ++ix) {
            const float ndcX = ((static_cast<float>(ix) / static_cast<float>(kGrid - 1)) * 2.0F) - 1.0F;
            const float ndcY = ((static_cast<float>(iy) / static_cast<float>(kGrid - 1)) * 2.0F) - 1.0F;
            const glm::vec3 dir = camera.primaryRay(basis, ndcX, ndcY)->dir;
            for (const float turn : {-2.0F, 2.0F}) {
                const glm::vec3 wrapped = camera.primaryRay(basis, ndcX + turn, ndcY)->dir;
                mismatches += angleBetween(dir, wrapped) > latLongBudget(3.0F * std::numbers::pi_v<float>) ? 1 : 0;
            }
        }
    }
    PT_EXPECT(ctx, mismatches == 0, std::to_string(mismatches) + " rays one turn apart departed from each other");
}

// dOmega = sin(colatitude) dcolatitude dlongitude (Snyder 1987): the differential's columns are orthogonal with area (pi^2/2) sin.
PT_CHECK(omnidirectional_differential_area_is_the_solid_angle_jacobian, Fast, Exact) {
    ctx.plan(2);
    const Camera camera{glm::vec3(0.0F), glm::vec3(-21.0F, 37.0F, 0.0F), kFullFrame, 35.0F, 0.01F, 100.0F, 2.8F, 0.008F, 400.0F,
                        kOmnidirectional};
    const Camera::ViewBasis basis = camera.viewBasis(2.0F);
    constexpr int kGrid = 33;
    int areaMismatches = 0;
    int skewed = 0;
    for (int iy = 0; iy < kGrid; ++iy) {
        for (int ix = 0; ix < kGrid; ++ix) {
            // Pixel-centre-like samples, never on a pole row's edge, where the x column is exactly zero.
            const float ndcX = (((static_cast<float>(ix) + 0.5F) / static_cast<float>(kGrid)) * 2.0F) - 1.0F;
            const float ndcY = (((static_cast<float>(iy) + 0.5F) / static_cast<float>(kGrid)) * 2.0F) - 1.0F;
            const glm::mat2x3 jacobian = camera.primaryRayDifferential(basis, ndcX, ndcY)->dirPerNdc;
            const double colatitude = 0.5 * std::numbers::pi * (1.0 - static_cast<double>(ndcY));
            const double expected = 0.5 * std::numbers::pi * std::numbers::pi * std::sin(colatitude);
            const double area = glm::length(glm::cross(glm::dvec3(jacobian[0]), glm::dvec3(jacobian[1])));
            const double scale = glm::length(glm::dvec3(jacobian[0])) * glm::length(glm::dvec3(jacobian[1]));
            areaMismatches += std::abs(area - expected) > latLongBudget(std::numbers::pi_v<float>) * expected ? 1 : 0;
            skewed += std::abs(glm::dot(glm::dvec3(jacobian[0]), glm::dvec3(jacobian[1]))) > latLongBudget(1.0F) * scale ? 1 : 0;
        }
    }
    PT_EXPECT(ctx, areaMismatches == 0, std::to_string(areaMismatches) + " differentials departed from the solid-angle Jacobian");
    PT_EXPECT(ctx, skewed == 0, std::to_string(skewed) + " differentials had non-orthogonal meridian and parallel columns");
}

// Every square texel centre of the 5 Nside film is one library cell's centre or no ray: 12 Nside^2 rays, each a distinct nested cell.
PT_CHECK(healpix_pixel_centres_are_the_library_cells, Fast, Exact) {
    constexpr int kOrder = 3;
    ctx.plan(3);
    const Camera camera = makeCamera(35.0F, healpixLens(kOrder));
    const Camera::ViewBasis basis = camera.viewBasis(1.0F);
    const pathtracer::scene::HealpixGrid grid(kOrder);
    const int side = pathtracer::scene::healpixFilmSide(kOrder);
    std::vector<int> texelOf(static_cast<std::size_t>(pathtracer::scene::healpixCells(kOrder)), -1);
    int rays = 0;
    int misplaced = 0;
    for (int y = 0; y < side; ++y) {
        for (int x = 0; x < side; ++x) {
            const float ndcX = (((static_cast<float>(x) + 0.5F) / static_cast<float>(side)) * 2.0F) - 1.0F;
            const float ndcY = 1.0F - (((static_cast<float>(y) + 0.5F) / static_cast<float>(side)) * 2.0F);
            const std::optional<Ray> ray = camera.primaryRay(basis, ndcX, ndcY);
            if (!ray) {
                continue;
            }
            ++rays;
            const glm::vec3 local(glm::dot(ray->dir, basis.right), glm::dot(ray->dir, basis.up), glm::dot(ray->dir, basis.forward));
            const int cell = grid.nest(local);
            texelOf[static_cast<std::size_t>(cell)] = (y * side) + x;
            misplaced += angleBetween(local, grid.centre(cell)) > kClosedFormUlps * kEps || grid.texel(cell) != (y * side) + x ? 1 : 0;
        }
    }
    PT_EXPECT(ctx, rays == pathtracer::scene::healpixCells(kOrder), std::to_string(rays) + " texels cast a ray, not the 12 Nside^2 cells");
    PT_EXPECT(ctx, std::find(texelOf.begin(), texelOf.end(), -1) == texelOf.end(), "a cell has no texel, so two texels share one");
    PT_EXPECT(ctx, misplaced == 0, std::to_string(misplaced) + " texel centres are not their cell's pix2vec centre or texel()");
}

// Gorski's face map in double at a grid of film points: forward at the centre, north up-right, phi rising rightward, gaps without rays.
PT_CHECK(healpix_primary_rays_match_the_closed_form, Fast, Exact) {
    ctx.plan(3);
    const Camera camera{glm::vec3(0.0F), glm::vec3(-21.0F, 37.0F, 0.0F), kFullFrame, 35.0F, 0.01F, 100.0F, 2.8F, 0.008F, 400.0F,
                        healpixLens(4)};
    const Camera::ViewBasis basis = camera.viewBasis(1.0F);
    constexpr int kGrid = 97;
    int mismatches = 0;
    for (int iy = 0; iy < kGrid; ++iy) {
        for (int ix = 0; ix < kGrid; ++ix) {
            const double ndcX = ((ix + 0.5) / kGrid * 2.0) - 1.0;
            const double ndcY = ((iy + 0.5) / kGrid * 2.0) - 1.0;
            const std::optional<Ray> ray = camera.primaryRay(basis, static_cast<float>(ndcX), static_cast<float>(ndcY));
            const std::optional<HealpixFacePoint> point = healpixFacePoint(ndcX, ndcY);
            if (ray.has_value() != point.has_value()) {
                ++mismatches;
                continue;
            }
            if (point) {
                const glm::dvec3 local = healpixDirectionDouble(point->face, point->x, point->y);
                const glm::vec3 expected = glm::vec3((local.x * glm::dvec3(basis.right)) + (local.y * glm::dvec3(basis.up)) +
                                                     (local.z * glm::dvec3(basis.forward)));
                mismatches += angleBetween(ray->dir, expected) > latLongBudget(std::numbers::pi_v<float>) ? 1 : 0;
            }
        }
    }
    PT_EXPECT(ctx, mismatches == 0, std::to_string(mismatches) + " film points departed from Gorski's face map or its gaps");
    const float budget = latLongBudget(std::numbers::pi_v<float>);
    PT_EXPECT(ctx, angleBetween(camera.primaryRay(basis, 0.0F, 0.0F)->dir, basis.forward) <= budget, "the film centre is not forward");
    // Equatorial face 6 spans the centre: its diagonal (x + y) climbs the meridian, its anti-diagonal (x - y) the equator rightward.
    const glm::vec3 north = camera.primaryRay(basis, 0.1F, 0.1F)->dir;
    const glm::vec3 east = camera.primaryRay(basis, 0.1F, -0.1F)->dir;
    PT_EXPECT(ctx, glm::dot(north, basis.up) > 0.0F && std::abs(glm::dot(north, basis.right)) <= budget &&
                       glm::dot(east, basis.right) > 0.0F && std::abs(glm::dot(east, basis.up)) <= budget,
              "up-right on the film is not north, or down-right is not along the equator to the right");
}

// Equal area: |d(dir)/d(ndcX) x d(dir)/d(ndcY)| is (4 pi / 12) / (2 / 5)^2 everywhere on the faces, the caps and poles included.
PT_CHECK(healpix_differential_area_is_constant, Fast, Exact) {
    ctx.plan(2);
    const Camera camera{glm::vec3(0.0F), glm::vec3(-21.0F, 37.0F, 0.0F), kFullFrame, 35.0F, 0.01F, 100.0F, 2.8F, 0.008F, 400.0F,
                        healpixLens(4)};
    const Camera::ViewBasis basis = camera.viewBasis(1.0F);
    const double expected = (std::numbers::pi / 3.0) / (0.4 * 0.4);
    constexpr int kGrid = 97;
    int imaged = 0;
    int mismatches = 0;
    double worst = 0.0;
    for (int iy = 0; iy < kGrid; ++iy) {
        for (int ix = 0; ix < kGrid; ++ix) {
            const float ndcX = (((static_cast<float>(ix) + 0.5F) / static_cast<float>(kGrid)) * 2.0F) - 1.0F;
            const float ndcY = (((static_cast<float>(iy) + 0.5F) / static_cast<float>(kGrid)) * 2.0F) - 1.0F;
            const std::optional<Camera::RayDifferential> differential = camera.primaryRayDifferential(basis, ndcX, ndcY);
            if (!differential) {
                continue;
            }
            ++imaged;
            const double area = glm::length(glm::cross(glm::dvec3(differential->dirPerNdc[0]), glm::dvec3(differential->dirPerNdc[1])));
            worst = std::max(worst, std::abs(area - expected) / expected);
            mismatches += std::abs(area - expected) > latLongBudget(std::numbers::pi_v<float>) * expected ? 1 : 0;
        }
    }
    std::cout << "camera_validate: healpix area -- " << imaged << " imaged, worst relative error " << worst << "\n";
    PT_EXPECT(ctx, imaged > 0, "no film point was imaged");
    PT_EXPECT(ctx, mismatches == 0, std::to_string(mismatches) + " differentials departed from the constant equal-area Jacobian");
}

// The HUD's FOV readout: the angle at the top of the gate, saturating at thetaMax once the circle falls inside it.
PT_CHECK(fisheye_vertical_extent_saturates_at_the_image_circle, Fast, Exact) {
    ctx.plan(3);
    constexpr float kFovDegrees = 180.0F;
    const Lens lens = fisheye(kEquisolidTaylor, kFovDegrees);
    const float thetaMax = maxThetaRadians(lens);
    const float halfHeightMm = 0.5F * kFullFrame.heightMm;
    // Focal length putting the circle exactly on the gate's top edge, so half of it leaves the circle inside and twice it outside.
    const float edgeFocalMm = halfHeightMm / kannalaBrandtRadius(lens.radialCoefficients, thetaMax);

    const Camera inside = makeCamera(0.5F * edgeFocalMm, lens);
    PT_EXPECT(ctx, inside.verticalAngularExtentRadians() == 2.0F * thetaMax,
              "a circle inside the gate must saturate the extent at the full field of view");

    // Outside, the gate cuts the circle at half its radius, so the extent is that radius' angle, by independent bisection.
    const Camera outside = makeCamera(2.0F * edgeFocalMm, lens);
    const float cutRadius = 0.5F * kannalaBrandtRadius(lens.radialCoefficients, thetaMax);
    const float expected = 2.0F * bisectTheta(lens.radialCoefficients, cutRadius, thetaMax);
    PT_EXPECT(ctx, std::abs(outside.verticalAngularExtentRadians() - expected) <=
                       2.0F * thetaTolerance(lens.radialCoefficients, 0.5F * expected, thetaMax),
              "a circle beyond the gate must give the angle imaged at the top edge, below the full field of view");

    // Under Rectilinear the extent is the pinhole vfov to the bit, so the readout agrees with the paraxial model it replaces.
    const Camera rectilinear = makeCamera(0.5F * edgeFocalMm, Lens{});
    PT_EXPECT(ctx, rectilinear.verticalAngularExtentRadians() == rectilinear.verticalFovRadians(),
              "Rectilinear must report the pinhole vertical field of view bitwise");
}

// The Jacobian no per-ray check can see: uniform sensor area maps to theta with CDF (theta_d(theta)/theta_d(thetaMax))^2.
PT_CHECK(fisheye_theta_distribution_matches_the_area_jacobian, Slow, Statistical) {
    ctx.plan(2);
    constexpr float kFovDegrees = 180.0F;
    const Lens lens = fisheye(kEquisolidTaylor, kFovDegrees);
    const float thetaMax = 0.5F * glm::radians(kFovDegrees);
    const float halfHeightMm = 0.5F * kFullFrame.heightMm;
    // Focal length chosen so the whole image circle sits inside the gate's shorter axis: every disc sample is then an ndc sample.
    const float focalMm = halfHeightMm / kannalaBrandtRadius(lens.radialCoefficients, thetaMax);
    const Camera camera = makeCamera(focalMm, lens);
    const Camera::ViewBasis basis = camera.viewBasis(kAspect);

    constexpr int kBins = 32;
    constexpr int kSamples = 400000;
    std::mt19937 rng(static_cast<std::uint32_t>(ctx.subSeed("area-samples")));
    std::uniform_real_distribution<float> unit(0.0F, 1.0F);
    std::array<long long, kBins> observed{};
    int unimaged = 0;
    for (int i = 0; i < kSamples; ++i) {
        // Area-uniform on the disc: radius by the square root of a uniform, azimuth uniform, which is the sensor's own measure.
        const float radiusMm = basis.maxRadiusMm * std::sqrt(unit(rng));
        const float phi = 2.0F * std::numbers::pi_v<float> * unit(rng);
        const std::optional<Ray> ray = camera.primaryRay(basis, (radiusMm * std::cos(phi)) / basis.halfWidthMm,
                                                          (radiusMm * std::sin(phi)) / basis.halfHeightMm);
        if (!ray.has_value()) {
            ++unimaged;
            continue;
        }
        const float theta = angleBetween(ray->dir, basis.forward);
        const auto bin = static_cast<std::size_t>(std::min(
            static_cast<int>((theta / thetaMax) * static_cast<float>(kBins)), kBins - 1));
        ++observed[bin];
    }
    PT_EXPECT(ctx, unimaged == 0,
              std::to_string(unimaged) + " area samples inside the image circle were not imaged");

    // Expected mass per bin straight from the CDF, evaluated forward only: theta_d(b)^2 - theta_d(a)^2 over theta_d(thetaMax)^2.
    const double total = static_cast<double>(kSamples - unimaged);
    const double radiusMax = kannalaBrandtRadius(lens.radialCoefficients, thetaMax);
    double chiSquare = 0.0;
    for (int bin = 0; bin < kBins; ++bin) {
        const float lower = thetaMax * (static_cast<float>(bin) / static_cast<float>(kBins));
        const float upper = thetaMax * (static_cast<float>(bin + 1) / static_cast<float>(kBins));
        const double lowerRadius = kannalaBrandtRadius(lens.radialCoefficients, lower);
        const double upperRadius = kannalaBrandtRadius(lens.radialCoefficients, upper);
        const double expected =
            total * (((upperRadius * upperRadius) - (lowerRadius * lowerRadius)) / (radiusMax * radiusMax));
        const double residual = static_cast<double>(observed[static_cast<std::size_t>(bin)]) - expected;
        chiSquare += (residual * residual) / expected;
    }
    const double pValue = tools::stats::chiSquareUpperTail(chiSquare, kBins - 1);
    PT_EXPECT(ctx, pValue > ctx.alpha(),
              "chi-square " + std::to_string(chiSquare) + " on " + std::to_string(kBins - 1) +
                  " degrees of freedom gives p = " + std::to_string(pValue));
}

// project is primaryRay's inverse: re-casting at the projected ndc recovers the direction, for points at any depth and at infinity.
PT_CHECK(project_inverts_primary_rays, Fast, Exact) {
    const std::array<std::pair<const char*, Lens>, 4> lenses{{{"rectilinear", Lens{}},
                                                              {"equisolid fisheye", fisheye(kEquisolidTaylor, 180.0F)},
                                                              {"omnidirectional", kOmnidirectional},
                                                              {"healpix", healpixLens(4)}}};
    ctx.plan((4 * static_cast<int>(lenses.size())) + 1);
    for (const auto& [name, lens] : lenses) {
        // Posed off every axis, so the basis rows are all exercised; at the origin, p - w * position is exact for both w.
        const Camera camera{glm::vec3(0.0F), glm::vec3(-21.0F, 37.0F, 0.0F), kFullFrame, 10.0F, 0.01F, 100.0F, 2.8F, 0.008F, 400.0F, lens};
        const Camera::ViewBasis basis = camera.viewBasis(kAspect);
        int imaged = 0;
        int mismatches = 0;
        int unprojected = 0;
        constexpr int kGrid = 65;
        constexpr std::array<float, 3> kDepths{0.5F, 8.0F, 0.0F};  // 0 marks the point at infinity, w = 0
        for (int iy = 0; iy < kGrid; ++iy) {
            for (int ix = 0; ix < kGrid; ++ix) {
                const float ndcX = ((static_cast<float>(ix) / static_cast<float>(kGrid - 1)) * 2.0F) - 1.0F;
                const float ndcY = ((static_cast<float>(iy) / static_cast<float>(kGrid - 1)) * 2.0F) - 1.0F;
                const std::optional<Ray> ray = camera.primaryRay(basis, ndcX, ndcY);
                if (!ray.has_value()) {
                    continue;
                }
                ++imaged;
                const float theta = angleBetween(ray->dir, basis.forward);
                // One forward and one inverse projection: the lens's own inverse budget on top of the closed form's rounding.
                const float budget = (lens.projection != LensProjection::FisheyePolynomial
                                          ? 0.0F
                                          : thetaTolerance(lens.radialCoefficients, theta, basis.maxThetaRadians)) +
                                     (2.0F * kClosedFormUlps * kEps * std::max(theta, 1.0F));
                for (const float depth : kDepths) {
                    const glm::vec4 point = depth > 0.0F ? glm::vec4(ray->origin + (depth * ray->dir), 1.0F)
                                                         : glm::vec4(ray->dir, 0.0F);
                    const std::optional<glm::vec2> ndc = camera.project(basis, point);
                    const std::optional<Ray> recast = ndc ? camera.primaryRay(basis, ndc->x, ndc->y) : std::nullopt;
                    if (!recast.has_value()) {
                        ++unprojected;
                        continue;
                    }
                    mismatches += angleBetween(recast->dir, ray->dir) > budget ? 1 : 0;
                }
            }
        }
        PT_EXPECT(ctx, imaged > 0, std::string(name) + ": no ndc sample on the grid was imaged");
        PT_EXPECT(ctx, unprojected == 0, std::string(name) + ": " + std::to_string(unprojected) + " imaged points did not project back");
        PT_EXPECT(ctx, mismatches == 0,
                  std::string(name) + ": " + std::to_string(mismatches) + " round trips departed from the cast direction");
        // Straight behind: no pinhole image, past a 180-degree circle's thetaMax, on the lat-long's seam, at healpix face 4's centre.
        const std::optional<glm::vec2> behind = camera.project(basis, glm::vec4(-basis.forward, 0.0F));
        bool behindExpected = !behind;
        if (lens.projection == LensProjection::Omnidirectional) {
            behindExpected = behind && std::abs(std::abs(behind->x) - 1.0F) <= latLongBudget(1.0F) && std::abs(behind->y) <= latLongBudget(1.0F);
        } else if (lens.projection == LensProjection::Healpix) {
            behindExpected = behind && glm::length(*behind - glm::vec2(-0.8F, 0.8F)) <= latLongBudget(1.0F);
        }
        PT_EXPECT(ctx, behindExpected, std::string(name) + ": the direction straight behind the camera was imaged wrongly");
    }
    // The eye itself is the one point the lat-long cannot image: it has no direction.
    const Camera omnidirectional{glm::vec3(1.0F, 2.0F, 3.0F), glm::vec3(0.0F), kFullFrame, 10.0F, 0.01F, 100.0F, 2.8F, 0.008F, 400.0F,
                                 kOmnidirectional};
    PT_EXPECT(ctx, !omnidirectional.project(omnidirectional.viewBasis(kAspect), glm::vec4(1.0F, 2.0F, 3.0F, 1.0F)).has_value(),
              "the eye itself was given a lat-long image point");
}

// Domain edges: a fisheye images nothing past thetaMax; behind a 360-degree lens the on-axis azimuth, hence the point, is undefined.
PT_CHECK(project_refuses_points_outside_the_lens_domain, Fast, Exact) {
    ctx.plan(3);
    const Camera narrow = makeCamera(10.0F, fisheye(std::array<float, 4>{}, 120.0F));
    const Camera::ViewBasis narrowBasis = narrow.viewBasis(kAspect);
    const auto offAxis = [&narrowBasis](float theta) {
        return glm::vec4((std::cos(theta) * narrowBasis.forward) + (std::sin(theta) * narrowBasis.right), 0.0F);
    };
    const float thetaMax = narrowBasis.maxThetaRadians;
    PT_EXPECT(ctx, narrow.project(narrowBasis, offAxis(thetaMax * (1.0F - (kBracketUlps * kEps)))).has_value(),
              "a direction just inside thetaMax was refused");
    PT_EXPECT(ctx, !narrow.project(narrowBasis, offAxis(thetaMax * (1.0F + (kBracketUlps * kEps)))).has_value(),
              "a direction just past thetaMax was given an image point");
    const Camera full = makeCamera(10.0F, fisheye(std::array<float, 4>{}, 360.0F));
    const Camera::ViewBasis fullBasis = full.viewBasis(kAspect);
    PT_EXPECT(ctx, !full.project(fullBasis, glm::vec4(-fullBasis.forward, 0.0F)).has_value(),
              "the axis behind a 360-degree lens, imaged as the whole rim, was given one point");
}

namespace {

// theta_d''(theta) = 6 k1 theta + 20 k2 theta^3 + 42 k3 theta^5 + 72 k4 theta^7, in double: the reference's curvature term.
double radiusCurvature(const std::array<float, 4>& k, double theta) {
    const double u = theta * theta;
    return theta * ((6.0 * k[0]) + (u * ((20.0 * k[1]) + (u * ((42.0 * k[2]) + (u * 72.0 * k[3]))))));
}

double radiusDouble(const std::array<float, 4>& k, double theta) {
    const double u = theta * theta;
    return theta * (1.0 + (u * (k[0] + (u * (k[1] + (u * (k[2] + (u * k[3]))))))));
}

// True where a central-difference stencil's points lie on different faces or on both sides of a cap boundary.
bool straddlesHealpixRegion(double ndcX, double ndcY, double step) {
    const HealpixFacePoint centre = *healpixFacePoint(ndcX, ndcY);
    for (const glm::dvec2 offset : {glm::dvec2(step, 0.0), glm::dvec2(-step, 0.0), glm::dvec2(0.0, step), glm::dvec2(0.0, -step)}) {
        const std::optional<HealpixFacePoint> point = healpixFacePoint(ndcX + offset.x, ndcY + offset.y);
        if (!point || point->face != centre.face || point->cap != centre.cap) {
            return true;
        }
    }
    return false;
}

// primaryRay's direction re-derived in double: the pinhole and lat-long closed forms, or bisection on theta_d to the last bit.
glm::dvec3 directionDouble(const Camera::ViewBasis& basis, double ndcX, double ndcY) {
    const glm::dvec3 forward(basis.forward);
    const glm::dvec3 right(basis.right);
    const glm::dvec3 up(basis.up);
    if (basis.lens.projection == LensProjection::Rectilinear) {
        return glm::normalize(forward + (ndcX * basis.halfWidth * right) + (ndcY * basis.halfHeight * up));
    }
    if (basis.lens.projection == LensProjection::Healpix) {
        const std::optional<HealpixFacePoint> point = healpixFacePoint(ndcX, ndcY);
        const glm::dvec3 local = healpixDirectionDouble(point->face, point->x, point->y);
        return (local.x * right) + (local.y * up) + (local.z * forward);
    }
    if (basis.lens.projection == LensProjection::Omnidirectional) {
        const double longitude = std::numbers::pi * ndcX;
        const double latitude = 0.5 * std::numbers::pi * ndcY;
        return (std::cos(latitude) * ((std::sin(longitude) * right) + (std::cos(longitude) * forward))) + (std::sin(latitude) * up);
    }
    const double xMm = ndcX * basis.halfWidthMm;
    const double yMm = ndcY * basis.halfHeightMm;
    const double radius = std::hypot(xMm, yMm) / basis.focalLengthMm;
    double lo = 0.0;
    double hi = basis.maxThetaRadians;
    for (int i = 0; i < 128; ++i) {
        const double mid = 0.5 * (lo + hi);
        (radiusDouble(basis.lens.radialCoefficients, mid) < radius ? lo : hi) = mid;
    }
    const double theta = 0.5 * (lo + hi);
    return (std::cos(theta) * forward) + (std::sin(theta) * ((xMm * right) + (yMm * up)) / std::hypot(xMm, yMm));
}

}  // namespace

// The closed form against central differences of the double direction: h = 1e-6 leaves O(h^2) and O(1e-16 / h) far below float.
PT_CHECK(primary_ray_differential_matches_central_differences, Fast, Exact) {
    const std::array<std::pair<const char*, Lens>, 5> lenses{{{"rectilinear", Lens{}},
                                                              {"equidistant 220", fisheye(std::array<float, 4>{}, 220.0F)},
                                                              {"equisolid fisheye", fisheye(kEquisolidTaylor, 180.0F)},
                                                              {"omnidirectional", kOmnidirectional},
                                                              {"healpix", healpixLens(4)}}};
    ctx.plan(2 * static_cast<int>(lenses.size()));
    constexpr double kStep = 1e-6;
    constexpr int kGrid = 33;
    for (const auto& [name, lens] : lenses) {
        const Camera camera{glm::vec3(0.0F), glm::vec3(-21.0F, 37.0F, 0.0F), kFullFrame, 10.0F, 0.01F, 100.0F, 2.8F, 0.008F, 400.0F, lens};
        const Camera::ViewBasis basis = camera.viewBasis(kAspect);
        // The lat-long's trig arguments reach pi, so its closed form rounds relative to pi rather than to 1.
        const bool spherical = lens.projection == LensProjection::Omnidirectional || lens.projection == LensProjection::Healpix;
        const float closedForm = latLongBudget(spherical ? std::numbers::pi_v<float> : 1.0F);
        int imaged = 0;
        int mismatches = 0;
        double worst = 0.0;
        for (int iy = 0; iy < kGrid; ++iy) {
            for (int ix = 0; ix < kGrid; ++ix) {
                // Off-grid by a half step, so the exact optical axis, where the azimuth is undefined, is approached but not hit.
                const float ndcX = (((static_cast<float>(ix) + 0.5F) / static_cast<float>(kGrid)) * 2.0F) - 1.0F;
                const float ndcY = (((static_cast<float>(iy) + 0.5F) / static_cast<float>(kGrid)) * 2.0F) - 1.0F;
                const std::optional<Camera::RayDifferential> differential = camera.primaryRayDifferential(basis, ndcX, ndcY);
                const std::optional<Ray> ray = camera.primaryRay(basis, ndcX, ndcY);
                if (differential.has_value() != ray.has_value()) {
                    ++mismatches;
                    continue;
                }
                // A stencil straddling the rim samples past the image circle, where the direction has no derivative.
                const auto step = static_cast<float>(kStep);
                if (!ray || !camera.primaryRay(basis, ndcX + step, ndcY + step) || !camera.primaryRay(basis, ndcX - step, ndcY - step)) {
                    continue;
                }
                // HEALPix is C0 across a face's cap boundary, x + y = 1, where the one-sided derivatives differ.
                if (lens.projection == LensProjection::Healpix && straddlesHealpixRegion(ndcX, ndcY, kStep)) {
                    continue;
                }
                ++imaged;
                mismatches += differential->ray.dir == ray->dir ? 0 : 1;
                const glm::dvec3 dx =
                    (directionDouble(basis, ndcX + kStep, ndcY) - directionDouble(basis, ndcX - kStep, ndcY)) / (2.0 * kStep);
                const glm::dvec3 dy =
                    (directionDouble(basis, ndcX, ndcY + kStep) - directionDouble(basis, ndcX, ndcY - kStep)) / (2.0 * kStep);
                const double scale = std::sqrt(glm::dot(dx, dx) + glm::dot(dy, dy));
                const glm::dvec3 errorX = glm::dvec3(differential->dirPerNdc[0]) - dx;
                const glm::dvec3 errorY = glm::dvec3(differential->dirPerNdc[1]) - dy;
                const double error = std::sqrt(glm::dot(errorX, errorX) + glm::dot(errorY, errorY));
                // Float rounding of the closed form, plus the inverse's theta error times the rate the rates change with theta.
                const float theta = angleBetween(ray->dir, basis.forward);
                const double thetaRate = lens.projection != LensProjection::FisheyePolynomial
                                             ? 0.0
                                             : 1.0 + (1.0 / theta) +
                                                   (std::abs(radiusCurvature(lens.radialCoefficients, theta)) /
                                                    kannalaBrandtRadiusSlope(lens.radialCoefficients, theta));
                const double thetaError = lens.projection != LensProjection::FisheyePolynomial
                                              ? 0.0
                                              : thetaTolerance(lens.radialCoefficients, theta, basis.maxThetaRadians);
                const double budget = scale * (closedForm + (thetaError * thetaRate));
                worst = std::max(worst, error / budget);
                mismatches += error > budget ? 1 : 0;
            }
        }
        std::cout << "camera_validate: differential " << name << " -- " << imaged << " imaged, worst " << worst << " of budget\n";
        PT_EXPECT(ctx, imaged > 0, std::string(name) + ": no ndc sample on the grid was imaged");
        PT_EXPECT(ctx, mismatches == 0, std::string(name) + ": " + std::to_string(mismatches) + " differentials departed from the stencil");
    }
}

// Every rule in Camera::validate, one field varied per row from a camera that validates, plus the boundary values each rule admits.
PT_CHECK(camera_validate_rejects_each_invalid_parameter, Fast, Exact) {
    constexpr float kInf = std::numeric_limits<float>::infinity();
    constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
    // theta_d' = 1 - theta^2 vanishes at 1 rad, inside a 180-degree circle's pi/2: rejected under rectilinear too, as the HUD can switch.
    const std::array<float, 4> nonMonotone{-1.0F / 3.0F, 0.0F, 0.0F, 0.0F};
    struct Row {
        const char* name;
        CameraArgs args;
        bool accepted;
    };
    const auto with = [](auto edit) {
        CameraArgs args;
        edit(args);
        return args;
    };
    const std::vector<Row> rows = {
        {"the base camera", CameraArgs{}, true},
        {"position x NaN", with([&](CameraArgs& a) { a.position.x = kNaN; }), false},
        {"position z inf", with([&](CameraArgs& a) { a.position.z = kInf; }), false},
        {"rotation x NaN", with([&](CameraArgs& a) { a.rotationDegrees.x = kNaN; }), false},
        {"rotation y inf", with([&](CameraArgs& a) { a.rotationDegrees.y = kInf; }), false},
        {"rotation z NaN", with([&](CameraArgs& a) { a.rotationDegrees.z = kNaN; }), false},
        {"rotation y 720, periodic", with([](CameraArgs& a) { a.rotationDegrees.y = 720.0F; }), true},
        // The retired yaw/pitch basis was singular here; a rotation's columns are not, so every one of these is a pose.
        {"rotation x 90, straight up", with([](CameraArgs& a) { a.rotationDegrees.x = 90.0F; }), true},
        {"rotation x -90, straight down", with([](CameraArgs& a) { a.rotationDegrees.x = -90.0F; }), true},
        {"rotation x 100, over the top", with([](CameraArgs& a) { a.rotationDegrees.x = 100.0F; }), true},
        {"rotation z 180, upside down", with([](CameraArgs& a) { a.rotationDegrees.z = 180.0F; }), true},
        {"film back width 0", with([](CameraArgs& a) { a.filmBack.widthMm = 0.0F; }), false},
        {"film back height -24", with([](CameraArgs& a) { a.filmBack.heightMm = -24.0F; }), false},
        {"film back height inf", with([&](CameraArgs& a) { a.filmBack.heightMm = kInf; }), false},
        {"film back width NaN", with([&](CameraArgs& a) { a.filmBack.widthMm = kNaN; }), false},
        {"focal 0", with([](CameraArgs& a) { a.focalLengthMm = 0.0F; }), false},
        {"focal -35", with([](CameraArgs& a) { a.focalLengthMm = -35.0F; }), false},
        {"focal inf", with([&](CameraArgs& a) { a.focalLengthMm = kInf; }), false},
        {"focal NaN", with([&](CameraArgs& a) { a.focalLengthMm = kNaN; }), false},
        {"focal 1e-7, a finite half-height", with([](CameraArgs& a) { a.focalLengthMm = 1e-7F; }), true},
        {"focal 1e-38, h/2f overflows", with([](CameraArgs& a) { a.focalLengthMm = 1e-38F; }), false},
        {"gate 1e-7 mm at focal 3e38, h/2f underflows",
         with([](CameraArgs& a) { a.filmBack = {1e-7F, 1e-7F}; a.focalLengthMm = 3e38F; }), false},
        {"near 0", with([](CameraArgs& a) { a.nearClip = 0.0F; }), false},
        {"near -1", with([](CameraArgs& a) { a.nearClip = -1.0F; }), false},
        {"near inf", with([&](CameraArgs& a) { a.nearClip = kInf; a.farClip = kInf; }), false},
        {"near NaN", with([&](CameraArgs& a) { a.nearClip = kNaN; }), false},
        {"far equal to near", with([](CameraArgs& a) { a.farClip = a.nearClip; }), false},
        {"far below near", with([](CameraArgs& a) { a.farClip = 0.5F * a.nearClip; }), false},
        {"far NaN", with([&](CameraArgs& a) { a.farClip = kNaN; }), false},
        {"far +inf, the unbounded ray", with([&](CameraArgs& a) { a.farClip = kInf; }), true},
        {"aperture 0", with([](CameraArgs& a) { a.aperture = 0.0F; }), false},
        {"aperture inf", with([&](CameraArgs& a) { a.aperture = kInf; }), false},
        {"aperture 1e30, EV100 overflows", with([](CameraArgs& a) { a.aperture = 1e30F; }), false},
        {"aperture 1e-30, EV100 underflows", with([](CameraArgs& a) { a.aperture = 1e-30F; }), false},
        {"aperture 1e-21, EV100 finite but the display gain overflows", with([](CameraArgs& a) { a.aperture = 1e-21F; }), false},
        {"shutter 0", with([](CameraArgs& a) { a.shutterSeconds = 0.0F; }), false},
        {"shutter -0.008", with([](CameraArgs& a) { a.shutterSeconds = -0.008F; }), false},
        {"shutter NaN", with([&](CameraArgs& a) { a.shutterSeconds = kNaN; }), false},
        {"ISO 0", with([](CameraArgs& a) { a.iso = 0.0F; }), false},
        {"ISO inf", with([&](CameraArgs& a) { a.iso = kInf; }), false},
        {"ISO NaN", with([&](CameraArgs& a) { a.iso = kNaN; }), false},
        {"field of view 0", with([](CameraArgs& a) { a.lens.maxFieldOfViewDegrees = 0.0F; }), false},
        {"field of view 360", with([](CameraArgs& a) { a.lens.maxFieldOfViewDegrees = 360.0F; }), true},
        {"field of view 360.5", with([](CameraArgs& a) { a.lens.maxFieldOfViewDegrees = 360.5F; }), false},
        {"field of view NaN", with([&](CameraArgs& a) { a.lens.maxFieldOfViewDegrees = kNaN; }), false},
        {"fisheye, equidistant", with([](CameraArgs& a) { a.lens = fisheye({}, 180.0F); }), true},
        {"omnidirectional", with([](CameraArgs& a) { a.lens.projection = LensProjection::Omnidirectional; }), true},
        {"healpix order 0", with([](CameraArgs& a) { a.lens = healpixLens(0); }), true},
        {"healpix order 10", with([](CameraArgs& a) { a.lens = healpixLens(10); }), true},
        {"healpix order 11, past float32's exact indices", with([](CameraArgs& a) { a.lens = healpixLens(11); }), false},
        {"healpix order -1", with([](CameraArgs& a) { a.lens = healpixLens(-1); }), false},
        {"healpix order 11 under rectilinear, read by the healpix AOV", with([](CameraArgs& a) { a.lens.healpixOrder = 11; }), false},
        {"healpix on the hexagonal lattice", with([](CameraArgs& a) {
             a.lens = healpixLens(4);
             a.pixelLattice = pathtracer::gfx::PixelLattice::Hexagonal;
         }), false},
        {"non-monotone polynomial under rectilinear", with([&](CameraArgs& a) { a.lens.radialCoefficients = nonMonotone; }), false},
        {"non-monotone polynomial under fisheye", with([&](CameraArgs& a) { a.lens = fisheye(nonMonotone, 180.0F); }), false},
        {"acceptance 0, a camera", with([](CameraArgs& a) { a.acceptanceAngleDegrees = 0.0F; }), true},
        {"acceptance 2, an apposition facet", with([](CameraArgs& a) { a.acceptanceAngleDegrees = 2.0F; }), true},
        {"acceptance 360, half density at the antipode", with([](CameraArgs& a) { a.acceptanceAngleDegrees = 360.0F; }), true},
        {"acceptance -1", with([](CameraArgs& a) { a.acceptanceAngleDegrees = -1.0F; }), false},
        {"acceptance 360.5", with([](CameraArgs& a) { a.acceptanceAngleDegrees = 360.5F; }), false},
        {"acceptance NaN", with([&](CameraArgs& a) { a.acceptanceAngleDegrees = kNaN; }), false},
        {"acceptance 1e-30, kappa overflows", with([](CameraArgs& a) { a.acceptanceAngleDegrees = 1e-30F; }), false},
    };
    ctx.plan(static_cast<int>(rows.size()));
    for (const Row& row : rows) {
        std::string error;
        const bool accepted = row.args.build().validate(error);
        // A rejection must name its reason; an acceptance must leave the caller's error untouched.
        PT_EXPECT(ctx, accepted == row.accepted && error.empty() == accepted,
                  std::string(row.name) + (accepted ? " was accepted" : " was rejected: " + error));
    }
}

// PhysLight v1.3's calculation sheets (secs 3.1, 3.4): a grey card lit at E_v = C N^2 / (t S) renders at its albedo; ISO 2720's K = 12.5.
PT_CHECK(gain_follows_physlight_and_meter_follows_iso_2720, Fast, Exact) {
    constexpr double kC = 312.5;
    constexpr double kAlbedo = 0.18;
    // Float arguments round each operand by u: a bound of a few ulps over the exact quotient.
    constexpr double kTolerance = 4.0 * std::numeric_limits<float>::epsilon();
    const auto near = [&](double got, double want) { return std::abs(got - want) <= kTolerance * want; };
    // The card's luminance under the exposure equation's illuminance, E_v rho / pi.
    const auto cardLuminance = [&](double aperture, double shutter, double iso) {
        return kC * aperture * aperture / (shutter * iso) * kAlbedo / std::numbers::pi;
    };
    ctx.plan(6);
    // Sec 3.4: S 100, N 5.6, t 1/60 s meters 5880 lx, so the card reads rho.
    PT_EXPECT(ctx, near(Camera::exposureGain(5.6F, 1.0F / 60.0F, 100.0F) * cardLuminance(5.6, 1.0 / 60.0, 100.0), kAlbedo),
              "a grey card lit at 5880 lx under f/5.6, 1/60 s, ISO 100 does not render at its albedo");
    // Sec 3.1: S 100, N 8, t 1/60 s meters 12000 lx, so 687.549 cd/m^2 reads 0.18.
    PT_EXPECT(ctx, near(Camera::exposureGain(8.0F, 1.0F / 60.0F, 100.0F) * cardLuminance(8.0, 1.0 / 60.0, 100.0), kAlbedo),
              "a grey card lit at 12000 lx under f/8, 1/60 s, ISO 100 does not render at its albedo");
    const float shutter = 0.008F;
    PT_EXPECT(ctx, Camera::exposureGain(2.8F, 2.0F * shutter, 400.0F) == 2.0F * Camera::exposureGain(2.8F, shutter, 400.0F) &&
                       Camera::exposureGain(2.8F, shutter, 800.0F) == 2.0F * Camera::exposureGain(2.8F, shutter, 400.0F),
              "doubling the shutter or the ISO must double the gain exactly: one stop is one stop");
    PT_EXPECT(ctx, Camera::meterEv100(0.125F) == 0.0F && Camera::meterEv100(1.0F) == 3.0F,
              "a spot meter at K = 12.5 reads EV100 0 at 0.125 cd/m^2 and 3 at 1 cd/m^2");
    // Sunny 16: f/16 at 1/128 s, ISO 100 is EV100 15, which a K = 12.5 meter sets for 2^15 * 12.5 / 100 = 4096 cd/m^2.
    PT_EXPECT(ctx, Camera::ev100(16.0F, 1.0F / 128.0F, 100.0F) == 15.0F && Camera::meterEv100(4096.0F) == 15.0F,
              "sunny 16 is not EV100 15, or 4096 cd/m^2 does not meter to it");
    // Metered at the camera's own EV100, a surface lands at pi K / C = 0.12566, the albedo whose incident and reflected readings agree.
    PT_EXPECT(ctx, near(Camera::exposureGain(16.0F, 1.0F / 128.0F, 100.0F) * 4096.0, std::numbers::pi * 12.5 / kC),
              "a surface metered at the camera's EV100 does not render at pi K / C = 0.12566");
}

// The over-range readout bins clip luminances 1/gain: every corner of the HUD's exposure sliders must fall strictly inside its window.
PT_CHECK(over_range_window_covers_every_hud_exposure, Fast, Exact) {
    using pathtracer::debug::kApertureSlider;
    using pathtracer::debug::kIsoSlider;
    using pathtracer::debug::kShutterSecondsSlider;
    ctx.plan(2);
    // Brightest: wide open, slowest, most sensitive; darkest: the opposite corner. The gain is monotone in each, so these bound it.
    const float lowestClip = 1.0F / Camera::exposureGain(kApertureSlider.min, kShutterSecondsSlider.max, kIsoSlider.max);
    const float highestClip = 1.0F / Camera::exposureGain(kApertureSlider.max, kShutterSecondsSlider.min, kIsoSlider.min);
    PT_EXPECT(ctx, pathtracer::scene::overRangeBin(lowestClip) > 0,
              "f/1, 1 s, ISO 6400 clips at " + std::to_string(lowestClip) + " cd/m^2, below the readout's first bin");
    PT_EXPECT(ctx, pathtracer::scene::overRangeBin(highestClip) < pathtracer::scene::kOverRangeBinCount - 1,
              "f/22, 1/4000 s, ISO 50 clips at " + std::to_string(highestClip) + " cd/m^2, above the readout's last bin");
}

// The basis is the rotation's columns, right +X, up +Y, forward -Z: orthonormal and right-handed for every finite triple.
PT_CHECK(rotation_basis_is_orthonormal_for_every_pose, Fast, Exact) {
    constexpr int kPoses = 256;
    // Six roundings of products of unit-magnitude terms, rotationXyz's two 3x3 products; eps, not u, also covers sin/cos's ulp.
    constexpr float kTolerance = 8.0F * std::numeric_limits<float>::epsilon();
    std::mt19937 rng(static_cast<std::mt19937::result_type>(ctx.seed()));
    std::uniform_real_distribution<float> angle(-360.0F, 360.0F);
    std::vector<glm::vec3> poses = {{90.0F, 0.0F, 0.0F}, {-90.0F, 30.0F, 0.0F}, {0.0F, 90.0F, 45.0F}, {0.0F, -90.0F, -120.0F}};
    while (poses.size() < kPoses) {
        poses.emplace_back(angle(rng), angle(rng), angle(rng));
    }
    ctx.plan(1);
    float worst = 0.0F;
    glm::vec3 worstPose(0.0F);
    for (const glm::vec3& pose : poses) {
        const Camera::ViewBasis basis = CameraArgs{.rotationDegrees = pose}.build().viewBasis(kAspect);
        const float error = std::max({std::fabs(glm::dot(basis.right, basis.up)), std::fabs(glm::dot(basis.up, basis.forward)),
                                      std::fabs(glm::dot(basis.forward, basis.right)), std::fabs(glm::length(basis.right) - 1.0F),
                                      std::fabs(glm::length(basis.up) - 1.0F), std::fabs(glm::length(basis.forward) - 1.0F),
                                      glm::length(glm::cross(basis.right, basis.up) + basis.forward)});
        if (error > worst) {
            worst = error;
            worstPose = pose;
        }
    }
    PT_EXPECT(ctx, worst <= kTolerance,
              "worst orthonormality error " + std::to_string(worst) + " at (" + std::to_string(worstPose.x) + ", " +
                  std::to_string(worstPose.y) + ", " + std::to_string(worstPose.z) + ")");
}

// z = 0 is the retired yaw/pitch camera exactly: x is pitch, y is yaw, so profiles and callers port as [pitch, yaw, 0].
PT_CHECK(rotation_without_roll_is_the_retired_yaw_pitch_basis, Fast, Exact) {
    constexpr std::array<glm::vec2, 5> kYawPitch{{{0.0F, 0.0F}, {37.0F, -21.0F}, {-150.0F, 60.0F}, {180.0F, 0.0F}, {90.0F, -89.0F}}};
    constexpr float kTolerance = 8.0F * std::numeric_limits<float>::epsilon();
    ctx.plan(static_cast<int>(kYawPitch.size()));
    for (const glm::vec2& yawPitch : kYawPitch) {
        const float yaw = glm::radians(yawPitch.x);
        const float pitch = glm::radians(yawPitch.y);
        // The retired camera's own closed forms: forward from yaw and pitch, right horizontal, up their cross product.
        const glm::vec3 forward(-std::sin(yaw) * std::cos(pitch), std::sin(pitch), -std::cos(yaw) * std::cos(pitch));
        const glm::vec3 right(std::cos(yaw), 0.0F, -std::sin(yaw));
        const glm::vec3 up = glm::cross(right, forward);
        const Camera::ViewBasis basis = CameraArgs{.rotationDegrees = {yawPitch.y, yawPitch.x, 0.0F}}.build().viewBasis(kAspect);
        const float error = std::max({glm::length(basis.forward - forward), glm::length(basis.right - right), glm::length(basis.up - up)});
        PT_EXPECT(ctx, error <= kTolerance,
                  "yaw " + std::to_string(yawPitch.x) + " pitch " + std::to_string(yawPitch.y) + ": basis error " + std::to_string(error));
    }
}

// Through the retired pole the frame turns smoothly: right is X's image, which pitch never moves, and roll turns right and up only.
PT_CHECK(rotation_passes_the_pole_and_rolls, Fast, Exact) {
    constexpr float kTolerance = 8.0F * std::numeric_limits<float>::epsilon();
    ctx.plan(2);
    const glm::vec3 yawRight(std::cos(glm::radians(37.0F)), 0.0F, -std::sin(glm::radians(37.0F)));
    float worstRight = 0.0F;
    for (float pitch = 85.0F; pitch <= 95.0F; pitch += 0.25F) {
        const Camera::ViewBasis basis = CameraArgs{.rotationDegrees = {pitch, 37.0F, 0.0F}}.build().viewBasis(kAspect);
        worstRight = std::max(worstRight, glm::length(basis.right - yawRight));
    }
    PT_EXPECT(ctx, worstRight <= kTolerance, "right moved while pitching through 90 degrees: " + std::to_string(worstRight));
    // Rz(90) takes X to +Y and Y to -X, and leaves -Z where it was.
    const Camera::ViewBasis rolled = CameraArgs{.rotationDegrees = {0.0F, 0.0F, 90.0F}}.build().viewBasis(kAspect);
    const float rollError = std::max({glm::length(rolled.right - glm::vec3(0.0F, 1.0F, 0.0F)),
                                      glm::length(rolled.up - glm::vec3(-1.0F, 0.0F, 0.0F)),
                                      glm::length(rolled.forward - glm::vec3(0.0F, 0.0F, -1.0F))});
    PT_EXPECT(ctx, rollError <= kTolerance, "a 90-degree roll did not turn right to +Y and up to -X: " + std::to_string(rollError));
}

// eulerXyzDegrees inverts rotationXyz to the matrix, the y = +/-90 lock included, so the orbit controller can hand any pose to Camera.
PT_CHECK(euler_extraction_recomposes_the_rotation, Fast, Exact) {
    constexpr int kPoses = 256;
    // Two compositions and one extraction, each a few ulps of unit-magnitude entries; atan2 is correctly rounded to within 1 ulp.
    constexpr float kTolerance = 32.0F * std::numeric_limits<float>::epsilon();
    std::mt19937 rng(static_cast<std::mt19937::result_type>(ctx.seed()));
    std::uniform_real_distribution<float> angle(-360.0F, 360.0F);
    std::vector<glm::vec3> poses = {{0.0F, 90.0F, 0.0F}, {30.0F, 90.0F, -60.0F}, {10.0F, -90.0F, 20.0F}, {0.0F, 180.0F, 0.0F}};
    while (poses.size() < kPoses) {
        poses.emplace_back(angle(rng), angle(rng), angle(rng));
    }
    ctx.plan(2);
    float worst = 0.0F;
    bool inRange = true;
    for (const glm::vec3& pose : poses) {
        const glm::mat3 rotation = pathtracer::scene::rotationXyz(pose);
        const glm::vec3 extracted = pathtracer::scene::eulerXyzDegrees(rotation);
        const glm::mat3 recomposed = pathtracer::scene::rotationXyz(extracted);
        for (int column = 0; column < 3; ++column) {
            worst = std::max(worst, glm::length(recomposed[column] - rotation[column]));
        }
        inRange = inRange && std::fabs(extracted.y) <= 90.0F && std::fabs(extracted.x) <= 180.0F && std::fabs(extracted.z) <= 180.0F;
    }
    PT_EXPECT(ctx, worst <= kTolerance, "worst recomposition error " + std::to_string(worst));
    PT_EXPECT(ctx, inRange, "an extracted angle fell outside y in [-90, 90], x and z in [-180, 180]");
}

// The viewer's orbit rig at cornell's eye: 6 m from the origin, looking down -Z at it, a quarter degree per pixel.
pathtracer::scene::DebugCameraController makeOrbitRig(const glm::vec3& rotationDegrees) {
    return {glm::vec3(0.0F, 0.0F, 6.0F), rotationDegrees, kFullFrame, 35.0F, 0.01F, 100.0F, 2.8F, 0.008F, 400.0F, Lens{},
            pathtracer::gfx::PixelLattice::Square, 0.0F, 1.0F, 0.25F};
}

// Orbit turns the rig rigidly about its pivot: the pivot stays on the view axis, the pole is passed, roll is kept, and it inverts.
PT_CHECK(orbit_turns_the_rig_rigidly_about_the_pivot, Fast, Exact) {
    constexpr float kDegreesPerPixel = 0.25F;
    // Each turn rounds a unit quaternion product a few ulps; 64 turns of 6 m give the distance bound, scaled by the arm.
    constexpr float kTolerance = 64.0F * 8.0F * std::numeric_limits<float>::epsilon();
    const glm::vec3 pivot(0.0F);
    ctx.plan(6);

    // Four 30-degree drags carry the eye over the pole to Rx(-120) of where it started, where the old rig clamped at 89 degrees.
    pathtracer::scene::DebugCameraController pitched = makeOrbitRig(glm::vec3(0.0F));
    pitched.beginOrbit(pivot);
    for (int i = 0; i < 4; ++i) {
        pitched.applyOrbitDelta(0.0F, 30.0F / kDegreesPerPixel);
    }
    const Camera overTheTop = pitched.snapshot();
    const glm::vec3 expected = pathtracer::scene::rotationXyz(glm::vec3(-120.0F, 0.0F, 0.0F)) * glm::vec3(0.0F, 0.0F, 6.0F);
    PT_EXPECT(ctx, glm::length(overTheTop.position() - expected) <= 6.0F * kTolerance,
              "four 30-degree drags did not carry the eye 120 degrees over the pole");
    PT_EXPECT(ctx, glm::length(glm::cross(overTheTop.forward(), glm::normalize(pivot - overTheTop.position()))) <= kTolerance,
              "the pivot left the view axis while pitching over the pole");

    // A yaw drag of a rolled rig is world Ry on the left of its rotation, so the roll is carried round, not levelled.
    pathtracer::scene::DebugCameraController rolledRig = makeOrbitRig(glm::vec3(0.0F, 0.0F, 30.0F));
    rolledRig.beginOrbit(pivot);
    rolledRig.applyOrbitDelta(-40.0F / kDegreesPerPixel, 0.0F);
    const glm::mat3 expectedRolled =
        pathtracer::scene::rotationXyz(glm::vec3(0.0F, 40.0F, 0.0F)) * pathtracer::scene::rotationXyz(glm::vec3(0.0F, 0.0F, 30.0F));
    const glm::mat3 rolled = pathtracer::scene::rotationXyz(rolledRig.snapshot().rotationDegrees());
    float rollError = 0.0F;
    for (int column = 0; column < 3; ++column) {
        rollError = std::max(rollError, glm::length(rolled[column] - expectedRolled[column]));
    }
    PT_EXPECT(ctx, rollError <= kTolerance, "a yaw orbit did not carry the 30-degree roll round: error " + std::to_string(rollError));

    // Yaw on the left and pitch on the right undo in reverse order, so opposite drags return the rig to where it began.
    pathtracer::scene::DebugCameraController rig = makeOrbitRig(glm::vec3(-10.0F, 25.0F, 5.0F));
    const Camera start = rig.snapshot();
    const glm::vec3 lookedAt = start.position() + (6.0F * start.forward());
    rig.beginOrbit(lookedAt);
    std::mt19937 rng(static_cast<std::mt19937::result_type>(ctx.seed()));
    std::uniform_real_distribution<float> drag(-200.0F, 200.0F);
    std::vector<glm::vec2> drags(32);
    for (glm::vec2& d : drags) {
        d = {drag(rng), drag(rng)};
        rig.applyOrbitDelta(d.x, d.y);
    }
    const float pivotDistance = glm::length(lookedAt - rig.snapshot().position());
    for (auto d = drags.rbegin(); d != drags.rend(); ++d) {
        rig.applyOrbitDelta(-d->x, -d->y);
    }
    const Camera back = rig.snapshot();
    PT_EXPECT(ctx, std::fabs(pivotDistance - 6.0F) <= 6.0F * kTolerance,
              "orbiting changed the distance to the pivot: " + std::to_string(pivotDistance));
    PT_EXPECT(ctx,
              glm::length(back.position() - start.position()) <= 6.0F * kTolerance &&
                  glm::length(back.forward() - start.forward()) <= kTolerance,
              "opposite drags in reverse did not return the rig to its start");

    // Many turns keep the frame a rotation, since the quaternion is renormalised per turn; reset restores the authored pose.
    for (int i = 0; i < 1000; ++i) {
        rig.applyOrbitDelta(drag(rng), drag(rng));
    }
    rig.endOrbit();
    const Camera::ViewBasis basis = rig.snapshot().viewBasis(kAspect);
    const float drift = std::max({std::fabs(glm::length(basis.right) - 1.0F), std::fabs(glm::dot(basis.right, basis.up)),
                                  glm::length(glm::cross(basis.right, basis.up) + basis.forward)});
    rig.resetToDefault();
    PT_EXPECT(ctx, drift <= kTolerance && rig.snapshot().position() == start.position() && rig.snapshot().forward() == start.forward(),
              "1000 turns drifted the frame by " + std::to_string(drift) + ", or reset did not restore the authored pose");
}

// The pinhole half-height is h/2f itself: tan(atan(h/2f)) saturates at small f, where atan rounds to a float at pi/2.
PT_CHECK(pinhole_half_height_is_exact_at_extreme_focal_lengths, Fast, Exact) {
    constexpr std::array<float, 4> kFocals{1e-7F, 1e-3F, 35.0F, 1e6F};
    ctx.plan(static_cast<int>(kFocals.size()));
    for (const float focal : kFocals) {
        const Camera camera = makeCamera(focal, Lens{});
        const Camera::ViewBasis basis = camera.viewBasis(kAspect);
        const std::optional<Ray> top = camera.primaryRay(basis, 0.0F, 1.0F);
        std::string error;
        PT_EXPECT(ctx,
                  camera.validate(error) && basis.halfHeight == basis.halfHeightMm / focal && top.has_value() &&
                      glm::dot(top->dir, basis.up) > 0.0F,
                  "focal " + std::to_string(focal) + " mm: half-height " + std::to_string(basis.halfHeight) +
                      ", or the top edge does not look up " + error);
    }
}

// The square lattice's centres are x + 1/2, y + 1/2 bit for bit: the film position every square render was made with before the lattice.
PT_CHECK(square_lattice_centres_are_the_half_integers, Fast, Exact) {
    using pathtracer::gfx::PixelLattice;
    int mismatches = 0;
    for (int y = 0; y < 512; ++y) {
        for (int x = 0; x < 512; ++x) {
            const glm::vec2 centre = pathtracer::gfx::pixelCentre(PixelLattice::Square, x, y);
            mismatches += centre == glm::vec2(static_cast<float>(x) + 0.5F, static_cast<float>(y) + 0.5F) ? 0 : 1;
        }
    }
    const glm::vec2 frame = pathtracer::gfx::frameExtent(PixelLattice::Square, 256, 128);
    ctx.plan(3);
    PT_EXPECT(ctx, mismatches == 0, std::to_string(mismatches) + " square centres are not the half-integers");
    PT_EXPECT(ctx, frame == glm::vec2(256.0F, 128.0F), "the square frame is not width x height");
    PT_EXPECT(ctx, pathtracer::gfx::pixelSide(PixelLattice::Square) == 1.0F, "the square pixel side is not exactly 1");
}

// latticeRows is the identity on square pixels and, on hexagonal ones, the row count whose extent is nearest the frame height.
PT_CHECK(lattice_rows_fill_the_frame_height, Fast, Exact) {
    using pathtracer::gfx::PixelLattice;
    constexpr int kMaxHeight = 4096;
    const double pitch = pathtracer::gfx::rowPitch(PixelLattice::Hexagonal);
    int squareMismatches = 0;
    int notNearest = 0;
    double worstResidual = 0.0;
    for (int height = 1; height <= kMaxHeight; ++height) {
        squareMismatches += pathtracer::gfx::latticeRows(PixelLattice::Square, height) == height ? 0 : 1;
        const int rows = pathtracer::gfx::latticeRows(PixelLattice::Hexagonal, height);
        const double residual = std::abs((rows * pitch) - height);
        worstResidual = std::max(worstResidual, residual);
        notNearest += residual <= std::abs(((rows - 1) * pitch) - height) && residual <= std::abs(((rows + 1) * pitch) - height) ? 0 : 1;
    }
    ctx.plan(4);
    PT_EXPECT(ctx, squareMismatches == 0, std::to_string(squareMismatches) + " square heights are not their own row count");
    PT_EXPECT(ctx, notNearest == 0, std::to_string(notNearest) + " hexagonal row counts are not the nearest to the frame height");
    PT_EXPECT(ctx, worstResidual <= 0.5 * pitch, "a hexagonal frame misses its height by " + std::to_string(worstResidual) + " pitches");
    PT_EXPECT(ctx, pathtracer::gfx::latticeRows(PixelLattice::Hexagonal, 32) == 37, "a 32-pitch frame is not 37 hexagonal rows");
}

// Every interior hexagonal pixel has six neighbours at distance 1 and the lattice is symmetric about the frame centre (Mersereau 1979).
PT_CHECK(hexagonal_lattice_is_regular_and_centred, Fast, Exact) {
    using pathtracer::gfx::PixelLattice;
    constexpr int kWidth = 64;
    constexpr int kHeight = 48;
    // Two centres near 64 differ by ulps of 64, so their distance carries a few of them relative to its unit length.
    const double budget = kClosedFormUlps * kEps * kWidth;
    double worstDistance = 0.0;
    int wrongCount = 0;
    for (int y = 1; y < kHeight - 1; ++y) {
        for (int x = 1; x < kWidth - 1; ++x) {
            const glm::dvec2 centre(pathtracer::gfx::pixelCentre(PixelLattice::Hexagonal, x, y));
            int nearest = 0;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    if (dx == 0 && dy == 0) {
                        continue;
                    }
                    const glm::dvec2 neighbour(pathtracer::gfx::pixelCentre(PixelLattice::Hexagonal, x + dx, y + dy));
                    const double distance = glm::length(neighbour - centre);
                    if (std::abs(distance - 1.0) <= budget) {
                        ++nearest;
                        worstDistance = std::max(worstDistance, std::abs(distance - 1.0));
                    } else if (distance < 1.0) {
                        ++wrongCount;
                    }
                }
            }
            wrongCount += nearest == 6 ? 0 : 1;
        }
    }
    // Pixel (x, y) and its point reflection (W-1-x, H-1-y) straddle the frame centre when H is even, so the lattice is centred.
    const glm::vec2 frame = pathtracer::gfx::frameExtent(PixelLattice::Hexagonal, kWidth, kHeight);
    double worstSymmetry = 0.0;
    for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            const glm::dvec2 sum = glm::dvec2(pathtracer::gfx::pixelCentre(PixelLattice::Hexagonal, x, y)) +
                                   glm::dvec2(pathtracer::gfx::pixelCentre(PixelLattice::Hexagonal, kWidth - 1 - x, kHeight - 1 - y));
            worstSymmetry = std::max(worstSymmetry, glm::length(sum - glm::dvec2(frame)));
        }
    }
    const double side = pathtracer::gfx::pixelSide(PixelLattice::Hexagonal);
    ctx.plan(3);
    PT_EXPECT(ctx, wrongCount == 0, std::to_string(wrongCount) + " interior pixels lack exactly six unit-distance neighbours, worst " +
                                         std::to_string(worstDistance));
    PT_EXPECT(ctx, worstSymmetry <= budget, "the lattice is off the frame centre by " + std::to_string(worstSymmetry));
    PT_EXPECT(ctx, std::abs((side * side) - (std::sqrt(3.0) / 2.0)) <= 4.0 * kEps,
              "the pixel side's square " + std::to_string(side * side) + " is not the hexagon's area sqrt(3)/2");
}

// nearestPixel is the lattice's Voronoi lookup: the identity on every centre and the brute-force nearest centre anywhere on the film.
PT_CHECK(nearest_pixel_is_the_nearest_centre, Fast, Exact) {
    using pathtracer::gfx::PixelLattice;
    constexpr int kWidth = 24;
    constexpr int kHeight = 16;
    std::mt19937 rng(static_cast<std::mt19937::result_type>(ctx.seed()));
    ctx.plan(4);
    for (const PixelLattice lattice : {PixelLattice::Square, PixelLattice::Hexagonal}) {
        const glm::vec2 frame = pathtracer::gfx::frameExtent(lattice, kWidth, kHeight);
        int centreMisses = 0;
        for (int y = 0; y < kHeight; ++y) {
            for (int x = 0; x < kWidth; ++x) {
                const glm::vec2 centre = pathtracer::gfx::pixelCentre(lattice, x, y);
                const glm::ivec2 cell = pathtracer::gfx::nearestPixel(lattice, centre, kWidth, kHeight, false);
                centreMisses += cell == glm::ivec2(x, y) ? 0 : 1;
            }
        }
        // Ties within float rounding of the centres' spacing may go either way, so a miss counts only beyond that.
        const float tieBudget = kClosedFormUlps * kEps * frame.x;
        std::uniform_real_distribution<float> along(0.0F, frame.x);
        std::uniform_real_distribution<float> down(0.0F, frame.y);
        int misses = 0;
        for (int trial = 0; trial < 20000; ++trial) {
            const glm::vec2 film(along(rng), down(rng));
            const bool wraps = trial % 2 == 1;
            const glm::ivec2 cell = pathtracer::gfx::nearestPixel(lattice, film, kWidth, kHeight, wraps);
            float best = std::numeric_limits<float>::infinity();
            for (int y = 0; y < kHeight; ++y) {
                for (int x = 0; x < kWidth; ++x) {
                    for (const float turn : {-frame.x, 0.0F, frame.x}) {
                        if (turn != 0.0F && !wraps) {
                            continue;
                        }
                        best = std::min(best, glm::length(pathtracer::gfx::pixelCentre(lattice, x, y) + glm::vec2(turn, 0.0F) - film));
                    }
                }
            }
            float found = std::numeric_limits<float>::infinity();
            for (const float turn : {-frame.x, 0.0F, frame.x}) {
                if (turn == 0.0F || wraps) {
                    const glm::vec2 centre = pathtracer::gfx::pixelCentre(lattice, cell.x, cell.y) + glm::vec2(turn, 0.0F);
                    found = std::min(found, glm::length(centre - film));
                }
            }
            misses += cell.x >= 0 && cell.x < kWidth && found <= best + tieBudget ? 0 : 1;
        }
        const std::string name = pathtracer::gfx::kPixelLatticeNames[static_cast<int>(lattice)];
        PT_EXPECT(ctx, centreMisses == 0, name + ": " + std::to_string(centreMisses) + " centres did not map to their own pixel");
        PT_EXPECT(ctx, misses == 0, name + ": " + std::to_string(misses) + " film points mapped to a cell other than the nearest");
    }
}

PT_CHECK_MAIN("camera_validate")

// The hexagonal fold is the lattice's own reflection group: each cell lands in frame, keeps its parity and sits on the reflected point.
PT_CHECK(hexagonal_reflection_is_a_lattice_symmetry, Fast, Exact) {
    using pathtracer::gfx::PixelLattice;
    ctx.plan(2);
    int misplaced = 0;
    int singleRowOutside = 0;
    for (const bool wraps : {false, true}) {
        for (const int width : {1, 2, 5, 6}) {
            for (const int height : {1, 2, 3, 4, 7}) {
                for (int y = -3 * height; y < 4 * height; ++y) {
                    for (int x = -3 * width; x < 4 * width; ++x) {
                        const glm::ivec2 cell = pathtracer::gfx::hexagonalReflection(x, y, width, height, wraps);
                        const bool inFrame = cell.x >= 0 && cell.x < width && cell.y >= 0 && cell.y < height;
                        if (height == 1) {
                            singleRowOutside += inFrame ? 0 : 1;
                            continue;
                        }
                        // Quarter-pitch film x reflected about x=1/4 and x=w-1/4 (period 2w-1) or wrapped (period w): exact in float.
                        const float film = pathtracer::gfx::pixelCentre(PixelLattice::Hexagonal, x, y).x;
                        float expected = 0.0F;
                        if (wraps) {
                            expected = std::fmod(std::fmod(film, static_cast<float>(width)) + static_cast<float>(width), static_cast<float>(width));
                        } else {
                            const auto period = static_cast<float>((2 * width) - 1);
                            const float offset = std::fmod(std::fmod(film - 0.25F, period) + period, period);
                            expected = 0.25F + (offset > static_cast<float>(width) - 0.5F ? period - offset : offset);
                        }
                        const bool reflected = (cell.y & 1) == (y & 1) && cell.y == pathtracer::gfx::mirrorIndex(y, height) &&
                                               pathtracer::gfx::pixelCentre(PixelLattice::Hexagonal, cell.x, cell.y).x == expected;
                        misplaced += inFrame && reflected ? 0 : 1;
                    }
                }
            }
        }
    }
    PT_EXPECT(ctx, misplaced == 0, std::to_string(misplaced) + " folded cells left the frame, changed parity or missed the reflected point");
    PT_EXPECT(ctx, singleRowOutside == 0, std::to_string(singleRowOutside) + " single-row folds left the frame");
}

// kappa is defined by its half maximum: the lobe's density at half the acceptance angle is half its peak, across the whole domain.
PT_CHECK(acceptance_concentration_halves_the_density_at_half_the_angle, Fast, Exact) {
    const std::array<double, 8> anglesDegrees{0.5, 1.0, 5.0, 30.0, 90.0, 180.0, 359.0, 360.0};
    ctx.plan(static_cast<int>(anglesDegrees.size()));
    for (const double degrees : anglesDegrees) {
        const auto kappa = static_cast<double>(pathtracer::scene::acceptanceConcentration(static_cast<float>(degrees)));
        const double halfAngle = 0.5 * degrees * std::numbers::pi / 180.0;
        const double ratio = std::exp(-kappa * 2.0 * std::pow(std::sin(0.5 * halfAngle), 2.0));
        // kappa is stored in float, so the exponent kappa (1 - cos) carries its half-ulp, which is ln2 times it at half maximum.
        PT_EXPECT(ctx, std::abs(ratio - 0.5) <= std::numbers::ln2 * static_cast<double>(kEps),
                  std::to_string(degrees) + " degrees: density at half the angle is " + std::to_string(ratio) + " of the peak");
    }
}

// The lobe is von Mises-Fisher: v = 1 - cos(theta) follows (1 - e^-kv) / (1 - e^-2k), azimuth is uniform, and pdf is its density.
PT_CHECK(acceptance_lobe_matches_the_von_mises_fisher_cdf, Slow, Statistical) {
    const std::array<float, 3> anglesDegrees{2.0F, 30.0F, 180.0F};
    ctx.plan(3 * static_cast<int>(anglesDegrees.size()));
    constexpr int kBins = 32;
    constexpr int kSamples = 200000;
    std::mt19937 rng(static_cast<std::uint32_t>(ctx.subSeed("acceptance-lobe")));
    std::uniform_real_distribution<float> unit(0.0F, 1.0F);
    const double alpha = tools::stats::sidak(ctx.alpha(), 2);
    for (const float degrees : anglesDegrees) {
        const float kappa = pathtracer::scene::acceptanceConcentration(degrees);
        const double mass = -std::expm1(-2.0 * static_cast<double>(kappa));
        // An oblique axis, so the lobe's own frame is exercised away from the identity it has about +z.
        const glm::vec3 axis = glm::normalize(glm::vec3(0.3F, -0.5F, 0.81F));
        const glm::vec3 tangent = glm::normalize(glm::cross(axis, glm::vec3(1.0F, 0.0F, 0.0F)));
        const glm::vec3 bitangent = glm::cross(axis, tangent);
        std::array<long long, kBins> polar{};
        std::array<long long, kBins> azimuth{};
        double worstPdf = 0.0;
        for (int i = 0; i < kSamples; ++i) {
            const pathtracer::scene::AcceptanceSample sample = pathtracer::scene::sampleAcceptance(axis, kappa, {unit(rng), unit(rng)});
            const double v = std::clamp(1.0 - static_cast<double>(glm::dot(sample.dir, axis)), 0.0, 2.0);
            // Equal-probability polar bins: the CDF itself maps v to [0, 1].
            const double cdf = -std::expm1(-static_cast<double>(kappa) * v) / mass;
            ++polar[static_cast<std::size_t>(std::min(static_cast<int>(cdf * kBins), kBins - 1))];
            const double phi = std::atan2(static_cast<double>(glm::dot(sample.dir, bitangent)), static_cast<double>(glm::dot(sample.dir, tangent)));
            ++azimuth[static_cast<std::size_t>(std::min(static_cast<int>(((phi / (2.0 * std::numbers::pi)) + 0.5) * kBins), kBins - 1))];
            const double density = static_cast<double>(kappa) * std::exp(-static_cast<double>(kappa) * v) / (2.0 * std::numbers::pi * mass);
            worstPdf = std::max(worstPdf, std::abs((static_cast<double>(sample.pdf) / density) - 1.0));
        }
        const auto chiSquare = [](const std::array<long long, kBins>& counts) {
            const double expected = static_cast<double>(kSamples) / kBins;
            double sum = 0.0;
            for (const long long count : counts) {
                sum += (static_cast<double>(count) - expected) * (static_cast<double>(count) - expected) / expected;
            }
            return tools::stats::chiSquareUpperTail(sum, kBins - 1);
        };
        const std::string name = std::to_string(degrees) + " degrees";
        PT_EXPECT(ctx, chiSquare(polar) > alpha, name + ": 1 - cos(theta) does not follow the von Mises-Fisher CDF");
        PT_EXPECT(ctx, chiSquare(azimuth) > alpha, name + ": azimuth about the axis is not uniform");
        // The float pdf against the double density: exp of kappa v carries kappa v ulps, bounded by 2 kappa, plus the products'.
        PT_EXPECT(ctx, worstPdf <= ((2.0 * static_cast<double>(kappa)) + 8.0) * static_cast<double>(kEps),
                  name + ": returned pdf is off the density by " + std::to_string(worstPdf));
    }
}

// The equivalent solid angle is 1 / the peak density, and tends to Snyder's pi rho^2 / (4 ln2) as the facet narrows.
PT_CHECK(acceptance_equivalent_solid_angle_is_snyders, Fast, Exact) {
    const std::array<float, 4> anglesDegrees{0.5F, 2.0F, 10.0F, 40.0F};
    ctx.plan(2 * static_cast<int>(anglesDegrees.size()));
    for (const float degrees : anglesDegrees) {
        const float kappa = pathtracer::scene::acceptanceConcentration(degrees);
        const float solidAngle = pathtracer::scene::acceptanceSolidAngle(kappa);
        // u at the concentric map's centre is the axis itself, where the density peaks.
        const float peak = pathtracer::scene::sampleAcceptance(glm::vec3(0.0F, 0.0F, 1.0F), kappa, {0.5F, 0.5F}).pdf;
        const std::string name = std::to_string(degrees) + " degrees";
        PT_EXPECT(ctx, std::abs((static_cast<double>(solidAngle) * static_cast<double>(peak)) - 1.0) <= 8.0 * static_cast<double>(kEps),
                  name + ": solid angle times peak density is not 1");
        // 4 pi sin^2(rho/4) / ln2 against pi rho^2 / (4 ln2): sin^2 x = x^2 (1 - x^2/3 + ...), so they part by x^2 / 3, x = rho / 4.
        const double rho = static_cast<double>(degrees) * std::numbers::pi / 180.0;
        const double snyder = std::numbers::pi * rho * rho / (4.0 * std::numbers::ln2);
        const double quarter = rho / 4.0;
        PT_EXPECT(ctx, std::abs((static_cast<double>(solidAngle) / snyder) - 1.0) <= (quarter * quarter / 3.0) + (8.0 * static_cast<double>(kEps)),
                  name + ": solid angle " + std::to_string(solidAngle) + " departs from Snyder's " + std::to_string(snyder));
    }
}
