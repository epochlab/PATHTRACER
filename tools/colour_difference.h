#pragma once

#include <cmath>
#include <cstddef>
#include <numbers>

#include <glm/glm.hpp>

#include "pathtracer/scene/cie.h"

// A reflectance's colour under a lamp and the difference between two: the metamer generator and the colour gate share them.
namespace tools::colour {

namespace cie = pathtracer::scene::cie;

// CIE A, Planck at c2/T = 1.435e-2/2848 (CIE 015:2018), as a kelvin on the ITS-90 c2 the renderer's blackbody uses.
inline constexpr double kIlluminantAKelvin = 2848.0 * 1.4388e-2 / 1.435e-2;

inline cie::Spectrum illuminantD65() {
    cie::Spectrum power{};
    for (int i = 0; i < cie::kSampleCount; ++i) {
        power[static_cast<std::size_t>(i)] = cie::tableRow(i).d65;
    }
    return power;
}

inline cie::Spectrum illuminantA() { return *cie::illuminantSpectrum(cie::Illuminant::Blackbody, kIlluminantAKelvin); }

// XYZ of a reflectance under power, the perfect reflector at Y = 1 (CIE 015:2018).
inline glm::dvec3 reflectedXyz(const cie::Spectrum& reflectance, const cie::Spectrum& power) {
    glm::dvec3 xyz(0.0);
    for (int i = 0; i < cie::kSampleCount; ++i) {
        const auto at = static_cast<std::size_t>(i);
        xyz += (reflectance[at] * power[at]) * cie::tableRow(i).colourMatching;
    }
    return xyz * (1.0 / cie::luminanceSum(power));
}

// CIELAB of XYZ against a white, CIE 015:2018.
inline glm::dvec3 lab(const glm::dvec3& xyz, const glm::dvec3& white) {
    constexpr double kDelta = 6.0 / 29.0;
    const auto f = [](double t) { return t > kDelta * kDelta * kDelta ? std::cbrt(t) : (t / (3.0 * kDelta * kDelta)) + (4.0 / 29.0); };
    const glm::dvec3 t = xyz / white;
    return {(116.0 * f(t.y)) - 16.0, 500.0 * (f(t.x) - f(t.y)), 200.0 * (f(t.y) - f(t.z))};
}

// CIEDE2000 (CIE 142:2001), in Sharma, Wu and Dalal's (2005) tested formulation.
inline double deltaE2000(const glm::dvec3& lab1, const glm::dvec3& lab2) {
    const auto degrees = [](double r) { return r * 180.0 / std::numbers::pi; };
    const auto radians = [](double d) { return d * std::numbers::pi / 180.0; };
    const double cBar = 0.5 * (std::hypot(lab1.y, lab1.z) + std::hypot(lab2.y, lab2.z));
    const double g = 0.5 * (1.0 - std::sqrt(std::pow(cBar, 7.0) / (std::pow(cBar, 7.0) + std::pow(25.0, 7.0))));
    const double a1 = (1.0 + g) * lab1.y;
    const double a2 = (1.0 + g) * lab2.y;
    const double c1 = std::hypot(a1, lab1.z);
    const double c2 = std::hypot(a2, lab2.z);
    const auto hue = [&](double a, double b) { return a == 0.0 && b == 0.0 ? 0.0 : std::fmod(degrees(std::atan2(b, a)) + 360.0, 360.0); };
    const double h1 = hue(a1, lab1.z);
    const double h2 = hue(a2, lab2.z);
    double dh = 0.0;
    if (c1 * c2 != 0.0) {
        dh = h2 - h1;
        dh = dh > 180.0 ? dh - 360.0 : (dh < -180.0 ? dh + 360.0 : dh);
    }
    const double dL = lab2.x - lab1.x;
    const double dC = c2 - c1;
    const double dH = 2.0 * std::sqrt(c1 * c2) * std::sin(radians(dh / 2.0));
    const double lBar = 0.5 * (lab1.x + lab2.x);
    const double cBarPrime = 0.5 * (c1 + c2);
    double hBar = h1 + h2;
    if (c1 * c2 != 0.0) {
        hBar = std::abs(h1 - h2) <= 180.0 ? 0.5 * (h1 + h2) : (h1 + h2 < 360.0 ? 0.5 * (h1 + h2 + 360.0) : 0.5 * (h1 + h2 - 360.0));
    }
    const double t = 1.0 - (0.17 * std::cos(radians(hBar - 30.0))) + (0.24 * std::cos(radians(2.0 * hBar))) +
                     (0.32 * std::cos(radians((3.0 * hBar) + 6.0))) - (0.20 * std::cos(radians((4.0 * hBar) - 63.0)));
    const double dTheta = 30.0 * std::exp(-std::pow((hBar - 275.0) / 25.0, 2.0));
    const double rc = 2.0 * std::sqrt(std::pow(cBarPrime, 7.0) / (std::pow(cBarPrime, 7.0) + std::pow(25.0, 7.0)));
    const double sl = 1.0 + (0.015 * (lBar - 50.0) * (lBar - 50.0) / std::sqrt(20.0 + ((lBar - 50.0) * (lBar - 50.0))));
    const double sc = 1.0 + (0.045 * cBarPrime);
    const double sh = 1.0 + (0.015 * cBarPrime * t);
    const double rt = -std::sin(radians(2.0 * dTheta)) * rc;
    return std::sqrt(std::pow(dL / sl, 2.0) + std::pow(dC / sc, 2.0) + std::pow(dH / sh, 2.0) + (rt * (dC / sc) * (dH / sh)));
}

}  // namespace tools::colour
