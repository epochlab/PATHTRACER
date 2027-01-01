#include "pathtracer/scene/gbuffer_shading.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>
#include <variant>

#include "microfacet.h"
#include "shading_math.h"

namespace pathtracer::scene {

namespace {

// A constant input is its own value at every uv, validated at load; a texel or pattern bit is clamped into the input's range.
template <typename T>
T evaluate(const MaterialInput<T>& input, glm::vec2 uv, const pathtracer::gfx::TextureFootprint& footprint, InputRange range) {
    if (const T* constant = std::get_if<T>(&input)) {
        return *constant;
    }
    if (const RandomChecker* checker = std::get_if<RandomChecker>(&input)) {
        return T(clampToRange(randomCheckerAt(*checker, uv), range));
    }
    const glm::vec3 texel = pathtracer::gfx::sampleTexture(**std::get_if<TextureHandle>(&input), uv, footprint);
    if constexpr (std::is_same_v<T, float>) {
        return clampToRange(texel.r, range);
    } else {
        return {clampToRange(texel.r, range), clampToRange(texel.g, range), clampToRange(texel.b, range)};
    }
}

}  // namespace

namespace {

// Offsets across a ray, scaled, moved along it onto the hit plane (Igehy 1999), then into uv by a Gram solve needing no dP/duv inverse.
pathtracer::gfx::TextureFootprint planeFootprint(const ShadingTriangle& triangle, const glm::vec3& dir, float scale,
                                                 const glm::mat2x3& offsets) {
    const glm::vec3 edge1 = triangle.v1.position - triangle.v0.position;
    const glm::vec3 edge2 = triangle.v2.position - triangle.v0.position;
    const glm::vec3 normal = glm::cross(edge1, edge2);
    // dP = scale * (o - ((o.n)/(D.n)) D): the offset ray meets the same plane, along D from where it crossed the ray.
    const float dirDotNormal = glm::dot(dir, normal);
    const auto onPlane = [&](const glm::vec3& offset) {
        return scale * (offset - ((glm::dot(offset, normal) / dirDotNormal) * dir));
    };
    // dP in the edges' basis by its Gram system, whose determinant is |n|^2: the uvs then carry it, whatever their orientation.
    const float e11 = glm::dot(edge1, edge1);
    const float e12 = glm::dot(edge1, edge2);
    const float e22 = glm::dot(edge2, edge2);
    const float inverseDet = 1.0F / glm::dot(normal, normal);
    const glm::vec2 uv1 = triangle.v1.uv - triangle.v0.uv;
    const glm::vec2 uv2 = triangle.v2.uv - triangle.v0.uv;
    const auto toUv = [&](const glm::vec3& dP) {
        const float p1 = glm::dot(edge1, dP);
        const float p2 = glm::dot(edge2, dP);
        return ((((e22 * p1) - (e12 * p2)) * uv1) + (((e11 * p2) - (e12 * p1)) * uv2)) * inverseDet;
    };
    return {toUv(onPlane(offsets[0])), toUv(onPlane(offsets[1]))};
}

}  // namespace

std::optional<Hit> intersectFromCamera(const EmbreeAccel& accel, const std::vector<ShadingTriangle>& triangles,
                                       const std::vector<MeshInstance>& instances, Ray ray) {
    std::optional<Hit> hit = accel.intersect(ray);
    const auto hidden = [&] {
        const int instance = hit->shape >= 0 ? accel.shapes()[static_cast<std::size_t>(hit->shape)].instanceIndex
                                             : triangles[static_cast<std::size_t>(hit->triangleIndex)].instanceIndex;
        return !instances[static_cast<std::size_t>(instance)].visible;
    };
    while (hit && hidden()) {
        ray.tMin = std::nextafter(hit->t, std::numeric_limits<float>::infinity());
        hit = accel.intersect(ray);
    }
    return hit;
}

pathtracer::gfx::TextureFootprint primaryHitFootprint(const ShadingTriangle& triangle, const Ray& ray, float t,
                                                      const glm::mat2x3& dirFootprint) {
    // A pinhole's origin is fixed, so the direction offsets times t are the offset rays' displacement across the ray at the hit.
    return planeFootprint(triangle, ray.dir, t, dirFootprint);
}

pathtracer::gfx::TextureFootprint coneHitFootprint(const ShadingTriangle& triangle, const Ray& ray, float width) {
    const glm::vec3 dir = glm::normalize(ray.dir);
    const glm::mat3 across = glm::transpose(toFrameAbout(dir));
    return planeFootprint(triangle, dir, std::abs(width), glm::mat2x3(across[0], across[1]));
}

float meanCurvature(const ShadingTriangle& triangle) {
    const glm::vec3 edge1 = triangle.v1.position - triangle.v0.position;
    const glm::vec3 edge2 = triangle.v2.position - triangle.v0.position;
    const glm::vec3 turn1 = triangle.v1.normal - triangle.v0.normal;
    const glm::vec3 turn2 = triangle.v2.normal - triangle.v0.normal;
    // H = div(n) / 2 for the interpolated normals: dn/dp is exact from two edges, its trace tr(G^-1 D) with G the edges' Gram matrix.
    const float e11 = glm::dot(edge1, edge1);
    const float e12 = glm::dot(edge1, edge2);
    const float e22 = glm::dot(edge2, edge2);
    const float trace =
        (e22 * glm::dot(turn1, edge1)) - (e12 * (glm::dot(turn1, edge2) + glm::dot(turn2, edge1))) + (e11 * glm::dot(turn2, edge2));
    return 0.5F * trace / ((e11 * e22) - (e12 * e12));
}

LineProximity nearLineSegmentPx(glm::vec2 p, glm::vec2 a, glm::vec2 b, float thicknessPx) {
    const glm::vec2 ab = b - a;
    const float abLenSq = glm::dot(ab, ab);
    const float t = abLenSq > 1e-12F ? std::clamp(glm::dot(p - a, ab) / abLenSq, 0.0F, 1.0F) : 0.0F;
    const glm::vec2 closest = a + (t * ab);
    return LineProximity{glm::length(p - closest) < thicknessPx, t};
}

OpenPbrInputs<Constant> resolveInputs(const Material& material, glm::vec2 uv, const pathtracer::gfx::TextureFootprint& footprint,
                                      const Rgb& vertexColour) {
    OpenPbrInputs<Constant> inputs;
    // Footprint filtering is exact in expectation only where radiance is linear; a lobe-shaping input is point-sampled.
    forEachInput(
        [&](const InputSpec& spec, auto& value, const auto& input) {
            // A bulk's interior inputs are read where a path enters it; a thin wall has no interior to read them for.
            if (spec.use == InputUse::Surface || (spec.use == InputUse::Volume && !material.geometryThinWalled)) {
                value = evaluate(input, uv, spec.filtered ? footprint : pathtracer::gfx::TextureFootprint{}, spec.range);
            }
        },
        inputs, material);
    inputs.measured = material.measured;
    if (material.measuredData) {
        resolveGrids(*material.measuredData, uv, inputs.measured, inputs.baseColor, inputs.specularColor, inputs.transmissionColor);
    }
    inputs.measured.baseColorTint = vertexColour;
    inputs.baseColor *= vertexColour;
    inputs.geometryThinWalled = material.geometryThinWalled;
    return inputs;
}

OpenPbrInputs<Spectral> toSpectral(const OpenPbrInputs<Constant>& inputs, const SampledWavelengths& lambda) {
    const auto reflectance = [&](const Rgb& rgb) { return reflectanceSpectrum(rgb, lambda); };
    // A measured spectrum is read as tabulated, never through its RGB projection.
    const auto colour = [&](const TabulatedSpectrum* measured, const Rgb& rgb) {
        return measured != nullptr ? sampleTabulated(*measured, lambda) : reflectance(rgb);
    };
    const SampledSpectrum baseColor = inputs.measured.baseColor != nullptr
                                          ? sampleTabulated(*inputs.measured.baseColor, lambda) * reflectance(inputs.measured.baseColorTint)
                                          : reflectance(inputs.baseColor);
    // The radius scale shapes only a bulk subsurface interior: elsewhere zero, which subsurfaceGate reads as no interior, unlooked-up.
    const bool subsurfaceInterior = inputs.subsurfaceWeight > 0.0F && !inputs.geometryThinWalled;
    return {.baseWeight = inputs.baseWeight,
            .baseColor = baseColor,
            .baseMetalness = inputs.baseMetalness,
            .baseDiffuseRoughness = inputs.baseDiffuseRoughness,
            .specularWeight = inputs.specularWeight,
            .specularColor = colour(inputs.measured.specularColor, inputs.specularColor),
            .specularRoughness = inputs.specularRoughness,
            .specularRoughnessAnisotropy = inputs.specularRoughnessAnisotropy,
            .specularIor = inputs.specularIor,
            .transmissionWeight = inputs.transmissionWeight,
            .transmissionColor = colour(inputs.measured.transmissionColor, inputs.transmissionColor),
            .transmissionDepth = inputs.transmissionDepth,
            .transmissionScatter = unboundedSpectrum(inputs.transmissionScatter, lambda),
            .transmissionScatterAnisotropy = inputs.transmissionScatterAnisotropy,
            .transmissionDispersionScale = inputs.transmissionDispersionScale,
            .transmissionDispersionAbbeNumber = inputs.transmissionDispersionAbbeNumber,
            .subsurfaceWeight = inputs.subsurfaceWeight,
            .subsurfaceColor = reflectance(inputs.subsurfaceColor),
            .subsurfaceRadius = inputs.subsurfaceRadius,
            .subsurfaceRadiusScale = subsurfaceInterior ? reflectance(inputs.subsurfaceRadiusScale) : SampledSpectrum(0.0F),
            .subsurfaceScatterAnisotropy = inputs.subsurfaceScatterAnisotropy,
            .coatWeight = inputs.coatWeight,
            .coatColor = reflectance(inputs.coatColor),
            .coatRoughness = inputs.coatRoughness,
            .coatRoughnessAnisotropy = inputs.coatRoughnessAnisotropy,
            .coatIor = inputs.coatIor,
            .coatDarkening = inputs.coatDarkening,
            .fuzzWeight = inputs.fuzzWeight,
            .fuzzColor = reflectance(inputs.fuzzColor),
            .fuzzRoughness = inputs.fuzzRoughness,
            .emissionLuminance = inputs.emissionLuminance,
            // emittedRadiance radiates emission from the material itself; no BSDF or medium reads it here.
            .emissionColor = SampledSpectrum(0.0F),
            .thinFilmWeight = inputs.thinFilmWeight,
            .thinFilmThickness = inputs.thinFilmThickness,
            .thinFilmIor = inputs.thinFilmIor,
            .geometryOpacity = inputs.geometryOpacity,
            .geometryThinWalled = inputs.geometryThinWalled,
            .measured = inputs.measured};
}

float opacityAt(const Material& material, glm::vec2 uv, const pathtracer::gfx::TextureFootprint& footprint) {
    return evaluate(material.geometryOpacity, uv, footprint, InputRange::Unit);
}

bool isDispersive(const OpenPbrInputs<Constant>& inputs, bool ambientDisperses) {
    // A thin wall transmits undeviated, so no wavelength bends apart from another; either side's dispersion bends the interior's ray.
    return !inputs.geometryThinWalled && (disperses(bulkIndexOf(inputs)) || ambientDisperses) &&
           (inputs.transmissionWeight > 0.0F || inputs.subsurfaceWeight > 0.0F) && inputs.baseMetalness < 1.0F;
}

SampledSpectrum emittedRadiance(const Material& material, const ShadingTriangle& triangle, const ShadingVertex& shading, const glm::vec3& wo,
                                const pathtracer::gfx::TextureFootprint& footprint, const SampledWavelengths& lambda) {
    // Most surfaces emit nothing: a zero luminance needs no colour lookup.
    const float luminance = evaluate(material.emissionLuminance, shading.uv, footprint, InputRange::NonNegative);
    // A bulk surface bounds an interior, so it emits outward alone; a thin wall has no interior and emits from both faces.
    if (!(luminance > 0.0F) || (!material.geometryThinWalled && !(glm::dot(wo, geometricNormalOf(triangle)) > 0.0F))) {
        return SampledSpectrum(0.0F);
    }
    SampledSpectrum emitted = luminance * illuminantSpectrum(evaluate(material.emissionColor, shading.uv, footprint, InputRange::NonNegative), lambda);
    // OpenPBR's layers over the emitter, their inputs as a vertex reads them, the coat's lerp(1, T_coat (1 - E_coat(wo)), C) along wo.
    const float coatWeight = evaluate(material.coatWeight, shading.uv, {}, InputRange::Unit);
    const auto normalOf = [&](const NormalInput& input) { return buildShadingFrame(triangle, shading, input)[2]; };
    glm::vec3 coatNormal(0.0F);
    if (coatWeight > 0.0F) {
        const ShadingFrame coatFrame = buildShadingFrame(triangle, shading, material.geometryCoatNormal);
        coatNormal = coatFrame[2];
        // wo on the coat's own side, a thin wall's back or a tilted coat; the coat's Fresnel and TIR withhold E_coat(wo) by reciprocity.
        glm::vec3 coatWo = wo * coatFrame;
        coatWo.z = std::abs(coatWo.z);
        const float coatIor = evaluate(material.coatIor, shading.uv, {}, InputRange::Positive);
        const float coatAlbedo = reflectionAlbedo(evaluate(material.coatRoughness, shading.uv, {}, InputRange::Unit),
                                                  evaluate(material.coatRoughnessAnisotropy, shading.uv, {}, InputRange::Unit), 1.0F, coatIor,
                                                  coatWo);
        const SampledSpectrum coatColor = reflectanceSpectrum(evaluate(material.coatColor, shading.uv, {}, InputRange::Unit), lambda);
        emitted *= SampledSpectrum(1.0F - coatWeight) + (coatWeight * (1.0F - coatAlbedo) * coatTransmittance(coatColor, coatIor, coatWo.z));
    }
    // The fuzz withholds what it reflects, 1 - F E_fuzz, its normal lerp(base, coat, C) as at a vertex: emission is "further reduced".
    const float fuzzWeight = evaluate(material.fuzzWeight, shading.uv, footprint, InputRange::Unit);
    if (fuzzWeight > 0.0F) {
        const glm::vec3 baseNormal = normalOf(material.geometryNormal);
        const glm::vec3 fuzzNormal = coatWeight > 0.0F ? glm::normalize(baseNormal + (coatWeight * (coatNormal - baseNormal))) : baseNormal;
        const float roughness = evaluate(material.fuzzRoughness, shading.uv, {}, InputRange::Unit);
        emitted *= 1.0F - (fuzzWeight * fuzzAlbedo(roughness, std::abs(glm::dot(fuzzNormal, wo))));
    }
    return emitted;
}

float meanEmittedLuminance(const Material& material, const ShadingTriangle& triangle) {
    const glm::vec2 uv = (triangle.v0.uv + triangle.v1.uv + triangle.v2.uv) / 3.0F;
    // The face's uv edges about its centroid: a filter that covers the face.
    const pathtracer::gfx::TextureFootprint face{triangle.v1.uv - triangle.v0.uv, triangle.v2.uv - triangle.v0.uv};
    const auto meanOf = [&]<typename T>(const MaterialInput<T>& input, InputRange range) {
        // A checker's bits are fair, so its mean is its levels'.
        if (const RandomChecker* checker = std::get_if<RandomChecker>(&input)) {
            return T(clampToRange(0.5F * (checker->low + checker->high), range));
        }
        return evaluate(input, uv, face, range);
    };
    const float emitted = meanOf(material.emissionLuminance, InputRange::NonNegative);
    if (!(emitted > 0.0F)) {
        return 0.0F;
    }
    return emitted * luminance(meanOf(material.emissionColor, InputRange::NonNegative)) * meanOf(material.geometryOpacity, InputRange::Unit);
}

ShadingFrame buildShadingFrame(const ShadingTriangle& triangle, const ShadingVertex& shading, const NormalInput& geometryNormal) {
    const glm::vec3 normal = glm::normalize(shading.normal);
    glm::vec3 tangent = glm::vec3(shading.tangent);
    tangent = glm::normalize(tangent - (glm::dot(tangent, normal) * normal));
    const glm::vec3 bitangent = glm::cross(normal, tangent) * shading.tangent.w;

    glm::vec3 mappedNormal = normal;
    if (geometryNormal.map) {
        // Point-sampled like the bump below: a filtered normal shortens and shades flatter (Toksvig 2005), +13% on a minified scan.
        const glm::vec3 normalSample = pathtracer::gfx::sampleTexture(*geometryNormal.map, shading.uv);
        const glm::vec3 local = glm::normalize((normalSample * 2.0F) - 1.0F);
        // A texel at or below its tangent plane is no height-field slope but a bake error, and Schussler's microsurface has none: n stands.
        if (local.z > 0.0F) {
            mappedNormal = glm::normalize(ShadingFrame(tangent, bitangent, normal) * local);
        }
    }

    // Bump (Blinn 1978) as Mikkelsen's surface gradient: height h = heightMetres*H in world units, n' = n - grad_s(h).
    glm::vec3 bumpedNormal = mappedNormal;
    if (geometryNormal.height) {
        // The lookup's own analytic dH/duv per unit uv: independent of texture resolution, and C1 across texel boundaries.
        const glm::vec2 dhduv = geometryNormal.heightMetres * pathtracer::gfx::sampleTextureGradient(*geometryNormal.height, shading.uv).dst;
        // Mikkelsen 2010, edges for screen derivatives: (dh1*R1 + dh2*R2)/det divides by dP/duv itself, so mirrored uvs keep their sign.
        const glm::vec3 edge1 = triangle.v1.position - triangle.v0.position;
        const glm::vec3 edge2 = triangle.v2.position - triangle.v0.position;
        const glm::vec3 r1 = glm::cross(edge2, normal);
        const glm::vec3 r2 = glm::cross(normal, edge1);
        const float dh1 = glm::dot(dhduv, triangle.v1.uv - triangle.v0.uv);
        const float dh2 = glm::dot(dhduv, triangle.v2.uv - triangle.v0.uv);
        const glm::vec3 surfaceGradient = ((dh1 * r1) + (dh2 * r2)) / glm::dot(edge1, r1);
        bumpedNormal = glm::normalize(mappedNormal - surfaceGradient);
    }

    // The tangent map orients the anisotropy in the mesh's (T, B), the normal map's own basis; a zero vector names none, so T stands.
    if (geometryNormal.tangent) {
        const glm::vec2 direction = (glm::vec2(pathtracer::gfx::sampleTexture(*geometryNormal.tangent, shading.uv)) * 2.0F) - 1.0F;
        if (glm::dot(direction, direction) > 0.0F) {
            tangent = (direction.x * tangent) + (direction.y * bitangent);
        }
    }
    const glm::vec3 finalTangent =
        glm::normalize(tangent - (glm::dot(tangent, bumpedNormal) * bumpedNormal));
    const glm::vec3 finalBitangent = glm::cross(bumpedNormal, finalTangent) * shading.tangent.w;
    return ShadingFrame(finalTangent, finalBitangent, bumpedNormal);
}

glm::vec3 geometricNormalOf(const ShadingTriangle& tri) {
    return glm::normalize(
        glm::cross(tri.v1.position - tri.v0.position, tri.v2.position - tri.v0.position));
}

}  // namespace pathtracer::scene
