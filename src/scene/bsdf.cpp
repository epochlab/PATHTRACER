#include "pathtracer/scene/bsdf.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "eon.h"
#include "fuzz.h"
#include "medium.h"
#include "microfacet.h"
#include "pathtracer/scene/fresnel_dielectric.h"
#include "shading_math.h"
#include "smith_walk.h"

namespace pathtracer::scene {

namespace {

float& massOf(BsdfClosure& closure, Technique technique) { return closure.mass[static_cast<std::size_t>(technique)]; }

float massOf(const BsdfClosure& closure, Technique technique) { return closure.mass[static_cast<std::size_t>(technique)]; }

// An interface's single-scattering and 2+ order energies, each by what its exit side carries: its walk technique's mass by order.
struct WalkEnergy {
    float single;
    float multi;
    [[nodiscard]] float total() const { return single + multi; }
};

WalkEnergy walkEnergy(const DielectricSlab& slab) {
    return {channelMean(slab.tint * slab.reflectSingle) + (slab.refractWeight * channelMean(slab.transmitSingle)),
            (slab.tintMean * slab.multiReflect) + (slab.refractWeight * slab.multiTransmit)};
}

// Rows (t, b, n) about unit n with t projected into its plane: an anisotropic lobe's alpha_t runs along t. Identity at (+z, +x).
glm::mat3 toFrameAlong(const glm::vec3& n, const glm::vec3& t) {
    const glm::vec3 tangent = glm::normalize(t - (glm::dot(t, n) * n));
    return glm::transpose(glm::mat3(tangent, glm::cross(n, tangent), n));
}

// OpenPBR's specular_weight: F0 = xi*F_s, capped at the largest float below 1 so the modulated ratio (1+eps)/(1-eps) stays finite.
float modulatedRatio(float eta, float specularWeight) {
    const float reflectance = ((eta - 1.0F) / (eta + 1.0F)) * ((eta - 1.0F) / (eta + 1.0F));
    const float epsilon = std::copysign(std::sqrt(std::min(specularWeight * reflectance, std::nextafter(1.0F, 0.0F))), eta - 1.0F);
    // At xi = 1 the modulation is the identity; taking the index as authored keeps it free of the ratio's rounding.
    return specularWeight == 1.0F ? eta : (1.0F + epsilon) / (1.0F - epsilon);
}

// What passes beneath the fuzz toward wi, untinted (OpenPBR): 1 - F E_fuzz(wo) from outside, from inside only leaving transmission.
float underFuzz(const BsdfClosure& closure, const glm::vec3& wi) {
    if (closure.fuzzWeight == 0.0F) {
        return 1.0F;
    }
    if (!closure.exiting) {
        return closure.belowFuzz;
    }
    return wi.z >= 0.0F ? 1.0F
                        : 1.0F - (closure.fuzzWeight * fuzzAlbedo(closure.fuzzRoughness, std::max((closure.toFuzz * wi).z, 0.0F)));
}

// The base's weight under the coat toward wi (OpenPBR's lerp(1, T_coat (1 - E_coat), C), darkened): side decides which rays cross it.
SampledSpectrum underCoat(const BsdfClosure& closure, const glm::vec3& wi) {
    if (closure.coatWeight == 0.0F) {
        return SampledSpectrum(1.0F);
    }
    // A coat normal tilted past wi leaves wi at the grazing limit of the coat, where the transmittance is its own limit.
    glm::vec3 coatWi = closure.toCoat * wi;
    coatWi.z = std::max(coatWi.z, 0.0F);
    const float mu = coatWi.z;
    if (closure.exiting) {
        // From inside only transmission crosses the coat, once, leaving toward wi; the base's internal reflection never reaches it.
        if (wi.z >= 0.0F) {
            return SampledSpectrum(1.0F);
        }
        const float coatAlbedo = reflectionAlbedo(closure.coatRoughness, closure.coatAnisotropy, 1.0F, closure.coatIor, coatWi);
        return SampledSpectrum(1.0F - closure.coatWeight) +
               ((closure.coatWeight * (1.0F - coatAlbedo)) * coatTransmittance(closure.coatColor, closure.coatIor, mu));
    }
    return wi.z < 0.0F ? closure.transmitUnder : closure.baseBare + (closure.baseUnder * coatTransmittance(closure.coatColor, closure.coatIor, mu));
}

// OpenPBR's thin film over the base's Fresnel at the lanes' wavelengths; a zero thickness is no film at all, its exact limit.
FilmLayer filmOf(const OpenPbrInputs<Spectral>& inputs, const SampledSpectrum& wavelengthNm, float ambientIor) {
    FilmLayer film{};
    if (inputs.thinFilmWeight > 0.0F && inputs.thinFilmThickness > 0.0F) {
        // thin_film_thickness is in micrometres.
        film.weight = inputs.thinFilmWeight;
        film.thicknessNm = inputs.thinFilmThickness * 1000.0F;
        film.ior = inputs.thinFilmIor;
        film.coatWeight = inputs.coatWeight;
        film.coatIor = inputs.coatIor;
        film.wavelengthNm = wavelengthNm;
        if (inputs.measured.conductorEta != nullptr) {
            film.measuredConductor = true;
            for (int j = 0; j < kSpectrumSamples; ++j) {
                film.conductorEta.lanes[j] = sampleTabulated(*inputs.measured.conductorEta, wavelengthNm[j]);
                film.conductorKappa.lanes[j] = sampleTabulated(*inputs.measured.conductorKappa, wavelengthNm[j]);
            }
            film.conductorEta /= ambientIor;
            film.conductorKappa /= ambientIor;
        }
    }
    return film;
}

// Optics read index ratios and optical paths alone: each index over the ambient's, film thickness times it, is exact.
OpenPbrInputs<Spectral> relativeTo(const OpenPbrInputs<Spectral>& inputs, float ambientIor) {
    OpenPbrInputs<Spectral> relative = inputs;
    relative.coatIor /= ambientIor;
    relative.thinFilmIor /= ambientIor;
    relative.thinFilmThickness *= ambientIor;
    return relative;
}

// The base interface from wo's side: coat shift and film from outside, no tint inside; a thin wall's refracts nothing (the sheet does).
InterfaceInputs baseInterface(const OpenPbrInputs<Spectral>& inputs, const FilmLayer& film, float roughness, float ior, float fresnelIor,
                              bool exiting) {
    // OpenPBR's two exclusive regimes: at transmission_depth > 0 the interior medium carries the colour; at 0 it tints the surface.
    const SampledSpectrum transmissionTint = inputs.transmissionDepth > 0.0F ? SampledSpectrum(1.0F) : inputs.transmissionColor;
    // Bulk subsurface refracts into the interior beside transmission (Adobe's trans + sss); a gated channel stays out.
    const SampledSpectrum subsurface = inputs.geometryThinWalled ? SampledSpectrum(0.0F)
                                                           : ((1.0F - inputs.transmissionWeight) * inputs.subsurfaceWeight) * subsurfaceGate(inputs);
    const float refracted = inputs.transmissionWeight + maxChannel(subsurface);
    const SampledSpectrum transmitTint =
        exiting || !(refracted > 0.0F) ? transmissionTint : ((inputs.transmissionWeight * transmissionTint) + subsurface) / refracted;
    return InterfaceInputs{.roughness = roughness,
                           .anisotropy = inputs.specularRoughnessAnisotropy,
                           .etaI = exiting ? ior : 1.0F,
                           .etaT = exiting ? 1.0F : ior,
                           .fresnelEtaI = exiting ? ior : 1.0F,
                           .fresnelEtaT = exiting ? 1.0F : fresnelIor,
                           .tint = exiting ? SampledSpectrum(1.0F) : inputs.specularColor,
                           .refractWeight = exiting ? 1.0F : inputs.geometryThinWalled ? 0.0F : refracted,
                           .transmitTint = transmitTint,
                           .film = film,
                           .baseIor = ior,
                           .fromBase = exiting};
}

// The metal: base_metalness of the mix, its Fresnel tinted by specular_color and scaled by specular_weight.
void addMetal(BsdfClosure& closure, const OpenPbrInputs<Spectral>& inputs, const FilmLayer& film, const SampledSpectrum& baseAlbedo,
              float roughness) {
    closure.metal = makeConductorSlab(roughness, inputs.specularRoughnessAnisotropy, baseAlbedo, inputs.specularColor, inputs.specularWeight,
                                      film, closure.wo);
    massOf(closure, Technique::MetalSingle) = closure.metalWeight * closure.metal.singleEnergy;
    massOf(closure, Technique::MetalMulti) = closure.metalWeight * closure.metal.multiEnergy;
}

// The dielectric's interface over mix(glossy-diffuse, translucent, T), or thin-walled over mix(glossy-diffuse, subsurface, S) alone.
void addDielectric(BsdfClosure& closure, const OpenPbrInputs<Spectral>& inputs, const FilmLayer& film, const SampledSpectrum& baseAlbedo,
                   float roughness, float ior, float fresnelIor) {
    // Only the interface faces a ray from inside: the translucent share is whole there, with no diffuse and no specular_color tint.
    const bool exiting = closure.exiting;
    const DielectricSlab& slab = closure.dielectric = makeDielectricSlab(baseInterface(inputs, film, roughness, ior, fresnelIor, exiting), closure.wo);
    const float weight = closure.dielectricWeight;
    // A rough refracting interface is drawn by its whole walk; a smooth one by deltas, an index-matched one's reflection by its VNDF.
    if (slab.deltaRefraction) {
        massOf(closure, Technique::DielectricSingle) = weight * channelMean(slab.tint * slab.reflectSingle);
        massOf(closure, Technique::DielectricRefract) = weight * slab.refractWeight * channelMean(slab.transmitSingle);
    } else {
        massOf(closure, Technique::DielectricWalk) = weight * walkEnergy(slab).total();
    }
    const float opaque = closure.thinWalled ? 1.0F : 1.0F - inputs.transmissionWeight;
    if (exiting || opaque == 0.0F) {
        return;
    }
    // Albedo scaling, f = f_spec + (1 - E_spec(wo)) f_diffuse: energy-exact for any substrate, non-reciprocal by the spec's definition.
    const SampledSpectrum underInterface = (weight * opaque) * (1.0F - (slab.tint * reflectAlbedo(slab)));
    closure.diffuseWeight = (1.0F - inputs.subsurfaceWeight) * underInterface;
    massOf(closure, Technique::Diffuse) = channelMean(closure.diffuseWeight * baseAlbedo);
    if (massOf(closure, Technique::Diffuse) > 0.0F) {
        closure.diffuse = makeDiffuseSlab(baseAlbedo, inputs.baseDiffuseRoughness, closure.wo);
    }
    // Albedo-1 lobes tinted by subsurface_color (spec 1266): thin-walled, f+ and f- in shares (1 -/+ g)/2; bulk, the zero-MFP limit.
    const SampledSpectrum surfaceShare = closure.thinWalled ? SampledSpectrum(1.0F) : 1.0F - subsurfaceGate(inputs);
    closure.subsurfaceWeight = (inputs.subsurfaceWeight * underInterface) * inputs.subsurfaceColor * surfaceShare;
    massOf(closure, Technique::DiffuseSubsurface) = channelMean(closure.subsurfaceWeight);
    if (massOf(closure, Technique::DiffuseSubsurface) > 0.0F) {
        // A bulk interior's limit reflects whole: OpenPBR's glossy-diffuse BSDF, the medium's opaque face at infinite density.
        closure.subsurfaceReflectShare = closure.thinWalled ? 0.5F * (1.0F - inputs.subsurfaceScatterAnisotropy) : 1.0F;
        closure.subsurface = makeDiffuseSlab(SampledSpectrum(1.0F), inputs.baseDiffuseRoughness, closure.wo);
        closure.thinTransmission = closure.thinTransmission || closure.subsurfaceReflectShare < 1.0F;
    }
}

// The thin wall's two faces from wo's side: the facing one at the coat-aware Fresnel ratio and under the film.
SheetInterfaces sheetInterfaces(const OpenPbrInputs<Spectral>& inputs, const FilmLayer& film, float ior, float fresnelIor) {
    return {inputs.specularColor, inputs.transmissionColor, fresnelIor, ior, film};
}

// OpenPBR's thin-walled translucent base: the sheet's reflection and its transmission mirrored through the wall (KC17).
void addSheet(BsdfClosure& closure, const OpenPbrInputs<Spectral>& inputs, const FilmLayer& film, float roughness, float ior,
              float fresnelIor) {
    const SheetSlab& sheet = closure.sheet = makeSheetSlab(sheetInterfaces(inputs, film, ior, fresnelIor),
                                                           (1.0F - inputs.baseMetalness) * inputs.transmissionWeight, roughness,
                                                           inputs.specularRoughnessAnisotropy, closure.wo);
    const float energy = channelMean(sheet.reflect) + channelMean(sheet.transmit);
    massOf(closure, Technique::SheetSingle) = energy * sheet.lobe.singleEnergy;
    massOf(closure, Technique::SheetMulti) = energy * sheet.lobe.multiEnergy;
    closure.thinTransmission = closure.thinTransmission || channelMean(sheet.transmit) > 0.0F;
}

// The whole base's albedo at normal incidence, E_b of OpenPBR's coat darkening: metal, and the glossy-diffuse or translucent dielectric.
SampledSpectrum baseAlbedoAtNormal(const OpenPbrInputs<Spectral>& inputs, const FilmLayer& film, const SampledSpectrum& baseAlbedo,
                                   float roughness, float ior, float fresnelIor) {
    const glm::vec3 normal(0.0F, 0.0F, 1.0F);
    const SampledSpectrum metal = makeConductorSlab(roughness, inputs.specularRoughnessAnisotropy, baseAlbedo, inputs.specularColor,
                                              inputs.specularWeight, film, normal)
                                .albedo;
    const SampledSpectrum specular =
        inputs.specularColor * reflectAlbedo(makeDielectricSlab(baseInterface(inputs, film, roughness, ior, fresnelIor, false), normal));
    if (!inputs.geometryThinWalled) {
        // The subsurface's albedo counts its every internal bounce, subsurface_color, open or at its zero-MFP limit (Adobe's E_b).
        const SampledSpectrum opaque = mix(baseAlbedo, inputs.subsurfaceColor, inputs.subsurfaceWeight);
        const SampledSpectrum dielectric = specular + ((1.0F - inputs.transmissionWeight) * (1.0F - specular) * opaque);
        return (inputs.baseMetalness * metal) + ((1.0F - inputs.baseMetalness) * dielectric);
    }
    // Thin-walled: the sheet's reflection, and the subsurface's reflected share beside the diffuse under the interface.
    const SampledSpectrum subsurface = 0.5F * (1.0F - inputs.subsurfaceScatterAnisotropy) * inputs.subsurfaceColor;
    const SampledSpectrum underInterface = (1.0F - specular) * mix(baseAlbedo, subsurface, inputs.subsurfaceWeight);
    const SampledSpectrum sheet = inputs.specularColor * sheetLadder(sheetInterfaces(inputs, film, ior, fresnelIor), 1.0F).reflect;
    const SampledSpectrum dielectric = mix(specular + underInterface, sheet, inputs.transmissionWeight);
    return (inputs.baseMetalness * metal) + ((1.0F - inputs.baseMetalness) * dielectric);
}

// OpenPBR's fuzz: its slab at wo in its own frame, F * fuzz_color * E_fuzz its mass, and 1 - F E_fuzz(wo) left for every layer beneath.
void addFuzz(BsdfClosure& closure, const OpenPbrInputs<Spectral>& inputs) {
    const glm::vec3 wo = closure.toFuzz * closure.wo;
    // A view below a tilted fuzz plane meets no fiber it could reflect from: the fuzz is undrawn and passes everything beneath.
    closure.belowFuzz = 1.0F;
    if (!(wo.z > 0.0F)) {
        return;
    }
    closure.fuzz = makeFuzzSlab(inputs.fuzzColor, closure.fuzzRoughness, wo);
    closure.belowFuzz = 1.0F - (closure.fuzzWeight * closure.fuzz.albedo);
    for (std::size_t t = static_cast<std::size_t>(Technique::CoatSingle); t < kTechniqueCount; ++t) {
        closure.mass[t] *= closure.belowFuzz;
    }
    massOf(closure, Technique::Fuzz) = closure.fuzzWeight * channelMean(inputs.fuzzColor) * closure.fuzz.albedo;
}

// OpenPBR's coat: its slab at wo in its own frame, then the base's absorption, (1 - E_coat) and darkening weights under it.
void addCoat(BsdfClosure& closure, const OpenPbrInputs<Spectral>& inputs, const FilmLayer& film, const SampledSpectrum& baseAlbedo,
             float roughness, float ior, float fresnelIor, float specularRatio) {
    const float weight = closure.coatWeight;
    glm::vec3 coatWo = closure.toCoat * closure.wo;
    coatWo.z = std::max(coatWo.z, 0.0F);
    const float muO = coatWo.z;
    const DielectricSlab& coat = closure.coat = makeDielectricSlab(InterfaceInputs{.roughness = closure.coatRoughness,
                                                                                    .anisotropy = closure.coatAnisotropy,
                                                                                    .etaI = 1.0F,
                                                                                    .etaT = closure.coatIor,
                                                                                    .fresnelEtaI = 1.0F,
                                                                                    .fresnelEtaT = closure.coatIor,
                                                                                    .tint = SampledSpectrum(1.0F),
                                                                                    .refractWeight = 0.0F,
                                                                                    .transmitTint = SampledSpectrum(1.0F),
                                                                                    .film = {},
                                                                                    .baseIor = closure.coatIor,
                                                                                    .fromBase = false},
                                                                   coatWo);
    // A view below a tilted coat plane meets no coat facet it could reflect from: the lobes stay undrawn, the absorption at its limit.
    if (muO > 0.0F) {
        massOf(closure, isSmooth(coat.alpha.x) ? Technique::CoatSingle : Technique::CoatWalk) = weight * walkEnergy(coat).total();
    }
    // Darkening (OpenPBR): Delta = (1-K)/(1-E_b K), K the internal reflectance between the smooth (F) and Lambertian (K_r) base limits.
    SampledSpectrum darkening(1.0F);
    SampledSpectrum transmitGain(1.0F);
    if (inputs.coatDarkening > 0.0F) {
        const float nc2 = closure.coatIor * closure.coatIor;
        const float smoothK = fresnelDielectric(muO, 1.0F, closure.coatIor);
        const float roughK = 1.0F - ((1.0F - fresnelAverage(closure.coatIor)) / nc2);
        // r_d = lerp(1, r, xi_s F_s), F_s at the coat-aware eta_s before modulation, xi_s F_s clamped to [0, 1] (spec 997-1000).
        const float specularF0 = ((specularRatio - 1.0F) / (specularRatio + 1.0F)) * ((specularRatio - 1.0F) / (specularRatio + 1.0F));
        const float dielectricRoughness = lerp1(1.0F, inputs.specularRoughness, std::min(inputs.specularWeight * specularF0, 1.0F));
        const float baseRoughness = lerp1(dielectricRoughness, inputs.specularRoughness, inputs.baseMetalness);
        const float k = lerp1(smoothK, roughK, baseRoughness);
        const SampledSpectrum below = 1.0F - (baseAlbedoAtNormal(inputs, film, baseAlbedo, roughness, ior, fresnelIor) * k);
        // E_b K <= 1 with equality only at E_b = K = 1, where nothing is absorbed or transmitted: both factors' limit there is exactly 1.
        const SampledSpectrum open = positive(below);
        const SampledSpectrum delta = select(open, (1.0F - k) / below, SampledSpectrum(1.0F));
        const SampledSpectrum series = select(open, 1.0F / below, SampledSpectrum(1.0F));
        darkening = SampledSpectrum(1.0F) + ((weight * inputs.coatDarkening) * (delta - 1.0F));
        // Light the base transmits never re-crosses the coat: the same series sums to T/(1 - E_b K), with no (1 - K) exit (Elias 2001).
        transmitGain = SampledSpectrum(1.0F) + ((weight * inputs.coatDarkening) * (series - 1.0F));
    }
    const SampledSpectrum throughCoat = (weight * (1.0F - reflectAlbedo(coat))) * coatTransmittance(closure.coatColor, closure.coatIor, muO);
    closure.baseBare = (1.0F - weight) * darkening;
    closure.baseUnder = throughCoat * darkening;
    closure.transmitUnder = ((1.0F - weight) + throughCoat) * transmitGain;
}

// Each technique's own density at wi given its discrete branch (facet split, wall side), unscaled by its selection mass.
using LobePdfs = std::array<float, kTechniqueCount>;

// A walk technique's MIS proxy at wi (Heitz et al. 2016 Sec. 9): order 1's VNDF density plus a diffuse lobe for the 2+ orders.
struct WalkProxy {
    float multi;  // the 2+ orders' energy over their lobe
    float pdf;
};

WalkProxy walkProxy(const DielectricSlab& slab, const DielectricEval& single, const glm::vec3& wi) {
    const WalkEnergy energy = walkEnergy(slab);
    // |cos| / 2 pi over both sides as their Mitsuba plugin, never the tables' side split, which is 0 where none of its walks exited.
    const float multi = energy.multi * std::abs(wi.z) / (2.0F * kPi);
    return {multi, ((energy.single * single.pdfSingle) + multi) / energy.total()};
}

// What a walk exit carries out of the slab: specular_color on its side, the transmission weight and colour across.
SampledSpectrum exitTint(const DielectricSlab& slab, bool reflected) {
    return reflected ? slab.tint : slab.refractWeight * slab.transmitTint;
}

// The slabs at wi: every value and the mixture density, and the closed-form techniques' lobes and density alone.
struct SlabEval {
    BsdfEval eval;
    BsdfEval closedForm;
    float diffusePdf = 0.0F;  // closedForm.pdf's part from the techniques a draw names diffuse, on wo's side
    SampledSpectrum multi{0.0F};  // the interface walks' 2+ orders by their proxy, whether or not eval holds them
};

// evaluateSlabs' running sums: the closed-form lobes, the walk-drawn interfaces and, where asked for, each technique's own density.
struct SlabSum {
    BsdfEval eval;
    BsdfEval walked;
    float diffusePdf = 0.0F;
    SampledSpectrum multi{0.0F};
    LobePdfs* lobePdfs;
    Sampler* walk;

    void record(Technique technique, float pdf) const {
        if (lobePdfs != nullptr) {
            (*lobePdfs)[static_cast<std::size_t>(technique)] = pdf;
        }
    }

    // A walk-drawn interface in its own frame: its closed order 1, its walks' 2+ orders given a walk, and its technique's proxy density.
    void addWalked(const BsdfClosure& closure, const DielectricSlab& slab, const glm::vec3& slabWo, const glm::vec3& slabWi,
                   const SampledSpectrum& scale, Technique technique) {
        const DielectricEval single = evaluateDielectric(slab, slabWo, slabWi);
        walked.specular += scale * single.reflect;
        walked.transmission += scale * single.transmit;
        const WalkProxy proxy = walkProxy(slab, single, slabWi);
        multi += scale * proxy.multi;
        walked.pdf += massOf(closure, technique) * proxy.pdf;
        record(technique, proxy.pdf);
        const bool reflected = slabWi.z > 0.0F;
        const SampledSpectrum tint = scale * exitTint(slab, reflected);
        if (walk != nullptr && channelMean(tint) > 0.0F) {
            (reflected ? walked.specular : walked.transmission) += tint * evaluateInterfaceMulti(slab, slabWo, slabWi, *walk);
        }
    }
};

// The opaque base at wi: metal, dielectric and diffuse, each at its weight under the coat and fuzz.
void addBase(SlabSum& sum, const BsdfClosure& closure, const glm::vec3& wi, const SampledSpectrum& under) {
    const glm::vec3& wo = closure.wo;
    if (closure.metalWeight > 0.0F && wi.z > 0.0F) {
        const ConductorEval metal = evaluateConductor(closure.metal, wo, wi);
        sum.eval.specular += (closure.metalWeight * under) * metal.value;
        sum.eval.pdf += (massOf(closure, Technique::MetalSingle) * metal.pdfSingle) + (massOf(closure, Technique::MetalMulti) * metal.pdfMulti);
        sum.record(Technique::MetalSingle, metal.pdfSingle);
        sum.record(Technique::MetalMulti, metal.pdfMulti);
    }
    if (massOf(closure, Technique::DielectricWalk) > 0.0F) {
        sum.addWalked(closure, closure.dielectric, wo, wi, closure.dielectricWeight * under, Technique::DielectricWalk);
    } else if (closure.dielectricWeight > 0.0F) {
        const DielectricEval dielectric = evaluateDielectric(closure.dielectric, wo, wi);
        sum.eval.specular += (closure.dielectricWeight * under) * dielectric.reflect;
        sum.eval.transmission += (closure.dielectricWeight * under) * dielectric.transmit;
        sum.eval.pdf += massOf(closure, Technique::DielectricSingle) * dielectric.pdfSingle;
        sum.record(Technique::DielectricSingle, dielectric.lobePdfSingle);
    }
    if (massOf(closure, Technique::Diffuse) > 0.0F) {
        const DiffuseEval diffuse = evaluateDiffuse(closure.diffuse, wo, wi);
        sum.eval.diffuse = (closure.diffuseWeight * under) * diffuse.value;
        sum.diffusePdf = massOf(closure, Technique::Diffuse) * diffuse.pdf;
        sum.eval.pdf += sum.diffusePdf;
        sum.record(Technique::Diffuse, diffuse.pdf);
    }
}

// A thin wall's lobes transmit as their reflection mirrored through the wall: one lobe, evaluated at wi's mirror below.
void addThinWall(SlabSum& sum, const BsdfClosure& closure, const glm::vec3& wi, const SampledSpectrum& under) {
    const glm::vec3& wo = closure.wo;
    const bool reflected = wi.z > 0.0F;
    const glm::vec3 above(wi.x, wi.y, std::abs(wi.z));
    if (massOf(closure, Technique::SheetSingle) + massOf(closure, Technique::SheetMulti) > 0.0F) {
        const SheetSlab& sheet = closure.sheet;
        const ConductorEval lobe = evaluateConductor(sheet.lobe, wo, above);
        (reflected ? sum.eval.specular : sum.eval.transmission) += (under * (reflected ? sheet.reflect : sheet.transmit)) * lobe.value;
        sum.eval.pdf += (reflected ? sheet.reflectShare : 1.0F - sheet.reflectShare) *
                    ((massOf(closure, Technique::SheetSingle) * lobe.pdfSingle) + (massOf(closure, Technique::SheetMulti) * lobe.pdfMulti));
        sum.record(Technique::SheetSingle, lobe.pdfSingle);
        sum.record(Technique::SheetMulti, lobe.pdfMulti);
    }
    if (massOf(closure, Technique::DiffuseSubsurface) > 0.0F) {
        const float share = reflected ? closure.subsurfaceReflectShare : 1.0F - closure.subsurfaceReflectShare;
        const DiffuseEval subsurface = evaluateDiffuse(closure.subsurface, wo, above);
        (reflected ? sum.eval.diffuse : sum.eval.transmission) += (share * closure.subsurfaceWeight * under) * subsurface.value;
        const float subsurfacePdf = massOf(closure, Technique::DiffuseSubsurface) * share * subsurface.pdf;
        sum.eval.pdf += subsurfacePdf;
        sum.diffusePdf += reflected ? subsurfacePdf : 0.0F;
        sum.record(Technique::DiffuseSubsurface, subsurface.pdf);
    }
}

// Every slab's continuous value at wi (wo on +z), the walks' 2+ orders only given a walk; the base's carry its weight under the coat.
SlabEval evaluateSlabs(const BsdfClosure& closure, const glm::vec3& wi, LobePdfs* lobePdfs, Sampler* walk) {
    SlabSum sum{.eval = {}, .walked = {}, .lobePdfs = lobePdfs, .walk = walk};
    const float beneath = underFuzz(closure, wi);
    const SampledSpectrum under = beneath * underCoat(closure, wi);
    addBase(sum, closure, wi, under);
    addThinWall(sum, closure, wi, under);
    // The coat reflects in its own frame, its transmission the base's under albedo scaling; a smooth coat's mirror has no lobe here.
    if (massOf(closure, Technique::CoatWalk) > 0.0F) {
        sum.addWalked(closure, closure.coat, closure.toCoat * closure.wo, closure.toCoat * wi, SampledSpectrum(closure.coatWeight * beneath), Technique::CoatWalk);
    }
    // The fuzz reflects in its own frame, its color tinting its own lobe alone; a sheen is reflection, so it reports as specular.
    if (massOf(closure, Technique::Fuzz) > 0.0F) {
        const FuzzEval fuzz = evaluateFuzz(closure.fuzz, closure.toFuzz * wi);
        sum.eval.specular += closure.fuzzWeight * fuzz.value;
        sum.eval.pdf += massOf(closure, Technique::Fuzz) * fuzz.pdf;
        sum.record(Technique::Fuzz, fuzz.pdf);
    }
    BsdfEval total = sum.eval;
    total.diffuse += sum.walked.diffuse;
    total.specular += sum.walked.specular;
    total.transmission += sum.walked.transmission;
    total.pdf += sum.walked.pdf;
    return {total, sum.eval, sum.diffusePdf, sum.multi};
}

// One-sample MIS over the closed-form techniques (Veach 1997 9.2.4): their lobes over sum_closed c_i p_i, unbiased for those lobes alone.
std::optional<BsdfSample> weighSample(const BsdfClosure& closure, const glm::vec3& wi, LobeType type, Technique technique) {
    LobePdfs lobePdfs{};
    const SlabEval slabs = evaluateSlabs(closure, wi, &lobePdfs, nullptr);
    const BsdfEval& drawn = slabs.closedForm;
    if (!(drawn.pdf > 0.0F)) {
        return std::nullopt;
    }
    return BsdfSample{glm::vec3(wi.x, wi.y, wi.z * closure.sign), drawn.total() / drawn.pdf, drawn.transmission / drawn.pdf, type, slabs.eval.pdf,
                      false, false, lobePdfs[static_cast<std::size_t>(technique)], false, drawn.pdf};
}

// A walk technique's draw: its exit's value over its selection mass, unbiased for its interface's every order, the rest of the split.
std::optional<BsdfSample> weighWalk(const BsdfClosure& closure, const glm::vec3& wi, const SampledSpectrum& value, Technique technique) {
    LobePdfs lobePdfs{};
    const SlabEval slabs = evaluateSlabs(closure, wi, &lobePdfs, nullptr);
    const SampledSpectrum weight = value / massOf(closure, technique);
    const bool crossed = wi.z < 0.0F;
    return BsdfSample{glm::vec3(wi.x, wi.y, wi.z * closure.sign), weight, crossed ? weight : SampledSpectrum(0.0F),
                      crossed ? LobeType::Transmission : LobeType::SpecularReflection, slabs.eval.pdf, false, false,
                      lobePdfs[static_cast<std::size_t>(technique)], true};
}

// One whole walk on an interface in frame toSlab under the layers above; reflected exits report specular, however broad their lobe.
std::optional<BsdfSample> walkInterface(const BsdfClosure& closure, const DielectricSlab& slab, const glm::mat3& toSlab, float scale,
                                        bool belowCoat, Technique technique, Sampler& walk) {
    const std::optional<WalkExit> exit = sampleInterfaceWalk(slab, toSlab * closure.wo, walk);
    if (!exit) {
        return std::nullopt;
    }
    // An exit to a side carrying no tint (an opaque slab's or a coat's transmission, the base's light) has neither value nor density.
    const SampledSpectrum tint = exitTint(slab, exit->reflected);
    if (!(channelMean(tint) > 0.0F)) {
        return std::nullopt;
    }
    const glm::vec3 wi = glm::transpose(toSlab) * exit->direction;
    const SampledSpectrum above = underFuzz(closure, wi) * (belowCoat ? underCoat(closure, wi) : SampledSpectrum(1.0F));
    return weighWalk(closure, wi, (scale * above) * tint * exit->weight, technique);
}

// A delta technique's sample: its value over its own mass, pdf 0, so NEE has no density to double-count against.
BsdfSample deltaSample(const BsdfClosure& closure, const glm::vec3& wi, const SampledSpectrum& value, Technique technique, LobeType type) {
    const SampledSpectrum weight = value / massOf(closure, technique);
    return BsdfSample{glm::vec3(wi.x, wi.y, wi.z * closure.sign), weight, type == LobeType::Transmission ? weight : SampledSpectrum(0.0F), type, 0.0F, true};
}

// wi mirrored through the wall when uSplit falls past the reflected share: a thin wall's transmission is its reflection's mirror.
glm::vec3 throughWall(const glm::vec3& wi, float uSplit, float reflectShare) {
    return uSplit < reflectShare ? wi : glm::vec3(wi.x, wi.y, -wi.z);
}

// The smooth sheet's two deltas, the mirror or -wo by side, each its value over the technique's mass times its side's probability.
BsdfSample sampleSmoothSheet(const BsdfClosure& closure, float uSplit) {
    const SheetSlab& sheet = closure.sheet;
    const glm::vec3& wo = closure.wo;
    const float mass = massOf(closure, Technique::SheetSingle);
    if (uSplit < sheet.reflectShare) {
        const glm::vec3 mirror(-wo.x, -wo.y, wo.z);
        const SampledSpectrum weight = (sheet.reflect * underFuzz(closure, mirror) * underCoat(closure, mirror)) / (mass * sheet.reflectShare);
        return BsdfSample{glm::vec3(mirror.x, mirror.y, mirror.z * closure.sign), weight, SampledSpectrum(0.0F), LobeType::SpecularReflection, 0.0F,
                          true};
    }
    const SampledSpectrum weight = passThrough(closure) / (mass * (1.0F - sheet.reflectShare));
    return BsdfSample{glm::vec3(-wo.x, -wo.y, -wo.z * closure.sign), weight, weight, LobeType::Transmission, 0.0F, true, true};
}

// Snell's direction off the smooth dielectric, wo on +z; its mass is the (1-F) energy, 0 past the critical angle, so no draw meets TIR.
glm::vec3 refracted(const BsdfClosure& closure) {
    const glm::vec3& wo = closure.wo;
    const float eta = closure.dielectric.etaI / closure.dielectric.etaT;
    return {-eta * wo.x, -eta * wo.y, -std::sqrt(cos2Transmitted(wo.z, eta))};
}

// The smooth refraction's coefficient toward its Snell direction wt.
SampledSpectrum refractionValue(const BsdfClosure& closure, const glm::vec3& wt) {
    const DielectricSlab& slab = closure.dielectric;
    // Non-symmetric radiance compression for camera-originated transport (Veach 1997 sec. 5.2): eta^2 = (etaI/etaT)^2.
    return (slab.transmitTint * underFuzz(closure, wt) * underCoat(closure, wt)) *
           (closure.dielectricWeight * slab.refractWeight * slab.transmitSingle * slab.etaSq);
}

// The coat's mirror of wo, about its own normal.
glm::vec3 coatMirror(const BsdfClosure& closure) {
    const glm::vec3 woCoat = closure.toCoat * closure.wo;
    return glm::transpose(closure.toCoat) * glm::vec3(-woCoat.x, -woCoat.y, woCoat.z);
}

// The smooth coat's mirror coefficient toward wi, its mirror in the coat's frame.
SampledSpectrum coatMirrorValue(const BsdfClosure& closure, const glm::vec3& wi) {
    return (closure.coatWeight * underFuzz(closure, wi)) * closure.coat.reflectSingle;
}

// The smooth metal's mirror coefficient under the coat and fuzz.
SampledSpectrum metalMirrorValue(const BsdfClosure& closure, const glm::vec3& mirror) {
    return (closure.metalWeight * underFuzz(closure, mirror) * underCoat(closure, mirror)) * conductorFresnel(closure.metal, closure.wo.z);
}

// The smooth dielectric's mirror coefficient under the coat and fuzz.
SampledSpectrum dielectricMirrorValue(const BsdfClosure& closure, const glm::vec3& mirror) {
    const DielectricSlab& slab = closure.dielectric;
    return (slab.tint * underFuzz(closure, mirror) * underCoat(closure, mirror)) * (closure.dielectricWeight * slab.reflectSingle);
}

// The thin wall's single-scattering draw, on the side uSplit picks.
std::optional<BsdfSample> sampleSheetSingle(const BsdfClosure& closure, float uSplit, Sampler& sampler) {
    const SheetSlab& sheet = closure.sheet;
    if (isSmooth(sheet.lobe.alpha.x)) {
        return sampleSmoothSheet(closure, uSplit);
    }
    const std::optional<glm::vec3> wi = sampleConductorSingle(sheet.lobe, closure.wo, sampler.next2D());
    if (!wi) {
        return std::nullopt;
    }
    const glm::vec3 side = throughWall(*wi, uSplit, sheet.reflectShare);
    return weighSample(closure, side, side.z > 0.0F ? LobeType::SpecularReflection : LobeType::Transmission, Technique::SheetSingle);
}

std::optional<BsdfSample> sampleTechnique(const BsdfClosure& closure, Technique technique, float uSplit, Sampler& sampler, Sampler& walk) {
    const glm::vec3& wo = closure.wo;
    const glm::vec3 mirror(-wo.x, -wo.y, wo.z);
    switch (technique) {
        case Technique::Fuzz:
            return weighSample(closure, glm::transpose(closure.toFuzz) * sampleFuzz(closure.fuzz, sampler.next2D()), LobeType::SpecularReflection,
                               technique);
        case Technique::CoatSingle: {
            const glm::vec3 wi = coatMirror(closure);
            return deltaSample(closure, wi, coatMirrorValue(closure, wi), technique, LobeType::SpecularReflection);
        }
        case Technique::CoatWalk:
            return walkInterface(closure, closure.coat, closure.toCoat, closure.coatWeight, false, technique, walk);
        case Technique::MetalSingle: {
            const ConductorSlab& slab = closure.metal;
            if (isSmooth(slab.alpha.x)) {
                return deltaSample(closure, mirror, metalMirrorValue(closure, mirror), technique, LobeType::SpecularReflection);
            }
            const std::optional<glm::vec3> wi = sampleConductorSingle(slab, wo, sampler.next2D());
            return wi ? weighSample(closure, *wi, LobeType::SpecularReflection, technique) : std::nullopt;
        }
        case Technique::MetalMulti:
            return weighSample(closure, sampleConductorMulti(closure.metal, sampler.next2D()), LobeType::SpecularReflection, technique);
        case Technique::DielectricSingle: {
            const DielectricSlab& slab = closure.dielectric;
            if (isSmooth(slab.alpha.x)) {
                return deltaSample(closure, mirror, dielectricMirrorValue(closure, mirror), technique, LobeType::SpecularReflection);
            }
            const std::optional<InterfaceSample> sample = sampleDielectricSingle(slab, wo, sampler.next2D(), uSplit);
            if (!sample) {
                return std::nullopt;
            }
            return weighSample(closure, sample->wi, sample->refracted ? LobeType::Transmission : LobeType::SpecularReflection, technique);
        }
        case Technique::DielectricRefract: {
            const glm::vec3 wt = refracted(closure);
            return deltaSample(closure, wt, refractionValue(closure, wt), technique, LobeType::Transmission);
        }
        case Technique::DielectricWalk:
            return walkInterface(closure, closure.dielectric, glm::mat3(1.0F), closure.dielectricWeight, true, technique, walk);
        case Technique::Diffuse:
            return weighSample(closure, sampleDiffuse(closure.diffuse, sampler.next2D()), LobeType::Diffuse, technique);
        case Technique::SheetSingle:
            return sampleSheetSingle(closure, uSplit, sampler);
        case Technique::SheetMulti: {
            const glm::vec3 side = throughWall(sampleConductorMulti(closure.sheet.lobe, sampler.next2D()), uSplit, closure.sheet.reflectShare);
            return weighSample(closure, side, side.z > 0.0F ? LobeType::SpecularReflection : LobeType::Transmission, technique);
        }
        case Technique::DiffuseSubsurface: {
            const glm::vec3 side = throughWall(sampleDiffuse(closure.subsurface, sampler.next2D()), uSplit, closure.subsurfaceReflectShare);
            return weighSample(closure, side, side.z > 0.0F ? LobeType::Diffuse : LobeType::Transmission, technique);
        }
        case Technique::Count:
            break;
    }
    return std::nullopt;
}

}  // namespace

// Malley's method, a uniform disk point lifted to the hemisphere (PBR 4th ed. 13.6.3). External for the AO lane, where the pdf cancels.
glm::vec3 sampleCosineHemisphere(glm::vec2 u) {
    const float r = std::sqrt(u.x);
    const float phi = 2.0F * kPi * u.y;
    return {r * std::cos(phi), r * std::sin(phi), std::sqrt(std::max(0.0F, 1.0F - u.x))};
}

// Cauchy n(lambda) = A + B/lambda^2, (A,B) from (n_d, V_d); V_d infinite, dispersion scale 0, gives B = 0 and the index itself.
float cauchyIor(float iorD, float abbe, float lambdaNm) {
    const float b = (iorD - 1.0F) / (abbe * ((1.0F / (kLambdaFNm * kLambdaFNm)) - (1.0F / (kLambdaCNm * kLambdaCNm))));
    const float a = iorD - (b / (kLambdaDNm * kLambdaDNm));
    return a + (b / (lambdaNm * lambdaNm));
}

float indexAt(const BulkIndex& index, std::optional<float> heroNm) {
    if (!heroNm.has_value()) {
        return index.ior;
    }
    if (index.measured != nullptr) {
        return sampleTabulated(*index.measured, *heroNm);
    }
    // A zero transmission_dispersion_scale is V_d infinite, no dispersion, whatever the Abbe number.
    const float ior = index.ior;
    if (index.dispersionScale == 0.0F) {
        return ior;
    }
    // V_d's least value keeping the longest wavelength's index on its side of the surround (the spec allows V_d = 0, unbounded dispersion).
    constexpr auto longest = static_cast<float>(cie::kLambdaMaxNm);
    const float leastAbbe = ((1.0F / (kLambdaDNm * kLambdaDNm)) - (1.0F / (longest * longest))) /
                            ((1.0F / (kLambdaFNm * kLambdaFNm)) - (1.0F / (kLambdaCNm * kLambdaCNm)));
    const float abbe = std::max(index.abbeNumber / index.dispersionScale, leastAbbe);
    // A medium rarer than its surround disperses as its reciprocal, the denser side, so short wavelengths still bend the most.
    const float dense = cauchyIor(std::max(ior, 1.0F / ior), abbe, *heroNm);
    return ior >= 1.0F ? dense : 1.0F / dense;
}

float modulatedIor(const OpenPbrInputs<Constant>& inputs, std::optional<float> heroNm) {
    return refractiveRatio(bulkIndexOf(inputs), inputs.specularWeight, heroNm, 1.0F);
}

float refractiveRatio(const BulkIndex& index, float specularWeight, std::optional<float> heroNm, float ambientIor) {
    return modulatedRatio(indexAt(index, heroNm) / ambientIor, specularWeight);
}

SampledSpectrum deltaValue(const BsdfClosure& closure, bool refract) {
    if (refract) {
        return massOf(closure, Technique::DielectricRefract) > 0.0F ? refractionValue(closure, refracted(closure)) : SampledSpectrum(0.0F);
    }
    const glm::vec3 mirror(-closure.wo.x, -closure.wo.y, closure.wo.z);
    SampledSpectrum value(0.0F);
    if (massOf(closure, Technique::CoatSingle) > 0.0F) {
        value += coatMirrorValue(closure, coatMirror(closure));
    }
    if (massOf(closure, Technique::MetalSingle) > 0.0F) {
        value += metalMirrorValue(closure, mirror);
    }
    if (massOf(closure, Technique::DielectricSingle) > 0.0F) {
        value += dielectricMirrorValue(closure, mirror);
    }
    return value;
}

float deltaOdds(const BsdfClosure& closure, bool refract) {
    return refract ? massOf(closure, Technique::DielectricRefract)
                   : massOf(closure, Technique::CoatSingle) + massOf(closure, Technique::MetalSingle) + massOf(closure, Technique::DielectricSingle);
}

SampledSpectrum coatTransmittance(const SampledSpectrum& coatColor, float coatIor, float mu) {
    // Past the coat's critical cosine (coat_ior < 1) no ray refracts in: mu_t = 0 and the exponent's limit is exact.
    const float muT = std::sqrt(std::max(1.0F - ((1.0F - (mu * mu)) / (coatIor * coatIor)), 0.0F));
    return pow(coatColor, SampledSpectrum(0.5F / muT));
}

namespace {

// The coat's authored properties and its frame, before its slab is built.
void setCoat(BsdfClosure& closure, const OpenPbrInputs<Spectral>& inputs, const glm::vec3& coatNormalLocal, const glm::vec3& coatTangentLocal,
             float layerSign) {
    closure.coatColor = inputs.coatColor;
    closure.coatIor = inputs.coatIor;
    closure.coatRoughness = inputs.coatRoughness;
    closure.coatAnisotropy = inputs.coatRoughnessAnisotropy;
    // The coat frame crosses wo's mirror, every coat cosine the unmirrored one; a thin wall's coat faces wo from either side.
    const auto mirrored = [&](const glm::vec3& v) { return glm::vec3(v.x, v.y, v.z * layerSign); };
    closure.toCoat = toFrameAlong(mirrored(coatNormalLocal), mirrored(coatTangentLocal));
}

// The fuzz's roughness and frame, before its slab is built.
void setFuzz(BsdfClosure& closure, const OpenPbrInputs<Spectral>& inputs, const glm::vec3& coatNormalLocal, float layerSign) {
    // OpenPBR's fuzz normal, lerp(base, coat, C), normalised, crossing the same mirror as the coat.
    const glm::vec3 normal = glm::normalize(glm::vec3(0.0F, 0.0F, 1.0F) + (closure.coatWeight * (coatNormalLocal - glm::vec3(0.0F, 0.0F, 1.0F))));
    closure.toFuzz = toFrameAbout(glm::vec3(normal.x, normal.y, normal.z * layerSign));
    closure.fuzzRoughness = inputs.fuzzRoughness;
}

// Each technique's mass is its energy at wo over the total; a massless technique is never drawn, and a black vertex draws nothing.
void normaliseMasses(BsdfClosure& closure) {
    float total = 0.0F;
    for (const float mass : closure.mass) {
        total += mass;
    }
    const float inverseTotal = total > 0.0F ? 1.0F / total : 0.0F;
    for (float& mass : closure.mass) {
        mass *= inverseTotal;
    }
}

}  // namespace

BsdfClosure makeBsdfClosure(const OpenPbrInputs<Spectral>& authored, const glm::vec3& woLocal, const SampledSpectrum& wavelengthNm,
                            std::optional<int> heroLane, const glm::vec3& coatNormalLocal, const glm::vec3& coatTangentLocal,
                            float ambientIor) {
    const OpenPbrInputs<Spectral> inputs = relativeTo(authored, ambientIor);
    BsdfClosure closure;
    closure.sign = woLocal.z >= 0.0F ? 1.0F : -1.0F;
    closure.wo = glm::vec3(woLocal.x, woLocal.y, woLocal.z * closure.sign);
    closure.thinWalled = inputs.geometryThinWalled;
    closure.exiting = closure.sign < 0.0F && hasInterior(inputs);
    closure.metalWeight = inputs.baseMetalness;
    closure.dielectricWeight = (1.0F - inputs.baseMetalness) * (closure.thinWalled ? 1.0F - inputs.transmissionWeight : 1.0F);
    const SampledSpectrum baseAlbedo = inputs.baseWeight * inputs.baseColor;
    // A thin wall transmits undeviated, so the hero wavelength disperses nothing there.
    const std::optional<float> hero = closure.thinWalled || !heroLane ? std::nullopt : std::optional(wavelengthNm[*heroLane]);
    const FilmLayer film = filmOf(inputs, wavelengthNm, ambientIor);
    // eta_s, the base's coat-aware index ratio to the ambient before specular_weight modulates it: darkening's F_s reads it.
    float specularRatio = indexAt(bulkIndexOf(inputs), hero) / ambientIor;
    const float ior = modulatedRatio(specularRatio, inputs.specularWeight);
    float roughness = inputs.specularRoughness;
    float fresnelIor = ior;
    closure.coatWeight = inputs.coatWeight;
    // Coat and fuzz lie on the outside, past the base from within; a thin wall has no within, so they face wo on either side.
    const float layerSign = closure.thinWalled ? 1.0F : closure.sign;
    if (closure.coatWeight > 0.0F) {
        setCoat(closure, inputs, coatNormalLocal, coatTangentLocal, layerSign);
        // OpenPBR's coat roughens the base, r' = lerp(r, min(1, r^4 + 2 r_c^4)^(1/4), C): the coat's blur crossed twice, in alpha^2.
        const float r2 = roughness * roughness;
        const float rc2 = inputs.coatRoughness * inputs.coatRoughness;
        roughness = lerp1(roughness, std::sqrt(std::sqrt(std::min(1.0F, (r2 * r2) + (2.0F * rc2 * rc2)))), closure.coatWeight);
        // Under the coat the base meets n_c, its Fresnel ratio n_b/n_c, inverted where n_c > n_b so no TIR appears; the bend is unchanged.
        const float base = specularRatio;
        const float coated = inputs.coatIor > base ? inputs.coatIor / base : base / inputs.coatIor;
        specularRatio = lerp1(base, coated, closure.coatWeight);
        fresnelIor = modulatedRatio(specularRatio, inputs.specularWeight);
    }
    closure.baseAlpha = alphaForRoughness(roughness, inputs.specularRoughnessAnisotropy);
    if (closure.metalWeight > 0.0F) {
        addMetal(closure, inputs, film, baseAlbedo, roughness);
    }
    if (closure.dielectricWeight > 0.0F) {
        addDielectric(closure, inputs, film, baseAlbedo, roughness, ior, fresnelIor);
    }
    if (closure.thinWalled && inputs.baseMetalness < 1.0F && inputs.transmissionWeight > 0.0F) {
        addSheet(closure, inputs, film, roughness, ior, fresnelIor);
    }
    closure.fuzzWeight = inputs.fuzzWeight;
    if (closure.fuzzWeight > 0.0F) {
        setFuzz(closure, inputs, coatNormalLocal, layerSign);
    }
    if (closure.coatWeight > 0.0F && !closure.exiting) {
        addCoat(closure, inputs, film, baseAlbedo, roughness, ior, fresnelIor, specularRatio);
        // The base's selection masses at its weight toward wo: selection only, so one scalar serves reflection and refraction alike.
        const float baseScale = channelMean(underCoat(closure, glm::vec3(-closure.wo.x, -closure.wo.y, closure.wo.z)));
        for (std::size_t t = static_cast<std::size_t>(Technique::MetalSingle); t < kTechniqueCount; ++t) {
            closure.mass[t] *= baseScale;
        }
    }
    if (closure.fuzzWeight > 0.0F && !closure.exiting) {
        addFuzz(closure, inputs);
    }
    normaliseMasses(closure);
    return closure;
}

BsdfEval evaluateBsdfSplit(const BsdfClosure& closure, const glm::vec3& wiLocal, Sampler& walk) {
    return evaluateSlabs(closure, glm::vec3(wiLocal.x, wiLocal.y, wiLocal.z * closure.sign), nullptr, &walk).eval;
}

BsdfEval evaluateClosedForm(const BsdfClosure& closure, const glm::vec3& wiLocal) {
    const SlabEval slabs = evaluateSlabs(closure, glm::vec3(wiLocal.x, wiLocal.y, wiLocal.z * closure.sign), nullptr, nullptr);
    return {slabs.eval.diffuse, slabs.eval.specular, slabs.eval.transmission, slabs.closedForm.pdf};
}

BsdfEval evaluateClosedTechniques(const BsdfClosure& closure, const glm::vec3& wiLocal) {
    return evaluateSlabs(closure, glm::vec3(wiLocal.x, wiLocal.y, wiLocal.z * closure.sign), nullptr, nullptr).closedForm;
}

float walkTableError(const BsdfClosure& closure) {
    float variance = 0.0F;
    // The interface weighs a diffuse or subsurface base by 1 - E_spec(wo); a coat its base by its own albedo, read at wo here.
    if (closure.dielectricWeight > 0.0F && channelMean(closure.diffuseWeight + closure.subsurfaceWeight) > 0.0F) {
        const float error = multiReflectError(closure.dielectric, closure.wo);
        variance += error * error;
    }
    const glm::vec3 coatWo = closure.toCoat * closure.wo;
    if (closure.coatWeight > 0.0F && coatWo.z > 0.0F) {
        const float error = multiReflectError(closure.coat, coatWo);
        variance += error * error;
    }
    return std::sqrt(variance);
}

float pdfBsdf(const BsdfClosure& closure, const glm::vec3& wiLocal) {
    return evaluateSlabs(closure, glm::vec3(wiLocal.x, wiLocal.y, wiLocal.z * closure.sign), nullptr, nullptr).eval.pdf;
}

SampledSpectrum passThrough(const BsdfClosure& closure) {
    if (!(massOf(closure, Technique::SheetSingle) > 0.0F) || !isSmooth(closure.sheet.lobe.alpha.x)) {
        return SampledSpectrum(0.0F);
    }
    const glm::vec3 through = -closure.wo;
    return closure.sheet.transmit * underFuzz(closure, through) * underCoat(closure, through);
}

namespace {

// The admitted technique whose cumulative mass first exceeds u, u uniform on their total: past it in float, the last drawable.
template <typename Admits>
std::optional<BsdfSample> sampleAdmitted(const BsdfClosure& closure, float u, const Admits& admits, Sampler& sampler, Sampler& walk) {
    float below = 0.0F;
    float chosenBelow = 0.0F;
    std::optional<std::size_t> chosen;
    for (std::size_t t = 0; t < kTechniqueCount; ++t) {
        if (!(closure.mass[t] > 0.0F) || !admits(t)) {
            continue;
        }
        chosen = t;
        chosenBelow = below;
        if (u < below + closure.mass[t]) {
            break;
        }
        below += closure.mass[t];
    }
    if (!chosen) {
        return std::nullopt;
    }
    // u's position within the chosen mass is uniform on [0,1): the interface's facet split reuses it rather than drawing a dimension.
    const float uSplit = std::min((u - chosenBelow) / closure.mass[*chosen], 1.0F);
    return sampleTechnique(closure, static_cast<Technique>(*chosen), uSplit, sampler, walk);
}

}  // namespace

std::optional<BsdfSample> sampleBsdf(const BsdfClosure& closure, Sampler& sampler, Sampler& walk) {
    return sampleAdmitted(closure, sampler.next1D(), [](std::size_t) { return true; }, sampler, walk);
}

namespace {

// The base slabs' reflected Fresnel at cosTheta, each at its mix weight: metal F82 and tinted dielectric.
SampledSpectrum baseFresnel(const BsdfClosure& closure, float cosTheta) {
    SampledSpectrum fresnel(0.0F);
    if (closure.metalWeight > 0.0F) {
        const ConductorSlab& slab = closure.metal;
        fresnel += closure.metalWeight * conductorFresnel(slab, cosTheta);
    }
    if (closure.dielectricWeight > 0.0F) {
        const DielectricSlab& slab = closure.dielectric;
        fresnel += slab.tint * closure.dielectricWeight * interfaceFresnel(slab, cosTheta);
    }
    if (massOf(closure, Technique::SheetSingle) + massOf(closure, Technique::SheetMulti) > 0.0F) {
        const SheetSlab& sheet = closure.sheet;
        fresnel += sheet.interfaces.tint * sheet.weight * sheetLadder(sheet.interfaces, cosTheta).reflect;
    }
    return fresnel;
}

// A slab's visible facet cosine dot(wo, h) for one VNDF draw; the macro normal's own when smooth, where the distribution is a delta.
float facetCosine(const glm::vec3& wo, const glm::vec2& alpha, glm::vec2 u) {
    // Clamped for rounding at a grazing visible facet: fresnelDielectric reads a negative cosine as the other side of the interface.
    return isSmooth(alpha.x) ? wo.z : std::max(glm::dot(wo, sampleVisibleNormal(wo, alpha, u)), 0.0F);
}

}  // namespace

SampledSpectrum fresnelAtViewAngle(const BsdfClosure& closure, float cosTheta) {
    const glm::vec3 mirror(-closure.wo.x, -closure.wo.y, closure.wo.z);
    SampledSpectrum fresnel = underCoat(closure, mirror) * baseFresnel(closure, cosTheta);
    if (massOf(closure, Technique::CoatSingle) > 0.0F) {
        fresnel += SampledSpectrum(closure.coatWeight * fresnelDielectric(cosTheta, 1.0F, closure.coatIor));
    }
    return underFuzz(closure, mirror) * fresnel;
}

SampledSpectrum fresnelAtMicrofacet(const BsdfClosure& closure, glm::vec2 u) {
    const glm::vec3 mirror(-closure.wo.x, -closure.wo.y, closure.wo.z);
    SampledSpectrum fresnel = underCoat(closure, mirror) * baseFresnel(closure, facetCosine(closure.wo, closure.baseAlpha, u));
    if (massOf(closure, Technique::CoatSingle) > 0.0F) {
        const float cosine = facetCosine(closure.toCoat * closure.wo, closure.coat.alpha, u);
        fresnel += SampledSpectrum(closure.coatWeight * fresnelDielectric(cosine, 1.0F, closure.coatIor));
    }
    return underFuzz(closure, mirror) * fresnel;
}

namespace {

enum class Facet { Perturbed, Wall };

// The medium w lies in, by omega_g's side: +1 above, -1 below; the microsurface it meets is the one on that side.
float mediumOf(const NormalMappedBsdf& bsdf, const glm::vec3& w) { return std::copysign(1.0F, glm::dot(w, bsdf.geometric)); }

// w mirrored by the wall, a plane mirror, so the mapping is its own inverse and preserves solid angle.
glm::vec3 offWall(const NormalMappedBsdf& bsdf, const glm::vec3& w) { return w - ((2.0F * glm::dot(w, bsdf.wall)) * bsdf.wall); }

// The unmasked share of a facet's projection toward w (eq. 13), the facets' areas a_p, a_t (eq. 8) on w's sigma side.
float masking(const NormalMappedBsdf& bsdf, const glm::vec3& w, Facet facet, float sigma) {
    const float perturbed = std::max(sigma * w.z, 0.0F) / bsdf.cosP;
    const float wall = std::max(sigma * glm::dot(w, bsdf.wall), 0.0F) * bsdf.sinP / bsdf.cosP;
    if (!((facet == Facet::Perturbed ? perturbed : wall) > 0.0F)) {
        return 0.0F;
    }
    return std::clamp(sigma * glm::dot(w, bsdf.geometric) / (perturbed + wall), 0.0F, 1.0F);
}

// A facet closure's lobes at w, weighted: reflection's if w stays in the vertex's medium, else transmission's; filed by wo's side.
void accumulate(BsdfEval& eval, const BsdfEval& lobes, float weight, bool atVertex, bool overall) {
    if (!overall) {
        eval.transmission += weight * (atVertex ? lobes.diffuse + lobes.specular : lobes.transmission);
    } else if (atVertex) {
        eval.diffuse += weight * lobes.diffuse;
        eval.specular += weight * lobes.specular;
    } else {
        eval.specular += weight * lobes.transmission;  // twice across the sheet: back on wo's side, as the walk's draw names it
    }
    eval.pdf += weight * lobes.pdf;
}

// eval += weight * terms by lobe, the density by pdfWeight: lambda for a first-vertex branch, zero for the walk's later orders.
void addScaled(BsdfEval& eval, const BsdfEval& terms, const SampledSpectrum& weight, float pdfWeight) {
    eval.diffuse += weight * terms.diffuse;
    eval.specular += weight * terms.specular;
    eval.transmission += weight * terms.transmission;
    eval.pdf += pdfWeight * terms.pdf;
}

// A facet closure's lobes at w and the whole mixture's density, the walks' 2+ orders given a walk; and the closed-form techniques' alone.
SlabEval lobesAt(const BsdfClosure& closure, const glm::vec3& w, Sampler* walk) {
    return evaluateSlabs(closure, glm::vec3(w.x, w.y, w.z * closure.sign), nullptr, walk);
}

// Both of lobesAt's evaluations, weighted alike.
void accumulate(SlabEval& eval, const SlabEval& lobes, float weight, bool atVertex, bool overall) {
    accumulate(eval.eval, lobes.eval, weight, atVertex, overall);
    accumulate(eval.closedForm, lobes.closedForm, weight, atVertex, overall);
    eval.diffusePdf += atVertex && overall ? weight * lobes.diffusePdf : 0.0F;
    eval.multi += weight * lobes.multi;
}

// A facet vertex met in medium sigma, its exits toward w: directly, or off the wall after the facet's ray along w's mirror is masked.
SlabEval exitsAt(const NormalMappedBsdf& bsdf, const BsdfClosure& closure, float sigma, const glm::vec3& w, Sampler* walk) {
    SlabEval eval{};
    const float exit = mediumOf(bsdf, w);
    const bool atVertex = exit == sigma;
    const bool overall = exit == bsdf.side;
    if (const float maskFacet = masking(bsdf, w, Facet::Perturbed, exit); maskFacet > 0.0F) {
        accumulate(eval, lobesAt(closure, w, walk), maskFacet, atVertex, overall);
    }
    if (const float maskWall = masking(bsdf, w, Facet::Wall, exit); maskWall > 0.0F) {
        const glm::vec3 mirrored = offWall(bsdf, w);
        if (const float odds = (1.0F - masking(bsdf, mirrored, Facet::Perturbed, exit)) * maskWall; odds > 0.0F) {
            accumulate(eval, lobesAt(closure, mirrored, walk), odds, atVertex, overall);
        }
    }
    return eval;
}

// One leg of the walk from a facet vertex: the facet's draw, then an exit off the facet, an exit off the wall, or a return to the facet.
struct Leg {
    BsdfSample drawn;
    glm::vec3 direction;  // the exit when escaped, else the ray the wall sends back to the facet
    bool escaped;
    bool direct;          // left off the facet without meeting the wall
};

// Draws from closure and walks the ray to its next event; sigma and weight carry the ray's medium and throughput across the leg.
std::optional<Leg> leave(const NormalMappedBsdf& bsdf, const BsdfClosure& closure, float& sigma, SampledSpectrum& weight, Sampler& draw,
                         Sampler& walk) {
    const std::optional<BsdfSample> drawn = sampleBsdf(closure, draw, walk);
    if (!drawn) {
        return std::nullopt;
    }
    // A draw across the facet's plane is a transmission lobe's and moves the ray to the far medium; any other is a reflection's.
    const bool crossed = (drawn->wiLocal.z > 0.0F) != (closure.sign > 0.0F);
    weight *= crossed ? drawn->transmitWeight : drawn->throughputWeight - drawn->transmitWeight;
    sigma = crossed ? -sigma : sigma;
    const float maskFacet = masking(bsdf, drawn->wiLocal, Facet::Perturbed, sigma);
    if (maskFacet == 1.0F || (maskFacet > 0.0F && walk.next1D() < maskFacet)) {
        return Leg{*drawn, drawn->wiLocal, true, true};
    }
    const glm::vec3 mirrored = offWall(bsdf, drawn->wiLocal);
    const float maskWall = masking(bsdf, mirrored, Facet::Wall, sigma);
    return Leg{*drawn, mirrored, maskWall == 1.0F || (maskWall > 0.0F && walk.next1D() < maskWall), false};
}

// The facet met again along the wall's ray: its closure toward the reversed ray.
BsdfClosure returnedTo(const NormalMappedBsdf& bsdf, const glm::vec3& direction) {
    if (!bsdf.inputs) {
        throw std::logic_error("returnedTo: an unperturbed BSDF has no wall to return from");
    }
    return makeBsdfClosure(*bsdf.inputs, -direction, bsdf.wavelengthNm, bsdf.heroLane, bsdf.coatNormal, bsdf.coatTangent, bsdf.ambientIor);
}

// Eq. 23 and the t-p-t exit, every lobe and the closed-form techniques' alone, each facet's share of wo's projection its weight.
SlabEval firstScattering(const NormalMappedBsdf& bsdf, const glm::vec3& wiLocal, Sampler* walk) {
    if (!bsdf.perturbed) {
        return lobesAt(bsdf.facet, wiLocal, walk);
    }
    SlabEval eval{};
    const auto add = [&](const SlabEval& exits, float lambda) {
        addScaled(eval.eval, exits.eval, SampledSpectrum(lambda), lambda);
        addScaled(eval.closedForm, exits.closedForm, SampledSpectrum(lambda), lambda);
        eval.diffusePdf += lambda * exits.diffusePdf;
        eval.multi += lambda * exits.multi;
    };
    if (bsdf.lambdaP > 0.0F) {
        add(exitsAt(bsdf, bsdf.facet, bsdf.side, wiLocal, walk), bsdf.lambdaP);
    }
    if (bsdf.viaWall) {
        add(exitsAt(bsdf, *bsdf.viaWall, bsdf.side, wiLocal, walk), bsdf.lambdaT);
    }
    return eval;
}

}  // namespace

BsdfEval evaluateFirstScattering(const NormalMappedBsdf& bsdf, const glm::vec3& wiLocal, Sampler* walk) {
    return firstScattering(bsdf, wiLocal, walk).eval;
}

NormalMappedBsdf makeNormalMappedBsdf(const OpenPbrInputs<Spectral>& inputs, const glm::vec3& woLocal, std::optional<glm::vec3> geometricLocal,
                                      const SampledSpectrum& wavelengthNm, std::optional<int> heroLane, const glm::vec3& coatNormalLocal,
                                      const glm::vec3& coatTangentLocal, float ambientIor) {
    const auto closureAt = [&](const glm::vec3& wo) {
        return makeBsdfClosure(inputs, wo, wavelengthNm, heroLane, coatNormalLocal, coatTangentLocal, ambientIor);
    };
    if (!geometricLocal) {
        return {.facet = closureAt(woLocal)};  // built in place: a closure is 2 KB to clear and copy
    }
    NormalMappedBsdf bsdf;
    bsdf.perturbed = true;
    bsdf.inputs = inputs;
    bsdf.wavelengthNm = wavelengthNm;
    bsdf.heroLane = heroLane;
    bsdf.coatNormal = coatNormalLocal;
    bsdf.coatTangent = coatTangentLocal;
    bsdf.ambientIor = ambientIor;
    bsdf.geometric = *geometricLocal;
    bsdf.cosP = bsdf.geometric.z;
    const glm::vec3 tilt = glm::vec3(0.0F, 0.0F, 1.0F) - (bsdf.cosP * bsdf.geometric);
    bsdf.sinP = glm::length(tilt);
    // An untilted facet has a wall of no area, any direction across omega_g serving; past 90 degrees no microsurface exists.
    bsdf.wall = bsdf.sinP > 0.0F ? -tilt / bsdf.sinP : glm::vec3(1.0F, 0.0F, 0.0F);
    if (!(bsdf.cosP > 0.0F)) {
        return bsdf;
    }
    bsdf.side = mediumOf(bsdf, woLocal);
    const float perturbed = std::max(bsdf.side * woLocal.z, 0.0F);
    const float wall = std::max(bsdf.side * glm::dot(woLocal, bsdf.wall), 0.0F) * bsdf.sinP;
    if (!(perturbed + wall > 0.0F)) {
        return bsdf;
    }
    bsdf.lambdaP = perturbed / (perturbed + wall);
    bsdf.lambdaT = wall / (perturbed + wall);
    if (bsdf.lambdaP > 0.0F) {
        bsdf.facet = closureAt(woLocal);
    }
    if (bsdf.lambdaT > 0.0F) {
        bsdf.viaWall = closureAt(offWall(bsdf, woLocal));
    }
    return bsdf;
}

bool scatters(const NormalMappedBsdf& bsdf) {
    return bsdf.perturbed ? (bsdf.lambdaP > 0.0F && scatters(bsdf.facet)) || (bsdf.viaWall && scatters(*bsdf.viaWall))
                          : scatters(bsdf.facet);
}

bool transmits(const NormalMappedBsdf& bsdf) {
    return bsdf.perturbed ? (bsdf.lambdaP > 0.0F && transmits(bsdf.facet)) || (bsdf.viaWall && transmits(*bsdf.viaWall))
                          : transmits(bsdf.facet);
}

// Along -wo exactly only the facet-first walk's direct escape: the wall turns every other undeviated ray aside.
SampledSpectrum passThrough(const NormalMappedBsdf& bsdf) {
    if (!bsdf.perturbed) {
        return passThrough(bsdf.facet);
    }
    if (!(bsdf.lambdaP > 0.0F)) {
        return SampledSpectrum(0.0F);
    }
    const glm::vec3 through = -bsdf.facet.wo * glm::vec3(1.0F, 1.0F, bsdf.facet.sign);
    return (bsdf.lambdaP * masking(bsdf, through, Facet::Perturbed, -bsdf.side)) * passThrough(bsdf.facet);
}

namespace {

// All orders toward wiLocal, later ones resumed from revisit, appended to orders if given; null lobes omits interface walks' 2+ orders.
BsdfEval walkedOrders(const NormalMappedBsdf& bsdf, const glm::vec3& wiLocal, const std::optional<WalkVertex>& revisit, Sampler& legs,
                      Sampler* lobes, std::vector<WalkOrder>* orders) {
    const SlabEval first = firstScattering(bsdf, wiLocal, lobes);
    BsdfEval eval = first.eval;
    if (orders != nullptr) {
        orders->push_back({first.eval, first.closedForm, SampledSpectrum(1.0F), first.diffusePdf, first.multi});
    }
    if (!revisit) {
        return eval;
    }
    // The later orders: each facet vertex the walk returns to adds its exits toward wiLocal, weighted by its throughput.
    float sigma = revisit->sigma;
    SampledSpectrum weight = revisit->weight;
    glm::vec3 direction = revisit->direction;
    while (true) {
        const BsdfClosure vertex = returnedTo(bsdf, direction);
        const SlabEval exits = exitsAt(bsdf, vertex, sigma, wiLocal, lobes);
        addScaled(eval, exits.eval, weight, 0.0F);
        if (orders != nullptr) {
            orders->push_back({exits.eval, exits.closedForm, weight, exits.diffusePdf, exits.multi});
        }
        const std::optional<Leg> leg = leave(bsdf, vertex, sigma, weight, legs, legs);
        if (!leg || leg->escaped || weight == SampledSpectrum(0.0F)) {
            return eval;
        }
        direction = leg->direction;
    }
}

}  // namespace

BsdfEval evaluateBsdfSplit(const NormalMappedBsdf& bsdf, const glm::vec3& wiLocal, const std::optional<WalkVertex>& revisit,
                           Sampler& walk) {
    return walkedOrders(bsdf, wiLocal, revisit, walk, &walk, nullptr);
}

BsdfEval evaluateForLight(const NormalMappedBsdf& bsdf, const glm::vec3& wiLocal, const std::optional<WalkVertex>& revisit, Sampler legs,
                          Sampler& walk, std::vector<WalkOrder>& orders) {
    return walkedOrders(bsdf, wiLocal, revisit, legs, &walk, &orders);
}

void closedFormOrders(const NormalMappedBsdf& bsdf, const glm::vec3& wiLocal, const std::optional<WalkVertex>& revisit, Sampler& legs,
                      std::vector<WalkOrder>& orders) {
    static_cast<void>(walkedOrders(bsdf, wiLocal, revisit, legs, nullptr, &orders));
}

SampledSpectrum expectedOrders(std::span<const WalkOrder> orders, bool farSide, float lightPdf, const ContinuationMix& mix) {
    SampledSpectrum expected(0.0F);
    for (const WalkOrder& order : orders) {
        const SampledSpectrum exits = farSide ? order.exits.transmission : order.exits.diffuse + order.exits.specular;
        expected += order.weight * (exits + order.multi) * powerHeuristic(lightPdf, mix.density(order.exits.pdf, order.closed.pdf));
    }
    return expected;
}

BsdfEval weighOrders(std::span<const WalkOrder> orders, float lightPdf, const ContinuationMix& mix) {
    BsdfEval weighted{};
    for (const WalkOrder& order : orders) {
        addScaled(weighted, order.exits, order.weight * powerHeuristic(lightPdf, mix.density(order.exits.pdf, order.closed.pdf)), 0.0F);
    }
    return weighted;
}

BsdfEval weighGuidedOrders(std::span<const WalkOrder> orders, const ContinuationMix& mix, float lightPdf) {
    BsdfEval weighted{};
    for (const WalkOrder& order : orders) {
        if (order.closed.pdf > 0.0F) {
            // One-sample MIS weighs no closed share apart, so the closed group's own mixture density is density(closed.pdf).
            const float share = powerHeuristic(mix.density(order.exits.pdf), lightPdf) / mix.density(order.closed.pdf);
            addScaled(weighted, order.closed, order.weight * share, 0.0F);
        }
    }
    return weighted;
}

float diffuseOdds(std::span<const WalkOrder> orders) {
    float diffuse = 0.0F;
    float closed = 0.0F;
    for (const WalkOrder& order : orders) {
        const float reach = channelMean(order.weight);  // the walk's throughput to the order stands in for its odds of exiting there
        diffuse += reach * order.diffusePdf;
        closed += reach * order.closed.pdf;
    }
    return closed > 0.0F ? diffuse / closed : 0.0F;
}

namespace {

// A technique weighSample weighs, by the closed forms' density: not a delta (the smooth mirrors and refraction) nor a Smith walk.
bool drawsClosedForm(const BsdfClosure& closure, Technique technique) {
    switch (technique) {
        case Technique::CoatSingle:
        case Technique::CoatWalk:
        case Technique::DielectricRefract:
        case Technique::DielectricWalk:
            return false;
        case Technique::MetalSingle:
            return !isSmooth(closure.metal.alpha.x);
        case Technique::DielectricSingle:
            return !isSmooth(closure.dielectric.alpha.x);
        case Technique::SheetSingle:
            return !isSmooth(closure.sheet.lobe.alpha.x);
        default:
            return true;
    }
}

float closedFormShare(const BsdfClosure& closure) {
    float total = 0.0F;
    float closed = 0.0F;
    for (std::size_t t = 0; t < kTechniqueCount; ++t) {
        total += closure.mass[t];
        if (drawsClosedForm(closure, static_cast<Technique>(t))) {
            closed += closure.mass[t];
        }
    }
    return total > 0.0F ? closed / total : 0.0F;
}

}  // namespace

// The microsurface's walk meets each facet first by its projected share, any function of the vertex being valid selection odds.
float closedFormShare(const NormalMappedBsdf& bsdf) {
    if (!bsdf.perturbed) {
        return closedFormShare(bsdf.facet);
    }
    return (bsdf.lambdaP > 0.0F ? bsdf.lambdaP * closedFormShare(bsdf.facet) : 0.0F) +
           (bsdf.viaWall ? bsdf.lambdaT * closedFormShare(*bsdf.viaWall) : 0.0F);
}

WalkOrder firstOrder(const NormalMappedBsdf& bsdf, const glm::vec3& wiLocal) {
    const SlabEval first = firstScattering(bsdf, wiLocal, nullptr);
    return {first.eval, first.closedForm, SampledSpectrum(1.0F), first.diffusePdf, first.multi};
}

std::optional<BsdfSample> sampleTechniqueGroup(const NormalMappedBsdf& bsdf, bool closedForm, Sampler& sampler, Sampler& walk) {
    const BsdfClosure& closure = bsdf.facet;
    const auto admits = [&](std::size_t t) { return drawsClosedForm(closure, static_cast<Technique>(t)) == closedForm; };
    float total = 0.0F;
    for (std::size_t t = 0; t < kTechniqueCount; ++t) {
        total += admits(t) ? closure.mass[t] : 0.0F;
    }
    // Each technique's odds stay its mass: the group's, then its share within it, so every estimate keeps its own weight.
    return total > 0.0F ? sampleAdmitted(closure, sampler.next1D() * total, admits, sampler, walk) : std::nullopt;
}

// Algorithm 2: the first facet by lambda, then facet draws until the ray escapes the facet or the wall; weight is the walk's throughput.
std::optional<BsdfSample> sampleBsdf(const NormalMappedBsdf& bsdf, Sampler& sampler, Sampler& walk, std::optional<WalkVertex>& revisit) {
    revisit.reset();
    if (!bsdf.perturbed) {
        return sampleBsdf(bsdf.facet, sampler, walk);
    }
    if (!(bsdf.lambdaP + bsdf.lambdaT > 0.0F)) {
        return std::nullopt;
    }
    const bool wallFirst = bsdf.viaWall && !(bsdf.lambdaP > 0.0F && sampler.next1D() < bsdf.lambdaP);
    float sigma = bsdf.side;
    SampledSpectrum weight(1.0F);
    std::optional<Leg> leg = leave(bsdf, wallFirst ? *bsdf.viaWall : bsdf.facet, sigma, weight, sampler, walk);
    // Only the facet-first walk's direct escape along -wo is the null vertex passThrough counts; a later exit there is a plain delta.
    const bool passesThrough = leg && leg->drawn.passThrough && !wallFirst && leg->direct;
    if (leg && !leg->escaped && weight != SampledSpectrum(0.0F)) {
        revisit = WalkVertex{leg->direction, sigma, weight};
    }
    std::optional<BsdfClosure> vertex;  // the facet vertex the exit leg left, past the first
    float vertexSigma = sigma;
    while (leg && !leg->escaped && weight != SampledSpectrum(0.0F)) {
        vertex = returnedTo(bsdf, leg->direction);
        vertexSigma = sigma;
        leg = leave(bsdf, *vertex, sigma, weight, walk, walk);
    }
    if (!leg || weight == SampledSpectrum(0.0F)) {
        return std::nullopt;
    }
    const glm::vec3 wi = leg->direction;
    const bool reflected = sigma == bsdf.side;
    const LobeType last = leg->drawn.type == LobeType::Transmission ? LobeType::SpecularReflection : leg->drawn.type;
    const LobeType type = reflected ? last : LobeType::Transmission;
    const SampledSpectrum transmitted = reflected ? SampledSpectrum(0.0F) : weight;
    // NEE weighs each vertex's exits against that vertex's exit density, so a smooth exit leg has none to share whatever came before.
    if (leg->drawn.delta) {
        return BsdfSample{wi, weight, transmitted, type, 0.0F, true, passesThrough};
    }
    const SlabEval exits = vertex ? exitsAt(bsdf, *vertex, vertexSigma, wi, nullptr) : firstScattering(bsdf, wi, nullptr);
    // A closed-form exit leg's density is its vertex's closed-form exits', the group a guided draw of that order joins.
    return BsdfSample{wi, weight, transmitted, type, exits.eval.pdf, false, false, leg->drawn.lobePdf, false,
                      leg->drawn.closedPdf > 0.0F ? exits.closedForm.pdf : 0.0F};
}

SampledSpectrum fresnelAtMicrofacet(const NormalMappedBsdf& bsdf, glm::vec2 u) {
    if (!bsdf.perturbed) {
        return fresnelAtMicrofacet(bsdf.facet, u);
    }
    SampledSpectrum fresnel(0.0F);
    if (bsdf.lambdaP > 0.0F) {
        fresnel += bsdf.lambdaP * fresnelAtMicrofacet(bsdf.facet, u);
    }
    if (bsdf.viaWall) {
        fresnel += bsdf.lambdaT * fresnelAtMicrofacet(*bsdf.viaWall, u);
    }
    return fresnel;
}

}  // namespace pathtracer::scene
