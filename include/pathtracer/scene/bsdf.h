#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include <glm/glm.hpp>

#include "pathtracer/scene/openpbr.h"
#include "pathtracer/scene/spectrum.h"
#include "pathtracer/scene/sampler.h"

namespace pathtracer::scene {

// Orthonormal shading basis, columns (tangent, bitangent, normal): frame * local is world, world * frame its transpose, local.
using ShadingFrame = glm::mat3;

// Which lobe sampleBsdf drew from; path_tracer.cpp buckets the transport AOVs by it.
enum class LobeType { Diffuse, SpecularReflection, Transmission };

struct BsdfSample {
    glm::vec3 wiLocal;            // sampled direction, local shading frame
    SampledSpectrum throughputWeight;  // the drawn technique's estimate of f(wi)*|cosThetaI| / pdf(wi): a walk's is its exit throughput
    SampledSpectrum transmitWeight;    // its transmission lobes' share: what a direction crossing the geometric surface carries
    LobeType type;
    // The density MIS weighs the draw by: pdfBsdf's for a closure, the exit vertex's for a normal-mapped walk; zero for a delta branch.
    float pdf;
    bool delta;  // a smooth reflection or refraction: no density for NEE to share, so MIS gives its continuation full weight
    bool passThrough = false;  // a smooth thin wall's undeviated transmission along -wo: a null vertex, the ray continues unchanged
    // The drawn lobe's own solid-angle density at wiLocal given its discrete branch, unscaled by selection mass: how narrow it is.
    float lobePdf = 0.0F;
    bool walked = false;  // an interface walk's exit: throughput its estimate, lobePdf its MIS proxy, no closed-form density
    // A closed-form technique's draw: those techniques' density at wiLocal, the group a guide's draw joins; 0 for a walk or a delta.
    float closedPdf = 0.0F;
};

// The BSDF's continuous lobes at one wi, cosine-weighted, f*|cos| about each lobe's own normal (Mitsuba 3's convention), by type.
struct BsdfEval {
    SampledSpectrum diffuse;
    SampledSpectrum specular;
    SampledSpectrum transmission;
    float pdf;
    [[nodiscard]] SampledSpectrum total() const { return diffuse + specular + transmission; }
};

// Veach 1997 eq. 9.13, beta 2: the MIS weight of the strategy with density own against one with density other.
[[nodiscard]] inline float powerHeuristic(float own, float other) {
    const float own2 = own * own;
    return own2 / (own2 + (other * other));
}

// A continuation's MIS density at a direction from the BSDF's whole and closed-form densities there: the BSDF's alone by default.
struct ContinuationMix {
    float bsdfShare = 1.0F;    // weight on the whole mixture's density: 1 - the guide's odds under one-sample MIS, else 1
    float closedShare = 0.0F;  // weight on the closed forms' density: -1/2 under RIS, which draws half their candidates from the guide
    float guidePdf = 0.0F;     // the guide's density at the direction times its share of the draws
    [[nodiscard]] float density(float bsdfPdf, float closedPdf = 0.0F) const {
        return (bsdfShare * bsdfPdf) + (closedShare * closedPdf) + guidePdf;
    }
};

// The four (roughness, anisotropy) rows of the anisotropic tables about one slab, each row's node alphas setting its azimuth axis.
struct AnisoRows {
    std::array<int, 4> row;
    std::array<float, 4> weight;
    std::array<glm::vec2, 4> alpha;
};

// OpenPBR's thin film over a base slab's Fresnel: weight 0 where absent or zero-thick; ambient-side index 1, or the coat's n_c with C.
struct FilmLayer {
    float weight = 0.0F;   // thin_film_weight, mixing the filmed and bare Fresnel
    float thicknessNm;
    float ior;             // thin_film_ior
    float coatWeight;      // the medium on the film's ambient side is a statistical mix of the ambient and the coat
    float coatIor;
    SampledSpectrum wavelengthNm;  // the path's lanes, at which the film interferes
    // A measured metal's complex index over the ambient's at the lanes; unmeasured, Gulbrandsen's estimate from its colours stands.
    bool measuredConductor = false;
    SampledSpectrum conductorEta;
    SampledSpectrum conductorKappa;
};

// OpenPBR's metal slab at one wo: GGX with the F82-tint Fresnel (Hoffman 2023) and its Kulla-Conty lobe (Kulla & Conty 2017).
struct ConductorSlab {
    float roughness;
    float anisotropy;      // specular_roughness_anisotropy, selecting the 4D tables over the isotropic ones
    AnisoRows rows;        // where anisotropy > 0, the tables' rows about (roughness, anisotropy), for the deficit at wi
    glm::vec2 alpha;       // (alpha_t, alpha_b) along the frame's tangent and bitangent
    SampledSpectrum f0;                // base_weight * base_color
    SampledSpectrum k;                 // F82's correction weight, fit so F(1/7) = specular_color * Schlick(1/7)
    float scale;           // specular_weight
    SampledSpectrum msTint;            // Kulla-Conty Fms per lane, the share of the single-scattering deficit surviving repeated bounces
    float msScaleWo;       // (1 - E(mu_o)) / (pi * (1 - Eavg)), the wo half of the Kulla-Conty lobe
    float singleEnergy;    // single-scattering albedo at wo, channel mean, the selection mass before weighting
    float multiEnergy;
    SampledSpectrum albedo;            // E(mu_o) per lane, single plus multiple scattering
    FilmLayer film;
    SampledSpectrum filmEta;           // the conductor's complex index under the film: measured, or Gulbrandsen 2014 from its colours
    SampledSpectrum filmKappa;
};

// An interface's single-scattering and 2+ order energies, each by what its exit side carries: its walk technique's mass by order.
struct WalkEnergy {
    float single;
    float multi;
    [[nodiscard]] float total() const { return single + multi; }
};

// A GGX dielectric interface at one wo (OpenPBR's specular slab): reflection, refraction, and the Smith walk's 2+ orders.
struct DielectricSlab {
    glm::vec2 alpha;       // (alpha_t, alpha_b) along the frame's tangent and bitangent
    float etaI;            // the media either side, wo's first: refraction bends by etaI/etaT
    float etaT;
    float fresnelEtaI;     // the ratio Fresnel and the escape tables read; OpenPBR's coat moves it toward n_b/n_c, not the bend
    float fresnelEtaT;
    bool deltaRefraction;  // smooth, or index-matched media: refraction is undeviated or Snell's, never a lobe
    SampledSpectrum tint;                // specular_color on reflection from above, white from inside
    float tintMean;
    // Of the light the interface transmits, the share leaving refracted: transmission_weight from above, 1 from inside, the rest diffuse.
    float refractWeight;
    SampledSpectrum transmitTint;        // transmission_color on the surface when transmission_depth is 0; white when the medium carries it
    SampledSpectrum reflectSingle;         // R_ss(mu_o), the film's through the kernel rule; F(mu_o) when smooth
    SampledSpectrum transmitSingle;  // T_ss(mu_o), a selection mass: 1 - F(mu_o) when smooth; undeviated, plus transmitted 2+ orders
    float multiReflect;      // the walk's 2+ order energy at mu_o leaving on wo's side, untinted (Heitz et al. 2016)
    float multiTransmit;     // the same leaving across the interface, before eta^2 and the transmission weights
    WalkEnergy energy;       // the four above under their tints and weights
    float roughness;         // the escape tables' coordinates: specular roughness and anisotropy, for their per-node errors
    float anisotropy;
    float etaSq;             // (etaI/etaT)^2, the radiance compression refraction carries
    FilmLayer film;
    float baseIor;           // the base's own index n_b, the film's substrate from outside and its incident medium from inside
    bool fromBase;           // wo inside the base: the film is met from below
};

// OpenPBR's diffuse slab at one wo: EON (Portsmouth, Kutz, Hill 2025) with its clipped-LTC/uniform sampling state.
struct DiffuseSlab {
    // From rho = base_weight * base_color: in albedo scaling OpenPBR states rho = C, no inversion to an observed albedo.
    SampledSpectrum singleScale;   // (rho / pi) * A_F, the FON single scatter's wi-free factor
    SampledSpectrum multiScaleWo;  // (rho_ms / pi) * max(eps, 1 - E_FON(mu_o)), the multiple-scattering lobe's wo half
    float multiNorm;               // 1 - avg E_FON, the lobe's normaliser
    float roughness;     // base_diffuse_roughness
    float uniformMix;    // the uniform hemisphere's share of the one-sample MIS, a function of mu_o and roughness alone
    glm::vec4 ltcM;      // clipped-LTC coefficients (a,b,c,d)
    glm::mat3 ltcBasisT; // the transposed LTC basis aligned to wo's azimuth
    float ltcS;          // the clipped LTC's normalisation
};

// A thin wall's two parallel faces (OpenPBR's thin-walled translucent base): what its ladder of internal reflections depends on.
struct SheetInterfaces {
    SampledSpectrum tint;          // specular_color, on reflection from the wall
    SampledSpectrum color;  // transmission_color, one crossing at normal incidence; transmission_depth has no meaning without an interior
    float fresnelIor;  // the facing face's Fresnel ratio, the coat's shift included
    float ior;         // the far face's ratio and the bend, specular_ior modulated by specular_weight
    FilmLayer film;    // on the facing face
};

// The translucent share of a thin wall at one wo: its ladder's albedos over a white GGX lobe, mirrored through the wall to transmit.
struct SheetSlab {
    SheetInterfaces interfaces;
    float weight;          // (1 - base_metalness) * transmission_weight
    ConductorSlab lobe;    // f0 = tint = 1: single plus Kulla-Conty scattering integrate to 1 at every mu_o
    SampledSpectrum reflect;           // weight * specular_color * R'(mu_o)
    SampledSpectrum transmit;          // weight * T'(mu_o)
    float reflectShare;    // mean(reflect) / mean(reflect + transmit): the side a draw from the lobe takes
};

// OpenPBR's fuzz slab at one wo: the volumetric SGGX sheen's LTC fit (Zeltner, Burley, Chiang 2022), in the fuzz frame.
struct FuzzSlab {
    SampledSpectrum color;           // fuzz_color, tinting the fuzz's own reflection alone
    float aInv;          // the LTC's inverse-matrix coefficients at (fuzz_roughness, mu_o)
    float bInv;
    float albedo;        // E_fuzz(mu_o), the sheen's directional albedo
    glm::mat3 basisT;    // to the LTC frame, wo's azimuth on +x
};

// One slab's sampling strategy; the closure's selection masses are indexed by it, so the order is the sample stream's contract.
enum class Technique : std::uint8_t {
    Fuzz,                    // the sheen LTC, sampled exactly
    CoatSingle,              // the smooth coat's mirror in its own frame
    CoatWalk,                // the rough coat's whole Smith walk in its own frame (Heitz et al. 2016), reflected exits alone
    MetalSingle,             // VNDF reflection, or the mirror when smooth
    MetalMulti,              // the Kulla-Conty lobe, drawn from kMsReflectDensity
    DielectricSingle,        // the smooth interface's mirror, or an index-matched rough one's VNDF reflection (Walter 2007)
    DielectricRefract,       // smooth or index-matched refraction, a delta
    DielectricWalk,          // the rough refracting interface's whole Smith walk (Heitz et al. 2016), leaving either side
    Diffuse,                 // EON
    SheetSingle,             // a thin wall's VNDF lobe, reflected or mirrored through it by side; the mirror or -wo when smooth
    SheetMulti,              // its Kulla-Conty lobe, reflected or mirrored through the wall
    DiffuseSubsurface,       // subsurface as an albedo-1 EON: a thin wall's, mirrored through it by g; a bulk's zero-MFP limit
    Count,
};
inline constexpr std::size_t kTechniqueCount = static_cast<std::size_t>(Technique::Count);

// One vertex's OpenPBR surface, layer(coat, mix(dielectric, metal, M)); a slab is read only where built, so unbuilt ones stay unwritten.
struct BsdfClosure {
    glm::vec3 wo;  // woLocal mirrored into the +z hemisphere, which every slab assumes
    float sign;    // the mirror that produced wo; wiLocal crosses it on the way in and the sampled wi on the way out
    bool exiting;  // wo inside a transmissive base: only its interface faces the ray, and only transmission crosses coat and fuzz
    bool thinWalled;  // geometry_thin_walled: no interior, so the wall is the same from either side and never exits
    glm::vec2 baseAlpha;  // the base slabs' one (alpha_t, alpha_b), specular_roughness after the coat's roughening
    // OpenPBR's fuzz over the coated base: fuzz_weight, its slab in its own frame, and 1 - F E_fuzz(wo), what passes beneath it.
    float fuzzWeight = 0.0F;
    glm::mat3 toFuzz;
    FuzzSlab fuzz;             // built where fuzzWeight > 0 and wo is outside
    float fuzzRoughness;
    float belowFuzz;
    // OpenPBR's coat: coat_weight of the surface, a dielectric slab in the frame toCoat takes the mirrored base frame to, x its tangent.
    float coatWeight = 0.0F;
    glm::mat3 toCoat;
    DielectricSlab coat;       // built where coatWeight > 0 and wo is outside
    SampledSpectrum coatColor;             // coat_color, the coat's squared normal-incidence transmittance
    float coatIor;
    float coatRoughness;
    float coatAnisotropy;
    // The base under the coat: reflection weighs baseBare + baseUnder * T(mu_i) under Delta, refraction transmitUnder under 1/(1 - E_b K).
    SampledSpectrum baseBare;
    SampledSpectrum baseUnder;
    SampledSpectrum transmitUnder;
    float metalWeight;        // base_metalness
    float dielectricWeight;   // the dielectric interface's share: 1 - base_metalness, times 1 - transmission_weight when thin-walled
    // OpenPBR's albedo scaling of the diffuse under the interface: (1 - M)(1 - T)(1 - S)(1 - E_spec(mu_o)), zero from inside.
    SampledSpectrum diffuseWeight{0.0F};
    ConductorSlab metal;        // built where metalWeight > 0
    DielectricSlab dielectric;  // built where dielectricWeight > 0
    DiffuseSlab diffuse;        // built where its selection mass is positive
    SheetSlab sheet;            // built where the thin wall's translucent share is positive
    // Subsurface as a surface lobe, (1 - M)(1 - T) S (1 - E_spec(mu_o)) subsurface_color: a thin wall's, or a bulk's gated channels.
    SampledSpectrum subsurfaceWeight{0.0F};
    float subsurfaceReflectShare;  // (1 - g)/2 on a thin wall, 1 for a bulk's limit
    DiffuseSlab subsurface;     // rho = 1, built where its selection mass is positive
    bool thinTransmission = false;  // a thin wall's sheet or subsurface transmits: light behind it reaches wo
    std::array<float, kTechniqueCount> mass{};  // selection probabilities: each technique's energy at wo over the total, or all zero
};

// Inputs at the lanes' wavelengths, wo, the lane dispersion committed to, the coat frame and the ambient index build it. No draws.
[[nodiscard]] BsdfClosure makeBsdfClosure(const OpenPbrInputs<Spectral>& inputs, const glm::vec3& woLocal, const SampledSpectrum& wavelengthNm,
                                          std::optional<int> heroLane = std::nullopt,
                                          const glm::vec3& coatNormalLocal = glm::vec3(0.0F, 0.0F, 1.0F),
                                          const glm::vec3& coatTangentLocal = glm::vec3(1.0F, 0.0F, 0.0F), float ambientIor = 1.0F);

// A vertex whose every strategy is massless has a zero BSDF: it can only emit, so neither NEE nor a continuation carries light from it.
[[nodiscard]] inline bool scatters(const BsdfClosure& closure) {
    for (const float mass : closure.mass) {
        if (mass > 0.0F) {
            return true;
        }
    }
    return false;
}

// Light behind the vertex reaches wo only through a refracting interface or a thin wall, so NEE samples the far side only here.
[[nodiscard]] inline bool transmits(const BsdfClosure& closure) {
    return (closure.dielectricWeight > 0.0F && closure.dielectric.refractWeight > 0.0F) || closure.thinTransmission;
}

// A smooth thin wall's undeviated transmission toward -wo, through fuzz, coat and sheet; zero for any other closure.
[[nodiscard]] SampledSpectrum passThrough(const BsdfClosure& closure);

// Schussler et al. 2017 to all orders (Algorithm 2) in the perturbed frame: facet +z and a mirror wall over the interpolated normal.
struct NormalMappedBsdf {
    bool perturbed = false;  // no normal or bump input: facet alone is the BSDF and every call forwards to it unchanged
    BsdfClosure facet{};     // at wo, the walk meeting the perturbed facet first; built where lambdaP > 0
    std::optional<BsdfClosure> viaWall{};  // at wo mirrored by the wall, the walk meeting the wall first; set exactly where lambdaT > 0
    glm::vec3 geometric{};   // omega_g
    glm::vec3 wall{};        // omega_t: perpendicular to omega_g, in the plane of omega_g and +z, against the facet's tilt
    float cosP = 0.0F;       // <omega_p, omega_g>
    float sinP = 0.0F;
    float side = 0.0F;       // sign <wo, omega_g>: seen from below, the microsurface is the point reflection of the one above
    float lambdaP = 0.0F;    // the facets' shares of wo's projected area (eq. 9)
    float lambdaT = 0.0F;
    // What the walk builds each later facet vertex from, at the direction the wall returns it along; set where perturbed.
    std::optional<OpenPbrInputs<Spectral>> inputs{};
    SampledSpectrum wavelengthNm{0.0F};
    std::optional<int> heroLane{};
    glm::vec3 coatNormal{};
    glm::vec3 coatTangent{};
    float ambientIor = 1.0F;
};

// Where a walk first returns to the facet, its Markov state: what NEE's estimate of the later orders resumes from.
struct WalkVertex {
    glm::vec3 direction;  // the ray the wall sends back to the facet
    float sigma;          // the medium it travels in, as mediumOf names it
    SampledSpectrum weight;           // the walk's throughput on arrival
};

// The closure at wo with geometricLocal, the interpolated normal in the perturbed frame, where a normal or bump input bends it.
[[nodiscard]] NormalMappedBsdf makeNormalMappedBsdf(const OpenPbrInputs<Spectral>& inputs, const glm::vec3& woLocal,
                                                    std::optional<glm::vec3> geometricLocal, const SampledSpectrum& wavelengthNm,
                                                    std::optional<int> heroLane,
                                                    const glm::vec3& coatNormalLocal, const glm::vec3& coatTangentLocal,
                                                    float ambientIor = 1.0F);

// The continuous lobes at wiLocal, split by transport type, the interfaces' 2+ orders an unbiased estimate drawn from walk.
[[nodiscard]] BsdfEval evaluateBsdfSplit(const BsdfClosure& closure, const glm::vec3& wiLocal, Sampler& walk);

// Every lobe but the interfaces' 2+ orders, deterministic, and the closed-form techniques' density, each scaled by its selection mass.
[[nodiscard]] BsdfEval evaluateClosedForm(const BsdfClosure& closure, const glm::vec3& wiLocal);

// The closed-form techniques' lobes alone and their density: a closed-form draw's throughput is exactly their ratio.
[[nodiscard]] BsdfEval evaluateClosedTechniques(const BsdfClosure& closure, const glm::vec3& wiLocal);

// multiReflect's standard error at wo: independent per-node errors through the read's weights, sqrt(sum w^2 sigma^2), both tables.
[[nodiscard]] float multiReflectError(const DielectricSlab& slab, const glm::vec3& wo);

// The walk tables' standard error in the 2+ reflection this closure's albedo scaling reads at wo: base interface and coat, in quadrature.
[[nodiscard]] float walkTableError(const BsdfClosure& closure);

// The whole mixture's density at wiLocal, the walks' by their proxy: the MIS density every estimator of this closure shares.
[[nodiscard]] float pdfBsdf(const BsdfClosure& closure, const glm::vec3& wiLocal);

// Selects a technique by its mass and draws from it, a walk technique's path on walk; MIS over the closed forms (Veach 1997 9.2.4).
[[nodiscard]] std::optional<BsdfSample> sampleBsdf(const BsdfClosure& closure, Sampler& sampler, Sampler& walk);

// The microsurface's forms, components by omega_g's side; walk draws the escapes, later vertices and the evaluation's higher orders.
[[nodiscard]] bool scatters(const NormalMappedBsdf& bsdf);
[[nodiscard]] bool transmits(const NormalMappedBsdf& bsdf);
[[nodiscard]] SampledSpectrum passThrough(const NormalMappedBsdf& bsdf);
// Eq. 23 and the t-p-t exit, facets' walks on walk or closed forms without; its pdf, the same either way, is the MIS density (sec. 7.3).
[[nodiscard]] BsdfEval evaluateFirstScattering(const NormalMappedBsdf& bsdf, const glm::vec3& wiLocal, Sampler* walk);
// The first scattering plus the later orders, resumed from a draw's revisit: unbiased, as the draw's first leg is the walk's own.
[[nodiscard]] BsdfEval evaluateBsdfSplit(const NormalMappedBsdf& bsdf, const glm::vec3& wiLocal, const std::optional<WalkVertex>& revisit,
                                         Sampler& walk);
// One facet vertex's exits toward a light and the walk's throughput reaching it; the first scattering's weight is 1.
struct WalkOrder {
    BsdfEval exits;
    BsdfEval closed;  // the closed-form techniques' exits alone and their density: what a guided draw estimates
    SampledSpectrum weight;
    float diffusePdf = 0.0F;  // the part of closed.pdf from techniques a draw names diffuse, on wo's side
    SampledSpectrum multi{0.0F};  // the interface walks' 2+ orders by energy over their MIS proxy's cosine lobe: a stand-in, no estimate
};
// evaluateBsdfSplit's value, each facet vertex's unweighted exits appended to orders for MIS; facet returns on legs, interfaces on walk.
[[nodiscard]] BsdfEval evaluateForLight(const NormalMappedBsdf& bsdf, const glm::vec3& wiLocal, const std::optional<WalkVertex>& revisit,
                                        Sampler legs, Sampler& walk, std::vector<WalkOrder>& orders);
// Veach 1997 ch. 9 at every facet vertex: each order's exits by powerHeuristic(lightPdf, mix.density(its densities)); pdf zero.
[[nodiscard]] BsdfEval weighOrders(std::span<const WalkOrder> orders, float lightPdf, const ContinuationMix& mix = {});
// evaluateForLight's orders with no interface walked: its exits lack their 2+ orders, which multi stands in for.
void closedFormOrders(const NormalMappedBsdf& bsdf, const glm::vec3& wiLocal, const std::optional<WalkVertex>& revisit, Sampler& legs,
                      std::vector<WalkOrder>& orders);
// weighOrders' value on one side from closedFormOrders, multi included: positive wherever evaluateForLight's is, as RIS's target must be.
[[nodiscard]] SampledSpectrum expectedOrders(std::span<const WalkOrder> orders, bool farSide, float lightPdf, const ContinuationMix& mix);
// A one-sample MIS guided draw per facet vertex: closed exits over mix.density(their density), by powerHeuristic against lightPdf.
[[nodiscard]] BsdfEval weighGuidedOrders(std::span<const WalkOrder> orders, const ContinuationMix& mix, float lightPdf);
// Herholz et al. 2025 eq. 24: the odds BSDF sampling names a reflected guided direction diffuse, its techniques' densities there.
[[nodiscard]] float diffuseOdds(std::span<const WalkOrder> orders);
// The closed-form techniques' selection mass: where f/pdf_mix <= f/(share pdf) bounds a guided draw; deltas have no density, walks a proxy.
[[nodiscard]] float closedFormShare(const NormalMappedBsdf& bsdf);
// The first scattering's order toward wiLocal, closed forms only for the interface walks: a guide candidate's value and densities.
[[nodiscard]] WalkOrder firstOrder(const NormalMappedBsdf& bsdf, const glm::vec3& wiLocal);
// An unperturbed closure's draw from its closed-form techniques or from the rest, each group's by its renormalised masses.
[[nodiscard]] std::optional<BsdfSample> sampleTechniqueGroup(const NormalMappedBsdf& bsdf, bool closedForm, Sampler& sampler, Sampler& walk);
// Algorithm 2 to termination, weighted by its throughput, pdf its exit vertex's, delta as its exit leg; revisit: its first facet return.
[[nodiscard]] std::optional<BsdfSample> sampleBsdf(const NormalMappedBsdf& bsdf, Sampler& sampler, Sampler& walk,
                                                   std::optional<WalkVertex>& revisit);
[[nodiscard]] SampledSpectrum fresnelAtMicrofacet(const NormalMappedBsdf& bsdf, glm::vec2 u);

// The slabs' reflected Fresnel at cosTheta = dot(h, wo), each at its layer and mix weight: coat, metal F82, tinted dielectric.
[[nodiscard]] SampledSpectrum fresnelAtViewAngle(const BsdfClosure& closure, float cosTheta);

// fresnelAtViewAngle at one VNDF half-vector (Dupuy & Benyoub 2023), per Walter 2007. One sample of E[F]: THE CALLER MUST AVERAGE.
[[nodiscard]] SampledSpectrum fresnelAtMicrofacet(const BsdfClosure& closure, glm::vec2 u);

// A bulk's index: specular_ior n_d with OpenPBR's Abbe dispersion, or a measured n(lambda) in that dispersion's place.
struct BulkIndex {
    float ior;              // specular_ior, n_d
    float abbeNumber;       // transmission_dispersion_abbe_number
    float dispersionScale;  // transmission_dispersion_scale
    const TabulatedSpectrum* measured;
};

template <template <typename> typename In>
[[nodiscard]] BulkIndex bulkIndexOf(const OpenPbrInputs<In>& inputs) {
    return {inputs.specularIor, inputs.transmissionDispersionAbbeNumber, inputs.transmissionDispersionScale, inputs.measured.specularIor};
}

// Whether wavelengths refract apart: a measured index always, an Abbe one at a positive scale.
[[nodiscard]] inline bool disperses(const BulkIndex& index) { return index.measured != nullptr || index.dispersionScale > 0.0F; }

// The index at the hero wavelength: measured, or Cauchy from V_d = abbe / scale; no hero or no dispersion, n_d. Bulks and ambients.
[[nodiscard]] float indexAt(const BulkIndex& index, std::optional<float> heroNm);

// The bulk dielectric's index ratio to ambientIor that makeBsdfClosure refracts by: indexAt, then specular_weight's modulation.
[[nodiscard]] float refractiveRatio(const BulkIndex& index, float specularWeight, std::optional<float> heroNm, float ambientIor);

// An all-delta closure's coefficient toward its Snell refraction (refract) or its mirror: each smooth lobe's value summed, f/delta.
[[nodiscard]] SampledSpectrum deltaValue(const BsdfClosure& closure, bool refract);
// The odds sampleBsdf draws that side's delta on an all-delta closure: its techniques' selection masses summed.
[[nodiscard]] float deltaOdds(const BsdfClosure& closure, bool refract);

// The dielectric's index ratio: the hero wavelength disperses specular_ior, specular_weight modulates it (OpenPBR's epsilon, eta').
[[nodiscard]] float modulatedIor(const OpenPbrInputs<Constant>& inputs, std::optional<float> heroNm);

// E_fuzz(mu) at fuzz_roughness, the sheen's directional albedo: what the fuzz reflects and so withholds from the layers beneath.
[[nodiscard]] float fuzzAlbedo(float roughness, float mu);

// The coat's one-pass transmittance at coat cosine mu: coat_color^(1/(2 mu_t)), mu_t refracted into the coat (OpenPBR).
[[nodiscard]] SampledSpectrum coatTransmittance(const SampledSpectrum& coatColor, float coatIor, float mu);

// Cosine-weighted hemisphere direction about +z, pdf = cos(theta)/pi. The AO lane relies on the pdf cancelling the cosine (Miller 1994).
[[nodiscard]] glm::vec3 sampleCosineHemisphere(glm::vec2 u);

// The metal's cosine-weighted average Fresnel 2*int_0^1 F82(mu)*mu dmu of the clamped F82, the Kulla-Conty tint input.
[[nodiscard]] SampledSpectrum metalFresnelAvg(const SampledSpectrum& f0, const SampledSpectrum& tint);

// The dielectric's 2*int_0^1 F(mu) mu dmu entering a medium of relative index eta, in closed form; 0 at eta = 1. The coat's E_F.
[[nodiscard]] float fresnelAverage(float eta);

// F82-split directional albedo E = F0*a + b - k*c and the deficit 1 - E, as (a, b, c, 1 - E), and the deficit's cosine-weighted mean.
[[nodiscard]] glm::vec4 directionalAlbedoSplit(float mu, float roughness);
[[nodiscard]] float averageAlbedoDeficit(float roughness);

// The grid those two index. mu is uniform in sqrt(mu), so never assume k/(res-1).
[[nodiscard]] glm::ivec2 albedoGridRes();
[[nodiscard]] float albedoGridRoughness(float index);
[[nodiscard]] float albedoGridMu(float index);

// Cauchy n(lambda) from (n_d, V_d) per OpenPBR's dispersion; V_d = transmission_dispersion_abbe_number / transmission_dispersion_scale.
[[nodiscard]] float cauchyIor(float iorD, float abbe, float lambdaNm);

}  // namespace pathtracer::scene
