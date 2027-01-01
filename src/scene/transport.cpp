#include "transport.h"

#include <cmath>
#include <limits>

#include "pathtracer/scene/shading_scene.h"

namespace pathtracer::scene {

namespace {

// The media's transmittance over the whole shadow ray, exact: its interior's in closed form, the VDB media's by regular tracking.
SampledSpectrum mediaTransmittance(const Ray& ray, const PassThroughScene& scene, const ShadowMedium& in, const SampledWavelengths& lambda,
                                   pathtracer::debug::ProfileTag* tag) {
    const SampledSpectrum interior = in.medium != nullptr ? transmittance(*in.medium, ray.tMax - ray.tMin) : SampledSpectrum(1.0F);
    if (scene.volumes.empty()) {
        return interior;
    }
    const pathtracer::debug::ProfileScope scope(tag, pathtracer::debug::Zone::VolumeTransmittance);
    return interior * scene.volumes.transmittance(ray, ray.tMin, ray.tMax, lambda);
}

}  // namespace

const MediumEntry* enclosingMedium(const std::vector<MediumEntry>& stack, int instance) {
    for (auto entry = stack.rbegin(); entry != stack.rend(); ++entry) {
        if (entry->instance != instance) {
            return &*entry;
        }
    }
    return nullptr;
}

float indexOf(const MediumEntry* entry, std::optional<float> heroNm) {
    return entry != nullptr ? indexAt(entry->index, heroNm) : 1.0F;
}

int drawLane(const SampledSpectrum& throughput, float u) {
    int lane = 0;
    float below = throughput[0];
    while (lane < kSpectrumSamples - 1 && u >= below) {
        below += throughput[++lane];
    }
    return lane;
}

std::vector<std::uint8_t> passThroughInstances(const std::vector<MeshInstance>& instances) {
    std::vector<std::uint8_t> may(instances.size());
    for (std::size_t i = 0; i < instances.size(); ++i) {
        const Material& material = instances[i].material;
        may[i] = !isConstant(material.geometryOpacity, 1.0F) ||
                 (material.geometryThinWalled && !isConstant(material.transmissionWeight, 0.0F));
    }
    return may;
}

NormalMappedBsdf closureAt(const Material& material, const ShadingTriangle& triangle, const ShadingVertex& shading,
                           const OpenPbrInputs<Spectral>& inputs, const ShadingFrame& frame, const glm::vec3& woWorld,
                           const SampledWavelengths& lambda, std::optional<int> heroLane, float ambientIor) {
    const ShadingFrame coatFrame = inputs.coatWeight > 0.0F ? buildShadingFrame(triangle, shading, material.geometryCoatNormal) : frame;
    const bool perturbed = material.geometryNormal.map || material.geometryNormal.height;
    return makeNormalMappedBsdf(inputs, woWorld * frame, perturbed ? std::optional(glm::normalize(shading.normal) * frame) : std::nullopt,
                                lambda.nm, heroLane, coatFrame[2] * frame, coatFrame[0] * frame, ambientIor);
}

SampledSpectrum transmittanceAlong(Ray ray, const PassThroughScene& scene, const SampledWavelengths& lambda, std::optional<int> heroLane,
                                   const ShadowMedium& in, std::uint64_t& shadowRays, pathtracer::debug::ProfileTag* tag) {
    const pathtracer::debug::ProfileScope scope(tag, pathtracer::debug::Zone::ShadowRays);
    if (!scene.any) {
        return scene.accel.occluded(ray) ? SampledSpectrum(0.0F) : mediaTransmittance(ray, scene, in, lambda, tag);
    }
    const Ray whole = ray;
    SampledSpectrum transmittance(1.0F);
    // Closest hit first, so each surface is met in order along the same ray: exact for presence and for an undeviated sheet.
    while (const std::optional<Hit> hit = scene.accel.intersect(ray)) {
        // A disk or sphere is a light's own surface, as opaque as any emitter.
        if (hit->shape >= 0) {
            return SampledSpectrum(0.0F);
        }
        const ShadingTriangle& triangle = scene.shadingTriangles[static_cast<std::size_t>(hit->triangleIndex)];
        const auto instance = static_cast<std::size_t>(triangle.instanceIndex);
        if (!scene.mayPassThrough[instance]) {
            return SampledSpectrum(0.0F);
        }
        const Material& material = scene.instances[instance].material;
        ShadingVertex shading = interpolateShading(triangle, hit->u, hit->v);
        const float opacity = opacityAt(material, shading.uv, {});
        SampledSpectrum crossing(1.0F - opacity);
        if (opacity > 0.0F) {
            shading.normal = viewAdaptedNormal(shading.normal, geometricNormalOf(triangle), -ray.dir);
            const OpenPbrInputs<Spectral> inputs = toSpectral(resolveInputs(material, shading.uv, {}, shading.colour), lambda);
            const ShadingFrame frame = buildShadingFrame(triangle, shading, material.geometryNormal);
            crossing += opacity * passThrough(closureAt(material, triangle, shading, inputs, frame, -ray.dir, lambda, heroLane, in.ior));
        }
        transmittance *= crossing;
        if (isBlack(transmittance)) {
            return transmittance;
        }
        ray.tMin = std::nextafter(hit->t, std::numeric_limits<float>::infinity());
        ++shadowRays;
    }
    return transmittance * mediaTransmittance(whole, scene, in, lambda, tag);
}

}  // namespace pathtracer::scene
