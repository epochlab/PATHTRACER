#pragma once

#include <vector>

#include <openpgl/cpp/OpenPGL.h>

#include "pathtracer/scene/path_guide.h"

namespace pathtracer::scene {

// One chunk's training data from one pass, in its texels' order: concatenated by chunk, the field's input is thread-count independent.
struct GuideRecords {
    std::vector<openpgl::cpp::SampleData> samples;
    std::vector<openpgl::cpp::ZeroValueSampleData> zeros;
};

// FieldConfig is neither copyable nor movable, so it is set in place before the field reads it: Open PGL's kd-tree of parallax-aware vMFs.
struct GuideConfig {
    openpgl::cpp::FieldConfig config;
    GuideConfig() { config.Init(PGL_SPATIAL_STRUCTURE_KDTREE, PGL_DIRECTIONAL_DISTRIBUTION_PARALLAX_AWARE_VMM, /*deterministic=*/true); }
};

struct GuideField {
    // NEON is 4 lanes wide; the field is read during a pass and updated between passes, when the path tracer's pool is idle.
    openpgl::cpp::Device device{PGL_DEVICE_TYPE_CPU_4};
    GuideConfig config;
    openpgl::cpp::Field field{&device, config.config};
    openpgl::cpp::SampleStorage storage;
    std::vector<GuideRecords> chunks;  // one per chunk of the current pass, kept so their buffers keep their capacity across passes
};

// One pass's records added in chunk order, then Open PGL's per-progression update; the storage is cleared for the next pass.
void trainGuide(GuideField& guide);

}  // namespace pathtracer::scene
