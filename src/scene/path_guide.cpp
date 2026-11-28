#include "pathtracer/scene/path_guide.h"

#include "guide_field.h"

namespace pathtracer::scene {

PathGuide::PathGuide() : field_(std::make_unique<GuideField>()) {}

PathGuide::~PathGuide() = default;

void PathGuide::reset() {
    field_->field.Reset();
    field_->storage.Clear();
    // A cancelled pass leaves its records unused: they belong to the accumulation being forgotten.
    for (GuideRecords& chunk : field_->chunks) {
        chunk.samples.clear();
        chunk.zeros.clear();
    }
}

void trainGuide(GuideField& guide) {
    for (GuideRecords& chunk : guide.chunks) {
        guide.storage.AddSamples(chunk.samples.data(), chunk.samples.size());
        guide.storage.AddZeroValueSamples(chunk.zeros.data(), chunk.zeros.size());
        chunk.samples.clear();
        chunk.zeros.clear();
    }
    guide.field.Update(guide.storage);
    guide.storage.Clear();
}

}  // namespace pathtracer::scene
