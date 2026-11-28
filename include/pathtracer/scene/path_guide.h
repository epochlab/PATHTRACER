#pragma once

#include <memory>

namespace pathtracer::scene {

// Open PGL's device, field and sample storage, defined in src/scene/guide_field.h so no Open PGL header reaches a consumer.
struct GuideField;

// Path guiding's incident radiance (Vorba et al. 2014; Open PGL, Ruppert et al. 2020), learned from one accumulation's own passes.
class PathGuide {
public:
    PathGuide();
    ~PathGuide();
    PathGuide(const PathGuide&) = delete;
    PathGuide& operator=(const PathGuide&) = delete;

    // Forgets the field: a new accumulation learns from its own passes only, so each image depends on its request alone.
    void reset();
    [[nodiscard]] GuideField& field() { return *field_; }

private:
    std::unique_ptr<GuideField> field_;
};

}  // namespace pathtracer::scene
