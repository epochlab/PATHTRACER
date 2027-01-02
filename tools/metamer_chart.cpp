// Writes metameric pairs as a chart: each ColorChecker patch beside a mix of four others of the same colour under D65, apart under CIE A.

#include <array>
#include <charconv>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "colour_difference.h"
#include "pathtracer/config/spectral_data.h"
#include "pathtracer/scene/cie.h"

namespace {

namespace cie = pathtracer::scene::cie;
using pathtracer::config::ChartPatch;

// Parts summing to 1 of four patches: XYZ and that sum are four equations, so no fewer patches meet a colour in general.
struct Mix {
    std::array<std::size_t, 4> patches;
    glm::dvec4 parts;
    double split;  // CIEDE2000 from the patch it matches, under CIE A
};

// Every patch's XYZ under one light, and the perfect reflector's.
struct LitPatches {
    std::vector<glm::dvec3> xyz;
    glm::dvec3 white;
};

LitPatches lightPatches(const std::vector<ChartPatch>& patches, const cie::Spectrum& power) {
    LitPatches lit{{}, tools::colour::reflectedXyz(cie::kUnitSpectrum, power)};
    for (const ChartPatch& patch : patches) {
        lit.xyz.push_back(tools::colour::reflectedXyz(patch.reflectance, power));
    }
    return lit;
}

// The mix of four other patches with target's XYZ under the reference light and the largest colour difference from it under the test light.
std::optional<Mix> mateOf(std::size_t target, const LitPatches& reference, const LitPatches& test) {
    std::vector<std::size_t> others;
    for (std::size_t i = 0; i < reference.xyz.size(); ++i) {
        if (i != target) {
            others.push_back(i);
        }
    }
    const glm::dvec3 targetLab = tools::colour::lab(test.xyz[target], test.white);
    std::optional<Mix> best;
    for (std::size_t a = 0; a < others.size(); ++a) {
        for (std::size_t b = a + 1; b < others.size(); ++b) {
            for (std::size_t c = b + 1; c < others.size(); ++c) {
                for (std::size_t d = c + 1; d < others.size(); ++d) {
                    const std::array<std::size_t, 4> four{others[a], others[b], others[c], others[d]};
                    // The parts are target's barycentric coordinates in the four colours' tetrahedron, all positive inside it.
                    const glm::dvec3& origin = reference.xyz[four[0]];
                    const glm::dmat3 edges(reference.xyz[four[1]] - origin, reference.xyz[four[2]] - origin, reference.xyz[four[3]] - origin);
                    const glm::dvec3 along = glm::inverse(edges) * (reference.xyz[target] - origin);
                    const glm::dvec4 parts(1.0 - along.x - along.y - along.z, along);
                    // A flat tetrahedron's infinite or NaN coordinates fail here too: their sum is 1, so they cannot all be positive.
                    if (!glm::all(glm::greaterThan(parts, glm::dvec4(0.0)))) {
                        continue;
                    }
                    glm::dvec3 xyz(0.0);
                    for (int i = 0; i < 4; ++i) {
                        xyz += parts[i] * test.xyz[four[static_cast<std::size_t>(i)]];
                    }
                    const double split = tools::colour::deltaE2000(targetLab, tools::colour::lab(xyz, test.white));
                    if (!best || split > best->split) {
                        best = Mix{four, parts, split};
                    }
                }
            }
        }
    }
    return best;
}

cie::Spectrum mixedReflectance(const std::vector<ChartPatch>& patches, const Mix& mix) {
    cie::Spectrum mixed{};
    for (std::size_t w = 0; w < mixed.size(); ++w) {
        for (int i = 0; i < 4; ++i) {
            mixed[w] += mix.parts[i] * patches[mix.patches[static_cast<std::size_t>(i)]].reflectance[w];
        }
    }
    return mixed;
}

// One chart row, each value the shortest text that reads back to the same double.
void writeRow(std::ostream& out, const std::string& name, const cie::Spectrum& reflectance) {
    out << name;
    std::array<char, 32> text{};
    for (const double value : reflectance) {
        out << ',' << std::string_view(text.data(), std::to_chars(text.data(), text.data() + text.size(), value).ptr);
    }
    out << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    std::string outPath = ASSET_ROOT_DIR "/spectra/metamers.csv";
    if (argc == 3 && std::strcmp(argv[1], "--out") == 0) {
        outPath = argv[2];
    } else if (argc != 1) {
        std::cerr << "usage: metamer_chart [--out PATH]\n";
        return EXIT_FAILURE;
    }
    const auto patches = pathtracer::config::loadChartCsv(ASSET_ROOT_DIR "/spectra/colorchecker_babelcolor_average.csv", "metamer_chart");
    if (!patches) {
        return EXIT_FAILURE;
    }
    const LitPatches reference = lightPatches(*patches, tools::colour::illuminantD65());
    const LitPatches test = lightPatches(*patches, tools::colour::illuminantA());

    std::ofstream out(outPath);
    out << "# Metameric pairs by metamer_chart: each ColorChecker patch, then its mate, the same CIE 1931 XYZ under D65 by a different spectrum\n"
           "# A mate mixes four other patches, of every such mix the one furthest from its patch under CIE A; a patch no mix matches is left out\n"
           "# Reflectances are colorchecker_babelcolor_average.csv's on the CIE 1 nm grid\n"
           "patch";
    for (int i = 0; i < cie::kSampleCount; ++i) {
        out << ',' << cie::wavelengthNm(i);
    }
    out << '\n';
    for (std::size_t target = 0; target < patches->size(); ++target) {
        const ChartPatch& patch = (*patches)[target];
        const std::optional<Mix> mate = mateOf(target, reference, test);
        if (!mate) {
            continue;
        }
        std::array<char, 64> split{};
        std::snprintf(split.data(), split.size(), "CIEDE2000 %.2f under A, mate", mate->split);
        std::string recipe = patch.name + ": " + split.data();
        for (int i = 0; i < 4; ++i) {
            std::array<char, 16> part{};
            std::snprintf(part.data(), part.size(), "%.4f ", mate->parts[i]);
            recipe += std::string(i == 0 ? " " : " + ") + part.data() + (*patches)[mate->patches[static_cast<std::size_t>(i)]].name;
        }
        out << "# " << recipe << '\n';
        writeRow(out, patch.name, patch.reflectance);
        writeRow(out, patch.name + " mate", mixedReflectance(*patches, *mate));
        std::cout << "  " << recipe << '\n';
    }
    out.close();
    if (!out) {
        std::cerr << "metamer_chart: failed to write " << outPath << '\n';
        return EXIT_FAILURE;
    }
    std::cout << "metamer_chart: wrote " << outPath << '\n';
    return EXIT_SUCCESS;
}
