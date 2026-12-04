#include "pathtracer/scene/healpix.h"

#include <cmath>
#include <numbers>

#include "healpix_base.h"

namespace pathtracer::scene {

namespace {

// The library's continuous face map and its face table are protected: the extension surface Healpix_Base leaves to subclasses.
struct FaceMap : Healpix_Base {
    FaceMap() : Healpix_Base(0, NEST) {}
    using Healpix_Base::xyf2loc;
    using Healpix_Tables::jrll;
};

const FaceMap& faceMap() {
    static const FaceMap map;
    return map;
}

// The library's finest nested grid, order 29: its cells are 2^-29 of a face, so a cell's centre is a face point to float precision.
const Healpix_Base2& finestGrid() {
    static const Healpix_Base2 grid(Healpix_Base2::order_max, NEST);
    return grid;
}

// HEALPix frame (sin t cos p, sin t sin p, cos t) to camera (right, up, forward): -x ahead puts phi = pi there, rising to the right.
glm::vec3 toCamera(double x, double y, double z) {
    return {static_cast<float>(-y), static_cast<float>(z), static_cast<float>(-x)};
}

vec3 fromCamera(const glm::vec3& c) {
    return {-c.z, -c.x, c.y};
}

// The film origin of a face in faces: the 45-degree staircase of Calabretta 2004, Fig. 2.
glm::ivec2 faceOrigin(int face) {
    const int k = face % 4;
    switch (face / 4) {
        case 0:
            return {k + 1, k};
        case 1:
            return {k, k};
        default:
            return {k, k + 1};
    }
}

// The face whose film square is (column, row) in faces, faceOrigin's inverse; nullopt in the staircase's empty squares.
std::optional<int> faceAt(int column, int row) {
    if (row == column && column >= 0 && column < 4) {
        return 4 + column;
    }
    if (column == row + 1 && row >= 0 && row < 4) {
        return row;
    }
    if (row == column + 1 && column >= 0 && column < 4) {
        return 8 + column;
    }
    return std::nullopt;
}

}  // namespace

glm::vec3 healpixDirection(const HealpixPoint& point) {
    double z = 0.0;
    double phi = 0.0;
    double sine = 0.0;
    bool haveSine = false;
    faceMap().xyf2loc(point.xy.x, point.xy.y, point.face, z, phi, sine, haveSine);
    if (!haveSine) {
        sine = std::sqrt((1.0 - z) * (1.0 + z));
    }
    return toCamera(sine * std::cos(phi), sine * std::sin(phi), z);
}

glm::mat2x3 healpixDirPerXy(const HealpixPoint& point) {
    double z = 0.0;
    double phi = 0.0;
    double sine = 0.0;
    bool haveSine = false;
    faceMap().xyf2loc(point.xy.x, point.xy.y, point.face, z, phi, sine, haveSine);
    if (!haveSine) {
        sine = std::sqrt((1.0 - z) * (1.0 + z));
    }
    constexpr double kQuarterPi = 0.25 * std::numbers::pi;
    // Gorski eq 17 continued: the ring in faces from the north pole, a cap where it lies within one face of either pole.
    const double ring = FaceMap::jrll[point.face] - static_cast<double>(point.xy.x) - static_cast<double>(point.xy.y);
    // Per column: dz, d(sin theta) and sin(theta) d(phi), the triple that stays finite at the pole.
    double dz = 2.0 / 3.0;
    double dSine = -z * dz / sine;
    glm::dvec2 sineDPhi = sine * kQuarterPi * glm::dvec2(1.0, -1.0);
    if (ring < 1.0 || ring > 3.0) {
        // Calabretta eq 10: in the caps x scales by sigma = t and y by 1/sigma; sin(theta) = t q with q = sqrt((2 - t^2/3) / 3).
        const double sign = ring < 1.0 ? 1.0 : -1.0;
        const double t = ring < 1.0 ? ring : 4.0 - ring;
        const double q = std::sqrt((2.0 - ((t * t) / 3.0)) / 3.0);
        const double across = t > 0.0 ? static_cast<double>(point.xy.x - point.xy.y) / t : 0.0;
        dz = (2.0 / 3.0) * t;
        dSine = (-2.0 * z) / (3.0 * q);
        sineDPhi = q * kQuarterPi * glm::dvec2(1.0 + (sign * across), (sign * across) - 1.0);
    }
    const double cosPhi = std::cos(phi);
    const double sinPhi = std::sin(phi);
    const auto column = [&](double sineDphi) {
        return toCamera((dSine * cosPhi) - (sineDphi * sinPhi), (dSine * sinPhi) + (sineDphi * cosPhi), dz);
    };
    return {column(sineDPhi.x), column(sineDPhi.y)};
}

HealpixPoint healpixPoint(const glm::vec3& direction) {
    const Healpix_Base2& grid = finestGrid();
    int x = 0;
    int y = 0;
    int face = 0;
    grid.pix2xyf(grid.vec2pix(fromCamera(direction)), x, y, face);
    const auto nside = static_cast<double>(grid.Nside());
    return {face, glm::vec2(static_cast<float>((x + 0.5) / nside), static_cast<float>((y + 0.5) / nside))};
}

glm::vec2 healpixFilmPoint(const HealpixPoint& point) {
    const glm::vec2 origin(faceOrigin(point.face));
    return {origin.x + point.xy.x, origin.y + 1.0F - point.xy.y};
}

std::optional<HealpixPoint> healpixPointAt(glm::vec2 film) {
    const glm::vec2 square = glm::floor(film);
    // Faces are closed: a point exactly on a square's left or top edge also lies on the right or bottom edge of the face before it.
    for (const glm::vec2 step : {glm::vec2(0.0F), glm::vec2(-1.0F, 0.0F), glm::vec2(0.0F, -1.0F), glm::vec2(-1.0F)}) {
        if ((step.x < 0.0F && film.x != square.x) || (step.y < 0.0F && film.y != square.y)) {
            continue;
        }
        const glm::vec2 origin = square + step;
        if (const std::optional<int> face = faceAt(static_cast<int>(origin.x), static_cast<int>(origin.y))) {
            return HealpixPoint{*face, {film.x - origin.x, 1.0F - (film.y - origin.y)}};
        }
    }
    return std::nullopt;
}

struct HealpixGrid::Base : Healpix_Base {
    explicit Base(int order) : Healpix_Base(order, NEST) {}
};

HealpixGrid::HealpixGrid(int order) : order_(order), base_(std::make_unique<Base>(order)) {}
HealpixGrid::~HealpixGrid() = default;
HealpixGrid::HealpixGrid(HealpixGrid&&) noexcept = default;
HealpixGrid& HealpixGrid::operator=(HealpixGrid&&) noexcept = default;

int HealpixGrid::nest(const glm::vec3& direction) const {
    return base_->vec2pix(fromCamera(direction));
}

glm::vec3 HealpixGrid::centre(int nest) const {
    const vec3 centre = base_->pix2vec(nest);
    return toCamera(centre.x, centre.y, centre.z);
}

int HealpixGrid::texel(int nest) const {
    int x = 0;
    int y = 0;
    int face = 0;
    base_->pix2xyf(nest, x, y, face);
    const int nside = base_->Nside();
    const glm::ivec2 origin = faceOrigin(face) * nside;
    return ((origin.y + nside - 1 - y) * healpixFilmSide(order_)) + origin.x + x;
}

}  // namespace pathtracer::scene
