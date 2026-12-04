#pragma once

#include <memory>
#include <optional>

#include <glm/glm.hpp>

namespace pathtracer::scene {

// HEALPix (Gorski et al. 2005) through the official HEALPix C++ library: 12 faces of Nside^2 equal-area cells, Nside = 2^order.

// Highest order whose 12 * 4^order nested indices a float32 AOV holds exactly, below 2^24: order 10's 12.6 M cells.
inline constexpr int kMaxHealpixOrder = 10;

// Film side in faces: the HEALPix projection turned 45 degrees (Calabretta 2004, Fig. 2) is a staircase inside 5 x 5 faces.
inline constexpr int kHealpixFilmFaces = 5;

[[nodiscard]] constexpr int healpixNside(int order) {
    return 1 << order;
}

[[nodiscard]] constexpr int healpixCells(int order) {
    return 12 << (2 * order);
}

// Film side in pixels at which every pixel on a face is exactly one cell.
[[nodiscard]] constexpr int healpixFilmSide(int order) {
    return kHealpixFilmFaces * healpixNside(order);
}

// Point of base face `face` at xy in [0, 1]^2 from its south corner, x running north-east and y north-west (Gorski eqs 13-16).
struct HealpixPoint {
    int face;
    glm::vec2 xy;
};

// Unit direction in the camera frame (right, up, forward) by the library's xyf2loc: north pole up, phi = pi ahead, rising rightward.
[[nodiscard]] glm::vec3 healpixDirection(const HealpixPoint& point);

// d(direction)/d(x, y) in the camera frame from Calabretta 2004 eqs 9-10, finite at the poles where 1/sigma and sin(theta) cancel.
[[nodiscard]] glm::mat2x3 healpixDirPerXy(const HealpixPoint& point);

// healpixDirection's inverse for any non-zero direction: the library's order-29 cell, whose 2^-29 width is below float rounding.
[[nodiscard]] HealpixPoint healpixPoint(const glm::vec3& direction);

// Film point in faces, row 0 at the top: north face k sits at (k + 1, k), equatorial 4 + k at (k, k), south 8 + k at (k, k + 1).
[[nodiscard]] glm::vec2 healpixFilmPoint(const HealpixPoint& point);

// healpixFilmPoint's inverse on closed faces, a shared edge read on the right or lower face; nullopt in the 52% of the film off them.
[[nodiscard]] std::optional<HealpixPoint> healpixPointAt(glm::vec2 film);

// One order's nested grid: the library's Healpix_Base, behind a pointer so its headers stay out of every includer.
class HealpixGrid {
public:
    explicit HealpixGrid(int order);
    ~HealpixGrid();
    HealpixGrid(HealpixGrid&&) noexcept;
    HealpixGrid& operator=(HealpixGrid&&) noexcept;

    [[nodiscard]] int order() const { return order_; }

    // Nested index of the cell holding a non-zero camera-frame direction (vec2pix).
    [[nodiscard]] int nest(const glm::vec3& direction) const;

    // Unit centre direction of nested cell `nest` in the camera frame (pix2vec).
    [[nodiscard]] glm::vec3 centre(int nest) const;

    // Row-major texel of nested cell `nest` on the healpixFilmSide(order) square film.
    [[nodiscard]] int texel(int nest) const;

private:
    struct Base;
    int order_;
    std::unique_ptr<Base> base_;
};

}  // namespace pathtracer::scene
