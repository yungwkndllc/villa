#include <vc_object_store/geometry/SurfaceIndex.hpp>
#include <vc_object_store/geometry/TriangleDistance.hpp>
#include "vc_object_store/geometry/Geometry.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
namespace vc::object_links {
namespace {
// The box around a query that a quad must reach to be within its tolerance.
struct Reach {
    cv::Vec3f low, high;
};

Reach reachOf(const cv::Vec3f& world, float tolerance)
{
    Reach reach;
    for (int axis = 0; axis < 3; ++axis) {
        // Round outwards to allow float triangle arithmetic at large world coordinates.
        const float slack = 8 * std::numeric_limits<float>::epsilon() * (std::abs(world[axis]) + tolerance + 1.f);
        reach.low[axis] = world[axis] - tolerance - slack;
        reach.high[axis] = world[axis] + tolerance + slack;
    }
    return reach;
}

struct Best {
    GridHit hit;
    float distanceSquared = INFINITY;
};

// Searches the quads of the 8 x 8 tile at (row, col). The first of equally near
// hits wins, so callers visit the tiles of a surface in row-major order.
template <class Valid>
void searchTile(const cv::Mat_<cv::Vec3f>& points, const Valid& valid, int row, int col,
                const cv::Vec3f& world, float tolerance, const Reach& reach, Best& best)
{
    const auto& [low, high] = reach;
    for (int r = row; r < std::min(row + 8, points.rows - 1); ++r) {
        for (int c = col; c < std::min(col + 8, points.cols - 1); ++c) {
            const auto a = points(r, c), b = points(r, c + 1);
            const auto d = points(r + 1, c), e = points(r + 1, c + 1);
            bool outside = false;
            for (int axis = 0; axis < 3; ++axis) {
                outside |= (a[axis] < low[axis] && b[axis] < low[axis] &&
                            d[axis] < low[axis] && e[axis] < low[axis]) ||
                           (a[axis] > high[axis] && b[axis] > high[axis] &&
                            d[axis] > high[axis] && e[axis] > high[axis]);
            }
            if (outside || !valid(r, c) || !valid(r, c + 1) || !valid(r + 1, c) || !valid(r + 1, c + 1)) continue;
            for (int t = 0; t < 2; ++t) {
                const auto hit = t ? objects::detail::closestPointOnTriangle(world, b, e, d)
                                   : objects::detail::closestPointOnTriangle(world, a, b, d);
                if (!std::isfinite(hit.distSq) || hit.distSq > tolerance * tolerance) continue;
                if (hit.distSq >= best.distanceSquared) continue;
                const float u = std::clamp(t ? hit.bary[0] + hit.bary[1] : hit.bary[1], 0.f, 1.f);
                const float v = std::clamp(t ? hit.bary[1] + hit.bary[2] : hit.bary[2], 0.f, 1.f);
                best = {GridHit{{c + u, r + v}, std::sqrt(hit.distSq), {c, r}}, hit.distSq};
            }
        }
    }
}
} // namespace

std::optional<GridHit> locateOnGrid(const cv::Mat_<cv::Vec3f>& points, const cv::Vec3f& world, float tolerance)
{
    if (!(tolerance >= 0) || !std::isfinite(tolerance)) return {};
    for (int axis = 0; axis < 3; ++axis)
        if (!std::isfinite(world[axis])) return {};
    if (points.rows < 2 || points.cols < 2) return {};
    const Reach reach = reachOf(world, tolerance);
    const auto valid = [&](int row, int col) {
        const auto& p = points(row, col);
        return p != cv::Vec3f(-1.f, -1.f, -1.f) && std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
    };
    // One bit per side of the box that a vertex lies beyond. A tile whose vertices
    // all lie beyond the same side has no quad within reach.
    std::vector<std::uint8_t> beyond(points.cols), tiles((points.cols - 1 + 7) / 8);
    Best best;
    for (int row = 0; row + 1 < points.rows; row += 8) {
        std::fill(tiles.begin(), tiles.end(), std::uint8_t{0xff});
        for (int r = row; r < std::min(row + 9, points.rows); ++r) {
            const float* p = points.ptr<float>(r);
            const float lx = reach.low[0], ly = reach.low[1], lz = reach.low[2];
            const float hx = reach.high[0], hy = reach.high[1], hz = reach.high[2];
            for (int c = 0; c < points.cols; ++c) {
                const float x = p[3 * c], y = p[3 * c + 1], z = p[3 * c + 2];
                beyond[c] = std::uint8_t((x < lx) | (x > hx) << 1 | (y < ly) << 2 | (y > hy) << 3 | (z < lz) << 4 | (z > hz) << 5);
            }
            for (std::size_t t = 0; t < tiles.size(); ++t)
                for (int c = int(t) * 8; c < std::min(int(t) * 8 + 9, points.cols); ++c) tiles[t] &= beyond[c];
        }
        for (std::size_t t = 0; t < tiles.size(); ++t)
            if (!tiles[t]) searchTile(points, valid, row, int(t) * 8, world, tolerance, reach, best);
    }
    if (!std::isfinite(best.distanceSquared)) return {};
    return best.hit;
}

void SurfaceIndex::rebuild(const std::vector<SurfacePtr>& surfaces)
{
    surfaces_ = surfaces;
    tiles_.clear();
    std::vector<objects::detail::BoundsIndex::Box> boxes;
    for (size_t i = 0; i < surfaces.size(); ++i) {
        const auto& points = surfaces[i]->rawPoints();
        for (int row = 0; row + 1 < points.rows; row += 8) {
            for (int col = 0; col + 1 < points.cols; col += 8) {
                objects::detail::BoundsIndex::Box box{INFINITY, INFINITY, INFINITY,
                                                     -INFINITY, -INFINITY, -INFINITY};
                for (int r = row; r < std::min(row + 9, points.rows); ++r) {
                    for (int c = col; c < std::min(col + 9, points.cols); ++c) {
                        const auto point = points(r, c);
                        if (!surfaces[i]->valid(r,c)) continue;
                        for (int axis = 0; axis < 3; ++axis) {
                            box[axis] = std::min(box[axis], double(point[axis]));
                            box[axis + 3] = std::max(box[axis + 3], double(point[axis]));
                        }
                    }
                }
                if (!std::isfinite(box[0])) continue;
                boxes.push_back(box);
                tiles_.push_back({i, row, col});
            }
        }
    }
    bounds_.build(std::move(boxes));
}

std::vector<SurfaceIndex::LookupResult> SurfaceIndex::locateAll(const PointQuery& query) const
{
    if (!(query.tolerance >= 0) || !std::isfinite(query.tolerance)) return {};
    for (int axis = 0; axis < 3; ++axis)
        if (!std::isfinite(query.worldPoint[axis])) return {};
    const Reach reach = reachOf(query.worldPoint, query.tolerance);
    objects::detail::BoundsIndex::Box box;
    for (int axis = 0; axis < 3; ++axis) {
        box[axis] = reach.low[axis];
        box[axis + 3] = reach.high[axis];
    }
    std::vector<size_t> candidates;
    bounds_.query(box, [&](size_t i) { candidates.push_back(i); });
    std::sort(candidates.begin(), candidates.end());
    std::map<size_t, Best> best;
    for (size_t index : candidates) {
        const auto& tile = tiles_[index];
        const auto& surface = surfaces_[tile.surface];
        if (query.surfaces.only && query.surfaces.only!=surface.get()) continue;
        if (query.surfaces.excludeRaw && query.surfaces.excludeRaw->contains(surface.get())) continue;
        if (query.surfaces.includeRaw && !query.surfaces.includeRaw->contains(surface.get())) continue;
        searchTile(surface->rawPoints(), [&](int r, int c) { return surface->valid(r, c); }, tile.row, tile.col,
                   query.worldPoint, query.tolerance, reach, best[tile.surface]);
    }
    std::vector<LookupResult> result;
    for (const auto& [id, found] : best)
        if (std::isfinite(found.distanceSquared))
            result.push_back({surfaces_[id], found.hit.grid, found.hit.distance, found.hit.cell});
    return result;
}

std::optional<SurfaceIndex::LookupResult> SurfaceIndex::locate(const PointQuery& query) const
{
    auto hits = locateAll(query);
    if (hits.empty()) return {};
    return *std::min_element(hits.begin(), hits.end(), [](const auto& a, const auto& b) {
        return a.distance < b.distance;
    });
}
} // namespace vc::object_links
