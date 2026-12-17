#pragma once
#include <vc_object_store/geometry/SurfaceGrid.hpp>
#include <vc_object_store/geometry/BoundsIndex.hpp>
#include <memory>
#include <span>
#include <optional>
#include <unordered_set>
namespace vc::object_links {
// A position on an XYZ grid: grid (column, row), its distance, and the quad it lies in.
struct GridHit {
    cv::Vec2f grid;
    float distance;
    cv::Vec2i cell;
};
// The nearest position within `tolerance` of `world`, as SurfaceIndex::locate() finds it
// on a grid of these points ((-1,-1,-1) and nonfinite ones are invalid), in one pass over
// them. For one or a few queries, where building an index costs far more than it saves.
std::optional<GridHit> locateOnGrid(const cv::Mat_<cv::Vec3f>& points, const cv::Vec3f& world, float tolerance);

class SurfaceIndex {
public:
    using SurfacePtr=std::shared_ptr<SurfaceGrid>;
    struct SurfaceFilter {const std::unordered_set<SurfaceGrid*>* includeRaw=nullptr; const std::unordered_set<SurfaceGrid*>* excludeRaw=nullptr; SurfaceGrid* only=nullptr;};
    struct PointQuery {cv::Vec3f worldPoint;float tolerance=1;SurfaceFilter surfaces;};
    struct LookupResult {
        SurfacePtr surface;
        cv::Vec2f grid;
        float distance;
        // Winning quad (column, row). floor(grid) can name a different,
        // invalid quad when the closest point lies on a shared boundary.
        cv::Vec2i cell;
    };
    bool empty() const { return tiles_.empty(); }
    size_t tileCount() const { return tiles_.size(); }
    void rebuild(const std::vector<SurfacePtr>& surfaces);
    std::vector<LookupResult> locateAll(const PointQuery&) const;
    std::optional<LookupResult> locate(const PointQuery&) const;
    template<class Visitor> void locateAllBatch(std::span<const cv::Vec3f> points,float tolerance,
        const SurfaceFilter& surfaces,Visitor visitor) const {
        for(size_t i=0;i<points.size();++i)visitor(i,locateAll({points[i],tolerance,surfaces}));
    }
private:
    struct Tile {size_t surface;int row,col;};
    std::vector<SurfacePtr> surfaces_;
    std::vector<Tile> tiles_;
    objects::detail::BoundsIndex bounds_;
};
}
