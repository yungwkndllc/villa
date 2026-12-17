#pragma once

#include <opencv2/core.hpp>

#include "vc/core/util/SheetWalk.hpp"

#include <array>
#include <cstdint>
#include <map>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

namespace vcr { class Array; }
namespace vcr::sheet_normal { struct CpuPatch; }

// CT sheet normals at world points, from the anisotropic structure tensor in
// vc_reader (sheet_normals, recipe ct-anisotropic-1-24-4-grid3-r48-v4).
// Legacy queries are rounded to a 3-voxel lattice and cached. Substep and
// streamline queries evaluate at their actual position. Thread-safe.
class SheetNormalField
{
public:
    // `volume`: the uint8 CT array whose indices (x, y, z) are the world coordinates.
    explicit SheetNormalField(std::shared_ptr<vcr::Array> volume);

    // Unit normal (unsigned) at the lattice point nearest `world`, or nothing
    // where the tensor is flat or ambiguous or the volume has no support.
    // continuous=true evaluates tensor weights at the exact world point,
    // without rounding the query; filtered patches are cached, not normals. The patch and gradient
    // sampling lattice stay fixed within each 3-voxel cache cell.
    std::optional<cv::Vec3f> normalAt(const cv::Vec3f& world, bool continuous = false);

    // Underlying 3D uint8 volume used for normal estimation (shared with FoldBridge walks).
    [[nodiscard]] std::shared_ptr<vcr::Array> volume() const noexcept { return _volume; }

private:
    std::shared_ptr<vcr::Array> _volume;
    std::mutex _mutex;
    std::map<std::array<int, 3>, std::optional<cv::Vec3f>> _cache;
    // 512 MiB of filtered patch data, excluding container/allocation overhead.
    // Queries hold shared references, so evicted patches still in use may
    // temporarily exceed that budget without invalidating worker evaluations.
    std::map<std::array<int, 3>, std::shared_ptr<const vcr::sheet_normal::CpuPatch>> _patchCache;
    std::deque<std::array<int, 3>> _patchOrder;
};

namespace vc::sheet {
// The chunks (ZYX grid indices, in order) of a volume of this ZYX shape and chunk
// size that the normals of `walk` read while its lines keep their first direction.
// Sheets bend, so a line is followed for at most 512 voxels.
std::vector<std::array<std::int64_t, 3>> sheetWalkChunks(const SheetWalk& walk,
                                                         const std::array<std::int64_t, 3>& shape,
                                                         const std::array<std::int64_t, 3>& chunk);
// Downloads those chunks of a remote volume together. The walk asks for them a row at
// a time, and neighbouring lines wait for the same few. Changes no result: the walk
// still reads any other chunk itself, and reports a failed download when it needs it.
void prefetchSheetWalk(vcr::Array& volume, const SheetWalk& walk);
} // namespace vc::sheet
