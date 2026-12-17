#include "vc/core/util/SheetNormalField.hpp"

#include <vc_reader/array.hpp>
#include <vc_reader/cache.hpp>

// Header-only CPU implementation shared with vc_reader's Python sheet_normals.
#include <vc_reader/native/sheet_normal/normal.hpp>

#include <algorithm>
#include <cmath>
#include <memory>
#include <set>
#include <stdexcept>
#include <vector>

namespace
{
constexpr int kWidth = vcr::sheet_normal::width; // 109 voxel patch
constexpr int kHalf = 54;                         // patch start = lattice point - 54
constexpr std::size_t kPatchCacheBytes = 512ULL * 1024 * 1024;
// CpuPatch owns six gradient arrays, each with `count` floats.
constexpr std::size_t kPatchBytes = sizeof(vcr::sheet_normal::CpuPatch) +
                                    6ULL * vcr::sheet_normal::count * sizeof(float);
constexpr std::size_t kPatchCacheCapacity = kPatchCacheBytes / kPatchBytes;
static_assert(kPatchCacheCapacity > 0, "The normal cache must hold at least one patch");

// The filtered patch of the 109 voxel cube around a lattice point. The cube is
// ZYX with x fastest; outside the volume, and where no chunk is stored, it reads
// as the fill value. Each thread keeps its cube and filter buffers: read_many
// writes every voxel of the cube and prepare() writes every buffer element it
// reads, so nothing carries over from the previous patch, and the 10 MB are not
// allocated, zeroed and page-faulted again for every new lattice point. Kept out
// of line so that queries answered from the cache never touch thread-local storage.
[[gnu::noinline]] std::shared_ptr<vcr::sheet_normal::CpuPatch> preparePatch(vcr::Array& volume,
                                                                             const std::array<int, 3>& lattice)
{
    thread_local auto image =
        std::make_unique_for_overwrite<uint8_t[]>(static_cast<size_t>(kWidth) * kWidth * kWidth);
    thread_local vcr::sheet_normal::CpuWorkspace workspace;
    const vcr::Index start{lattice[2] - kHalf, lattice[1] - kHalf, lattice[0] - kHalf};
    volume.read_many({start}, {{kWidth, kWidth, kWidth}}, {image.get()});
    auto prepared = std::make_shared<vcr::sheet_normal::CpuPatch>();
    workspace.prepare(image.get(), *prepared);
    return prepared;
}

} // namespace

SheetNormalField::SheetNormalField(std::shared_ptr<vcr::Array> volume)
    : _volume(std::move(volume))
{
    if (_volume && (_volume->ndim() != 3 || _volume->itemsize() != 1))
        throw std::invalid_argument("sheet normals read a three-dimensional uint8 volume");
}

std::optional<cv::Vec3f> SheetNormalField::normalAt(const cv::Vec3f& world, bool continuous)
{
    if (!_volume || !std::isfinite(world[0]) || !std::isfinite(world[1]) || !std::isfinite(world[2])) {
        return std::nullopt;
    }
    const std::array<int, 3> lattice{static_cast<int>(std::lround(world[0] / 3.0f)) * 3,
                                     static_cast<int>(std::lround(world[1] / 3.0f)) * 3,
                                     static_cast<int>(std::lround(world[2] / 3.0f)) * 3};
    if (!continuous) {
        std::lock_guard<std::mutex> lock(_mutex);
        if (auto it = _cache.find(lattice); it != _cache.end()) {
            return it->second;
        }
    }

    std::shared_ptr<const vcr::sheet_normal::CpuPatch> patch;
    if (continuous) {
        std::lock_guard lock(_mutex);
        if (auto it = _patchCache.find(lattice); it != _patchCache.end()) {
            patch = it->second;
        }
    }
    std::optional<cv::Vec3f> result;
    if (!patch) {
        patch = preparePatch(*_volume, lattice);
        if (continuous) {
            std::lock_guard lock(_mutex);
            // Two workers may prepare the same patch concurrently. Keep
            // only one copy in the bounded cache; their values are identical.
            if (_patchCache.emplace(lattice, patch).second) {
                _patchOrder.push_back(lattice);
                if (_patchOrder.size() > kPatchCacheCapacity) {
                    _patchCache.erase(_patchOrder.front());
                    _patchOrder.pop_front();
                }
            }
        }
    }
    if (patch) {
        // Patch voxel 54 is estimator coordinate 48 (gradient grid starts at 6).
        const float center[4] = {
            48.0f + (continuous ? world[0] - lattice[0] : 0.0f),
            48.0f + (continuous ? world[1] - lattice[1] : 0.0f),
            48.0f + (continuous ? world[2] - lattice[2] : 0.0f), 1.0f};
        float out[4] = {};
        patch->evaluate(center, out);
        if (out[3] > 0.0f) result = cv::Vec3f(out[0], out[1], out[2]);
    }

    if (!continuous) {
        std::lock_guard<std::mutex> lock(_mutex);
        _cache[lattice] = result;
    }
    return result;
}

namespace vc::sheet {
std::vector<std::array<std::int64_t, 3>> sheetWalkChunks(const SheetWalk& walk,
                                                         const std::array<std::int64_t, 3>& shape,
                                                         const std::array<std::int64_t, 3>& chunk)
{
    constexpr double maxReach = 512;
    constexpr double half = kHalf + 2; // the patch, with its centre rounded to the 3 voxel lattice
    std::set<std::array<std::int64_t, 3>> found;
    const auto add = [&](const cv::Vec3d& p) {
        std::array<std::int64_t, 3> lo, hi;
        for (int axis = 0; axis < 3; ++axis) {
            const double at = p[2 - axis]; // points are XYZ
            if (!std::isfinite(at) || at + half < 0 || at - half >= double(shape[axis])) return;
            lo[axis] = std::max<std::int64_t>(0, std::int64_t(std::floor(at - half))) / chunk[axis];
            hi[axis] = std::min<std::int64_t>(shape[axis] - 1, std::int64_t(std::ceil(at + half))) / chunk[axis];
        }
        for (auto z = lo[0]; z <= hi[0]; ++z)
            for (auto y = lo[1]; y <= hi[1]; ++y)
                for (auto x = lo[2]; x <= hi[2]; ++x) found.insert({z, y, x});
    };
    for (std::size_t line = 0; line < walk.origins.size() && line < walk.steps.size(); ++line) {
        const cv::Vec3d origin(walk.origins[line]), step(walk.steps[line]);
        const double length = cv::norm(step);
        if (!std::isfinite(length) || length <= 0) continue;
        // Half steps: where the walk asks for normals. Two lie less than a patch apart
        // unless the step is longer than one.
        for (int k = 0; k <= 2 * walk.cells && k * length / 2 <= maxReach; ++k) add(origin + step * (k / 2.));
    }
    return {found.begin(), found.end()};
}

void prefetchSheetWalk(vcr::Array& volume, const SheetWalk& walk)
{
    if (!volume.remote() || volume.ndim() != 3) return;
    const auto& shape = volume.spec().shape;
    const auto& chunk = volume.spec().chunks;
    std::vector<vcr::Index> chunks;
    for (const auto& at : sheetWalkChunks(walk, {shape[0], shape[1], shape[2]}, {chunk[0], chunk[1], chunk[2]}))
        chunks.emplace_back(at.begin(), at.end());
    (void)vcr::cache::prefill(volume, chunks);
}
} // namespace vc::sheet
