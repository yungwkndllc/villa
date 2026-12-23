#include "vc/core/util/SheetNormalField.hpp"

#include <vc_reader/array.hpp>

// Header-only CPU implementation shared with vc_reader's Python sheet_normals.
#include <vc_reader/native/sheet_normal/normal.hpp>

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

namespace
{
constexpr int kHalf = 54; // the 109 voxel patch starts at lattice point - 54
constexpr std::size_t kPatchCacheBytes = 512ULL * 1024 * 1024;
// CpuPatch owns six gradient arrays, each with `count` floats.
constexpr std::size_t kPatchBytes = sizeof(vcr::sheet_normal::CpuPatch) +
                                    6ULL * vcr::sheet_normal::count * sizeof(float);
constexpr std::size_t kPatchCacheCapacity = kPatchCacheBytes / kPatchBytes;
static_assert(kPatchCacheCapacity > 0, "The normal cache must hold at least one patch");

// Filtered gradients sit on the 3-voxel lattice of the whole volume: patch site i
// of the patch around lattice point L is global site L/3 - 16 + i, and its floats
// depend only on the voxels around it (CpuWorkspace::filter). A patch's gradients
// are therefore copied from cached cubes of 16 global sites per axis, each filtered
// once from the 58 voxel box around it, instead of filtering the 109 voxel cube
// again for every lattice point. A patch's 33 sites span at most three blocks per axis.
constexpr int kSiteOffset = 16;  // patch site 0 is lattice site - 16
static_assert(kHalf - 6 == 3 * kSiteOffset);
constexpr int kBlockSites = 16;
constexpr int kBlockVoxels = 3 * kBlockSites + 10;
constexpr int kBlockCount = kBlockSites * kBlockSites * kBlockSites;
constexpr std::size_t kBlockCacheBytes = 256ULL * 1024 * 1024;
constexpr std::size_t kBlockCacheCapacity = kBlockCacheBytes / (6ULL * kBlockCount * sizeof(float));
static_assert((kBlockSites - 1 + vcr::sheet_normal::sites + kBlockSites - 1) / kBlockSites == 3);

// Each thread's filter and median buffers, shared by the blocks and patches it prepares.
vcr::sheet_normal::CpuWorkspace& threadWorkspace()
{
    thread_local vcr::sheet_normal::CpuWorkspace workspace;
    return workspace;
}

int floorDiv(int value, int divisor)
{
    return value >= 0 ? value / divisor : -((-value + divisor - 1) / divisor);
}

// One block's six gradient channels, kBlockCount floats each, sites ZYX with x fastest.
// Outside the volume, and where no chunk is stored, voxels read as the fill value,
// as they do for a whole patch. Each thread keeps its source box and filter buffers:
// read_many writes every voxel of the box and filter() writes every buffer element
// it reads, so nothing carries over from the previous block.
std::unique_ptr<float[]> filterBlock(vcr::Array& volume, const std::array<int, 3>& block)
{
    thread_local auto image = std::make_unique_for_overwrite<uint8_t[]>(
        static_cast<size_t>(kBlockVoxels) * kBlockVoxels * kBlockVoxels);
    const vcr::Index start{3 * kBlockSites * block[2] - 6, 3 * kBlockSites * block[1] - 6,
                           3 * kBlockSites * block[0] - 6};
    volume.read_many({start}, {{kBlockVoxels, kBlockVoxels, kBlockVoxels}}, {image.get()});
    auto gradients = std::make_unique_for_overwrite<float[]>(6 * kBlockCount);
    threadWorkspace().filter(image.get(), kBlockSites, kBlockSites, kBlockSites, gradients.get());
    return gradients;
}

} // namespace

struct SheetNormalField::PendingNormal {
    std::once_flag once;
    std::optional<cv::Vec3f> result;
};

struct SheetNormalField::GradientBlock {
    std::once_flag once;
    std::unique_ptr<float[]> gradients;
};

// The filtered patch around a lattice point, assembled from its 27 blocks. Kept
// out of line so that queries answered from the cache never touch thread-local storage.
[[gnu::noinline]] std::shared_ptr<vcr::sheet_normal::CpuPatch>
SheetNormalField::preparePatch(const std::array<int, 3>& lattice)
{
    using vcr::sheet_normal::count;
    using vcr::sheet_normal::sites;
    int first[3], offset[3];  // per axis XYZ: first block, and patch site 0 inside it
    for (int a = 0; a < 3; ++a) {
        const int site = lattice[a] / 3 - kSiteOffset;
        first[a] = floorDiv(site, kBlockSites);
        offset[a] = site - first[a] * kBlockSites;
    }
    std::array<std::shared_ptr<GradientBlock>, 27> blocks;
    {
        std::lock_guard lock(_blockMutex);
        for (int i = 0; i < 27; ++i) {
            const std::array<int, 3> key{first[0] + i % 3, first[1] + (i / 3) % 3, first[2] + i / 9};
            if (auto it = _blocks.find(key); it != _blocks.end()) {
                _blockOrder.splice(_blockOrder.begin(), _blockOrder, it->second.second);
                blocks[i] = it->second.first;
                continue;
            }
            blocks[i] = std::make_shared<GradientBlock>();
            _blockOrder.push_front(key);
            _blocks.emplace(key, std::make_pair(blocks[i], _blockOrder.begin()));
            if (_blocks.size() > kBlockCacheCapacity) {
                _blocks.erase(_blockOrder.back());
                _blockOrder.pop_back();
            }
        }
    }
    for (int i = 0; i < 27; ++i) {
        const std::array<int, 3> key{first[0] + i % 3, first[1] + (i / 3) % 3, first[2] + i / 9};
        std::call_once(blocks[i]->once, [&] { blocks[i]->gradients = filterBlock(*_volume, key); });
    }

    auto prepared = std::make_shared<vcr::sheet_normal::CpuPatch>();
    float* g = prepared->gradients.get();
    for (int z = 0; z < sites; ++z) {
        const int bz = (offset[2] + z) / kBlockSites, lz = (offset[2] + z) % kBlockSites;
        for (int y = 0; y < sites; ++y) {
            const int by = (offset[1] + y) / kBlockSites, ly = (offset[1] + y) % kBlockSites;
            for (int x = 0; x < sites;) {
                const int bx = (offset[0] + x) / kBlockSites, lx = (offset[0] + x) % kBlockSites;
                const int run = std::min(sites - x, kBlockSites - lx);
                const float* src = blocks[bz * 9 + by * 3 + bx]->gradients.get() +
                                   (lz * kBlockSites + ly) * kBlockSites + lx;
                float* dst = g + (z * sites + y) * sites + x;
                for (int c = 0; c < 6; ++c)
                    std::copy_n(src + c * kBlockCount, run, dst + c * count);
                x += run;
            }
        }
    }
    threadWorkspace().finish(*prepared);
    return prepared;
}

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
    const auto evaluate = [&](const vcr::sheet_normal::CpuPatch& patch) -> std::optional<cv::Vec3f> {
        // Patch voxel 54 is estimator coordinate 48 (gradient grid starts at 6).
        const float center[4] = {
            48.0f + (continuous ? world[0] - lattice[0] : 0.0f),
            48.0f + (continuous ? world[1] - lattice[1] : 0.0f),
            48.0f + (continuous ? world[2] - lattice[2] : 0.0f), 1.0f};
        float out[4] = {};
        patch.evaluate(center, out);
        if (out[3] > 0.0f) return cv::Vec3f(out[0], out[1], out[2]);
        return std::nullopt;
    };

    if (!continuous) {
        // Neighbouring walk lines ask for the same lattice point at about the same
        // time: the first computes it, the others wait for its result.
        std::shared_ptr<PendingNormal> pending;
        {
            std::lock_guard<std::mutex> lock(_mutex);
            if (auto it = _cache.find(lattice); it != _cache.end()) {
                return it->second;
            }
            auto& slot = _pending[lattice];
            if (!slot) slot = std::make_shared<PendingNormal>();
            pending = slot;
        }
        std::call_once(pending->once, [&] {
            pending->result = evaluate(*preparePatch(lattice));
            std::lock_guard<std::mutex> lock(_mutex);
            _cache[lattice] = pending->result;
            _pending.erase(lattice);
        });
        return pending->result;
    }

    std::shared_ptr<const vcr::sheet_normal::CpuPatch> patch;
    {
        std::lock_guard lock(_mutex);
        if (auto it = _patchCache.find(lattice); it != _patchCache.end()) {
            patch = it->second;
        }
    }
    if (!patch) {
        patch = preparePatch(lattice);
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
    return evaluate(*patch);
}
