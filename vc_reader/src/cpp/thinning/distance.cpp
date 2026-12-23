#include "common.hpp"
#include <vc_reader/distance_transform.hpp>
#include <bit>
#include <cstring>
#include <vector>
namespace vcr::thinning::detail {
void prepare(const std::uint8_t* input, int rows, int cols, std::size_t stride, Scratch& scratch, Stats& stats) {
    const auto start = std::chrono::steady_clock::now();
    const auto n = std::size_t(rows) * cols;
    scratch.distance.resize(n);
    auto* d = scratch.distance.data();
    if (stride != std::size_t(cols)) {
        for (int y=0;y<rows;++y) std::copy_n(input+std::size_t(y)*stride,cols,d+std::size_t(y)*cols);
        input=d;
    }
    distance::manhattan(input,d,{std::size_t(rows),std::size_t(cols)});
    stats.distanceTransformSeconds = elapsed(start);
    const auto seedStart = std::chrono::steady_clock::now();
    scratch.seedPoints.clear();
    // A seed is a non-zero pixel that no 8-neighbour exceeds: v >= the max of its clipped 3x3
    // window. Take that max from the horizontal 3-maxima of the rows above, at and below
    // (each computed once), so every pass is a straight vectorizable loop.
    std::vector<std::uint8_t> buffer(4 * std::size_t(cols));
    auto *previous = buffer.data(), *current = previous + cols, *next = current + cols, *seed = next + cols;
    const auto horizontalMax = [&](int y, std::uint8_t* out) {
        const auto* r = d + std::size_t(y) * cols;
        if (cols == 1) { out[0] = r[0]; return; }
        out[0] = std::max(r[0], r[1]);
        for (int x = 1; x + 1 < cols; ++x) out[x] = std::max(std::max(r[x-1], r[x]), r[x+1]);
        out[cols-1] = std::max(r[cols-2], r[cols-1]);
    };
    horizontalMax(0, current);
    if (rows > 1) horizontalMax(1, next);
    for (int y = 0; y < rows; ++y) {
        const auto* row = d + std::size_t(y) * cols;
        const auto* above = y > 0 ? previous : current;
        const auto* below = y + 1 < rows ? next : current;
        for (int x = 0; x < cols; ++x) {
            const auto v = row[x];
            const auto m = std::max(std::max(above[x], current[x]), below[x]);
            seed[x] = std::uint8_t((v != 0) & (m <= v));
        }
        for (int x = 0; x < cols; ++x) {
            if (x + 8 <= cols) {
                std::uint64_t word;
                std::memcpy(&word, seed + x, sizeof word);
                if constexpr (std::endian::native == std::endian::little) {
                    for (; word; word &= word - 1)
                        scratch.seedPoints.push_back({x + std::countr_zero(word) / 8, y});
                    x += 7;
                    continue;
                }
                if (!word) { x += 7; continue; }
            }
            if (seed[x]) scratch.seedPoints.push_back({x,y});
        }
        auto* spare = previous; previous = current; current = next; next = spare;
        if (y + 2 < rows) horizontalMax(y + 2, next);
    }
    stats.seedCount = scratch.seedPoints.size();
    stats.seedDetectionSeconds = elapsed(seedStart);
}
}
