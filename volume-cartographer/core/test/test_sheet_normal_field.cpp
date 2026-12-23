// SheetNormalField against the direct estimator on the 109 voxel cube around each query.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "vc/core/types/Volume.hpp"
#include "vc/core/util/SheetNormalField.hpp"
#include "vc_reader/array.hpp"
#include "vc_reader/native/sheet_normal/normal.hpp"
#include "vc_reader/zarr.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace
{
constexpr int kNz = 96, kNy = 112, kNx = 128, kChunk = 32;

// A tilted wavy sheet over noise, in 32^3 chunks; the chunk at (1,1,1) is not
// stored, so it reads as the fill value.
fs::path writeVolume(const fs::path& dir)
{
    std::vector<uint8_t> voxels(std::size_t(kNz) * kNy * kNx);
    std::uint32_t lcg = 7;
    for (int z = 0; z < kNz; ++z)
        for (int y = 0; y < kNy; ++y)
            for (int x = 0; x < kNx; ++x) {
                lcg = lcg * 1664525u + 1013904223u;
                const double sheet = 48 + 0.2 * x + 6 * std::sin(0.11 * y);
                const double d = std::abs(z - sheet);
                const double v = (d < 3 ? 210 - 40 * d : 40) + (lcg >> 28);
                voxels[(std::size_t(z) * kNy + y) * kNx + x] = static_cast<uint8_t>(std::clamp(v, 0.0, 255.0));
            }
    fs::create_directories(dir / "0");
    std::ofstream(dir / ".zgroup") << R"({"zarr_format": 2})";
    std::ofstream(dir / ".zattrs") << R"({"multiscales":[{"datasets":[{"path":"0"}]}]})";
    const nlohmann::json zarray = {{"zarr_format", 2}, {"shape", {kNz, kNy, kNx}},
                                   {"chunks", {kChunk, kChunk, kChunk}}, {"dtype", "|u1"},
                                   {"compressor", nullptr}, {"fill_value", 0}, {"order", "C"},
                                   {"filters", nullptr}, {"dimension_separator", "/"}};
    std::ofstream(dir / "0/.zarray") << zarray.dump();
    std::vector<uint8_t> chunk(std::size_t(kChunk) * kChunk * kChunk);
    for (int cz = 0; cz < kNz / kChunk; ++cz)
        for (int cy = 0; cy < kNy / kChunk + 1; ++cy)
            for (int cx = 0; cx < kNx / kChunk; ++cx) {
                if (cz == 1 && cy == 1 && cx == 1) continue;
                for (int z = 0; z < kChunk; ++z)
                    for (int y = 0; y < kChunk; ++y)
                        for (int x = 0; x < kChunk; ++x) {
                            const int gz = cz * kChunk + z, gy = cy * kChunk + y, gx = cx * kChunk + x;
                            chunk[(std::size_t(z) * kChunk + y) * kChunk + x] =
                                gy < kNy ? voxels[(std::size_t(gz) * kNy + gy) * kNx + gx] : 0;
                        }
                const fs::path file = dir / "0" / std::to_string(cz) / std::to_string(cy) / std::to_string(cx);
                fs::create_directories(file.parent_path());
                std::ofstream(file, std::ios::binary)
                    .write(reinterpret_cast<const char*>(chunk.data()), std::streamsize(chunk.size()));
            }
    return dir;
}

// What normalAt computed before it shared filtered blocks: the estimator on the
// 109 voxel cube read around the query's lattice point.
std::optional<cv::Vec3f> direct(vcr::Array& volume, const cv::Vec3f& world, bool continuous)
{
    using namespace vcr::sheet_normal;
    int lattice[3];
    for (int a = 0; a < 3; ++a) lattice[a] = int(std::lround(world[a] / 3.0f)) * 3;
    std::vector<uint8_t> cube(std::size_t(width) * width * width);
    volume.read_many({{lattice[2] - 54, lattice[1] - 54, lattice[0] - 54}}, {{width, width, width}}, {cube.data()});
    CpuWorkspace workspace;
    CpuPatch patch;
    workspace.prepare(cube.data(), patch);
    const float center[4] = {48.0f + (continuous ? world[0] - lattice[0] : 0.0f),
                             48.0f + (continuous ? world[1] - lattice[1] : 0.0f),
                             48.0f + (continuous ? world[2] - lattice[2] : 0.0f), 1.0f};
    float out[4] = {};
    patch.evaluate(center, out);
    if (out[3] > 0.0f) return cv::Vec3f(out[0], out[1], out[2]);
    return std::nullopt;
}

bool same(const std::optional<cv::Vec3f>& a, const std::optional<cv::Vec3f>& b)
{
    return a.has_value() == b.has_value() && (!a || std::memcmp(&*a, &*b, sizeof(cv::Vec3f)) == 0);
}
} // namespace

TEST_CASE("sheet normals from shared filtered blocks equal the estimator on each query's own cube")
{
    const fs::path dir = fs::temp_directory_path() / ("vc_test_sheet_normal_field_" + std::to_string(std::random_device{}()));
    fs::remove_all(dir);
    auto volume = Volume::New(writeVolume(dir / "ct.zarr"));
    auto level0 = std::make_shared<vcr::zarr::OpenedArray>(volume->openLevel(0));
    std::shared_ptr<vcr::Array> array(level0, level0->array.get());  // keeps the level open

    // Points inside, at and past every edge, on both sides of the missing chunk,
    // with every lattice site residue modulo the 16 site blocks along each axis.
    std::vector<cv::Vec3f> points;
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> jitter(-1.0f, 1.0f);
    for (int i = 0; i < 48; ++i) {  // x lattice sites -3 to 44
        const float s = 3.0f * float(i) - 8.0f;
        points.emplace_back(s, 0.8f * s + jitter(rng), 0.6f * s + jitter(rng));
    }
    std::uniform_real_distribution<float> x(-10.0f, kNx + 10.0f), y(-10.0f, kNy + 10.0f), z(-10.0f, kNz + 10.0f);
    for (int i = 0; i < 48; ++i) points.emplace_back(x(rng), y(rng), z(rng));
    points.emplace_back(48.0f, 48.0f, 48.0f);  // inside the missing chunk

    for (const bool continuous : {false, true}) {
        CAPTURE(continuous);
        std::vector<std::optional<cv::Vec3f>> want;
        int valid = 0;
        for (const auto& p : points) {
            want.push_back(direct(*array, p, continuous));
            valid += want.back().has_value();
        }
        CHECK(valid > 20);

        // Several workers query the same points in different orders, twice, so
        // patches, blocks and lattice normals are both computed concurrently and reused.
        SheetNormalField field(array);
        constexpr int kWorkers = 6;
        std::vector<std::vector<std::optional<cv::Vec3f>>> got(kWorkers, std::vector<std::optional<cv::Vec3f>>(points.size()));
        std::vector<std::thread> workers;
        for (int w = 0; w < kWorkers; ++w)
            workers.emplace_back([&, w] {
                for (int pass = 0; pass < 2; ++pass)
                    for (std::size_t k = 0; k < points.size(); ++k) {
                        const std::size_t i = (k * (2 * w + 1) + w) % points.size();
                        got[w][i] = field.normalAt(points[i], continuous);
                    }
            });
        for (auto& worker : workers) worker.join();
        for (int w = 0; w < kWorkers; ++w)
            for (std::size_t i = 0; i < points.size(); ++i) {
                CAPTURE(w);
                CAPTURE(i);
                CHECK(same(got[w][i], want[i]));
            }
    }
    fs::remove_all(dir);
}
