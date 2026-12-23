#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
#include "vc/core/util/NormalGridGenerate.hpp"
#include <filesystem>
#include <fstream>
#include <random>
#include <opencv2/core.hpp>
#include "vc_reader/zarr_write.hpp"

TEST_CASE("Native normal-grid assembly covers sparse edges and parallel read errors")
{
    namespace fs = std::filesystem;
    using namespace vc::core::util;
    const auto root = fs::temp_directory_path() / ("vc-ng-" + std::to_string(std::random_device{}()));
    struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};
    {
        const int version = 2;
        vcr::zarr::CreateOptions options;
        options.version = version;
        options.shape = {3, 5, 7};
        options.chunks = {2, 3, 4};
        options.dtype = "|u1";
        const auto path = root / std::to_string(version);
        auto writer = vcr::zarr::Writer::create(path.string(), options);
        std::vector<std::uint8_t> bytes(24, 1);
        writer.writeChunk({1, 1, 1}, bytes.data(), bytes.size());
        auto source = vcr::zarr::openArray(path.string(), {});
        for (auto direction : {NormalGridSliceDirection::XY, NormalGridSliceDirection::XZ, NormalGridSliceDirection::YZ}) {
            cv::Mat image = cv::Mat::zeros(normalGridSliceSize({3,5,7}, direction), CV_8U);
            BinarySliceTarget target{&image, 0, false};
            fillBinarySliceBatchFromArray(source, direction, 1, {3,5,7}, {2,3,4}, {&target, 1}, 2);
            CHECK(target.anyNonZero);
            const int expected = direction == NormalGridSliceDirection::XY ? 6 :
                                 direction == NormalGridSliceDirection::XZ ? 3 : 2;
            CHECK(cv::countNonZero(image) == expected);
        }
        {
            std::ofstream broken(writer.chunkPath({1,1,1}), std::ios::binary | std::ios::trunc);
            broken << "invalid compressed chunk";
        }
        cv::Mat brokenImage = cv::Mat::zeros(5,7,CV_8U);
        BinarySliceTarget brokenTarget{&brokenImage,0,false};
        // A corrupt chunk is noted and skipped: it reads as fill.
        auto reopened = vcr::zarr::openArray(path.string(), {});
        CHECK_NOTHROW(fillBinarySliceBatchFromArray(reopened, NormalGridSliceDirection::XY, 1,
                                                    {3,5,7}, {2,3,4}, {&brokenTarget,1}, 2));
        CHECK_FALSE(brokenTarget.anyNonZero);
        CHECK(reopened.array->stats().corrupt == 1);
        writer.setFillValue(1);
        auto nonzero = vcr::zarr::openArray(path.string(), {});
        cv::Mat image = cv::Mat::zeros(5,7,CV_8U);
        BinarySliceTarget target{&image,0,false};
        CHECK_THROWS(fillBinarySliceBatchFromArray(nonzero, NormalGridSliceDirection::XY, 0,
                                                  {3,5,7}, {2,3,4}, {&target,1}, 2));
    }
}

TEST_CASE("Binary slices match the volume voxel by voxel in every direction")
{
    namespace fs = std::filesystem;
    using namespace vc::core::util;
    const auto root = fs::temp_directory_path() / ("vc-ng-slices-" + std::to_string(std::random_device{}()));
    struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};

    // Edge chunks are partial on every axis; one chunk is absent (fill).
    const std::array<int, 3> shape{5, 7, 9}, chunks{2, 3, 4};
    vcr::zarr::CreateOptions options;
    options.version = 2;
    options.shape = {5, 7, 9};
    options.chunks = {2, 3, 4};
    options.dtype = "|u1";
    auto writer = vcr::zarr::Writer::create((root / "v").string(), options);
    std::mt19937 rng(7);
    std::vector<std::uint8_t> volume(5 * 7 * 9, 0);
    const auto at = [&](int z, int y, int x) -> std::uint8_t& { return volume[(z * 7 + y) * 9 + x]; };
    for (int cz = 0; cz < 3; ++cz)
        for (int cy = 0; cy < 3; ++cy)
            for (int cx = 0; cx < 3; ++cx) {
                if (cz == 1 && cy == 0 && cx == 2) continue;
                std::vector<std::uint8_t> bytes(2 * 3 * 4);
                for (int z = 0; z < 2; ++z)
                    for (int y = 0; y < 3; ++y)
                        for (int x = 0; x < 4; ++x) {
                            const auto v = static_cast<std::uint8_t>(rng() % 256);
                            bytes[(z * 3 + y) * 4 + x] = v;
                            const int gz = cz * 2 + z, gy = cy * 3 + y, gx = cx * 4 + x;
                            if (gz < 5 && gy < 7 && gx < 9) at(gz, gy, gx) = v;
                        }
                writer.writeChunk({cz, cy, cx}, bytes.data(), bytes.size());
            }
    auto source = vcr::zarr::openArray((root / "v").string(), {});

    const std::uint8_t threshold = 100;
    for (auto direction : {NormalGridSliceDirection::XY, NormalGridSliceDirection::XZ, NormalGridSliceDirection::YZ}) {
        const int axis = static_cast<int>(normalGridSliceAxis(direction));
        const int len = chunks[axis];
        for (int chunk = 0; chunk * len < shape[axis]; ++chunk) {
            // Every local slice but the first: a batch need not cover the chunk.
            std::vector<cv::Mat> images;
            std::vector<BinarySliceTarget> targets;
            for (int local = 1; local < len; ++local)
                images.push_back(cv::Mat::zeros(normalGridSliceSize({5, 7, 9}, direction), CV_8U));
            for (int local = 1; local < len; ++local)
                targets.push_back({&images[std::size_t(local - 1)], local, false});
            fillBinarySliceBatchFromArray(source, direction, chunk, shape, chunks, targets, 2, threshold);
            for (const auto& target : targets) {
                const int slice = chunk * len + target.localSliceIndex;
                cv::Mat expected = cv::Mat::zeros(target.binarySlice->size(), CV_8U);
                if (slice < shape[axis]) {
                    for (int r = 0; r < expected.rows; ++r)
                        for (int c = 0; c < expected.cols; ++c) {
                            const std::uint8_t v = direction == NormalGridSliceDirection::XY ? at(slice, r, c)
                                                 : direction == NormalGridSliceDirection::XZ ? at(r, slice, c)
                                                                                             : at(r, c, slice);
                            expected.at<std::uint8_t>(r, c) = v >= threshold ? 255 : 0;
                        }
                }
                CAPTURE(static_cast<int>(direction));
                CAPTURE(slice);
                CHECK(cv::countNonZero(*target.binarySlice != expected) == 0);
                CHECK(target.anyNonZero == (cv::countNonZero(expected) > 0));
            }
        }
    }
}
