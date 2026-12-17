#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <array>
#include <algorithm>
#include <doctest/doctest.h>
#include "vc/core/util/SheetNormalField.hpp"
#include "vc/core/util/SheetSeed.hpp"
#include <limits>

using namespace vc::sheet;

TEST_CASE("sheet seed stays fixed and produces identical planar grids across modes and workers")
{
    const cv::Vec3f seed(100, 200, 300);
    for (auto mode : {SheetWalkMode::Projection, SheetWalkMode::Streamline}) {
        for (auto integrator : {SheetIntegrator::Midpoint, SheetIntegrator::Heun, SheetIntegrator::RK4}) {
            SeedOptions options;
            options.generations = 3;
            options.spacing = 2;
            options.walk = {0.5, mode, integrator};
            const auto normal = [](const cv::Vec3f&) { return std::optional<cv::Vec3f>({0, 0, -1}); };
            const auto points = growSheetSeed(seed, normal, options);
            CHECK(points.rows == 7);
            CHECK(points.cols == 7);
            for (int r = 0; r < 7; ++r)
                for (int c = 0; c < 7; ++c)
                    CHECK(cv::norm(points(r, c) - (seed + cv::Vec3f(2 * (c - 3), 2 * (r - 3), 0))) < 1e-5);
            options.workers = 4;
            const auto parallel = growSheetSeed(seed, normal, options);
            CHECK(cv::norm(points, parallel, cv::NORM_INF) == 0);
        }
    }
}

TEST_CASE("sheet seed follows a cylinder and is insensitive to normal signs")
{
    SeedOptions options;
    options.generations = 5;
    options.spacing = 2;
    options.walk = {0.25, SheetWalkMode::Streamline, SheetIntegrator::RK4};
    const auto cylinder = [](const cv::Vec3f& p) -> std::optional<cv::Vec3f> {
        auto n = cv::Vec3f(p[0], p[1], 0);
        return n / cv::norm(n);
    };
    const auto points = growSheetSeed({100, 0, 100}, cylinder, options);
    const auto flipped = growSheetSeed({100, 0, 100}, [&](const cv::Vec3f& p) {
        auto n = cylinder(p);
        return p[1] < 0 ? n : std::optional<cv::Vec3f>(-*n);
    }, options);
    CHECK(cv::norm(points, flipped, cv::NORM_INF) < 1e-4);
    for (const auto& p : points)
        CHECK(std::abs(std::hypot(p[0], p[1]) - 100) < 1e-3);
    CHECK(cv::norm(points(5, 5) - cv::Vec3f(100, 0, 100)) == 0);
}

TEST_CASE("sheet seed rejects missing normals and invalid sizes")
{
    SeedOptions options;
    CHECK_THROWS(growSheetSeed({10, 10, 10}, {}, options));
    const SheetNormalFn normal = [](const cv::Vec3f&) { return std::optional<cv::Vec3f>({0, 0, 1}); };
    options.generations = 100000;
    CHECK_THROWS(growSheetSeed({10, 10, 10}, normal, options));
    options.generations = 2;
    options.spacing = std::numeric_limits<double>::quiet_NaN();
    CHECK_THROWS(growSheetSeed({10, 10, 10}, normal, options));
    options.spacing = 2;
    CHECK_THROWS(growSheetSeed({10, 10, 10}, [](const cv::Vec3f& p) -> std::optional<cv::Vec3f> {
        if (p[0] != 10) throw std::runtime_error("read failed");
        return cv::Vec3f(0, 0, 1);
    }, options));
}

TEST_CASE("sheet seed progress is ordered and complete with multiple workers")
{
    for (auto mode : {SheetWalkMode::Projection, SheetWalkMode::Streamline}) {
        for (double maxStep : {0.0, 0.5}) {
            SeedOptions options;
            options.generations = 3;
            options.spacing = 2;
            options.workers = 4;
            options.walk = {maxStep, mode, SheetIntegrator::RK4};
            const SheetNormalFn normal = [](const cv::Vec3f&) { return std::optional<cv::Vec3f>({0, 0, 1}); };
            struct Event { SeedStage stage; std::size_t completed, total; };
            std::vector<Event> events;
            const auto observed = growSheetSeed({10, 20, 30}, normal, options,
                [&](SeedStage stage, std::size_t completed, std::size_t total) {
                    events.push_back({stage, completed, total});
                });
            const auto unobserved = growSheetSeed({10, 20, 30}, normal, options);
            CHECK(cv::norm(observed, unobserved, cv::NORM_INF) == 0);
            std::size_t index = 0;
            const std::size_t totals[] = {1, 6, 6, 42};
            for (auto stage : {SeedStage::SeedNormal, SeedStage::CentralColumn,
                               SeedStage::RowDirections, SeedStage::Rows}) {
                const auto total = totals[static_cast<int>(stage)];
                for (std::size_t count = 0; count <= total; ++count) {
                    REQUIRE(index < events.size());
                    CHECK(events[index].stage == stage);
                    CHECK(events[index].completed == count);
                    CHECK(events[index].total == total);
                    ++index;
                }
            }
            CHECK(index == events.size());
        }
    }
}

TEST_CASE("sheet seed does not report completed growth after a failed query")
{
    SeedOptions options;
    options.generations = 3;
    options.workers = 4;
    bool rowsCompleted = false;
    const auto normal = [](const cv::Vec3f& p) -> std::optional<cv::Vec3f> {
        if (p[0] != 100) throw std::runtime_error("read failed");
        return cv::Vec3f(0, 0, 1);
    };
    CHECK_THROWS(growSheetSeed({100, 100, 100}, normal, options,
        [&](SeedStage stage, std::size_t completed, std::size_t total) {
            if (stage == SeedStage::Rows && completed == total) rowsCompleted = true;
        }));
    CHECK_FALSE(rowsCompleted);
}

TEST_CASE("a growing edge reseeds converging rays and preserves transverse spacing")
{
    const SheetNormalFn normal = [](const cv::Vec3f&) { return std::optional<cv::Vec3f>({0, 0, 1}); };
    for (auto mode : {SheetWalkMode::Projection, SheetWalkMode::Streamline}) {
        SheetWalk walk;
        walk.cells = 20;
        walk.options = {0.5, mode, SheetIntegrator::Midpoint};
        for (int row = -4; row <= 4; ++row) {
            walk.origins.emplace_back(100, 100 + row * 2, 100);
            cv::Vec3f heading(20, -row * 2, 0);
            walk.steps.push_back(heading * static_cast<float>(2.0 / cv::norm(heading)));
        }
        std::vector<cv::Vec3f> independent(walk.origins.size() * walk.cells);
        walkSheetLines(walk, normal, independent, 1);
        // This is the old failure: rows pass each other although every ray
        // keeps moving forward. A normal-sign or turn-angle fix cannot help.
        CHECK(independent.back()[1] < independent[walk.cells - 1][1]);
        std::vector<cv::Vec3f> coherent(independent.size());
        std::size_t completed = 0;
        walkSheetStrip(walk, normal, coherent, 4, [&] { ++completed; });
        CHECK(completed == coherent.size());
        for (std::size_t row = 0; row < walk.origins.size(); ++row)
            for (int cell = 0; cell < walk.cells; ++cell) {
                const cv::Vec3f expected(102 + 2 * cell, 92 + 2 * row, 100);
                CHECK(cv::norm(coherent[row * walk.cells + cell] - expected) < 1e-4);
            }
        std::vector<cv::Vec3f> serial(coherent.size());
        walkSheetStrip(walk, normal, serial, 1);
        CHECK(coherent == serial);
    }
}

TEST_CASE("a contracting curved front redistributes points instead of losing mesh spacing")
{
    SheetWalk walk;
    walk.cells = 8;
    walk.options = {0.5, SheetWalkMode::Streamline, SheetIntegrator::Midpoint};
    for (int row = -4; row <= 4; ++row) {
        const float angle = row * 0.1f;
        const cv::Vec3f radial(std::cos(angle), std::sin(angle), 0);
        walk.origins.push_back(cv::Vec3f(100, 100, 100) + radial * 40.f);
        walk.steps.push_back(-radial * 2.f);
    }
    const auto origins = walk.origins;
    const SheetNormalFn normal = [](const cv::Vec3f&) { return std::optional<cv::Vec3f>({0, 0, 1}); };
    std::vector<cv::Vec3f> points(walk.origins.size() * walk.cells);
    walkSheetStrip(walk, normal, points, 4);
    const double spacing = cv::norm(origins[1] - origins[0]);
    for (int k = 0; k < walk.cells; ++k)
        for (std::size_t row = 1; row < origins.size(); ++row) {
            const double gap = cv::norm(points[row * walk.cells + k] - points[(row - 1) * walk.cells + k]);
            CHECK(gap > spacing * 0.95);
            CHECK(gap < spacing * 1.01);
        }
    CHECK(walk.origins == origins);
}

TEST_CASE("front spacing remains fixed when normals disappear after a curve")
{
    SheetWalk walk;
    walk.cells = 8;
    walk.options.maxStep = 1;
    walk.origins = {{40, 0, 10}, {40, 0, 12}, {40, 0, 14}};
    walk.steps = {{0, 4, 0}, {0, 4, 0}, {0, 4, 0}};
    const SheetNormalFn normal = [](const cv::Vec3f& p) -> std::optional<cv::Vec3f> {
        if (p[1] >= 8) return std::nullopt;
        cv::Vec3f n(p[0], p[1], 0);
        return n / cv::norm(n);
    };
    std::vector<cv::Vec3f> points(walk.origins.size() * walk.cells);
    walkSheetStrip(walk, normal, points, 2);
    for (std::size_t row = 0; row < walk.origins.size(); ++row)
        for (int k = 4; k < walk.cells; ++k)
            CHECK(std::abs(cv::norm(points[row * walk.cells + k] - points[row * walk.cells + k - 1]) - 4) < 1e-5);
    walk.steps[0] = {0, 0, 0};
    CHECK_THROWS(walkSheetStrip(walk, normal, points, 2));
}

TEST_CASE("sheetWalkChunks lists the chunks a straight walk reads")
{
    using Key = std::array<std::int64_t, 3>;
    const Key shape{700, 900, 2000}, chunk{128, 64, 100};
    vc::sheet::SheetWalk walk;
    walk.cells = 6;
    for (int line = 0; line < 5; ++line) {
        walk.origins.emplace_back(300.f, 400.f + 20 * line, 350.f);
        walk.steps.emplace_back(19.f, 3.f, -5.f);
    }
    const auto chunks = vc::sheet::sheetWalkChunks(walk, shape, chunk);
    CHECK(std::is_sorted(chunks.begin(), chunks.end()));
    const auto listed = [&](const std::vector<Key>& in, const cv::Vec3f& p) {
        const Key key{std::int64_t(p[2]) / chunk[0], std::int64_t(p[1]) / chunk[1], std::int64_t(p[0]) / chunk[2]};
        return std::binary_search(in.begin(), in.end(), key);
    };
    // A normal reads the 109 voxel cube around its position.
    for (std::size_t line = 0; line < walk.origins.size(); ++line)
        for (int k = 0; k < walk.cells; ++k)
            for (int corner = 0; corner < 8; ++corner) {
                const cv::Vec3f offset(corner & 1 ? 54.f : -54.f, corner & 2 ? 54.f : -54.f, corner & 4 ? 54.f : -54.f);
                CHECK(listed(chunks, walk.origins[line] + walk.steps[line] * (k + .5f) + offset));
            }
    CHECK_FALSE(listed(chunks, {700.f, 440.f, 350.f}));

    // A long walk is listed for 512 voxels, and lines without a direction or outside the volume not at all.
    walk.origins = {{100.f, 400.f, 350.f}};
    walk.steps = {{20.f, 0.f, 0.f}};
    walk.cells = 90;
    const auto far = vc::sheet::sheetWalkChunks(walk, shape, chunk);
    CHECK(listed(far, {600.f, 400.f, 350.f}));
    CHECK_FALSE(listed(far, {900.f, 400.f, 350.f}));
    walk.steps = {{0.f, 0.f, 0.f}};
    CHECK(vc::sheet::sheetWalkChunks(walk, shape, chunk).empty());
    walk.origins = {{-500.f, 400.f, 350.f}};
    walk.steps = {{-20.f, 0.f, 0.f}};
    CHECK(vc::sheet::sheetWalkChunks(walk, shape, chunk).empty());
}
