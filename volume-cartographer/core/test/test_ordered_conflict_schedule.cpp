// run_in_conflict_order gives the result of running the points one after the other, on any number of threads.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "../src/GrowPatchStraightLoss.hpp"
#include "vc/core/util/OrderedConflictSchedule.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
constexpr int kSize = 64;

// Like a local solve: moves the cells within the radius of `p`, from all those it reads, so the order matters.
void solve(std::vector<double>& grid, const cv::Vec2i& p, int radius)
{
    double sum = 0;
    const auto disc = [&](int reach, const auto& visit) {
        for (int y = -reach; y <= reach; ++y)
            for (int x = -reach; x <= reach; ++x)
                if (const int gy = p[0] + y, gx = p[1] + x; gy >= 0 && gy < kSize && gx >= 0 && gx < kSize && y * y + x * x <= reach * reach)
                    visit(grid[gy * kSize + gx]);
    };
    disc(radius, [&](double& v) { sum += v; });
    for (int i = 0; i < 200; ++i) sum = std::sin(sum) + p[0] + 0.5 * p[1];
    disc(radius, [&](double& v) { v = 0.5 * v + sum; });
}

std::vector<cv::Vec2i> frame()
{
    std::vector<cv::Vec2i> points;
    for (int x = 0; x < kSize; ++x) points.push_back({0, x});
    for (int y = 1; y + 1 < kSize; ++y) points.insert(points.end(), {{y, 0}, {y, kSize - 1}});
    for (int x = 0; x < kSize; ++x) points.push_back({kSize - 1, x});
    return points;
}
}  // namespace

TEST_CASE("the result does not depend on the number of threads")
{
    auto scattered = frame();
    for (int y = 0; y < kSize; y += 3)
        for (int x = 0; x < kSize; x += 2) scattered.push_back({y, x});
    std::shuffle(scattered.begin(), scattered.end(), std::mt19937(7));
    for (const int radius : {1, 3, 8})
        for (const auto& points : {frame(), scattered}) {
            const LocalSolveConflicts conflicts(radius);
            std::vector<double> expected(kSize * kSize, 1.0);
            for (const auto& p : points) solve(expected, p, radius);
            for (const int threads : {1, 2, 4, 16}) {
                std::vector<double> grid(kSize * kSize, 1.0);
                run_in_conflict_order(points, conflicts.reach(), conflicts, threads, [&](std::size_t i) { solve(grid, points[i], radius); });
                CHECK(grid == expected);
            }
        }
}

TEST_CASE("points that do not conflict run together")
{
    const std::vector<cv::Vec2i> points{{0, 0}, {-100, 100}};
    const LocalSolveConflicts conflicts(3);
    std::atomic<int> started{0};
    run_in_conflict_order(points, conflicts.reach(), conflicts, 2, [&](std::size_t) {
        ++started;
        while (started < 2) std::this_thread::yield();
    });
    CHECK(started == 2);
}

TEST_CASE("an exception ends the run and reaches the caller; no points is no work")
{
    const auto points = frame();
    const LocalSolveConflicts conflicts(3);
    for (const int threads : {1, 4})
        CHECK_THROWS_AS(run_in_conflict_order(points, conflicts.reach(), conflicts, threads, [](std::size_t i) {
            if (i == 20) throw std::runtime_error("solve failed");
        }), std::runtime_error);
    run_in_conflict_order({}, 1, conflicts, 4, [](std::size_t) { FAIL("no point to run"); });
}
