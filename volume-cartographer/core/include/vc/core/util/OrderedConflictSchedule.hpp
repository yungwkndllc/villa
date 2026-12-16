#pragma once

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <map>
#include <mutex>
#include <queue>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <opencv2/core/matx.hpp>

// Runs work(i) for every point on `threads` threads with the result of running them one after the other in order:
// a point starts once every earlier point it conflicts with is done. conflicts(a, b) is true when either point's work
// touches what the other's reads or writes, and only for points at most `reach` apart along each axis.
// `work` must not depend on the thread it runs on. The first exception ends the run and is rethrown.
template <class Conflicts, class Work>
void run_in_conflict_order(const std::vector<cv::Vec2i>& points, int reach, const Conflicts& conflicts, int threads, const Work& work)
{
    const std::size_t count = points.size();
    threads = static_cast<int>(std::min<std::size_t>(std::max(threads, 1), count));
    if (threads <= 1) {
        for (std::size_t i = 0; i < count; ++i) work(i);
        return;
    }

    std::vector<std::vector<std::size_t>> later(count);  // the conflicting points that wait for each point
    std::vector<std::size_t> waiting(count, 0);          // the earlier points each point still waits for
    const int cell = std::max(reach, 1);
    const auto cell_of = [cell](int v) { return v >= 0 ? v / cell : -((-v + cell - 1) / cell); };
    std::map<std::pair<int, int>, std::vector<std::size_t>> cells;
    for (std::size_t i = 0; i < count; ++i) {
        const int cy = cell_of(points[i][0]), cx = cell_of(points[i][1]);
        for (int y = cy - 1; y <= cy + 1; ++y)
            for (int x = cx - 1; x <= cx + 1; ++x)
                if (const auto near = cells.find({y, x}); near != cells.end())
                    for (const std::size_t j : near->second)
                        if (conflicts(points[j], points[i])) {
                            later[j].push_back(i);
                            ++waiting[i];
                        }
        cells[{cy, cx}].push_back(i);
    }
    // The longest chain each point holds up: those go first. The choice only affects the time taken.
    std::vector<std::size_t> chain(count, 1);
    for (std::size_t i = count; i-- > 0;)
        for (const std::size_t j : later[i]) chain[i] = std::max(chain[i], chain[j] + 1);

    std::mutex mutex;
    std::condition_variable wake;
    std::priority_queue<std::pair<std::size_t, std::size_t>> ready;
    std::size_t done = 0;
    std::exception_ptr error;
    for (std::size_t i = 0; i < count; ++i)
        if (!waiting[i]) ready.emplace(chain[i], i);

    const auto run = [&] {
        std::unique_lock lock(mutex);
        for (;;) {
            wake.wait(lock, [&] { return error || done == count || !ready.empty(); });
            if (error || done == count) return;
            const std::size_t i = ready.top().second;
            ready.pop();
            lock.unlock();
            std::exception_ptr failure;
            try {
                work(i);
            } catch (...) {
                failure = std::current_exception();
            }
            lock.lock();
            if (failure && !error) error = failure;
            ++done;
            std::size_t released = 0;
            for (const std::size_t j : later[i])
                if (--waiting[j] == 0) {
                    ready.emplace(chain[j], j);
                    ++released;
                }
            // This thread takes one of them itself.
            if (error || done == count) wake.notify_all();
            else for (; released > 1; --released) wake.notify_one();
        }
    };
    std::vector<std::thread> others;
    others.reserve(threads - 1);
    try {
        for (int t = 1; t < threads; ++t) others.emplace_back(run);
    } catch (const std::system_error&) {
        // Fewer threads do the same work.
    }
    run();
    for (auto& other : others) other.join();
    if (error) std::rethrow_exception(error);
}
