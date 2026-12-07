// SPDX-License-Identifier: GPL-3.0-or-later
#include "test_framework.hpp"

#include <array>
#include <atomic>

#include "tn/thread_pool.hpp"

TEST_CASE(thread_pool_processes_every_partition_after_resize) {
    tn::ThreadPool pool(1);
    for (unsigned round = 0; round < 40; ++round) {
        pool.set_concurrency(1 + round % 4);
        for (int pass = 0; pass < 3; ++pass) {
            std::array<std::atomic<int>, 73> hits{};
            for (auto& hit : hits) hit.store(0);
            pool.parallel_for(hits.size(), [&](int64_t begin, int64_t end) {
                for (auto i = begin; i < end; ++i) ++hits[i];
            });
            bool visited_once = true;
            for (const auto& hit : hits) visited_once &= hit.load() == 1;
            CHECK(visited_once);
        }
    }
}
