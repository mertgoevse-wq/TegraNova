// SPDX-License-Identifier: GPL-3.0-or-later
#include "test_framework.hpp"

#include <array>
#include <atomic>

#include "tn/cpu_plan.hpp"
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

TEST_CASE(thread_pool_helper_workers_run_background_jobs) {
    tn::ThreadPool pool(3);
    pool.set_helper_workers(2);
    CHECK(pool.helper_count() >= 1u);

    std::atomic<int> ran{0};
    std::atomic<int> total{0};
    for (int i = 0; i < 8; ++i) {
        const bool queued = pool.submit_background([&] {
            ran.fetch_add(1);
            total.fetch_add(3);
        });
        CHECK(queued);
    }
    pool.wait_background();
    CHECK_EQ(ran.load(), 8);
    CHECK_EQ(total.load(), 24);

    // Without helpers the pool must refuse the job instead of dropping it.
    tn::ThreadPool solo(1);
    CHECK(!solo.submit_background([] {}));
    solo.wait_background();
}

TEST_CASE(thread_pool_topology_is_detected_on_every_platform) {
    const tn::CoreTopology topo = tn::ThreadPool::detect_topology();
    CHECK(topo.usable_count() >= 1u);
    CHECK(topo.fast_mask() != 0ull);
    tn::ThreadPool pool(0);
    CHECK(pool.concurrency() >= 1u);
}
