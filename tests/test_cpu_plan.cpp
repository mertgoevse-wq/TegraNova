// SPDX-License-Identifier: GPL-3.0-or-later
#include "test_framework.hpp"

#include <set>

#include "tn/cpu_plan.hpp"

using tn::CoreAssignment;
using tn::CoreRole;
using tn::CoreTopology;

TEST_CASE(cpu_plan_topology_masks_follow_the_process_mask) {
    CoreTopology retail;  // Horizon gives a title the four A57 cores
    retail.fast_core_count = 4;
    retail.slow_core_count = 4;
    retail.process_mask = 0xFull;
    retail.mask_known = true;

    CHECK_EQ(retail.fast_mask(), 0xFull);
    CHECK_EQ(retail.slow_mask(), 0ull);
    CHECK(!retail.slow_cores_usable());
    CHECK_EQ(retail.usable_count(), 4u);

    CoreTopology extended = retail;
    extended.process_mask = 0xFFull;  // A53 cores included
    CHECK_EQ(extended.slow_mask(), 0xF0ull);
    CHECK(extended.slow_cores_usable());
    CHECK_EQ(extended.usable_count(), 8u);

    CoreTopology unknown;  // the OS did not report a mask
    unknown.mask_known = false;
    CHECK_EQ(unknown.fast_mask(), 0xFull);
    CHECK_EQ(unknown.slow_mask(), 0ull);
    CHECK(!unknown.slow_cores_usable());
}

TEST_CASE(cpu_plan_places_compute_workers_on_fast_cores) {
    CoreTopology topo;
    topo.process_mask = 0xFull;
    topo.mask_known = true;

    auto plan = tn::plan_core_assignments(topo, 3, 0);
    CHECK_EQ(plan.size(), size_t{3});
    std::set<unsigned> used;
    for (const auto& a : plan) {
        CHECK(a.role == CoreRole::Compute);
        CHECK(a.pinned);
        CHECK_EQ(a.affinity, 1ull << a.core);
        CHECK(a.core < 4);
        CHECK_EQ(a.priority, tn::kComputeThreadPriority);
        used.insert(a.core);
    }
    CHECK_EQ(used.size(), size_t{3});
}

TEST_CASE(cpu_plan_never_pins_a_worker_to_the_caller_core) {
    CoreTopology topo;
    topo.process_mask = 0xFull;
    topo.mask_known = true;

    auto plan = tn::plan_core_assignments(topo, 4, 0, 2);
    for (const auto& a : plan) CHECK(a.core != 2u);
}

TEST_CASE(cpu_plan_spreads_more_workers_than_cores) {
    CoreTopology topo;
    topo.process_mask = 0xFull;
    topo.mask_known = true;

    auto plan = tn::plan_core_assignments(topo, 6, 0);
    CHECK_EQ(plan.size(), size_t{6});
    std::set<unsigned> used;
    for (const auto& a : plan) {
        used.insert(a.core);
        CHECK_EQ(a.affinity, 1ull << a.core);
    }
    CHECK_EQ(used.size(), size_t{4});  // reused, but every worker is pinned
}

TEST_CASE(cpu_plan_uses_slow_cores_for_helpers_when_allowed) {
    CoreTopology topo;
    topo.process_mask = 0xFFull;
    topo.mask_known = true;

    auto plan = tn::plan_core_assignments(topo, 2, 2);
    CHECK_EQ(plan.size(), size_t{4});
    unsigned helpers = 0;
    for (const auto& a : plan) {
        if (a.role != CoreRole::Helper) continue;
        ++helpers;
        CHECK(a.core >= 4u);
        CHECK_EQ(a.affinity, 1ull << a.core);
        CHECK_EQ(a.priority, tn::kHelperThreadPriority);
    }
    CHECK_EQ(helpers, 2u);
}

TEST_CASE(cpu_plan_helpers_fall_back_when_slow_cores_are_not_allowed) {
    CoreTopology topo;
    topo.process_mask = 0xFull;  // retail title: A57 only
    topo.mask_known = true;

    auto plan = tn::plan_core_assignments(topo, 1, 2);
    unsigned helpers = 0;
    for (const auto& a : plan) {
        if (a.role != CoreRole::Helper) continue;
        ++helpers;
        CHECK(!a.pinned);
        CHECK_EQ(a.affinity, 0xFull);
    }
    CHECK_EQ(helpers, 2u);
}

TEST_CASE(cpu_plan_describes_topology_for_the_diagnostics_export) {
    CoreTopology topo;
    topo.process_mask = 0xFFull;
    topo.mask_known = true;
    const std::string text = tn::describe_topology(topo);
    CHECK(text.find("0xF") != std::string::npos);
    CHECK(text.find("A53 usable") != std::string::npos);

    CoreTopology retail = topo;
    retail.process_mask = 0xFull;
    CHECK(tn::describe_topology(retail).find("A53 not in process mask") != std::string::npos);
    CHECK_EQ(tn::format_core_mask(0xFull), std::string("0xF"));
}

TEST_CASE(cpu_plan_compute_worker_count_keeps_the_caller) {
    CHECK_EQ(tn::plan_compute_workers(1), 0u);
    CHECK_EQ(tn::plan_compute_workers(4), 3u);
    CHECK_EQ(tn::plan_compute_workers(0), 1u);
    CHECK_EQ(tn::plan_compute_workers(2), 1u);
}
