// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/cpu_plan.hpp"

#include <algorithm>
#include <cstdio>

namespace tn {
namespace {

uint64_t mask_range(uint32_t first, uint32_t count) {
    if (count == 0 || count >= 64) return 0;
    return ((1ull << count) - 1ull) << first;
}

}  // namespace

uint64_t CoreTopology::fast_mask() const {
    const uint64_t raw = mask_range(0, fast_core_count);
    if (!mask_known || process_mask == 0) return raw;
    return raw & process_mask;
}

uint64_t CoreTopology::slow_mask() const {
    const uint64_t raw = mask_range(fast_core_count, slow_core_count);
    if (!mask_known || process_mask == 0) return 0;  // no mask: do not touch slow cores
    return raw & process_mask;
}

uint64_t CoreTopology::usable_mask() const { return fast_mask() | slow_mask(); }

uint32_t CoreTopology::usable_count() const {
    uint64_t m = usable_mask();
    uint32_t n = 0;
    while (m) {
        n += static_cast<uint32_t>(m & 1u);
        m >>= 1;
    }
    return n ? n : 1u;
}

unsigned plan_compute_workers(unsigned threads) {
    if (threads == 0) return 1;   // auto: one worker plus the calling thread
    if (threads <= 1) return 0;  // the calling thread alone
    return threads - 1u;         // the calling thread participates as well
}

unsigned plan_helper_workers(const CoreTopology& topology, const std::string& policy) {
    if (policy == "fast_only") return 0;
    uint64_t slow = topology.slow_mask();
    if (!slow) {
        // "all_cores" still asks for helpers when the OS keeps the slow cores
        // away; they then share the fast cores with the compute workers.
        if (policy != "all_cores") return 0;
        slow = topology.fast_mask();
        if (!slow) return 0;
    }
    unsigned count = 0;
    while (slow) {
        count += static_cast<unsigned>(slow & 1u);
        slow >>= 1;
    }
    return std::min(count, 4u);
}

std::vector<CoreAssignment> plan_core_assignments(const CoreTopology& topology, unsigned compute_workers,
                                                   unsigned helper_workers, unsigned caller_core) {
    std::vector<CoreAssignment> plan;
    const uint64_t fast = topology.fast_mask();
    const uint64_t slow = topology.slow_mask();

    // Collect the usable fast core IDs in ascending order.
    std::vector<unsigned> fast_cores;
    for (unsigned c = 0; c < 64u; ++c) {
        if (fast & (1ull << c)) fast_cores.push_back(c);
    }
    std::vector<unsigned> slow_cores;
    for (unsigned c = 0; c < 64u; ++c) {
        if (slow & (1ull << c)) slow_cores.push_back(c);
    }

    // 1. Compute workers: one pinned fast core each, the rest share the mask.
    const unsigned compute_slots = fast_cores.empty() ? 1u : static_cast<unsigned>(fast_cores.size());
    for (unsigned i = 0; i < compute_workers; ++i) {
        CoreAssignment a;
        a.role = CoreRole::Compute;
        a.priority = kComputeThreadPriority;
        if (!fast_cores.empty()) {
            // Skip the caller's core for the first slot so the caller keeps it.
            unsigned pick = i % compute_slots;
            if (caller_core != 0xFFFFFFFFu && fast_cores.size() > 1u) {
                for (unsigned k = 0; k < static_cast<unsigned>(fast_cores.size()); ++k) {
                    if (fast_cores[(pick + k) % fast_cores.size()] != caller_core) {
                        pick = (pick + k) % static_cast<unsigned>(fast_cores.size());
                        break;
                    }
                }
            }
            a.core = fast_cores[pick];
            a.affinity = 1ull << a.core;
            a.pinned = true;
        } else {
            a.core = 0;
            a.affinity = fast;
            a.pinned = false;
        }
        a.label = "compute";
        plan.push_back(a);
    }

    // 2. Helper workers: slow cores when the process mask allows them.
    for (unsigned i = 0; i < helper_workers; ++i) {
        CoreAssignment a;
        a.role = CoreRole::Helper;
        a.priority = kHelperThreadPriority;
        if (!slow_cores.empty()) {
            a.core = slow_cores[i % slow_cores.size()];
            a.affinity = 1ull << a.core;
            a.pinned = true;
        } else {
            a.core = 0;
            a.affinity = fast;
            a.pinned = false;
        }
        a.label = "helper";
        plan.push_back(a);
    }
    return plan;
}

std::string format_core_mask(uint64_t mask) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "0x%llX", static_cast<unsigned long long>(mask));
    return buf;
}

std::string describe_topology(const CoreTopology& topology) {
    std::string out = "fast=" + format_core_mask(topology.fast_mask());
    out += " slow=" + format_core_mask(topology.slow_mask());
    out += topology.slow_cores_usable() ? " (A53 usable)" : " (A53 not in process mask)";
    if (topology.mask_known) {
        out += " process=" + format_core_mask(topology.process_mask);
    } else {
        out += " process=unknown";
    }
    return out;
}

}  // namespace tn
