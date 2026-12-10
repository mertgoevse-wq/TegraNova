// CPU scheduling policy for the Switch (and the host harness).
//
// The Tegra X1 in the Nintendo Switch carries two core classes:
//
//   * 4x Cortex-A57 @ 1020 MHz - the "application" cores (core IDs 0-3).
//   * 4x Cortex-A53 @  800 MHz - the "system" cores (core IDs 4-7) that the
//     Horizon OS itself runs on.
//
// Horizon does not let a title schedule anywhere by default. The kernel
// exposes the set of usable core IDs per process through
// `svcGetInfo(InfoType_CoreMask)` and clamps every per-thread affinity mask
// (`svcSetThreadCoreMask`) to that set. This module contains only the pure
// policy: which core a worker of a given role gets, with which affinity mask
// and which thread priority. The platform layer performs the syscalls.
//
// Evidence level of the policy: HOST_TESTED (unit tests). Whether the A53
// cores are actually reachable for a retail title is measured at runtime and
// reported in the diagnostics export - it is never assumed here.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace tn {

// What a worker thread is used for. Compute workers run the matvec kernels
// and want the fastest cores; helper workers do I/O bound work (tokenizer,
// HTTP, download, PNG encode) and are happy on slower cores.
enum class CoreRole : uint8_t { Compute = 0, Helper = 1 };

// Core classes of the target SoC.
enum class CoreClass : uint8_t { Fast = 0, Slow = 1 };

struct CoreTopology {
    uint32_t fast_core_count = 4;    // Cortex-A57 application cores (IDs 0..3)
    uint32_t slow_core_count = 4;    // Cortex-A53 system cores (IDs 4..7)
    uint64_t process_mask = 0;       // mask the OS allows for this process
    bool mask_known = false;         // false: the OS did not report a mask

    uint64_t fast_mask() const;
    uint64_t slow_mask() const;
    uint64_t usable_mask() const;
    bool slow_cores_usable() const { return slow_mask() != 0; }
    uint32_t usable_count() const;
};

// One planned worker thread.
struct CoreAssignment {
    CoreRole role = CoreRole::Compute;
    unsigned core = 0;          // preferred core ID
    uint64_t affinity = 0;      // mask the thread may run on
    int priority = 0;           // Horizon thread priority (lower = higher)
    bool pinned = true;         // affinity is a single core
    std::string label;
};

// Thread priorities used by the pool. Horizon priorities run from 0x00
// (highest) to 0x3F (lowest); the OS uses the middle of that range for
// foreground work.
constexpr int kComputeThreadPriority = 0x20;
constexpr int kHelperThreadPriority = 0x28;

// Number of compute workers to use for `threads` participants.
unsigned plan_compute_workers(unsigned threads);

// Number of helper workers for a scheduling policy.
//
//   "fast_only"  - never use the slow cores (classic behaviour).
//   "auto"       - one helper per usable slow core, none otherwise.
//   "all_cores"  - one helper per slow core, also when the OS does not grant
//                  them (the helpers then share the fast cores).
unsigned plan_helper_workers(const CoreTopology& topology, const std::string& policy);

// Places `compute_workers` compute workers and `helper_workers` helper
// workers on the cores described by `topology`.
//
// Rules:
//   1. Compute workers get single-core affinity on the fast cores, spread
//      evenly. When more compute workers than fast cores exist, the extra
//      workers share the whole fast mask so the OS scheduler can balance.
//   2. Helper workers get single-core affinity on the slow (A53) cores when
//      the process mask allows them. When it does not, they fall back to the
//      fast mask and are marked as not pinned to a slow core.
//   3. The caller's own core is never handed out as a pinned core, so the
//      calling thread keeps running where it is.
std::vector<CoreAssignment> plan_core_assignments(const CoreTopology& topology, unsigned compute_workers,
                                                   unsigned helper_workers, unsigned caller_core = 0xFFFFFFFFu);

// Human readable one-line summary for the diagnostics export and the UI.
std::string describe_topology(const CoreTopology& topology);

// "0xF (A57 x4)" style rendering of a core mask.
std::string format_core_mask(uint64_t mask);

}  // namespace tn
