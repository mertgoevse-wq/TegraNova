// Backend registry and capability reporting.
//
// TegraNova never advertises acceleration that has not executed real AI
// operators. Each backend reports a status plus the concrete reason when it
// cannot run, which the UI and the diagnostics JSON surface verbatim.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "tn/platform.hpp"

namespace tn {

enum class BackendKind { CPU, Vulkan, Deko3D, OpenGL };

enum class SupportLevel {
    Unsupported,    // cannot work on this target, reason recorded
    NotImplemented, // route is plausible but TegraNova has no code yet
    Experimental,   // implemented, numerically unverified on hardware
    Supported,      // implemented and host-verified
    Verified,       // implemented and physically verified on Switch
};

const char* support_level_name(SupportLevel level);
const char* backend_kind_name(BackendKind kind);

struct BackendCapabilities {
    BackendKind kind = BackendKind::CPU;
    std::string name;
    std::string api_version;
    SupportLevel level = SupportLevel::Unsupported;
    bool compute = false;
    bool fp32 = true;
    bool fp16_storage = false;
    bool fp16_arithmetic = false;
    bool int8_dot = false;
    bool timestamp_queries = false;
    uint32_t max_workgroup = 0;
    uint64_t max_storage_buffer_bytes = 0;
    uint64_t max_shared_bytes = 0;
    uint32_t subgroup_size = 0;
    std::vector<std::string> operators;  // verified operator names
    std::string reason;                  // why the level is what it is
    std::string notes;
};

// Enumerates every route the mission requires us to consider, with the truth
// about each on the given hardware (real device or host harness).
std::vector<BackendCapabilities> enumerate_backends(const HardwareProfile& hw);

// Chooses the fastest usable backend for a requested operator set.
// With no GPU backend verified, this is CPU; the function still exists so the
// scheduler, UI and tests share one policy.
struct BackendChoice {
    BackendKind kind = BackendKind::CPU;
    std::string rationale;
};
BackendChoice choose_backend(const std::vector<BackendCapabilities>& caps, const std::vector<std::string>& operators);

}  // namespace tn
