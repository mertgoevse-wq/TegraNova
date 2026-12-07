// One writer for benchmarks/latest.json, shared by the host CLI and the NRO.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "tn/config.hpp"
#include "tn/json.hpp"

namespace tn {

// Prepend a measured run, keep at most 8 recent runs and write the file
// atomically. Returns the write status; callers log, they do not crash.
Status record_benchmark_run(const Paths& paths, const Json& run);

}  // namespace tn
