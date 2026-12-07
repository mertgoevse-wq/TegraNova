// Shared benchmark record writer.
// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/benchmark.hpp"

#include <string>

#include "tn/fs.hpp"
#include "tn/log.hpp"

namespace tn {

Status record_benchmark_run(const Paths& paths, const Json& run) {
    const std::string file = fs::join(paths.benchmarks, "latest.json");
    Json latest = Json::object();
    if (auto existing = fs::read_file(file); existing.ok()) {
        auto parsed = Json::parse(*existing);
        if (parsed.ok()) latest = *parsed;
    }
    latest["schema"] = "tegranova.benchmark/1";
    Json runs = latest["runs"].is_array() ? latest["runs"] : Json::array();
    Json kept = Json::array();
    kept.push_back(run);
    for (size_t i = 0; i < runs.size() && kept.size() < 8; ++i) kept.push_back(runs[i]);
    latest["runs"] = kept;
    fs::ensure_dirs(paths.benchmarks);
    const Status st = latest.write_file(file, 2);
    if (!st.ok()) TN_WARN("bench", "could not write %s: %s", file.c_str(), st.message.c_str());
    return st;
}

}  // namespace tn
