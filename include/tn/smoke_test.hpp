// Post-download smoke test: run a fixed prompt with a deterministic sampler and
// compare against a per-model expected output (keyed by sha256 of the GGUF).
//
// Why this exists: the existing parity tests in tests/ check the math kernels
// against an external reference (llama.cpp). What they do *not* do is catch a
// file that loaded cleanly but tokenised something subtly different from what
// we recorded. The smoke test is a cheap end-to-end "did this download produce
// a usable model?" gate that the UI runs once after a download completes and
// again any time the user presses "Test" on a model card.
//
// Design constraints:
//  * No network, no audio, no GPU. CPU-only, deterministic.
//  * The expected output lives next to the model under <data>/smoke/<sha256>.json
//    so the user can audit it and add their own. The file format is JSON for
//    the same reason the rest of the project uses JSON.
//  * The result is one of: passed, mismatched_tokens, mismatched_text,
//    load_failed, generation_failed, timeout, no_spec. Anything other than
//    "passed" must be visible in the UI before the model is offered for chat.
//  * The smoke test is short (a handful of tokens, greedy, no chat template)
//    so it runs in seconds even on A57.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "tn/json.hpp"
#include "tn/status.hpp"

namespace tn {

class Engine;

enum class SmokeResult {
    Passed,
    NoSpec,
    LoadFailed,
    GenerationFailed,
    MismatchedTokens,
    MismatchedText,
    Timeout,
    Cancelled,
};

const char* smoke_result_name(SmokeResult r);

// A single deterministic completion to test.
struct SmokeCase {
    std::string name;             // "smoke-capital-france" or any short tag
    std::string prompt;           // raw prompt text (tokenised with add_special=true)
    int32_t max_tokens = 16;      // short by design
    std::vector<int32_t> expected_tokens;   // ground truth (greedy, no sampling)
    std::string expected_text;    // pre-rendered text for human readability

    Json to_json() const;
};

// A model-specific bundle: cases are looked up by sha256 of the GGUF file.
struct SmokeSpec {
    std::string model_sha256;                 // 64-char lower-hex
    std::string model_name;                   // display label
    std::string arch;                         // llama / qwen2 / qwen3
    std::string quantization;                 // e.g. "Q8_0/Q4_K" or "F16"
    std::vector<SmokeCase> cases;             // one is enough; many allowed

    Json to_json() const;
    static Result<SmokeSpec> from_json(const Json& j);
};

struct SmokeOptions {
    uint32_t n_threads = 0;        // 0 = auto
    uint32_t n_ctx = 0;            // 0 = engine default
    double timeout_s = 30.0;       // hard cap on generation time
    bool record_observed = false;  // auto-register mode: when no spec exists
};

// One result for one (model, case) pair.
struct SmokeOutcome {
    std::string case_name;
    SmokeResult result = SmokeResult::NoSpec;
    std::string prompt;
    std::string observed_text;
    std::string expected_text;
    std::vector<int32_t> observed_tokens;
    double generation_time_s = 0.0;
    uint32_t tokens_generated = 0;
    std::string error_message;
    // True when this run stored the observed output as the new reference.
    // Such a pass only shows that the model is self-consistent; it is not an
    // independent check against a reference implementation.
    bool reference_recorded = false;
    Json to_json() const;
};

struct SmokeReport {
    std::string model_path;
    std::string model_sha256;
    std::string arch;
    bool spec_found = false;
    std::vector<SmokeOutcome> outcomes;
    bool all_passed() const;
    Json to_json() const;
};

using SmokeProgressFn = std::function<void(const SmokeOutcome&)>;

// Runs all cases against the file at `path`. If no spec is on disk for this
// sha256 and `options.record_observed` is true, the observed output is
// captured into a new spec at <root>/smoke/<sha256>.json and the report says
// "passed (auto-registered)".
Status run_smoke_test(const std::string& path, const std::string& root,
                     const SmokeOptions& options, SmokeReport& report,
                     const SmokeProgressFn& progress = nullptr,
                     const std::function<bool()>& cancel = nullptr);

// Same as run_smoke_test, but reuses an engine the caller already loaded for
// `path`. The device must never hold two copies of a model at once, so the UI
// uses this variant right after a successful load.
Status run_smoke_test_loaded(Engine& engine, const std::string& path, const std::string& root,
                             const SmokeOptions& options, SmokeReport& report,
                             const SmokeProgressFn& progress = nullptr,
                             const std::function<bool()>& cancel = nullptr);

// Loads a spec from <root>/smoke/<sha256>.json. Empty sha256 => not found.
Result<SmokeSpec> load_spec(const std::string& root, const std::string& sha256);

// Writes a spec atomically.
Status save_spec(const std::string& root, const SmokeSpec& spec);

// Compute the sha256 of a file as 64-char lower hex. Empty string on error.
std::string sha256_of_file(const std::string& path);

// Default spec directory: <root>/smoke/. Created if missing.
std::string spec_dir(const std::string& root);

}  // namespace tn
