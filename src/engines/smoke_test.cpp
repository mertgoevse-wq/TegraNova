// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/smoke_test.hpp"

#include <algorithm>
#include <cstdio>

#include "tn/engine.hpp"
#include "tn/fs.hpp"
#include "tn/log.hpp"
#include "tn/platform.hpp"
#include "tn/sha256.hpp"

namespace tn {
namespace {

// The canonical smoke prompt. It is short, ASCII-only and semantically simple
// so that a tokeniser bug shows up immediately instead of hiding behind
// clever wording.
constexpr const char* kDefaultPrompt = "The capital of France is";

constexpr const char* kDefaultCaseName = "smoke-capital-france";

std::string sanitize_sha(const std::string& s) {
    std::string out;
    out.reserve(64);
    for (char c : s) {
        if ((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')) out.push_back(c);
    }
    return out;
}

}  // namespace

const char* smoke_result_name(SmokeResult r) {
    switch (r) {
        case SmokeResult::Passed: return "passed";
        case SmokeResult::NoSpec: return "no_spec";
        case SmokeResult::LoadFailed: return "load_failed";
        case SmokeResult::GenerationFailed: return "generation_failed";
        case SmokeResult::MismatchedTokens: return "mismatched_tokens";
        case SmokeResult::MismatchedText: return "mismatched_text";
        case SmokeResult::Timeout: return "timeout";
        case SmokeResult::Cancelled: return "cancelled";
    }
    return "unknown";
}

Json SmokeCase::to_json() const {
    Json j = Json::object();
    j["name"] = name;
    j["prompt"] = prompt;
    j["max_tokens"] = static_cast<uint32_t>(max_tokens);
    Json toks = Json::array();
    for (int32_t t : expected_tokens) toks.push_back(Json(static_cast<int64_t>(t)));
    j["expected_tokens"] = toks;
    j["expected_text"] = expected_text;
    return j;
}

Json SmokeSpec::to_json() const {
    Json j = Json::object();
    j["schema"] = "tegranova.smoke-spec/1";
    j["model_sha256"] = model_sha256;
    j["model_name"] = model_name;
    j["arch"] = arch;
    j["quantization"] = quantization;
    Json arr = Json::array();
    for (const auto& c : cases) arr.push_back(c.to_json());
    j["cases"] = arr;
    return j;
}

Result<SmokeSpec> SmokeSpec::from_json(const Json& j) {
    SmokeSpec s;
    s.model_sha256 = j["model_sha256"].as_string("");
    s.model_name = j["model_name"].as_string("");
    s.arch = j["arch"].as_string("");
    s.quantization = j["quantization"].as_string("");
    if (s.model_sha256.size() != 64) {
        return Result<SmokeSpec>::failure(Code::ParseError, "smoke spec has no valid model_sha256");
    }
    const Json& cases = j["cases"];
    if (!cases.is_array() || cases.size() == 0) {
        return Result<SmokeSpec>::failure(Code::ParseError, "smoke spec has no cases");
    }
    for (size_t i = 0; i < cases.size(); ++i) {
        const Json& c = cases[i];
        SmokeCase sc;
        sc.name = c["name"].as_string("case" + std::to_string(i));
        sc.prompt = c["prompt"].as_string("");
        sc.max_tokens = static_cast<int32_t>(c["max_tokens"].as_int(16));
        sc.expected_text = c["expected_text"].as_string("");
        const Json& toks = c["expected_tokens"];
        if (toks.is_array()) {
            for (size_t t = 0; t < toks.size(); ++t) {
                sc.expected_tokens.push_back(static_cast<int32_t>(toks[t].as_int(0)));
            }
        }
        if (sc.prompt.empty()) continue;
        s.cases.push_back(std::move(sc));
    }
    if (s.cases.empty()) {
        return Result<SmokeSpec>::failure(Code::ParseError, "smoke spec contains no usable case");
    }
    return Result<SmokeSpec>::success(std::move(s));
}

Json SmokeOutcome::to_json() const {
    Json j = Json::object();
    j["case"] = case_name;
    j["result"] = smoke_result_name(result);
    j["prompt"] = prompt;
    j["observed_text"] = observed_text;
    j["expected_text"] = expected_text;
    Json toks = Json::array();
    for (int32_t t : observed_tokens) toks.push_back(Json(static_cast<int64_t>(t)));
    j["observed_tokens"] = toks;
    j["generation_time_s"] = generation_time_s;
    j["tokens_generated"] = static_cast<uint32_t>(tokens_generated);
    j["error"] = error_message;
    j["reference_recorded"] = reference_recorded;
    return j;
}

Json SmokeReport::to_json() const {
    Json j = Json::object();
    j["schema"] = "tegranova.smoke-report/1";
    j["model_path"] = model_path;
    j["model_sha256"] = model_sha256;
    j["arch"] = arch;
    j["spec_found"] = spec_found;
    j["all_passed"] = all_passed();
    Json arr = Json::array();
    for (const auto& o : outcomes) arr.push_back(o.to_json());
    j["outcomes"] = arr;
    return j;
}

bool SmokeReport::all_passed() const {
    if (outcomes.empty()) return false;
    for (const auto& o : outcomes) {
        if (o.result != SmokeResult::Passed) return false;
    }
    return true;
}

std::string sha256_of_file(const std::string& path) {
    auto r = sha256_file(path);
    if (!r.ok()) return std::string();
    return *r;
}

std::string spec_dir(const std::string& root) { return fs::join(root, "smoke"); }

Result<SmokeSpec> load_spec(const std::string& root, const std::string& sha256) {
    const std::string clean = sanitize_sha(sha256);
    if (clean.size() != 64) {
        return Result<SmokeSpec>::failure(Code::NotFound, "no sha256 given");
    }
    const std::string path = fs::join(spec_dir(root), clean + ".json");
    if (!fs::exists(path)) {
        return Result<SmokeSpec>::failure(Code::NotFound, "no smoke spec for " + clean);
    }
    auto parsed = Json::parse_file(path);
    if (!parsed.ok()) return Result<SmokeSpec>::failure(parsed.status);
    return SmokeSpec::from_json(*parsed);
}

Status save_spec(const std::string& root, const SmokeSpec& spec) {
    const std::string clean = sanitize_sha(spec.model_sha256);
    if (clean.size() != 64) return Status::error(Code::InvalidArgument, "smoke spec has no valid sha256");
    Status st = fs::ensure_dirs(spec_dir(root));
    if (!st.ok()) return st;
    SmokeSpec copy = spec;
    copy.model_sha256 = clean;
    return copy.to_json().write_file(fs::join(spec_dir(root), clean + ".json"));
}

Status run_smoke_test(const std::string& path, const std::string& root, const SmokeOptions& options,
                      SmokeReport& report, const SmokeProgressFn& progress,
                      const std::function<bool()>& cancel) {
    report = SmokeReport{};
    report.model_path = path;

    if (!fs::exists(path)) {
        report.outcomes.push_back(SmokeOutcome{"", SmokeResult::LoadFailed, "", "", "", {}, 0.0, 0,
                                               "model file not found: " + path});
        return Status::error(Code::NotFound, "model file not found: " + path);
    }

    Engine::Options opts;
    opts.n_threads = options.n_threads;
    opts.n_ctx = options.n_ctx;
    auto engine = Engine::load(path, opts);
    if (!engine.ok()) {
        report.outcomes.push_back(SmokeOutcome{"", SmokeResult::LoadFailed, "", "", "", {}, 0.0, 0,
                                               engine.status.message});
        return engine.status;
    }
    return run_smoke_test_loaded(**engine, path, root, options, report, progress, cancel);
}

Status run_smoke_test_loaded(Engine& engine, const std::string& path, const std::string& root,
                             const SmokeOptions& options, SmokeReport& report, const SmokeProgressFn& progress,
                             const std::function<bool()>& cancel) {
    report = SmokeReport{};
    report.model_path = path;

    const std::string sha = sha256_of_file(path);
    if (sha.empty()) {
        report.outcomes.push_back(SmokeOutcome{"", SmokeResult::LoadFailed, "", "", "", {}, 0.0, 0,
                                               "could not hash model file"});
        return Status::error(Code::IoError, "could not hash model file");
    }
    report.model_sha256 = sha;

    auto spec_result = load_spec(root, sha);
    SmokeSpec spec;
    bool have_spec = spec_result.ok();
    if (have_spec) {
        spec = *spec_result;
        report.spec_found = true;
    }

    report.arch = engine.info().arch;

    // Cases: either the recorded ones, or a single default case that captures
    // the current behaviour when the caller asked us to auto-register.
    std::vector<SmokeCase> cases;
    if (have_spec && !spec.cases.empty()) {
        cases = spec.cases;
    } else {
        SmokeCase c;
        c.name = kDefaultCaseName;
        c.prompt = kDefaultPrompt;
        c.max_tokens = 16;
        cases.push_back(c);
    }

    for (const SmokeCase& c : cases) {
        SmokeOutcome outcome;
        outcome.case_name = c.name;
        outcome.prompt = c.prompt;
        outcome.expected_text = c.expected_text;

        if (cancel && cancel()) {
            outcome.result = SmokeResult::Cancelled;
            outcome.error_message = "cancelled before the case ran";
            report.outcomes.push_back(outcome);
            if (progress) progress(outcome);
            return Status::error(Code::Cancelled, "smoke test cancelled");
        }

        GenerationParams params;
        params.max_tokens = c.max_tokens > 0 ? c.max_tokens : 16;
        params.temperature = 0.0f;  // greedy: reproducible on every platform
        params.top_p = 1.0f;
        params.top_k = 0;
        params.repeat_penalty = 1.0f;
        params.seed = 1;  // irrelevant for greedy, but keeps the RNG deterministic

        const double deadline = Clock::monotonic_s() + options.timeout_s;
        std::string text;
        std::vector<int32_t> ids;
        auto token_cb = [&](int32_t id, const std::string& piece) {
            text += piece;
            ids.push_back(id);
            return true;
        };
        auto time_cb = [&]() { return Clock::monotonic_s() > deadline || (cancel && cancel()); };

        const double t0 = Clock::monotonic_s();
        auto gen = engine.generate_text(c.prompt, params, token_cb, true, time_cb);
        outcome.generation_time_s = Clock::monotonic_s() - t0;
        outcome.observed_text = text;
        outcome.observed_tokens = ids;
        outcome.tokens_generated = static_cast<uint32_t>(ids.size());

        if (!gen.ok()) {
            outcome.result = SmokeResult::GenerationFailed;
            outcome.error_message = gen.status.message;
        } else if (gen->cancelled) {
            // The engine reports an abort as a successful but cancelled run. The
            // deadline and the user both land here; the user poll is checked again
            // to tell them apart.
            const bool user_cancelled = cancel && cancel();
            outcome.result = user_cancelled ? SmokeResult::Cancelled : SmokeResult::Timeout;
            outcome.error_message = user_cancelled ? "cancelled by user" : "generation exceeded the time limit";
        } else if (ids.empty()) {
            outcome.result = SmokeResult::GenerationFailed;
            outcome.error_message = "model produced no tokens";
        } else if (!have_spec) {
            // No recorded expectation: the model works, we just do not know
            // what it "should" say yet.
            outcome.result = options.record_observed ? SmokeResult::Passed : SmokeResult::NoSpec;
            if (options.record_observed) {
                SmokeCase recorded = c;
                recorded.expected_tokens = ids;
                recorded.expected_text = text;
                SmokeSpec new_spec;
                new_spec.model_sha256 = sha;
                new_spec.model_name = fs::basename(path);
                new_spec.arch = report.arch;
                new_spec.quantization = engine.info().quantization;
                new_spec.cases.push_back(recorded);
                const Status st = save_spec(root, new_spec);
                if (!st.ok()) {
                    outcome.result = SmokeResult::NoSpec;
                    outcome.error_message = "could not store the reference: " + st.message;
                } else {
                    outcome.expected_text = text;
                    outcome.reference_recorded = true;
                    report.spec_found = true;
                }
            } else {
                outcome.error_message = "no reference recorded for this model yet";
            }
        } else {
            // Compare token-for-token first: that is the strictest and the most
            // useful signal (a text difference can come from decoding, a token
            // difference means the maths drifted).
            // `cases` was taken from the spec, so `c` is the recorded expectation.
            const SmokeCase& expected = c;
            const bool same_len = expected.expected_tokens.size() == ids.size();
            bool same_tokens = same_len;
            if (same_len) {
                for (size_t i = 0; i < ids.size(); ++i) {
                    if (ids[i] != expected.expected_tokens[i]) {
                        same_tokens = false;
                        break;
                    }
                }
            }
            if (same_tokens) {
                outcome.result = SmokeResult::Passed;
            } else if (!expected.expected_text.empty() && expected.expected_text == text) {
                // Same text, different token split: the model is fine, the
                // reference was recorded with a different tokeniser build.
                outcome.result = SmokeResult::Passed;
                outcome.error_message = "token ids differ but the text matches the reference";
            } else {
                outcome.result = SmokeResult::MismatchedTokens;
                outcome.expected_text = expected.expected_text;
                outcome.error_message = "output differs from the recorded reference";
            }
        }
        report.outcomes.push_back(outcome);
        if (progress) progress(outcome);
        if (outcome.result == SmokeResult::Cancelled) {
            return Status::error(Code::Cancelled, "smoke test cancelled");
        }
    }

    TN_INFO("smoke", "%s (%s): %s", fs::basename(path).c_str(), sha.c_str(),
            report.all_passed() ? "passed" : "failed");
    return Status::success();
}

}  // namespace tn
