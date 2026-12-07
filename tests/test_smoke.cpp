// Post-download smoke test: reference recording, replay and mismatch detection.
//
// These tests use the generated tiny llama model, so they run in any checkout
// without a downloaded checkpoint and without network access.
// SPDX-License-Identifier: GPL-3.0-or-later
#include <cstdio>
#include <string>
#include <vector>

#ifdef _WIN32
#include <direct.h>
#else
#include <unistd.h>
#endif

#include "test_framework.hpp"
#include "tiny_model.hpp"
#include "tn/engine.hpp"
#include "tn/fs.hpp"
#include "tn/json.hpp"
#include "tn/smoke_test.hpp"

using namespace tn;

namespace {

// std::remove() cannot delete directories on MSVC; the POSIX path is only used
// by host builds elsewhere.
bool remove_empty_dir(const std::string& path) {
#ifdef _WIN32
    return _rmdir(path.c_str()) == 0;
#else
    return rmdir(path.c_str()) == 0;
#endif
}

// Every test works in its own directory so that parallel runs and leftover
// files cannot influence each other.
struct Sandbox {
    std::string dir;
    explicit Sandbox(const char* tag) {
        dir = std::string("tn_smoke_") + tag;
        fs::remove_file(fs::join(dir, "model.gguf"));
        fs::ensure_dirs(dir);
    }
    ~Sandbox() {
        fs::remove_file(fs::join(dir, "model.gguf"));
        const std::string smoke_dir = fs::join(dir, "smoke");
        const auto files = fs::list_dir(smoke_dir);
        if (files.ok()) {
            for (const auto& f : *files) fs::remove_file(fs::join(smoke_dir, f));
        }
        remove_empty_dir(smoke_dir);
        remove_empty_dir(dir);
    }
    std::string model() const { return fs::join(dir, "model.gguf"); }
};

}  // namespace

TEST_CASE(smoke_spec_survives_a_json_roundtrip) {
    SmokeSpec spec;
    spec.model_sha256 = std::string(64, 'a');
    spec.model_name = "Tiny-Llama";
    spec.arch = "llama";
    spec.quantization = "F32";
    SmokeCase c;
    c.name = "smoke-capital-france";
    c.prompt = "The capital of France is";
    c.max_tokens = 8;
    c.expected_tokens = {1, 2, 3};
    c.expected_text = " Paris.";
    spec.cases.push_back(c);

    const Json j = spec.to_json();
    auto parsed = SmokeSpec::from_json(j);
    REQUIRE_OK(parsed);
    CHECK_EQ(parsed->model_sha256, spec.model_sha256);
    CHECK_EQ(parsed->model_name, spec.model_name);
    CHECK_EQ(parsed->arch, spec.arch);
    CHECK_EQ(parsed->cases.size(), size_t(1));
    CHECK_EQ(parsed->cases[0].name, c.name);
    CHECK_EQ(parsed->cases[0].prompt, c.prompt);
    CHECK_EQ(parsed->cases[0].max_tokens, 8);
    CHECK_EQ(parsed->cases[0].expected_tokens.size(), size_t(3));
    CHECK_EQ(parsed->cases[0].expected_tokens[2], 3);
    CHECK_EQ(parsed->cases[0].expected_text, c.expected_text);
}

TEST_CASE(smoke_spec_rejects_a_broken_document) {
    Json j = Json::object();
    j["model_sha256"] = "not-a-hash";
    Json cases = Json::array();
    j["cases"] = cases;
    auto parsed = SmokeSpec::from_json(j);
    CHECK(!parsed.ok());

    Json j2 = Json::object();
    j2["model_sha256"] = std::string(64, 'b');
    j2["cases"] = Json::array();
    auto parsed2 = SmokeSpec::from_json(j2);
    CHECK(!parsed2.ok());
}

TEST_CASE(smoke_records_a_reference_and_then_replays_it) {
    Sandbox sb("record");
    CHECK(tn_test::write_tiny_llama_model(sb.model()));
    CHECK(fs::file_size(sb.model()) > 0);

    SmokeOptions opts;
    opts.n_ctx = 64;
    opts.record_observed = true;

    SmokeReport first;
    REQUIRE_OK(run_smoke_test(sb.model(), sb.dir, opts, first));
    CHECK_EQ(first.outcomes.size(), size_t(1));
    CHECK_EQ(first.outcomes[0].result, SmokeResult::Passed);
    CHECK(first.spec_found);
    CHECK(first.all_passed());
    CHECK(first.outcomes[0].tokens_generated > 0);

    // The reference must be on disk and reloadable.
    const std::string sha = sha256_of_file(sb.model());
    CHECK_EQ(sha.size(), size_t(64));
    auto spec = load_spec(sb.dir, sha);
    REQUIRE_OK(spec);
    CHECK_EQ(spec->cases.size(), size_t(1));
    CHECK_EQ(spec->cases[0].expected_tokens.size(), first.outcomes[0].observed_tokens.size());
    CHECK_EQ(spec->cases[0].expected_text, first.outcomes[0].observed_text);

    // Replaying against the stored reference must pass and must be stable.
    SmokeOptions replay;
    replay.n_ctx = 64;
    SmokeReport second;
    REQUIRE_OK(run_smoke_test(sb.model(), sb.dir, replay, second));
    CHECK(second.spec_found);
    CHECK(second.all_passed());
    CHECK_EQ(second.outcomes[0].result, SmokeResult::Passed);
    CHECK_EQ(second.outcomes[0].observed_tokens.size(), first.outcomes[0].observed_tokens.size());
}

TEST_CASE(smoke_detects_a_changed_model) {
    Sandbox sb("changed");
    CHECK(tn_test::write_tiny_llama_model(sb.model()));

    SmokeOptions opts;
    opts.n_ctx = 64;
    opts.record_observed = true;
    SmokeReport first;
    REQUIRE_OK(run_smoke_test(sb.model(), sb.dir, opts, first));
    CHECK(first.all_passed());

    // Tamper with the recorded reference: the next run has to fail loudly
    // instead of silently reporting a working model.
    const std::string sha = sha256_of_file(sb.model());
    auto spec = load_spec(sb.dir, sha);
    REQUIRE_OK(spec);
    spec->cases[0].expected_tokens.push_back(999999);
    spec->cases[0].expected_text = "a completely different answer";
    REQUIRE_OK(save_spec(sb.dir, *spec));

    SmokeOptions verify;
    verify.n_ctx = 64;
    SmokeReport second;
    REQUIRE_OK(run_smoke_test(sb.model(), sb.dir, verify, second));
    CHECK(!second.all_passed());
    CHECK_EQ(second.outcomes[0].result, SmokeResult::MismatchedTokens);
}

TEST_CASE(smoke_reports_a_missing_file_instead_of_throwing) {
    Sandbox sb("missing");
    SmokeOptions opts;
    SmokeReport report;
    auto st = run_smoke_test(fs::join(sb.dir, "does-not-exist.gguf"), sb.dir, opts, report);
    CHECK(!st.ok());
    CHECK_EQ(report.outcomes.size(), size_t(1));
    CHECK_EQ(report.outcomes[0].result, SmokeResult::LoadFailed);
    CHECK(!report.all_passed());
}

TEST_CASE(smoke_reports_an_unknown_model_when_no_reference_exists) {
    Sandbox sb("unknown");
    CHECK(tn_test::write_tiny_llama_model(sb.model()));
    SmokeOptions opts;
    opts.n_ctx = 64;
    opts.record_observed = false;  // do not create a reference
    SmokeReport report;
    REQUIRE_OK(run_smoke_test(sb.model(), sb.dir, opts, report));
    CHECK_EQ(report.outcomes.size(), size_t(1));
    // The model itself works, but nothing is known about it yet.
    CHECK_EQ(report.outcomes[0].result, SmokeResult::NoSpec);
    CHECK(!report.spec_found);
    CHECK(!report.all_passed());
    CHECK(report.outcomes[0].tokens_generated > 0);
}

TEST_CASE(smoke_flags_a_freshly_recorded_reference_as_self_consistency_only) {
    Sandbox sb("selfcons");
    CHECK(tn_test::write_tiny_llama_model(sb.model()));
    SmokeOptions opts;
    opts.n_ctx = 64;
    opts.record_observed = true;
    SmokeReport report;
    REQUIRE_OK(run_smoke_test(sb.model(), sb.dir, opts, report));
    CHECK(!report.outcomes.empty());
    CHECK(report.outcomes[0].reference_recorded);
    CHECK(report.outcomes[0].to_json()["reference_recorded"].as_bool());

    // A replay against that reference is an independent check and must not carry the flag.
    SmokeReport replay;
    REQUIRE_OK(run_smoke_test(sb.model(), sb.dir, opts, replay));
    CHECK(!replay.outcomes[0].reference_recorded);
}

TEST_CASE(smoke_runs_on_an_engine_the_caller_already_loaded) {
    Sandbox sb("loaded");
    CHECK(tn_test::write_tiny_llama_model(sb.model()));
    Engine::Options eopts;
    eopts.n_ctx = 64;
    auto engine = Engine::load(sb.model(), eopts);
    CHECK(engine.ok());
    if (!engine.ok()) return;

    SmokeOptions opts;
    opts.n_ctx = 64;
    opts.record_observed = true;
    SmokeReport report;
    REQUIRE_OK(run_smoke_test_loaded(**engine, sb.model(), sb.dir, opts, report));
    CHECK(report.all_passed());
    CHECK(report.outcomes[0].tokens_generated > 0);
    CHECK_EQ(report.arch, (*engine)->info().arch);

    // The same engine must stay usable for the next run (no second load needed).
    SmokeReport again;
    REQUIRE_OK(run_smoke_test_loaded(**engine, sb.model(), sb.dir, opts, again));
    CHECK(again.all_passed());
    CHECK(!again.outcomes[0].reference_recorded);
}

TEST_CASE(smoke_reports_a_user_abort_as_cancelled_not_as_timeout) {
    Sandbox sb("abort");
    CHECK(tn_test::write_tiny_llama_model(sb.model()));
    SmokeOptions opts;
    opts.n_ctx = 64;
    opts.record_observed = true;
    SmokeReport first;
    REQUIRE_OK(run_smoke_test(sb.model(), sb.dir, opts, first));

    // Abort after a few polls: the first poll happens before the case, the rest during generation.
    int polls = 0;
    auto cancel = [&]() { return ++polls > 3; };
    Engine::Options eopts;
    eopts.n_ctx = 64;
    auto engine = Engine::load(sb.model(), eopts);
    CHECK(engine.ok());
    if (!engine.ok()) return;
    SmokeReport report;
    auto st = run_smoke_test_loaded(**engine, sb.model(), sb.dir, opts, report, nullptr, cancel);
    CHECK(!st.ok());
    CHECK(!report.outcomes.empty());
    CHECK_EQ(report.outcomes[0].result, SmokeResult::Cancelled);
    CHECK(!report.all_passed());
}

TEST_CASE(smoke_reports_a_deadline_as_timeout_not_as_a_token_mismatch) {
    Sandbox sb("deadline");
    CHECK(tn_test::write_tiny_llama_model(sb.model()));
    SmokeOptions opts;
    opts.n_ctx = 64;
    opts.record_observed = true;
    SmokeReport first;
    REQUIRE_OK(run_smoke_test(sb.model(), sb.dir, opts, first));
    CHECK(first.all_passed());

    // A budget that is already in the past expires before the first token, without
    // depending on how fine the clock is.
    SmokeOptions tight;
    tight.n_ctx = 64;
    tight.timeout_s = -1.0;
    SmokeReport report;
    auto st = run_smoke_test(sb.model(), sb.dir, tight, report);
    CHECK(st.ok());
    CHECK(!report.outcomes.empty());
    CHECK_EQ(report.outcomes[0].result, SmokeResult::Timeout);
    CHECK(!report.all_passed());
}
