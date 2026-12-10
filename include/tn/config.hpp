// Persistent settings and credentials.
//
// Settings live in <config>/settings.json and survive updates. Model files,
// chats and outputs live under <data>/ so an application update never touches
// them. Credentials are stored separately and the UI states plainly that SD
// card storage is not encrypted.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <string>

#include "tn/json.hpp"
#include "tn/memory.hpp"
#include "tn/status.hpp"

namespace tn {

struct Settings {
    int schema = 1;
    std::string language = "en";
    std::string theme = "midnight";
    bool simple_mode = false;  // expert layout on first run; one toggle switches
    bool setup_seen = false;
    uint32_t threads = 0;  // 0 = use the runtime's detected CPU capacity
    uint32_t context = 1024;
    PerformanceProfile profile = PerformanceProfile::Balanced;
    double temperature = 0.7;
    double top_p = 0.95;
    int top_k = 40;
    double repeat_penalty = 1.1;
    uint64_t seed = 0;
    bool stream_tokens = true;
    bool show_estimates = true;

    bool api_enabled = false;  // local HTTP API is OFF by default
    uint16_t api_port = 11434;
    bool api_lan = false;      // LAN access requires explicit opt-in + token
    bool api_token_required = true;

    std::string hf_endpoint = "https://huggingface.co";
    std::string civitai_endpoint = "https://civitai.com";
    std::string last_model;
    std::string download_dir;  // empty = <data>/downloads

    std::string compute_mode = "cpu";  // cpu | hybrid_exp | hybrid_stream | gpu_exp
    std::string kv_quant = "fp32";     // fp32 | fp16 | q8_0
    bool speculative_lookup = false;
    bool tools_enabled = true;
    bool memory_enabled = true;
    std::string persona = "agent";
    bool show_thinking = false;
    bool use_builtin_keyboard = true;
    bool allow_unfiltered_hub = false;
    std::string autotune_summary;

    // CPU placement policy: "auto" (fast cores + helpers on the slow cores
    // when the OS allows), "fast_only" (A57 only) or "all_cores" (fast cores
    // for compute, slow cores for helpers, and the caller's core shared).
    std::string cpu_scheduling = "auto";
    // Ask Horizon for the CPU boost clock while the app runs.
    bool cpu_boost = true;

    Json extra = Json::object();

    Json to_json() const;
    static Settings from_json(const Json& j);
    Status load(const std::string& path);
    Status save(const std::string& path) const;
    Status validate();  // clamps out-of-range values, returns notes
    std::string summary_de() const;
};

const char* next_language(const std::string& code);

struct Credentials {
    std::string hf_token;
    std::string civitai_token;
    std::string api_token;  // bearer token for the local API; generated on first enable
    std::string gemini_api_key;
    std::string github_token;
    std::string github_repo = "mertgoevse-wq/TegraNova";
    std::string github_branch = "main";
    Json cloud_keys = Json::object();  // provider ID to API key
    Json mcp_tokens = Json::object();  // MCP server ID to bearer token / key
    bool hf_token_set() const { return !hf_token.empty(); }
    bool civitai_token_set() const { return !civitai_token.empty(); }
    Status load(const std::string& path);
    Status save(const std::string& path) const;
    void clear();
};

// Settings directory layout under a platform data root.
struct Paths {
    std::string root;       // e.g. sdmc:/switch/TegraNova
    std::string config;     // root/config
    std::string models;     // root/models (llm/, diffusion/, ...)
    std::string loras;      // root/loras
    std::string downloads;  // root/downloads
    std::string outputs;    // root/outputs
    std::string chats;      // root/chats
    std::string logs;       // root/logs
    std::string diagnostics;
    std::string cache;
    std::string benchmarks;

    static Paths from_root(const std::string& root);
    Status ensure_all() const;
};

}  // namespace tn
