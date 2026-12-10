// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/config.hpp"

#include <algorithm>

#include "tn/fs.hpp"
#include "tn/log.hpp"
#include "tn/version.hpp"

namespace tn {

Json Settings::to_json() const {
    Json j = Json::object();
    j["schema"] = schema;
    j["language"] = language;
    j["theme"] = theme;
    j["simple_mode"] = simple_mode;
    j["setup_seen"] = setup_seen;
    j["threads"] = static_cast<int64_t>(threads);
    j["context"] = static_cast<int64_t>(context);
    j["profile"] = profile_name(profile);
    j["temperature"] = temperature;
    j["top_p"] = top_p;
    j["top_k"] = top_k;
    j["repeat_penalty"] = repeat_penalty;
    j["seed"] = static_cast<uint64_t>(seed);
    j["stream_tokens"] = stream_tokens;
    j["show_estimates"] = show_estimates;
    j["api_enabled"] = api_enabled;
    j["api_port"] = static_cast<int64_t>(api_port);
    j["api_lan"] = api_lan;
    j["api_token_required"] = api_token_required;
    j["hf_endpoint"] = hf_endpoint;
    j["civitai_endpoint"] = civitai_endpoint;
    j["last_model"] = last_model;
    j["download_dir"] = download_dir;
    j["compute_mode"] = compute_mode;
    j["kv_quant"] = kv_quant;
    j["speculative_lookup"] = speculative_lookup;
    j["tools_enabled"] = tools_enabled;
    j["memory_enabled"] = memory_enabled;
    j["persona"] = persona;
    j["show_thinking"] = show_thinking;
    j["use_builtin_keyboard"] = use_builtin_keyboard;
    j["allow_unfiltered_hub"] = allow_unfiltered_hub;
    j["autotune_summary"] = autotune_summary;
    j["cpu_scheduling"] = cpu_scheduling;
    j["cpu_boost"] = cpu_boost;
    j["extra"] = extra;
    return j;
}

Settings Settings::from_json(const Json& j) {
    Settings s;
    s.schema = static_cast<int>(j["schema"].as_int(kStateSchema));
    s.language = j["language"].as_string("en");
    s.theme = j["theme"].as_string("midnight");
    s.simple_mode = j["simple_mode"].as_bool(false);
    s.setup_seen = j["setup_seen"].as_bool(false);
    s.threads = static_cast<uint32_t>(j["threads"].as_uint(0));
    s.context = static_cast<uint32_t>(j["context"].as_uint(1024));
    const std::string prof = j["profile"].as_string("balanced");
    if (prof == "battery_saver") s.profile = PerformanceProfile::BatterySaver;
    else if (prof == "performance") s.profile = PerformanceProfile::Performance;
    else if (prof == "custom") s.profile = PerformanceProfile::Custom;
    else s.profile = PerformanceProfile::Balanced;
    s.temperature = j["temperature"].as_double(0.7);
    s.top_p = j["top_p"].as_double(0.95);
    s.top_k = static_cast<int>(j["top_k"].as_int(40));
    s.repeat_penalty = j["repeat_penalty"].as_double(1.1);
    s.seed = j["seed"].as_uint(0);
    s.stream_tokens = j["stream_tokens"].as_bool(true);
    s.show_estimates = j["show_estimates"].as_bool(true);
    s.api_enabled = j["api_enabled"].as_bool(false);
    s.api_port = static_cast<uint16_t>(j["api_port"].as_uint(11434));
    s.api_lan = j["api_lan"].as_bool(false);
    s.api_token_required = j["api_token_required"].as_bool(true);
    s.hf_endpoint = j["hf_endpoint"].as_string("https://huggingface.co");
    s.civitai_endpoint = j["civitai_endpoint"].as_string("https://civitai.com");
    s.last_model = j["last_model"].as_string("");
    s.download_dir = j["download_dir"].as_string("");
    s.compute_mode = j["compute_mode"].as_string("cpu");
    s.kv_quant = j["kv_quant"].as_string("fp32");
    s.speculative_lookup = j["speculative_lookup"].as_bool(false);
    s.tools_enabled = j["tools_enabled"].as_bool(true);
    s.memory_enabled = j["memory_enabled"].as_bool(true);
    s.persona = j["persona"].as_string("agent");
    s.show_thinking = j["show_thinking"].as_bool(false);
    s.use_builtin_keyboard = j["use_builtin_keyboard"].as_bool(true);
    s.allow_unfiltered_hub = j["allow_unfiltered_hub"].as_bool(false);
    s.cpu_scheduling = j["cpu_scheduling"].as_string("auto");
    s.cpu_boost = j["cpu_boost"].as_bool(true);
    s.autotune_summary = j["autotune_summary"].as_string("");
    s.extra = j["extra"];
    return s;
}

Status Settings::load(const std::string& path) {
    if (!fs::exists(path)) {
        *this = Settings{};
        return Status::success();
    }
    auto text = fs::read_file(path);
    if (!text.ok()) return text.status;
    auto parsed = Json::parse(*text);
    if (!parsed.ok()) return Status(Code::ParseError, "settings.json: " + parsed.status.message);
    *this = from_json(*parsed);
    return validate();
}

Status Settings::save(const std::string& path) const {
    Status st = fs::ensure_dirs(fs::dirname(path));
    if (!st.ok()) return st;
    return to_json().write_file(path, 2);
}

Status Settings::validate() {
    if (language != "de" && language != "en" && language != "tr") language = "en";
    if (context < 128) context = 128;
    if (context > 32768) context = 32768;
    if (threads > 16) threads = 16;
    if (temperature < 0.0) temperature = 0.0;
    if (temperature > 5.0) temperature = 5.0;
    if (top_p < 0.0 || top_p > 1.0) top_p = 0.95;
    if (top_k < 0) top_k = 0;
    if (repeat_penalty < 0.5) repeat_penalty = 0.5;
    if (repeat_penalty > 3.0) repeat_penalty = 3.0;
    if (api_port < 1024) api_port = 11434;
    // LAN exposure without a token would be an unauthenticated server; the
    // settings screen enforces this and so does validate().
    if (api_lan) api_token_required = true;
    if (compute_mode != "cpu" && compute_mode != "hybrid_exp" && compute_mode != "hybrid_stream" &&
        compute_mode != "gpu_exp") {
        compute_mode = "cpu";
    }
    if (kv_quant != "fp32" && kv_quant != "fp16" && kv_quant != "q8_0" && kv_quant != "q4_0") kv_quant = "fp32";
    if (cpu_scheduling != "auto" && cpu_scheduling != "fast_only" && cpu_scheduling != "all_cores") {
        cpu_scheduling = "auto";
    }
    if (persona != "agent" && persona != "default" && persona != "coder" && persona != "planner" &&
        persona != "creative" && persona != "fast") {
        persona = "agent";
    }
    if (schema != kStateSchema) schema = kStateSchema;
    return Status::success();
}

std::string Settings::summary_de() const {
    return std::string("Sprache ") + language + ", Profil " + profile_name(profile) + ", Kontext " +
           std::to_string(context) + ", API " + (api_enabled ? "an" : "aus");
}

const char* next_language(const std::string& code) {
    if (code == "en") return "de";
    if (code == "de") return "tr";
    return "en";
}

Status Credentials::load(const std::string& path) {
    if (!fs::exists(path)) return Status::success();
    auto text = fs::read_file(path);
    if (!text.ok()) return text.status;
    auto parsed = Json::parse(*text);
    if (!parsed.ok()) return Status(Code::ParseError, "credentials.json: " + parsed.status.message);
    hf_token = (*parsed)["hf_token"].as_string("");
    civitai_token = (*parsed)["civitai_token"].as_string("");
    api_token = (*parsed)["api_token"].as_string("");
    gemini_api_key = (*parsed)["gemini_api_key"].as_string();
    github_token = (*parsed)["github_token"].as_string("");
    github_repo = (*parsed)["github_repo"].as_string("mertgoevse-wq/TegraNova");
    github_branch = (*parsed)["github_branch"].as_string("main");
    if (github_branch.empty()) github_branch = "main";
    const Json& keys = (*parsed)["cloud_keys"];
    cloud_keys = keys.is_object() ? keys : Json::object();
    const Json& mcp = (*parsed)["mcp_tokens"];
    mcp_tokens = mcp.is_object() ? mcp : Json::object();
    return Status::success();
}

Status Credentials::save(const std::string& path) const {
    Json j = Json::object();
    j["hf_token"] = hf_token;
    j["civitai_token"] = civitai_token;
    j["api_token"] = api_token;
    j["gemini_api_key"] = gemini_api_key;
    j["github_token"] = github_token;
    j["github_repo"] = github_repo;
    j["github_branch"] = github_branch;
    j["cloud_keys"] = cloud_keys;
    j["mcp_tokens"] = mcp_tokens;
    j["warning"] = "plain text on SD card; not encrypted";
    return j.write_file(path, 2);
}

void Credentials::clear() {
    hf_token.clear();
    civitai_token.clear();
    api_token.clear();
    gemini_api_key.clear();
    github_token.clear();
    cloud_keys = Json::object();
    mcp_tokens = Json::object();
}

Paths Paths::from_root(const std::string& root) {
    Paths p;
    p.root = root;
    p.config = fs::join(root, "config");
    p.models = fs::join(root, "models");
    p.loras = fs::join(root, "loras");
    p.downloads = fs::join(root, "downloads");
    p.outputs = fs::join(root, "outputs");
    p.chats = fs::join(root, "chats");
    p.logs = fs::join(root, "logs");
    p.diagnostics = fs::join(root, "diagnostics");
    p.cache = fs::join(root, "cache");
    p.benchmarks = fs::join(root, "benchmarks");
    return p;
}

Status Paths::ensure_all() const {
    const std::string dirs[] = {root,       config,      models,           fs::join(models, "llm"),
                                fs::join(models, "diffusion"), fs::join(models, "video"), fs::join(models, "vision"),
                                fs::join(models, "embeddings"), fs::join(loras, "llm"), fs::join(loras, "image"),
                                fs::join(loras, "video"), downloads,   outputs,          fs::join(outputs, "images"),
                                fs::join(outputs, "videos"), fs::join(outputs, "frames"), fs::join(outputs, "audio"),
                                fs::join(outputs, "documents"), fs::join(outputs, "artifacts"),
                                chats,      logs,        diagnostics, cache,            benchmarks,
                                fs::join(root, "extensions"), fs::join(root, "workflows"), fs::join(root, "workspace")};
    for (const auto& dir : dirs) {
        Status st = fs::ensure_dirs(dir);
        if (!st.ok()) return st;
    }
    return Status::success();
}

}  // namespace tn
