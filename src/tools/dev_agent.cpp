// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/dev_agent.hpp"

#include <algorithm>
#include <cctype>
#include <vector>

#include "tn/autotuner.hpp"
#include "tn/diag.hpp"
#include "tn/fs.hpp"
#include "tn/log.hpp"
#include "tn/platform.hpp"
#include "tn/tools.hpp"
#include "tn/version.hpp"

namespace tn {
namespace {

bool valid_repo_slug(const std::string& repo) {
    if (repo.empty() || repo.size() > 140 || repo.find("..") != std::string::npos) return false;
    if (std::count(repo.begin(), repo.end(), '/') != 1) return false;
    if (repo.front() == '/' || repo.back() == '/') return false;
    return repo.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_./") ==
           std::string::npos;
}

bool valid_repo_path(const std::string& path) {
    if (path.empty() || path.size() > 220 || path.front() == '/' || path.find("..") != std::string::npos ||
        path.find('\\') != std::string::npos || path.find(':') != std::string::npos) {
        return false;
    }
    return std::none_of(path.begin(), path.end(), [](unsigned char ch) { return ch < 32 || ch >= 127; });
}

}  // namespace

std::string base64_encode(const std::string& input) {
    static constexpr char kTbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((input.size() + 2) / 3) * 4);
    for (size_t i = 0; i < input.size(); i += 3) {
        const uint32_t b0 = static_cast<uint8_t>(input[i]);
        const uint32_t b1 = (i + 1 < input.size()) ? static_cast<uint8_t>(input[i + 1]) : 0u;
        const uint32_t b2 = (i + 2 < input.size()) ? static_cast<uint8_t>(input[i + 2]) : 0u;
        const uint32_t triple = (b0 << 16) | (b1 << 8) | b2;
        out.push_back(kTbl[(triple >> 18) & 0x3Fu]);
        out.push_back(kTbl[(triple >> 12) & 0x3Fu]);
        out.push_back((i + 1 < input.size()) ? kTbl[(triple >> 6) & 0x3Fu] : '=');
        out.push_back((i + 2 < input.size()) ? kTbl[triple & 0x3Fu] : '=');
    }
    return out;
}

std::string redact_secrets(std::string text) {
    const char* prefixes[] = {"sk-", "ghp_", "github_pat_", "Bearer ", "hf_"};
    for (const char* pref : prefixes) {
        const std::string p(pref);
        size_t pos = 0;
        while ((pos = text.find(p, pos)) != std::string::npos) {
            size_t end = pos + p.size();
            while (end < text.size()) {
                const unsigned char ch = static_cast<unsigned char>(text[end]);
                if (!std::isalnum(ch) && ch != '-' && ch != '_' && ch != '.') break;
                ++end;
            }
            if (end > pos + p.size()) {
                text.replace(pos + p.size(), end - (pos + p.size()), "***");
                pos += p.size() + 3;
            } else {
                pos += p.size();
            }
        }
    }
    return text;
}

Result<Json> dev_hardware_inspect(const Paths& paths) {
    auto platform = create_platform();
    const HardwareProfile hw = platform->detect();
    Settings settings;
    settings.load(fs::join(paths.config, "settings.json"));

    Json root = Json::object();
    root["app_version"] = kVersionString;
    root["platform"] = hw.platform_name;
    root["soc"] = hw.soc;
    root["revision"] = hw.hardware_revision;
    root["applet_mode"] = hw.applet_mode;

    Json cpu = Json::object();
    cpu["model"] = hw.cpu.model_name;
    cpu["logical_cores"] = hw.cpu.logical_cores;
    cpu["usable_cores"] = hw.cpu.usable_cores;
    cpu["frequency_hz"] = hw.cpu.frequency_hz;
    cpu["neon"] = hw.cpu.neon;
    cpu["isa"] = hw.cpu.isa;
    root["cpu"] = std::move(cpu);

    Json mem = Json::object();
    mem["total_bytes"] = hw.memory.total_bytes;
    mem["available_bytes"] = hw.memory.available_bytes;
    mem["app_heap_bytes"] = hw.memory.app_heap_bytes;
    mem["usable_model_bytes"] = usable_model_memory(hw);
    root["memory"] = std::move(mem);

    Json gpu = Json::object();
    gpu["api"] = hw.gpu.api;
    gpu["name"] = hw.gpu.name;
    gpu["compute_supported"] = hw.gpu.compute_supported;
    gpu["notes"] = hw.gpu.notes;
    root["gpu"] = std::move(gpu);

    Json storage = Json::object();
    storage["mount"] = hw.storage.mount;
    storage["fs_type"] = hw.storage.fs_type;
    storage["free_bytes"] = hw.storage.free_bytes;
    storage["large_file_supported"] = hw.storage.large_file_supported;
    root["storage"] = std::move(storage);

    root["settings"] = settings.to_json();

    auto list_names = [](const std::string& dir) {
        Json arr = Json::array();
        auto entries = fs::list_dir(dir);
        if (entries.ok()) {
            for (const auto& name : *entries) {
                if (!fs::is_dir(fs::join(dir, name))) arr.push_back(name);
            }
        }
        return arr;
    };
    Json installed = Json::object();
    installed["llm_models"] = list_names(fs::join(paths.models, "llm"));
    installed["llm_loras"] = list_names(fs::join(paths.loras, "llm"));
    installed["image_loras"] = list_names(fs::join(paths.loras, "image"));
    installed["extensions"] = list_names(fs::join(paths.root, "extensions"));
    installed["workspace"] = list_names(fs::join(paths.root, "workspace"));
    root["installed"] = std::move(installed);

    auto tuned = AutoTuner::load_saved(paths);
    if (tuned.ok()) root["autotuner"] = tuned->to_json();
    return Result<Json>::success(std::move(root));
}

Result<std::string> dev_read_logs(const Paths& paths, size_t max_lines) {
    const size_t cap = std::clamp<size_t>(max_lines, 5, 250);
    auto entries = fs::list_dir(paths.logs);
    if (!entries.ok() || entries->empty()) {
        return Result<std::string>::success("(no log files found)");
    }
    std::vector<std::string> log_files;
    for (const auto& name : *entries) {
        if (fs::extension(name) == "log" || fs::extension(name) == "txt") log_files.push_back(name);
    }
    if (log_files.empty()) return Result<std::string>::success("(no .log files in logs/)");
    std::sort(log_files.begin(), log_files.end());
    auto text = fs::read_file(fs::join(paths.logs, log_files.back()));
    if (!text.ok()) return Result<std::string>::failure(text.status);

    std::vector<std::string> lines;
    size_t start = 0;
    while (start < text->size()) {
        const size_t nl = text->find('\n', start);
        if (nl == std::string::npos) {
            lines.push_back(text->substr(start));
            break;
        }
        lines.push_back(text->substr(start, nl - start));
        start = nl + 1;
    }
    const size_t begin = lines.size() > cap ? (lines.size() - cap) : 0;
    std::string out = "Log file: " + log_files.back() + "\n";
    for (size_t i = begin; i < lines.size(); ++i) {
        out += redact_secrets(lines[i]) + "\n";
    }
    return Result<std::string>::success(std::move(out));
}

Result<std::string> dev_workspace_patch(const Paths& paths, const std::string& rel_path,
                                        const std::string& find_str, const std::string& replace_str) {
    if (find_str.empty()) return Result<std::string>::failure(Code::InvalidArgument, "find string must not be empty");
    const std::string ws = fs::join(paths.root, "workspace");
    auto resolved = resolve_sandbox_path(ws, rel_path);
    if (!resolved.ok()) return Result<std::string>::failure(resolved.status);
    if (!fs::exists(*resolved)) return Result<std::string>::failure(Code::NotFound, "Workspace file not found: " + rel_path);

    auto current = fs::read_file(*resolved);
    if (!current.ok()) return Result<std::string>::failure(current.status);
    const size_t pos = current->find(find_str);
    if (pos == std::string::npos) {
        return Result<std::string>::failure(Code::NotFound, "Target snippet not found in workspace/" + rel_path);
    }
    fs::write_file_atomic(*resolved + ".bak", *current);
    std::string updated = *current;
    updated.replace(pos, find_str.size(), replace_str);
    const Status wr = fs::write_file_atomic(*resolved, updated);
    if (!wr.ok()) return Result<std::string>::failure(wr);
    return Result<std::string>::success("Patched workspace/" + rel_path + " (backup: " + rel_path + ".bak)");
}

Result<GithubUploadResult> dev_github_upload(HttpTransport& transport, const std::string& token,
                                             const std::string& repo, const std::string& branch,
                                             const std::string& repo_path, const std::string& content,
                                             const std::string& commit_message) {
    using Out = Result<GithubUploadResult>;
    if (!transport.supports_tls()) return Out::failure(Code::Unsupported, "GitHub REST sync requires TLS.");
    if (token.empty() || std::any_of(token.begin(), token.end(), [](unsigned char ch) { return ch <= 32 || ch >= 127; })) {
        return Out::failure(Code::Auth, "Configure github_token in config/credentials.json first.");
    }
    if (!valid_repo_slug(repo)) return Out::failure(Code::InvalidArgument, "Expected GitHub repository as owner/name.");
    if (!valid_repo_path(repo_path)) return Out::failure(Code::InvalidArgument, "Invalid target repository file path.");

    const std::string target_branch = branch.empty() ? std::string("main") : branch;
    const std::string url = "https://api.github.com/repos/" + repo + "/contents/" + repo_path;
    HttpOptions opt;
    opt.follow_redirects = false;
    opt.timeout_ms = 30000;

    // Step 1: Check if file already exists to retrieve its current blob SHA
    std::string existing_sha;
    HttpRequest get_req;
    get_req.method = "GET";
    get_req.url = url + "?ref=" + target_branch;
    get_req.headers = {
        {"Authorization", "Bearer " + token},
        {"Accept", "application/vnd.github+json"},
        {"User-Agent", "TegraNova-Studio"},
    };
    auto get_resp = transport.request(get_req, opt);
    if (get_resp.ok() && get_resp->ok()) {
        auto parsed = Json::parse(get_resp->body);
        if (parsed.ok() && parsed->is_object()) {
            existing_sha = (*parsed)["sha"].as_string("");
        }
    }

    // Step 2: PUT base64-encoded file commit
    Json body = Json::object();
    body["message"] = commit_message.empty() ? ("tegranova: update " + repo_path) : commit_message;
    body["content"] = base64_encode(content);
    body["branch"] = target_branch;
    if (!existing_sha.empty()) body["sha"] = existing_sha;

    HttpRequest put_req;
    put_req.method = "PUT";
    put_req.url = url;
    put_req.content_type = "application/json";
    put_req.headers = {
        {"Authorization", "Bearer " + token},
        {"Accept", "application/vnd.github+json"},
        {"User-Agent", "TegraNova-Studio"},
    };
    put_req.body = body.dump();

    auto put_resp = transport.request(put_req, opt);
    if (!put_resp.ok()) return Out::failure(put_resp.status.code, "GitHub PUT request failed.");
    if (!put_resp->ok()) {
        const auto c = (put_resp->status == 401 || put_resp->status == 403) ? Code::Auth : Code::Network;
        return Out::failure(c, "GitHub API returned HTTP " + std::to_string(put_resp->status));
    }

    auto parsed = Json::parse(put_resp->body);
    GithubUploadResult res;
    res.repo = repo;
    res.path = repo_path;
    res.branch = target_branch;
    if (parsed.ok() && parsed->is_object()) {
        res.commit_sha = (*parsed)["commit"]["sha"].as_string("");
        res.html_url = (*parsed)["content"]["html_url"].as_string("");
    }
    return Out::success(std::move(res));
}

}  // namespace tn
