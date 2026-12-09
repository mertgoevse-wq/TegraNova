// Switch Dev, Diagnostics, Workspace Patching, and GitHub REST Sync tools.
// Used both by ChatGPT/cloud agents, the local HTTP/OpenAPI bridge, and Switch UI.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <string>

#include "tn/config.hpp"
#include "tn/http.hpp"
#include "tn/json.hpp"
#include "tn/status.hpp"

namespace tn {

struct GithubUploadResult {
    std::string repo;
    std::string path;
    std::string branch;
    std::string commit_sha;
    std::string html_url;
};

std::string base64_encode(const std::string& input);
std::string redact_secrets(std::string text);

Result<Json> dev_hardware_inspect(const Paths& paths);
Result<std::string> dev_read_logs(const Paths& paths, size_t max_lines = 80);
Result<std::string> dev_workspace_patch(const Paths& paths, const std::string& rel_path,
                                        const std::string& find_str, const std::string& replace_str);

Result<GithubUploadResult> dev_github_upload(HttpTransport& transport, const std::string& token,
                                             const std::string& repo, const std::string& branch,
                                             const std::string& repo_path, const std::string& content,
                                             const std::string& commit_message);

}  // namespace tn
