// Native Hugging Face Hub and Civitai clients (documented public APIs).
//
// Neither client bypasses gated access, age gates or provider terms: the
// user's own token is forwarded and a 401/403 is surfaced as an auth error.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "tn/http.hpp"
#include "tn/json.hpp"
#include "tn/status.hpp"

namespace tn {

struct HubFile {
    std::string name;       // path inside the repository
    uint64_t size_bytes = 0;
    std::string sha256;     // may be empty (HF LFS oid is sha256)
    bool lfs = false;
    std::string download_url;
    Json to_json() const;
};

struct HubModel {
    std::string id;          // "HuggingFaceTB/SmolLM2-135M-Instruct"
    std::string author;
    std::string pipeline_tag;
    std::string license;     // only known from the model card; may be empty
    std::string last_modified;
    std::string gated;       // "false" | "auto" | "manual"
    uint64_t downloads = 0;
    uint64_t likes = 0;
    std::vector<std::string> tags;
    std::string url;
    std::vector<HubFile> files;
    Json raw;
    Json to_json() const;
};

struct HubFilters {
    std::string search;
    std::string author;
    std::string task;        // -> pipeline_tag filter
    std::string library;
    std::string sort = "downloads";  // downloads | likes | lastModified | trendingScore
    std::string direction = "-1";
    int limit = 20;
    std::string cursor;
    bool gated_ok = false;
    uint64_t max_file_bytes = 0;  // 0 = no limit
};

struct HubPage {
    std::vector<HubModel> models;
    std::string next_cursor;
};

class HuggingFaceClient {
public:
    HuggingFaceClient(HttpTransport& transport, std::string endpoint, std::string token);
    Result<HubPage> search(const HubFilters& filters);
    Result<HubModel> model_info(const std::string& repo_id);
    Result<std::vector<HubFile>> files(const std::string& repo_id, const std::string& revision = "main");
    std::string download_url(const std::string& repo_id, const std::string& revision, const std::string& file) const;
    Result<Json> get_json(const std::string& path);
    bool has_token() const { return !token_.empty(); }
    const std::string& endpoint() const { return endpoint_; }

private:
    HttpRequest make_request(const std::string& path, const QueryPairs& query) const;
    HttpTransport& transport_;
    std::string endpoint_;
    std::string token_;
};

struct CivitaiFile {
    std::string name;
    uint64_t size_bytes = 0;
    std::string sha256;
    std::string download_url;
    std::string type;  // Model | VAE | LoRA | ...
    Json to_json() const;
};

struct CivitaiVersion {
    int64_t id = 0;
    std::string name;
    std::string base_model;
    std::string trained_words;
    std::vector<CivitaiFile> files;
    std::vector<std::string> preview_urls;
    Json to_json() const;
};

struct CivitaiModel {
    int64_t id = 0;
    std::string name;
    std::string type;   // Checkpoint | LORA | ...
    bool nsfw = false;
    std::string creator;
    uint64_t downloads = 0;
    uint64_t likes = 0;
    std::vector<CivitaiVersion> versions;
    std::string url;
    Json to_json() const;
};

struct CivitaiFilters {
    std::string query;
    std::string types;   // comma separated
    std::string sort = "Highest Rated";
    std::string base_models;
    int limit = 20;
    std::string cursor;
    bool include_nsfw = false;
};

class CivitaiClient {
public:
    CivitaiClient(HttpTransport& transport, std::string endpoint, std::string token);
    Result<std::vector<CivitaiModel>> search(const CivitaiFilters& filters, std::string* next_cursor = nullptr);
    Result<CivitaiModel> model_info(int64_t model_id);
    bool has_token() const { return !token_.empty(); }
    const std::string& endpoint() const { return endpoint_; }

private:
    HttpTransport& transport_;
    std::string endpoint_;
    std::string token_;
};

}  // namespace tn
