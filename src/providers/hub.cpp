// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/hub.hpp"
#include "tn/hub_search.hpp"

#include <algorithm>
#include <cctype>

#include "tn/log.hpp"

namespace tn {
namespace {

std::string link_next_cursor(const HttpResponse& resp) {
    const std::string link = resp.header("link");
    if (link.empty()) return {};
    const size_t rel = link.find("rel=\"next\"");
    if (rel == std::string::npos) return {};
    const size_t open = link.rfind('<', rel);
    const size_t close = link.find('>', open == std::string::npos ? 0 : open);
    if (open == std::string::npos || close == std::string::npos || close <= open) return {};
    const std::string url = link.substr(open + 1, close - open - 1);
    const size_t q = url.find("cursor=");
    if (q == std::string::npos) return {};
    std::string cursor = url.substr(q + 7);
    const size_t amp = cursor.find('&');
    if (amp != std::string::npos) cursor.resize(amp);
    return url_decode(cursor);
}

int auth_status(const HttpResponse& resp) {
    if (resp.status == 401) return 1;
    if (resp.status == 403) return 2;
    return 0;
}

CivitaiModel parse_civitai_model(const Json& m, const std::string& endpoint) {
    CivitaiModel model;
    model.id = m["id"].as_int(0);
    model.name = m["name"].as_string("");
    model.type = m["type"].as_string("");
    model.nsfw = m["nsfw"].as_bool(false);
    model.creator = m["creator"]["username"].as_string("");
    model.downloads = m["stats"]["downloadCount"].as_uint(0);
    model.likes = m["stats"]["thumbsUpCount"].as_uint(0);
    model.url = join_url(endpoint, "/models/" + std::to_string(model.id));
    for (size_t v = 0; v < m["modelVersions"].size(); ++v) {
        const Json& ver = m["modelVersions"][v];
        CivitaiVersion version;
        version.id = ver["id"].as_int(0);
        version.name = ver["name"].as_string("");
        version.base_model = ver["baseModel"].as_string("");
        for (size_t w = 0; w < ver["trainedWords"].size(); ++w) {
            if (!version.trained_words.empty()) version.trained_words += ", ";
            version.trained_words += ver["trainedWords"][w].as_string("");
        }
        for (size_t f = 0; f < ver["files"].size(); ++f) {
            const Json& file = ver["files"][f];
            CivitaiFile cf;
            cf.name = file["name"].as_string("");
            cf.size_bytes = static_cast<uint64_t>(file["sizeKB"].as_double(0.0) * 1024.0);
            cf.sha256 = file["hashes"]["SHA256"].as_string("");
            cf.download_url = file["downloadUrl"].as_string("");
            cf.type = file["type"].as_string("");
            version.files.push_back(std::move(cf));
        }
        for (size_t p = 0; p < ver["images"].size(); ++p) {
            const std::string url = ver["images"][p]["url"].as_string("");
            if (!url.empty()) version.preview_urls.push_back(url);
        }
        model.versions.push_back(std::move(version));
    }
    return model;
}

}  // namespace

Json HubFile::to_json() const {
    Json j = Json::object();
    j["name"] = name;
    j["size_bytes"] = size_bytes;
    j["sha256"] = sha256;
    j["lfs"] = lfs;
    j["download_url"] = download_url;
    return j;
}

Json HubModel::to_json() const {
    Json j = Json::object();
    j["id"] = id;
    j["author"] = author;
    j["pipeline_tag"] = pipeline_tag;
    j["license"] = license;
    j["last_modified"] = last_modified;
    j["gated"] = gated;
    j["downloads"] = downloads;
    j["likes"] = likes;
    Json t = Json::array();
    for (const auto& tag : tags) t.push_back(Json(tag));
    j["tags"] = t;
    j["url"] = url;
    Json f = Json::array();
    for (const auto& file : files) f.push_back(file.to_json());
    j["files"] = f;
    return j;
}

HuggingFaceClient::HuggingFaceClient(HttpTransport& transport, std::string endpoint, std::string token)
    : transport_(transport), endpoint_(std::move(endpoint)), token_(std::move(token)) {}

HttpRequest HuggingFaceClient::make_request(const std::string& path, const QueryPairs& query) const {
    HttpRequest req;
    req.method = "GET";
    req.url = join_url(endpoint_, path, query);
    if (!token_.empty()) req.headers.emplace_back("Authorization", "Bearer " + token_);
    req.headers.emplace_back("Accept", "application/json");
    return req;
}

namespace {

// Percent-encode a path while keeping '/' separators. Repository names and file
// names come from the network, so they must not be pasted into a URL verbatim.
std::string encode_path(const std::string& in) {
    static const char* hex = "0123456789ABCDEF";
    std::string out;
    out.reserve(in.size() + 8);
    for (const unsigned char c : in) {
        const bool plain = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                           c == '-' || c == '_' || c == '.' || c == '~' || c == '/';
        if (plain) {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('%');
            out.push_back(hex[c >> 4]);
            out.push_back(hex[c & 0x0F]);
        }
    }
    return out;
}

}  // namespace

std::string HuggingFaceClient::download_url(const std::string& repo_id, const std::string& revision,
                                            const std::string& file) const {
    // Documented resolve endpoint; works for public and (with token) gated repos.
    std::string url =
        join_url(endpoint_, encode_path(repo_id + "/resolve/" + revision + "/" + file));
    return url;
}

Result<Json> HuggingFaceClient::get_json(const std::string& path) {
    HttpOptions opt;
    auto resp = transport_.request(make_request(path, {}), opt);
    if (!resp.ok()) return Result<Json>::failure(resp.status);
    if (const int a = auth_status(*resp)) {
        return Result<Json>::failure(a == 1 ? Code::Auth : Code::Permission,
                                     a == 1 ? "Hugging Face: token missing or invalid (401)"
                                            : "Hugging Face: access denied (403) - gated model?");
    }
    if (!resp->ok()) {
        return Result<Json>::failure(Code::Network, "Hugging Face HTTP " + std::to_string(resp->status));
    }
    auto parsed = Json::parse(resp->body);
    if (!parsed.ok()) return Result<Json>::failure(Code::ParseError, "Hugging Face: " + parsed.status.message);
    return parsed;
}

Result<HubPage> HuggingFaceClient::search(const HubFilters& filters) {
    QueryPairs q;
    q.emplace_back("search", filters.search);
    q.emplace_back("author", filters.author);
    q.emplace_back("filter", filters.task);
    if (!filters.library.empty()) q.emplace_back("filter", filters.library);
    q.emplace_back("sort", filters.sort);
    q.emplace_back("direction", filters.direction);
    q.emplace_back("limit", std::to_string(filters.limit));
    q.emplace_back("cursor", filters.cursor);
    HttpOptions opt;
    opt.max_body_bytes = 4 * 1024 * 1024;
    auto resp = transport_.request(make_request("/api/models", q), opt);
    if (!resp.ok()) return Result<HubPage>::failure(resp.status);
    if (const int a = auth_status(*resp)) {
        return Result<HubPage>::failure(a == 1 ? Code::Auth : Code::Permission,
                                        a == 1 ? "Hugging Face token rejected" : "Hugging Face access denied");
    }
    if (!resp->ok()) {
        return Result<HubPage>::failure(Code::Network, "Hugging Face HTTP " + std::to_string(resp->status));
    }
    if (resp->truncated) return Result<HubPage>::failure(Code::Exhausted, "Hugging Face results exceeded 4 MiB");
    auto parsed = Json::parse(resp->body);
    if (!parsed.ok()) return Result<HubPage>::failure(Code::ParseError, parsed.status.message);
    HubPage page;
    page.next_cursor = link_next_cursor(*resp);
    for (size_t i = 0; i < parsed->size(); ++i) {
        const Json& m = (*parsed)[i];
        HubModel model;
        model.id = m["id"].as_string("");
        model.author = m["author"].as_string("");
        model.pipeline_tag = m["pipeline_tag"].as_string("");
        model.last_modified = m["lastModified"].as_string("");
        model.gated = m["gated"].as_string("false");
        model.downloads = m["downloads"].as_uint(0);
        model.likes = m["likes"].as_uint(0);
        model.url = join_url(endpoint_, model.id);
        model.raw = m;
        for (size_t t = 0; t < m["tags"].size(); ++t) model.tags.push_back(m["tags"][t].as_string(""));
        for (const auto& tag : model.tags) {
            if (tag.rfind("license:", 0) == 0) model.license = tag.substr(8);
        }
        if (!model.id.empty()) page.models.push_back(std::move(model));
    }
    TN_DEBUG("hub", "HF search completed (%zu results)", page.models.size());
    return Result<HubPage>::success(std::move(page));
}

Result<std::vector<HubFile>> HuggingFaceClient::files(const std::string& repo_id, const std::string& revision) {
    auto info = model_info(repo_id);
    if (!info.ok()) return Result<std::vector<HubFile>>::failure(info.status);
    if (!revision.empty() && revision != "main") {
        // Siblings are the same across revisions for our purposes; the resolve
        // URL carries the revision.
    }
    return Result<std::vector<HubFile>>::success(info->files);
}

Result<HubModel> HuggingFaceClient::model_info(const std::string& repo_id) {
    HttpOptions options;
    options.max_body_bytes = 8 * 1024 * 1024;
    auto response = transport_.request(make_request("/api/models/" + encode_path(repo_id), {{"blobs", "true"}}), options);
    if (!response.ok()) return Result<HubModel>::failure(response.status);
    if (!response->ok()) return Result<HubModel>::failure(Code::Network, "Hugging Face HTTP " + std::to_string(response->status));
    if (response->truncated) return Result<HubModel>::failure(Code::Exhausted, "Model metadata exceeded 8 MiB");
    auto json = Json::parse(response->body);
    if (!json.ok()) return Result<HubModel>::failure(json.status);
    HubModel model;
    const Json& m = *json;
    model.id = m["id"].as_string(repo_id);
    model.author = m["author"].as_string("");
    model.pipeline_tag = m["pipeline_tag"].as_string("");
    model.last_modified = m["lastModified"].as_string("");
    model.gated = m["gated"].as_string("false");
    model.downloads = m["downloads"].as_uint(0);
    model.likes = m["likes"].as_uint(0);
    model.url = join_url(endpoint_, model.id);
    model.raw = m;
    for (size_t t = 0; t < m["tags"].size(); ++t) model.tags.push_back(m["tags"][t].as_string(""));
    for (const auto& tag : model.tags) {
        if (tag.rfind("license:", 0) == 0) model.license = tag.substr(8);
    }
    const auto revision = m["sha"].as_string("main");
    const Json& siblings = m["siblings"];
    for (size_t i = 0; i < siblings.size(); ++i) {
        HubFile f;
        f.name = siblings[i]["rfilename"].as_string("");
        f.lfs = siblings[i].contains("lfs");
        if (f.lfs) {
            f.size_bytes = siblings[i]["lfs"]["size"].as_uint(0);
            f.sha256 = siblings[i]["lfs"]["sha256"].as_string("");
        }
        if (siblings[i].contains("size")) f.size_bytes = siblings[i]["size"].as_uint(f.size_bytes);
        f.download_url = download_url(model.id, revision, f.name);
        if (!f.name.empty()) model.files.push_back(std::move(f));
    }
    if (model.gated != "false" && model.gated != "False" && !has_token()) {
        return Result<HubModel>::failure(Code::Permission,
                                         "Hugging Face: model '" + repo_id +
                                             "' is gated; add a HF token in Settings to access it");
    }
    return Result<HubModel>::success(std::move(model));
}

Json CivitaiFile::to_json() const {
    Json j = Json::object();
    j["name"] = name;
    j["size_bytes"] = size_bytes;
    j["sha256"] = sha256;
    j["download_url"] = download_url;
    j["type"] = type;
    return j;
}

Json CivitaiVersion::to_json() const {
    Json j = Json::object();
    j["id"] = id;
    j["name"] = name;
    j["base_model"] = base_model;
    j["trained_words"] = trained_words;
    Json f = Json::array();
    for (const auto& file : files) f.push_back(file.to_json());
    j["files"] = f;
    Json p = Json::array();
    for (const auto& url : preview_urls) p.push_back(Json(url));
    j["previews"] = p;
    return j;
}

Json CivitaiModel::to_json() const {
    Json j = Json::object();
    j["id"] = id;
    j["name"] = name;
    j["type"] = type;
    j["nsfw"] = nsfw;
    j["creator"] = creator;
    j["downloads"] = downloads;
    j["likes"] = likes;
    j["url"] = url;
    Json v = Json::array();
    for (const auto& ver : versions) v.push_back(ver.to_json());
    j["versions"] = v;
    return j;
}

CivitaiClient::CivitaiClient(HttpTransport& transport, std::string endpoint, std::string token)
    : transport_(transport), endpoint_(std::move(endpoint)), token_(std::move(token)) {}

Result<CivitaiModel> CivitaiClient::model_info(int64_t model_id) {
    HttpRequest req;
    req.method = "GET";
    req.url = join_url(endpoint_, "/api/v1/models/" + std::to_string(model_id));
    req.headers.emplace_back("Accept", "application/json");
    if (!token_.empty()) req.headers.emplace_back("Authorization", "Bearer " + token_);
    HttpOptions opt;
    auto resp = transport_.request(req, opt);
    if (!resp.ok()) return Result<CivitaiModel>::failure(resp.status);
    if (!resp->ok()) {
        return Result<CivitaiModel>::failure(resp->status == 401 ? Code::Auth : Code::Network,
                                             "Civitai HTTP " + std::to_string(resp->status));
    }
    auto json = Json::parse(resp->body);
    if (!json.ok()) return Result<CivitaiModel>::failure(Code::ParseError, json.status.message);
    return Result<CivitaiModel>::success(parse_civitai_model(*json, endpoint_));
}

Result<std::vector<CivitaiModel>> CivitaiClient::search(const CivitaiFilters& filters, std::string* next_cursor) {
    QueryPairs q;
    q.emplace_back("query", filters.query);
    q.emplace_back("types", filters.types);
    q.emplace_back("sort", filters.sort);
    q.emplace_back("baseModels", filters.base_models);
    q.emplace_back("limit", std::to_string(filters.limit));
    q.emplace_back("cursor", filters.cursor);
    q.emplace_back("nsfw", filters.include_nsfw ? "true" : "false");
    HttpRequest req;
    req.method = "GET";
    req.url = join_url(endpoint_, "/api/v1/models", q);
    req.headers.emplace_back("Accept", "application/json");
    if (!token_.empty()) req.headers.emplace_back("Authorization", "Bearer " + token_);
    HttpOptions opt;
    auto resp = transport_.request(req, opt);
    if (!resp.ok()) return Result<std::vector<CivitaiModel>>::failure(resp.status);
    if (!resp->ok()) {
        return Result<std::vector<CivitaiModel>>::failure(
            resp->status == 401 ? Code::Auth : Code::Network, "Civitai HTTP " + std::to_string(resp->status));
    }
    auto json = Json::parse(resp->body);
    if (!json.ok()) return Result<std::vector<CivitaiModel>>::failure(Code::ParseError, json.status.message);
    std::vector<CivitaiModel> out;
    const Json& items = (*json)["items"];
    for (size_t i = 0; i < items.size(); ++i) {
        CivitaiModel model = parse_civitai_model(items[i], endpoint_);
        if (!model.nsfw || filters.include_nsfw) out.push_back(std::move(model));
    }
    if (next_cursor) *next_cursor = (*json)["metadata"]["nextCursor"].as_string("");
    return Result<std::vector<CivitaiModel>>::success(std::move(out));
}

std::string hub_param_hint(const std::string& id) {
    for (size_t i = 0; i + 1 < id.size(); ++i) {
        if (id[i] < '0' || id[i] > '9') continue;
        size_t j = i;
        while (j < id.size() && ((id[j] >= '0' && id[j] <= '9') || id[j] == '.')) ++j;
        if (j < id.size() && (id[j] == 'M' || id[j] == 'B') &&
            (j + 1 == id.size() || !std::isalnum(static_cast<unsigned char>(id[j + 1])))) {
            return "~" + id.substr(i, j - i + 1);
        }
    }
    return "—";
}

Result<std::vector<UiHubRow>> hub_search_hf(HttpTransport& transport, const std::string& endpoint,
                                            const std::string& token, const std::string& query, int limit,
                                            const std::string& library_filter, const std::string& task_filter) {
    HuggingFaceClient client(transport, endpoint, token);
    HubFilters f;
    f.search = query;
    f.limit = limit;
    f.task = task_filter;
    f.library = library_filter;
    auto found = client.search(f);
    if (!found.ok()) return Result<std::vector<UiHubRow>>::failure(found.status);

    std::vector<UiHubRow> rows;
    for (const auto& m : found->models) {
        UiHubRow row;
        row.id = m.id;
        row.catalog_id = m.id;
        row.meta = std::to_string(m.downloads) + " downloads · " + std::to_string(m.likes) + " likes";
        if (!m.last_modified.empty()) row.meta += " · " + m.last_modified.substr(0, 10);
        row.badge = m.gated == "false" ? "open" : "gated";
        row.badge_level = m.gated == "false" ? 2 : 3;
        row.size_text = hub_param_hint(m.id);
        row.license = m.license.empty() ? "unknown" : m.license;
        rows.push_back(std::move(row));
    }
    return Result<std::vector<UiHubRow>>::success(std::move(rows));
}

Result<std::vector<UiHubRow>> hub_search_civitai(HttpTransport& transport, const std::string& endpoint,
                                                 const std::string& token, const std::string& query, int limit,
                                                 const std::string& types, bool include_nsfw) {
    CivitaiClient client(transport, endpoint, token);
    CivitaiFilters f;
    f.query = query;
    f.limit = limit;
    f.types = types;
    f.include_nsfw = include_nsfw;
    auto found = client.search(f);
    if (!found.ok()) return Result<std::vector<UiHubRow>>::failure(found.status);

    std::vector<UiHubRow> rows;
    for (const auto& m : *found) {
        UiHubRow row;
        row.id = m.name;
        row.catalog_id = std::to_string(m.id);
        row.meta = m.type + " · " + m.creator + " · " + std::to_string(m.downloads) + " downloads";
        row.badge = m.versions.empty() ? "no versions" : m.versions.front().base_model;
        row.badge_level = 5;
        row.size_text = m.versions.empty() || m.versions.front().files.empty()
                            ? "—"
                            : std::to_string(m.versions.front().files.front().size_bytes / 1048576) + " MB";
        row.license = m.nsfw ? "NSFW" : "public";
        rows.push_back(std::move(row));
    }
    return Result<std::vector<UiHubRow>>::success(std::move(rows));
}

}  // namespace tn
