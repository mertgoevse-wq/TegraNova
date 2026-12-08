// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/hub_search.hpp"

#include <cctype>

#include "tn/hub.hpp"

namespace tn {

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
                                            const std::string& token, const std::string& query, int limit) {
    HuggingFaceClient client(transport, endpoint, token);
    HubFilters f;
    f.search = query;
    f.limit = limit;
    f.task = "text-generation";
    f.library = "gguf";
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
                                                 const std::string& token, const std::string& query, int limit) {
    CivitaiClient client(transport, endpoint, token);
    CivitaiFilters f;
    f.query = query;
    f.limit = limit;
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
