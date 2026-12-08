// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/library.hpp"

#include <algorithm>
#include <charconv>
#include <cctype>
#include <string_view>

#include "tn/fs.hpp"
#include "tn/hub.hpp"

namespace tn {
namespace {

constexpr uint64_t kMiB = 1024 * 1024;
constexpr auto kHF = "huggingface.co";
constexpr auto kCivitai = "civitai.com";

bool numeric_id(std::string_view text) {
    return !text.empty() && text.find_first_not_of("0123456789") == std::string_view::npos;
}

bool valid_file(const LibraryFile& file) {
    const bool text = file.kind == LibraryKind::Text;
    const auto name = fs::basename(file.name);
    const auto url = parse_url(file.url);
    if (name.empty() || name.size() > 160 || file.name.find("..") != std::string::npos ||
        file.name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_./- ") !=
            std::string::npos ||
        file.sha256.size() != 64 || file.sha256.find_first_not_of("0123456789abcdefABCDEF") != std::string::npos ||
        file.bytes == 0 || !url.ok() || !url->tls || url->port != 443 || !url->userinfo.empty())
        return false;
    if (text) {
        return file.source == LibrarySource::HuggingFace && url->host == kHF && url->query.empty() &&
               url->path.find("/resolve/") != std::string::npos &&
               fs::extension(name) == "gguf" && name.rfind("mmproj", 0) != 0 &&
               name.rfind("mtp-", 0) != 0 && name.find("-of-") == std::string::npos;
    }
    constexpr std::string_view civitai_path = "/api/download/models/";
    constexpr std::string_view file_id = "fileId=";
    const std::string_view query = url->query;
    return file.source == LibrarySource::Civitai && url->host == kCivitai &&
           url->path.rfind(civitai_path, 0) == 0 && numeric_id(std::string_view(url->path).substr(civitai_path.size())) &&
           (query.empty() || (query.rfind(file_id, 0) == 0 && numeric_id(query.substr(file_id.size())))) &&
           fs::extension(name) == "safetensors";
}

}  // namespace

std::vector<UiHubRow> library_starters(const HardwareProfile& hw, uint32_t context) {
    struct Starter {
        const char* repo;
        const char* file;
        const char* license;
        uint32_t weights_mib;
        uint32_t working_mib;  // Conservative budget for host-tested settings, including a console margin.
    };
    constexpr Starter starters[] = {
        {"bartowski/SmolLM2-135M-Instruct-GGUF", "SmolLM2-135M-Instruct-Q8_0.gguf", "Apache-2.0", 139, 300},
        {"Qwen/Qwen2.5-0.5B-Instruct-GGUF", "qwen2.5-0.5b-instruct-q4_0.gguf", "Apache-2.0", 409, 560},
        {"unsloth/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q4_K_M.gguf", "Apache-2.0", 379, 960},
        {"TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF", "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf", "Apache-2.0", 638, 880},
    };
    const uint64_t memory = hw.memory.app_heap_bytes ? hw.memory.app_heap_bytes : hw.memory.available_bytes;
    std::vector<UiHubRow> rows;
    for (const auto& model : starters) {
        const uint64_t context_reserve = context > 1024 ? (context - 1024) * 128ull * 1024 : 0;
        if (memory < model.working_mib * kMiB + context_reserve) continue;
        if (hw.storage.valid && hw.storage.free_bytes < (model.weights_mib + 256) * kMiB) continue;
        rows.push_back({model.repo, model.file, "Estimated fit", 1, std::to_string(model.weights_mib) + " MiB",
                        model.license, model.repo, model.file});
    }
    return rows;
}

Json save_library_rows(const std::vector<UiHubRow>& rows) {
    Json list = Json::array();
    for (const auto& row : rows) {
        Json item = Json::object();
        item["name"] = row.id;
        item["meta"] = row.meta;
        item["badge"] = row.badge;
        item["tone"] = row.badge_level;
        item["size"] = row.size_text;
        item["license"] = row.license;
        item["id"] = row.catalog_id;
        item["preferred_file"] = row.preferred_file;
        list.push_back(std::move(item));
    }
    return list;
}

std::vector<UiHubRow> load_library_rows(const Json& value) {
    std::vector<UiHubRow> rows;
    for (size_t i = 0; value.is_array() && i < std::min<size_t>(value.size(), 32); ++i) {
        const auto& row = value[i];
        if (!row["name"].as_string().empty() && !row["id"].as_string().empty())
            rows.push_back({row["name"].as_string(), row["meta"].as_string(), row["badge"].as_string(),
                            static_cast<int>(std::clamp<int64_t>(row["tone"].as_int(), 0, 5)), row["size"].as_string(),
                            row["license"].as_string(), row["id"].as_string(), row["preferred_file"].as_string()});
    }
    return rows;
}

Result<std::vector<LibraryFile>> library_files(HttpTransport& transport, LibrarySource source,
                                              const std::string& token, const std::string& id) {
    using Files = Result<std::vector<LibraryFile>>;
    if (!transport.supports_tls()) return Files::failure(Code::Unsupported, "The model library requires HTTPS.");
    if (std::any_of(token.begin(), token.end(), [](unsigned char ch) { return ch <= 32 || ch >= 127; }))
        return Files::failure(Code::InvalidArgument, "The library key contains invalid characters.");
    std::vector<LibraryFile> files;
    if (source == LibrarySource::HuggingFace) {
        if (id.empty() || id.size() > 180 || id.front() == '/' || id.back() == '/' ||
            id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_. /") !=
                std::string::npos || id.find("..") != std::string::npos || id.find(' ') != std::string::npos ||
            std::count(id.begin(), id.end(), '/') != 1)
            return Files::failure(Code::InvalidArgument, "Expected a Hugging Face owner/repository ID.");
        HuggingFaceClient client(transport, "https://huggingface.co", token);
        const auto model = client.model_info(id);
        if (!model.ok()) return Files::failure(model.status);
        for (const auto& file : model->files) {
            LibraryFile candidate{source, LibraryKind::Text, file.name, file.download_url, file.sha256, file.size_bytes};
            if (valid_file(candidate)) files.push_back(std::move(candidate));
        }
    } else {
        int64_t number = 0;
        const auto parsed = std::from_chars(id.data(), id.data() + id.size(), number);
        if (parsed.ec != std::errc{} || parsed.ptr != id.data() + id.size() || number < 1)
            return Files::failure(Code::InvalidArgument, "Expected a Civitai model ID.");
        CivitaiClient client(transport, "https://civitai.com", token);
        const auto model = client.model_info(number);
        if (!model.ok()) return Files::failure(model.status);
        if (model->nsfw) return Files::failure(Code::Permission, "This model is outside the library's content filter.");
        if (model->type != "LORA" && model->type != "Checkpoint")
            return Files::failure(Code::Unsupported, "Choose a Civitai checkpoint or LoRA.");
        const auto kind = model->type == "LORA" ? LibraryKind::ImageAdapter : LibraryKind::Image;
        for (const auto& version : model->versions) {
            for (const auto& file : version.files) {
                if (file.type != "Model") continue;
                LibraryFile candidate{source, kind, file.name, file.download_url, file.sha256, file.size_bytes};
                if (valid_file(candidate)) files.push_back(std::move(candidate));
            }
        }
    }
    std::stable_sort(files.begin(), files.end(), [](const auto& a, const auto& b) { return a.bytes < b.bytes; });
    if (files.size() > 32) files.resize(32);
    return Files::success(std::move(files));
}

Result<DownloadTask> make_library_task(const LibraryFile& file, const Paths& paths) {
    using Task = Result<DownloadTask>;
    if (!valid_file(file)) return Task::failure(Code::InvalidArgument, "The file cannot be verified or installed.");
    const auto dir = file.kind == LibraryKind::Text ? fs::join(paths.models, "llm") :
                     file.kind == LibraryKind::Image ? fs::join(paths.models, "diffusion") : fs::join(paths.loras, "image");
    DownloadTask task;
    task.display_name = fs::basename(file.name);
    task.dest_path = fs::join(dir, task.display_name);
    task.url = file.url;
    task.expected_bytes = file.bytes;
    task.expected_sha256 = file.sha256;
    std::transform(task.expected_sha256.begin(), task.expected_sha256.end(), task.expected_sha256.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return Task::success(std::move(task));
}

}  // namespace tn
