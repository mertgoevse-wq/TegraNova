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

std::string lower_str(std::string s) {
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s;
}

bool is_hf_boilerplate_json(const std::string& lower_name) {
    return lower_name == "config.json" || lower_name == "tokenizer.json" ||
           lower_name == "tokenizer_config.json" || lower_name == "generation_config.json" ||
           lower_name == "special_tokens_map.json" || lower_name == "vocab.json" ||
           lower_name == "quantize_config.json" || lower_name == "added_tokens.json";
}

bool valid_file(const LibraryFile& file) {
    const auto name = fs::basename(file.name);
    const auto url = parse_url(file.url);
    if (name.empty() || name.size() > 160 || file.name.find("..") != std::string::npos ||
        file.name.find_first_of(":*?\"<>|\\\\") != std::string::npos ||
        file.name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_./- ") !=
            std::string::npos ||
        !url.ok() || !url->tls || url->port != 443 || !url->userinfo.empty())
        return false;

    const bool require_sha = (file.kind != LibraryKind::Extension);
    if (require_sha) {
        if (file.sha256.size() != 64 ||
            file.sha256.find_first_not_of("0123456789abcdefABCDEF") != std::string::npos ||
            file.bytes == 0) {
            return false;
        }
    } else if (!file.sha256.empty()) {
        if (file.sha256.size() != 64 ||
            file.sha256.find_first_not_of("0123456789abcdefABCDEF") != std::string::npos) {
            return false;
        }
    } else if (file.bytes == 0) {
        return false;
    }

    const std::string ext = lower_str(fs::extension(name));
    if (file.source == LibrarySource::HuggingFace) {
        if (url->host != kHF || !url->query.empty() || url->path.find("/resolve/") == std::string::npos) return false;
        if (file.kind == LibraryKind::Text || file.kind == LibraryKind::TextAdapter) {
            return ext == "gguf" && name.rfind("mmproj", 0) != 0 &&
                   name.rfind("mtp-", 0) != 0 && name.find("-of-") == std::string::npos;
        }
        if (file.kind == LibraryKind::Image || file.kind == LibraryKind::ImageAdapter) {
            return ext == "safetensors";
        }
        return ext == "lua" || (ext == "json" && !is_hf_boilerplate_json(lower_str(name)));
    }
    constexpr std::string_view civitai_path = "/api/download/models/";
    constexpr std::string_view file_id = "fileId=";
    const std::string_view query = url->query;
    const bool url_ok = file.source == LibrarySource::Civitai && url->host == kCivitai &&
                        url->path.rfind(civitai_path, 0) == 0 &&
                        numeric_id(std::string_view(url->path).substr(civitai_path.size())) &&
                        (query.empty() || (query.rfind(file_id, 0) == 0 && numeric_id(query.substr(file_id.size()))));
    if (!url_ok) return false;
    if (file.kind == LibraryKind::Extension) return ext == "json" || ext == "lua" || ext == "safetensors";
    return ext == "safetensors" || ext == "gguf";
}

}  // namespace

const char* library_category_name(LibraryCategory category) {
    switch (category) {
        case LibraryCategory::All: return "All";
        case LibraryCategory::Models: return "Qwen & LLMs";
        case LibraryCategory::Abliterated: return "Abliterated";
        case LibraryCategory::Loras: return "LoRAs";
        case LibraryCategory::Extensions: return "Extensions";
    }
    return "All";
}

LibraryCategory next_library_category(LibraryCategory category) {
    const int n = (static_cast<int>(category) + 1) % 5;
    return static_cast<LibraryCategory>(n);
}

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

std::vector<UiHubRow> library_catalog_starters(const HardwareProfile& hw, uint32_t, LibrarySource source,
                                               LibraryCategory category) {
    struct CatalogEntry {
        LibraryCategory cat;
        const char* name;
        const char* preferred_file;
        const char* meta;
        const char* badge;
        int tone;
        const char* size_text;
        const char* license;
        const char* catalog_id;
    };
    std::vector<UiHubRow> rows;
    if (source == LibrarySource::HuggingFace) {
        constexpr CatalogEntry hf_entries[] = {
            {LibraryCategory::Models, "bartowski/SmolLM2-135M-Instruct-GGUF", "SmolLM2-135M-Instruct-Q8_0.gguf",
             "Ultra-fast Applet LLM (Llama arch)", "RAM Fit", 2, "139 MiB", "Apache-2.0",
             "bartowski/SmolLM2-135M-Instruct-GGUF"},
            {LibraryCategory::Models, "Qwen/Qwen2.5-0.5B-Instruct-GGUF", "qwen2.5-0.5b-instruct-q4_0.gguf",
             "Multilingual compact Qwen2.5", "RAM Fit", 2, "409 MiB", "Apache-2.0",
             "Qwen/Qwen2.5-0.5B-Instruct-GGUF"},
            {LibraryCategory::Models, "unsloth/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q4_K_M.gguf",
             "Qwen3 QK-norm reasoning", "RAM Fit", 2, "379 MiB", "Apache-2.0", "unsloth/Qwen3-0.6B-GGUF"},
            {LibraryCategory::Models, "Qwen/Qwen2.5-1.5B-Instruct-GGUF", "qwen2.5-1.5b-instruct-q4_k_m.gguf",
             "1.5B Qwen2.5 (Title mode / Hybrid)", "RAM Fit", 2, "1118 MiB", "Apache-2.0",
             "Qwen/Qwen2.5-1.5B-Instruct-GGUF"},
            {LibraryCategory::Models, "unsloth/Qwen3-1.7B-GGUF", "Qwen3-1.7B-Q4_K_M.gguf",
             "1.7B Qwen3 (RAM + Hybrid)", "Hybrid Fit", 1, "1120 MiB", "Apache-2.0", "unsloth/Qwen3-1.7B-GGUF"},
            {LibraryCategory::Models, "Qwen/Qwen2.5-3B-Instruct-GGUF", "qwen2.5-3b-instruct-q3_k_m.gguf",
             "3B Multi-Billion Qwen (Hybrid+Stream Q3_K)", "Hybrid+Stream", 3, "1650 MiB", "Qwen-Research",
             "Qwen/Qwen2.5-3B-Instruct-GGUF"},
            {LibraryCategory::Models, "unsloth/Qwen3-4B-GGUF", "Qwen3-4B-Q3_K_M.gguf",
             "4B Qwen3 (Hybrid+Stream Q3_K + Q8_0 KV)", "Hybrid+Stream", 3, "2050 MiB", "Apache-2.0",
             "unsloth/Qwen3-4B-GGUF"},
            {LibraryCategory::Models, "Qwen/Qwen2.5-7B-Instruct-GGUF", "qwen2.5-7b-instruct-q2_k.gguf",
             "7B Qwen2.5 Q2_K (Layer Streaming)", "Hybrid+Stream", 3, "2890 MiB", "Apache-2.0",
             "Qwen/Qwen2.5-7B-Instruct-GGUF"},
            {LibraryCategory::Models, "unsloth/Qwen3-8B-GGUF", "Qwen3-8B-Q2_K.gguf",
             "8B Multi-Billion Qwen3 Q2_K (Layer Streaming)", "Hybrid+Stream", 3, "3180 MiB", "Apache-2.0",
             "unsloth/Qwen3-8B-GGUF"},
            {LibraryCategory::Models, "bartowski/gemma-2-2b-it-GGUF", "gemma-2-2b-it-Q4_K_M.gguf",
             "Gemma-2 2B (Softcap + RMSNorm+1)", "Hybrid Fit", 1, "1630 MiB", "Gemma Terms",
             "bartowski/gemma-2-2b-it-GGUF"},
            {LibraryCategory::Models, "bartowski/Phi-3.5-mini-instruct-GGUF", "Phi-3.5-mini-instruct-Q3_K_M.gguf",
             "Phi-3.5 Mini (3.8B fused QKV/Up)", "Hybrid+Stream", 3, "1850 MiB", "MIT",
             "bartowski/Phi-3.5-mini-instruct-GGUF"},
            {LibraryCategory::Abliterated, "mlabonne/Qwen2.5-3B-Instruct-abliterated-GGUF",
             "qwen2.5-3b-instruct-abliterated-q4_k_m.gguf", "3B Abliterated Qwen2.5 (Uncensored GGUF)",
             "Abliterated", 5, "1930 MiB", "Apache-2.0", "mlabonne/Qwen2.5-3B-Instruct-abliterated-GGUF"},
            {LibraryCategory::Abliterated, "mradermacher/Qwen3-4B-abliterated-GGUF", "Qwen3-4B-abliterated.Q3_K_M.gguf",
             "4B Abliterated Qwen3 (Hybrid+Stream)", "Abliterated", 5, "2050 MiB", "Apache-2.0",
             "mradermacher/Qwen3-4B-abliterated-GGUF"},
            {LibraryCategory::Abliterated, "mradermacher/Qwen2.5-7B-Instruct-abliterated-v2-GGUF",
             "Qwen2.5-7B-Instruct-abliterated-v2.Q2_K.gguf", "7B Abliterated Qwen2.5 (Layer Streaming)",
             "Abliterated", 5, "2900 MiB", "Apache-2.0",
             "mradermacher/Qwen2.5-7B-Instruct-abliterated-v2-GGUF"},
            {LibraryCategory::Abliterated, "bartowski/Llama-3.2-3B-Instruct-uncensored-GGUF",
             "Llama-3.2-3B-Instruct-uncensored-Q4_K_M.gguf", "3B Uncensored Llama 3.2", "Abliterated", 5,
             "1920 MiB", "Llama-3.2", "bartowski/Llama-3.2-3B-Instruct-uncensored-GGUF"},
            {LibraryCategory::Loras, "Search GGUF LoRA Adapters (HF)", "",
             "Press X to search HF LoRA GGUF adapters -> downloads to loras/llm/", "LoRA Guide", 1, "—", "open",
             "Qwen/Qwen2.5-0.5B-Instruct-GGUF"},
            {LibraryCategory::Extensions, "TegraNova Lua & Workflow Hub (HF)", "",
             "Press X to search .lua / .json extensions on HF -> saves to extensions/", "Ext Guide", 1, "—", "MIT",
             "Qwen/Qwen2.5-0.5B-Instruct-GGUF"},
        };
        const uint64_t free_b = hw.storage.valid ? hw.storage.free_bytes : 0;
        for (const auto& e : hf_entries) {
            if (category != LibraryCategory::All && e.cat != category) continue;
            if (free_b > 0 && free_b < 256ull * kMiB) continue;
            rows.push_back({e.name, e.meta, e.badge, e.tone, e.size_text, e.license, e.catalog_id, e.preferred_file});
        }
    } else {
        constexpr CatalogEntry civ_entries[] = {
            {LibraryCategory::Models, "DreamShaper 8 (SD 1.5)", "", "Popular versatile SD 1.5 Checkpoint",
             "SD 1.5", 5, "~2000 MB", "Civitai", "4384"},
            {LibraryCategory::Models, "Juggernaut XL (SDXL)", "", "Photorealistic SDXL Checkpoint",
             "SDXL", 5, "~3500 MB", "Civitai", "133005"},
            {LibraryCategory::Loras, "Detail Tweaker LoRA (SD 1.5)", "", "Image Adapter LoRA -> loras/image/",
             "LoRA", 1, "~144 MB", "Civitai", "58390"},
            {LibraryCategory::Loras, "Add More Details XL (SDXL LoRA)", "", "SDXL Detail LoRA -> loras/image/",
             "SDXL LoRA", 1, "~220 MB", "Civitai", "122359"},
            {LibraryCategory::Abliterated, "Pony Diffusion V6 XL (Unfiltered)", "",
             "Requires Unfiltered toggle ON in Settings / ZL", "Unfiltered", 3, "~3500 MB", "Civitai", "257749"},
            {LibraryCategory::Extensions, "Press X to search Civitai Workflows/VAEs", "",
             "Filter checkpoints, LoRAs, VAEs, and ComfyUI workflows", "Search", 0, "—", "Civitai", "4384"},
        };
        for (const auto& e : civ_entries) {
            if (category != LibraryCategory::All && e.cat != category) continue;
            rows.push_back({e.name, e.meta, e.badge, e.tone, e.size_text, e.license, e.catalog_id, e.preferred_file});
        }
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
                                              const std::string& token, const std::string& id,
                                              bool allow_unfiltered) {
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
        const std::string repo_low = lower_str(id);
        for (const auto& file : model->files) {
            const std::string ext = lower_str(fs::extension(file.name));
            const std::string low = lower_str(file.name);
            LibraryKind kind = LibraryKind::Text;
            if (ext == "gguf") {
                const bool is_lora = low.find("lora") != std::string::npos || low.find("adapter") != std::string::npos ||
                                     repo_low.find("lora") != std::string::npos;
                kind = is_lora ? LibraryKind::TextAdapter : LibraryKind::Text;
            } else if (ext == "safetensors") {
                if (!allow_unfiltered && repo_low.find("lora") == std::string::npos &&
                    low.find("lora") == std::string::npos) {
                    continue;
                }
                kind = (low.find("lora") != std::string::npos || repo_low.find("lora") != std::string::npos)
                           ? LibraryKind::ImageAdapter
                           : LibraryKind::Image;
            } else if ((ext == "lua" || ext == "json") && allow_unfiltered) {
                kind = LibraryKind::Extension;
            } else {
                continue;
            }
            LibraryFile candidate{source, kind, file.name, file.download_url, file.sha256, file.size_bytes};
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
        if (model->nsfw && !allow_unfiltered)
            return Files::failure(Code::Permission, "This model is NSFW; enable Unfiltered Hub in Settings or press R.");
        const bool is_adapter = model->type == "LORA" || model->type == "LoCon" || model->type == "DoRA" ||
                                model->type == "TextualInversion";
        const bool is_image = model->type == "Checkpoint" || model->type == "VAE";
        const bool is_ext = model->type == "Workflows";
        if (!is_adapter && !is_image && !is_ext)
            return Files::failure(Code::Unsupported, "Unsupported Civitai asset type: " + model->type);
        for (const auto& version : model->versions) {
            for (const auto& file : version.files) {
                if (file.type != "Model" && file.type != "VAE" && file.type != "Config") continue;
                const std::string ext = lower_str(fs::extension(file.name));
                LibraryKind kind = is_ext ? LibraryKind::Extension :
                                   is_adapter ? (ext == "gguf" ? LibraryKind::TextAdapter : LibraryKind::ImageAdapter) :
                                                (ext == "gguf" ? LibraryKind::Text : LibraryKind::Image);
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
    std::string dir;
    switch (file.kind) {
        case LibraryKind::Text: dir = fs::join(paths.models, "llm"); break;
        case LibraryKind::TextAdapter: dir = fs::join(paths.loras, "llm"); break;
        case LibraryKind::Image: dir = fs::join(paths.models, "diffusion"); break;
        case LibraryKind::ImageAdapter: dir = fs::join(paths.loras, "image"); break;
        case LibraryKind::Extension: dir = fs::join(paths.root, "extensions"); break;
    }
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
