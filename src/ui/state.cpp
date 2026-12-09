// SPDX-License-Identifier: GPL-3.0-or-later
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "tn/backend.hpp"
#include "tn/chat_history.hpp"
#include "tn/compat.hpp"
#include "tn/diag.hpp"
#include "tn/download.hpp"
#include "tn/fs.hpp"
#include "tn/hybrid.hpp"
#include "tn/log.hpp"
#include "tn/mcp.hpp"
#include "tn/memory.hpp"
#include "tn/memory_store.hpp"
#include "tn/plugin_installer.hpp"
#include "tn/sha256.hpp"
#include "tn/ui.hpp"
#include "tn/version.hpp"
#include "tn/workflows.hpp"

namespace tn {
namespace {

std::string mb(uint64_t bytes) {
    char buf[48];
    if (bytes >= 1024ull * 1024 * 1024) {
        std::snprintf(buf, sizeof(buf), "%.1f GB", static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0));
    } else {
        std::snprintf(buf, sizeof(buf), "%.0f MB", static_cast<double>(bytes) / (1024.0 * 1024.0));
    }
    return buf;
}

std::string one_decimal(double v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.1f", v);
    return buf;
}

// GGUF stores a per-tensor type list, but users name models by the file tag
// (Q4_K_M, Q8_0, ...). Prefer the tag that appears in the filename.
std::string short_quant(const std::string& filename, const std::string& fallback) {
    std::string upper = filename;
    for (char& ch : upper) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
    for (const char* tag : {"Q2_K", "Q3_K_M", "Q3_K_S", "Q4_K_M", "Q4_K_S", "Q4_0", "Q4_1", "Q5_K_M", "Q5_K_S",
                            "Q5_0", "Q5_1", "Q6_K", "Q8_0", "F16", "BF16"}) {
        if (upper.find(tag) != std::string::npos) return tag;
    }
    return fallback;
}

int compat_tone(CompatibilityState s) {
    switch (s) {
        case CompatibilityState::VerifiedOnSwitch: return 2;
        case CompatibilityState::ExpectedUntested: return 1;
        case CompatibilityState::Experimental:
        case CompatibilityState::RequiresConversion: return 3;
        case CompatibilityState::InsufficientMemory:
        case CompatibilityState::UnsupportedArchitecture:
        case CompatibilityState::UnsupportedOperator:
        case CompatibilityState::MissingDependency:
        case CompatibilityState::RemoteOnly: return 4;
        default: return 0;
    }
}

const char* state_short(CompatibilityState s, Lang lang) {
    const bool de = lang == Lang::De;
    switch (s) {
        case CompatibilityState::VerifiedOnSwitch: return de ? "verifiziert" : "verified";
        case CompatibilityState::ExpectedUntested: return de ? "erwartet" : "expected";
        case CompatibilityState::Experimental: return "experimental";
        case CompatibilityState::RequiresConversion: return de ? "Konvertierung" : "conversion";
        case CompatibilityState::InsufficientMemory: return de ? "zu wenig RAM" : "insufficient RAM";
        case CompatibilityState::UnsupportedArchitecture: return de ? "Architektur" : "unsupported arch";
        case CompatibilityState::UnsupportedOperator: return de ? "Operator" : "unsupported op";
        case CompatibilityState::MissingDependency: return de ? "Abhängigkeit" : "dependency";
        case CompatibilityState::RemoteOnly: return de ? "nur remote" : "remote only";
        default: return de ? "unbekannt" : "unknown";
    }
}

std::string log_time(const LogRecord& rec) {
    const double seconds = rec.timestamp_s;
    char buf[32];
    const int total = static_cast<int>(seconds);
    std::snprintf(buf, sizeof(buf), "%02d:%02d.%03d", (total / 60) % 100, total % 60,
                  static_cast<int>((seconds - total) * 1000.0));
    return buf;
}

const char* level_name(LogLevel l) {
    switch (l) {
        case LogLevel::Trace: return "trace";
        case LogLevel::Debug: return "debug";
        case LogLevel::Info: return "info";
        case LogLevel::Warn: return "warn";
        case LogLevel::Error: return "error";
        default: return "off";
    }
}

void load_downloads(const Paths& paths, UiState* state) {
    const std::string queue = fs::join(paths.downloads, "queue.json");
    auto text = fs::read_file(queue);
    if (!text.ok()) return;
    auto j = Json::parse(*text);
    if (!j.ok()) return;
    const Json& tasks = (*j)["tasks"];
    for (size_t i = 0; i < tasks.size() && i < 12; ++i) {
        auto t = DownloadTask::from_json(tasks[i]);
        if (!t.ok()) continue;
        UiDownloadRow row;
        row.name = t->display_name.empty() ? fs::basename(t->dest_path) : t->display_name;
        row.detail = t->url.empty() ? t->dest_path : t->url;
        row.done = t->bytes_done;
        row.total = t->expected_bytes;
        row.state = download_state_name(t->state);
        if (!t->error.empty()) row.detail = t->error;
        state->downloads.push_back(std::move(row));
    }
}

void load_benchmarks(const Paths& paths, UiState* state) {
    std::string file = fs::join(paths.benchmarks, "latest.json");
    if (!fs::exists(file)) {
        auto listing = fs::list_dir(paths.benchmarks);
        if (!listing.ok()) return;
        for (const auto& name : *listing) {
            if (fs::extension(name) == "json") {
                file = fs::join(paths.benchmarks, name);
                break;
            }
        }
    }
    auto text = fs::read_file(file);
    if (!text.ok()) return;
    auto j = Json::parse(*text);
    if (!j.ok()) return;
    const Json& runs = (*j)["runs"];
    const Json& single = *j;
    const size_t count = runs.is_array() ? runs.size() : (single["model"].is_string() ? 1 : 0);
    for (size_t i = 0; i < count && i < 12; ++i) {
        const Json& r = runs.is_array() ? runs[i] : single;
        UiBenchmarkRow row;
        row.model = fs::basename(r["model"].as_string(""));
        row.quant = r["quant"].as_string("");
        row.backend = r["backend"].as_string("CPU");
        row.threads = static_cast<int>(r["threads"].as_int(0));
        row.pp_tps = r["pp_tps"].as_double(r["prompt_tps"].as_double(0.0));
        row.tg_tps = r["tg_tps"].as_double(r["gen_tps"].as_double(0.0));
        const uint64_t peak = r["peak_memory_bytes"].as_uint(0);
        row.memory = peak ? mb(peak) : r["memory"].as_string("—");
        row.note = r["note"].as_string("");
        state->benchmarks.push_back(std::move(row));
    }
}

}  // namespace

void render_ui_canvas(UiState& state, const Font& font, Canvas& canvas) {
    UiRenderer renderer(state, font);
    renderer.render(canvas);
}

bool render_ui_png(UiState& state, int width, int height, const std::string& path, std::string* error) {
    auto font = Font::from_memory(embedded_font_data(), embedded_font_size());
    if (!font.ok()) {
        if (error) *error = font.status.message;
        return false;
    }
    Canvas canvas(width, height);
    render_ui_canvas(state, *font, canvas);
    return canvas.write_png(path, error);
}

UiState build_ui_state(const UiStateInput& in) {
    UiState s;
    s.screen = in.screen;
    s.lang = in.lang;
    s.docked = in.docked;
    s.mode_label = in.docked ? "Docked" : "Handheld";
    if (in.settings) {
        s.theme_name = in.settings->theme;
        s.simple_mode = in.settings->simple_mode;
        s.profile = profile_name(in.settings->profile);
        if (!s.profile.empty()) s.profile[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(s.profile[0])));
        s.lang = parse_language(in.settings->language);
        s.context = static_cast<int>(in.settings->context);
        s.threads = static_cast<int>(in.settings->threads);
        s.api_port = in.settings->api_port;
        s.api_lan = in.settings->api_lan;
        s.api_token_required = in.settings->api_token_required || in.settings->api_lan;
        s.persona = in.settings->persona;
        s.compute_mode = compute_mode_label(parse_compute_mode(in.settings->compute_mode));
        s.kv_quant = in.settings->kv_quant;
        s.tools_enabled = in.settings->tools_enabled;
        s.memory_enabled = in.settings->memory_enabled;
        s.show_thinking = in.settings->show_thinking;
        s.use_builtin_keyboard = in.settings->use_builtin_keyboard;
        s.allow_unfiltered_hub = in.settings->allow_unfiltered_hub;
        s.autotune_summary = in.settings->autotune_summary;
    }
    s.api_running = in.api_running;
    if (in.hw) {
        const HardwareProfile& hw = *in.hw;
        TN_INFO("platform", "detected %s (%s), %u/%u cores usable, %.0f MiB available", hw.platform_name.c_str(),
                hw.hardware_revision.c_str(), hw.cpu.usable_cores, hw.cpu.logical_cores,
                static_cast<double>(hw.memory.available_bytes) / 1048576.0);
        s.hardware_measured = hw.platform == PlatformKind::Horizon;
        s.device_name = hw.platform == PlatformKind::Horizon ? hw.platform_name : "Development host";
        if (hw.platform == PlatformKind::Horizon && !hw.hardware_revision.empty())
            s.device_name = hw.platform_name + " · " + hw.hardware_revision;
        s.device_note = hw.platform == PlatformKind::Horizon
                            ? (hw.cfw.empty() ? "Horizon OS" : hw.cfw + (hw.atmosphere_version.empty() ? "" : " " + hw.atmosphere_version))
                            : hw.cpu.model_name + " · " + hw.os_version;
        s.ram_text = mb(hw.memory.total_bytes);
        s.ram_free_text = mb(hw.memory.heap_measured ? hw.memory.app_heap_bytes : hw.memory.available_bytes);
        s.storage_text = hw.storage.valid ? mb(hw.storage.free_bytes) + " free" : "not mounted";
        s.cpu_clock_text = hw.cpu.frequency_hz ? std::to_string(hw.cpu.frequency_hz / 1000000) + " MHz" : "—";
        s.temperature_text = hw.thermal.available ? std::to_string(static_cast<int>(hw.thermal.cpu_c)) + " °C" : "n/a";
        if (hw.mode == OperatingMode::Docked) {
            s.mode_label = "Docked";
            s.docked = true;
        } else if (hw.mode == OperatingMode::Handheld) {
            s.mode_label = "Handheld";
            s.docked = false;
        }
        const auto caps = enumerate_backends(hw);
        const auto choice = choose_backend(caps, {"matvec", "attention", "rmsnorm"});
        s.backend_name = choice.kind == BackendKind::CPU ? "CPU" : backend_kind_name(choice.kind);
        for (const auto& cap : caps) {
            if (cap.kind == choice.kind) s.backend_detail = support_level_name(cap.level);
        }

        s.hardware_stats = {
            UiStat{"SoC", hw.soc.empty() ? "unknown" : hw.soc, hw.revision_measured ? "measured" : "documented", 0},
            UiStat{"CPU", hw.cpu.model_name,
                   std::to_string(hw.cpu.usable_cores) + " usable of " + std::to_string(hw.cpu.logical_cores) + " cores",
                   hw.cpu.usable_cores >= 4 ? 2 : 3},
            UiStat{hw.platform == PlatformKind::Horizon ? "NEON / FP16" : "SIMD / FP16",
                   hw.platform == PlatformKind::Horizon
                       ? (std::string(hw.cpu.neon ? "NEON" : "scalar") +
                          (hw.cpu.fp16_arithmetic ? " + FP16" : " + FP16 conv"))
                       : std::string("SSE/AVX (host) + FP16 conv"),
                   hw.cpu.dotprod ? "SDOT available" : "no dot-product (A57)", 0},
            UiStat{"GPU", hw.gpu.name.empty() ? "not probed" : hw.gpu.name,
                   hw.gpu.compute_supported ? "compute reported" : "no compute API verified", 3},
            UiStat{"Memory", mb(hw.memory.total_bytes), mb(hw.memory.available_bytes) + " available", 0},
            UiStat{"App heap", hw.memory.app_heap_bytes ? mb(hw.memory.app_heap_bytes) : "not probed",
                   hw.applet_mode ? "applet mode" : "application mode", hw.applet_mode ? 3 : 2},
            UiStat{"Storage", hw.storage.fs_type, mb(hw.storage.free_bytes) + " free", 0},
            UiStat{"Display", std::to_string(hw.display.width) + "x" + std::to_string(hw.display.height),
                   hw.display.docked ? "docked" : "handheld", 0},
            UiStat{"Temperature", s.temperature_text, "no public sensor API", hw.thermal.available ? 2 : 3},
        };
        const DiagReport report = collect_diagnostics(hw);
        for (const auto& f : report.fields) {
            if (s.diagnostic_stats.size() >= 9) break;
            s.diagnostic_stats.push_back(UiStat{f.label, f.value, f.source, 0});
        }
    } else {
        s.device_name = "Nintendo Switch V1 (Erista)";
        s.device_note = "Atmosphère / Horizon OS";
    }

    // Engine / model
    if (in.engine) {
        const ModelInfo& info = in.engine->info();
        s.model_loaded = true;
        const std::string file = fs::basename(info.path);
        s.model_name = file.size() > 5 ? file.substr(0, file.size() - 5) : file;
        s.model_arch = info.arch;
        s.model_quant = short_quant(file, info.quantization);
        s.model_size_text = mb(info.weight_bytes);
        s.model_path = info.path;
        s.context = static_cast<int>(info.n_ctx_configured);
        s.threads = static_cast<int>(in.engine->thread_count());
        s.model_size_text = mb(in.engine->memory_bytes());
        s.activities.insert(s.activities.begin(), "Loaded " + s.model_name + " (" + info.quantization + ")");
    } else if (in.settings && !in.settings->last_model.empty()) {
        s.model_name = fs::basename(in.settings->last_model);
        s.model_path = in.settings->last_model;
    }

    if (in.paths) {
        const std::string dir = fs::join(in.paths->models, "llm");
        if (in.installed_models) {
            s.models = *in.installed_models;
        } else if (auto files = fs::list_dir(dir); files.ok()) {
            int count = 0;
            for (const auto& name : *files) {
                if (fs::extension(name) != "gguf") continue;
                const std::string path = fs::join(dir, name);
                UiModelRow row;
                row.name = name;
                row.path = path;
                row.size_text = mb(fs::file_size(path));
                auto facts = ModelFacts::inspect(path);
                if (facts.ok()) {
                    row.arch = facts->arch.empty() ? facts->family : facts->arch;
                    // GGUF truth is a per-tensor type list; the filename carries the
                    // user-facing quant label (Q4_K_M, Q8_0, ...). Prefer it.
                    row.quant = short_quant(name, facts->quantization);
                    if (in.hw) {
                        const uint32_t ctx = in.settings && in.settings->context ? in.settings->context : 1024;
                        const auto verdict = evaluate(*facts, *in.hw, ctx);
                        row.compat = state_short(verdict.state, s.lang);
                        row.compat_level = compat_tone(verdict.state);
                        row.state = verdict.can_activate ? "ready" : "blocked";
                    } else {
                        row.compat = "unknown";
                        row.compat_level = 0;
                        row.state = "unknown";
                    }
                } else {
                    row.compat = "inspect failed";
                    row.compat_level = 4;
                    row.state = "error";
                }
                s.models.push_back(std::move(row));
                ++count;
            }
            TN_INFO("models", "scanned %s: %d GGUF model(s)", dir.c_str(), count);
            if (in.hw && !s.models.empty()) {
                TN_INFO("compat", "%s -> %s", s.models.front().name.c_str(), s.models.front().compat.c_str());
            }
        } else {
            TN_WARN("models", "model directory %s is missing", dir.c_str());
        }
        load_downloads(*in.paths, &s);
        load_benchmarks(*in.paths, &s);
        if (auto aud = fs::list_dir(fs::join(in.paths->outputs, "audio")); aud.ok()) {
            for (const auto& f : *aud) {
                if (fs::extension(f) == "wav") s.audio_files.push_back(f);
            }
            std::sort(s.audio_files.begin(), s.audio_files.end());
        }
        if (auto vids = fs::list_dir(fs::join(in.paths->outputs, "videos")); vids.ok()) {
            for (const auto& f : *vids) {
                if (fs::extension(f) == "gif") s.video_clips.push_back(fs::stem(f));
            }
            std::sort(s.video_clips.begin(), s.video_clips.end());
        }
        if (auto docs = fs::list_dir(fs::join(in.paths->outputs, "documents")); docs.ok()) {
            for (const auto& f : *docs) {
                const auto ext = fs::extension(f);
                if (ext == "pdf" || ext == "md" || ext == "txt") s.doc_files.push_back(f);
            }
            std::sort(s.doc_files.begin(), s.doc_files.end());
        }
        if (auto arts = fs::list_dir(fs::join(in.paths->outputs, "artifacts")); arts.ok()) {
            for (const auto& f : *arts) {
                if (!f.empty() && f.front() != '.') s.artifact_files.push_back(f);
            }
            std::sort(s.artifact_files.begin(), s.artifact_files.end());
        }
        MemoryStore mem;
        if (mem.load(fs::join(in.paths->config, "memory.json")).ok()) {
            for (const auto& entry : mem.entries()) {
                s.memory_items.push_back(entry.key + ": " + entry.value);
            }
        }
        WorkflowManager wf;
        if (wf.load(fs::join(in.paths->root, "workflows")).ok()) {
            for (const auto& item : wf.workflows()) {
                UiWorkflowRow wr;
                wr.id = item.id;
                wr.name = item.name;
                wr.description = item.description;
                wr.step_count = item.steps.size();
                s.workflows.push_back(std::move(wr));
            }
        }
        McpManager mcp;
        Credentials creds;
        creds.load(fs::join(in.paths->config, "credentials.json"));
        s.chatgpt_connected = !creds.cloud_keys["openai"].as_string("").empty();
        s.github_connected = !creds.github_token.empty();
        if (mcp.load(fs::join(in.paths->config, "mcp_servers.json")).ok()) {
            for (const auto& srv : mcp.servers()) {
                UiConnectorRow row;
                row.id = srv.id;
                row.name = srv.name;
                row.url = srv.url;
                row.preset = srv.preset;
                row.status = srv.last_status;
                row.enabled = srv.enabled;
                row.has_token = creds.mcp_tokens.is_object() && creds.mcp_tokens.contains(srv.id) &&
                                !creds.mcp_tokens[srv.id].as_string("").empty();
                row.tool_count = srv.cached_tools.size();
                for (const auto& t : srv.cached_tools) row.tool_names.push_back(t.name);
                s.connectors.push_back(std::move(row));
            }
        }
        PluginRegistry preg(fs::join(in.paths->config, "plugins.json"));
        if (preg.load().ok()) {
            for (const auto& pl : preg.plugins()) {
                UiPluginRow pr;
                pr.id = pl.id;
                pr.repo = pl.repo;
                pr.name = pl.name;
                pr.format = pl.format;
                pr.description = pl.description;
                pr.skills = pl.skills.size();
                pr.mcp_servers = pl.mcp_servers.size();
                pr.has_bridge = !pl.bridge_ps1.empty();
                pr.enabled = pl.enabled;
                s.plugins.push_back(std::move(pr));
            }
        }
        if (!s.models.empty() && !s.model_loaded) {
            s.activities.push_back(std::to_string(s.models.size()) + " GGUF models on SD");
        }
        if (!s.benchmarks.empty()) {
            s.activities.push_back("Benchmark " + one_decimal(s.benchmarks.front().tg_tps) + " tok/s generation");
        }
    }

    // Logs
    s.log_on_disk = Log::instance().file_open();
    for (const auto& rec : Log::instance().recent(48)) {
        UiLogRow row;
        row.time = log_time(rec);
        row.level = level_name(rec.level);
        row.message = rec.tag.empty() ? rec.message : "[" + rec.tag + "] " + rec.message;
        s.logs.push_back(std::move(row));
    }


    if (in.engine && !in.chat_prompt.empty()) {
        GenerationParams params;
        params.max_tokens = in.max_tokens;
        params.temperature = 0.7f;
        params.top_p = 0.95f;
        std::vector<ChatMessage> messages;
        messages.push_back({"system", kChatSystemPrompt});
        messages.push_back({"user", in.chat_prompt});
        const std::string prompt = in.engine->chat_template().format(messages);
        std::string reply;
        auto stats = in.engine->generate_text(
            prompt, params,
            [&](int32_t, const std::string& piece) {
                reply += piece;
                return true;
            },
            true);
        if (stats.ok()) {
            s.chat.push_back(UiChatMessage{"user", in.chat_prompt, ""});
            s.chat.push_back(UiChatMessage{"assistant", reply,
                                           one_decimal(stats->gen_tokens_per_s()) + " tok/s · " +
                                               std::to_string(stats->generated_tokens) + " tokens"});
            s.prompt_tokens = static_cast<int>(stats->prompt_tokens);
            s.generated_tokens = static_cast<int>(stats->generated_tokens);
            s.pp_tps = stats->prompt_tokens_per_s();
            s.tg_tps = stats->gen_tokens_per_s();
            s.last_generation_s = stats->tg_time_s;
            s.composer = "Follow up...";
            s.activities.insert(s.activities.begin(),
                                "Generated " + std::to_string(stats->generated_tokens) + " tokens at " +
                                    one_decimal(stats->gen_tokens_per_s()) + " tok/s");
            TN_INFO("engine", "%u prompt + %u generated tokens, %.2f tok/s, %.1f MiB peak", stats->prompt_tokens,
                    stats->generated_tokens, stats->gen_tokens_per_s(),
                    static_cast<double>(stats->peak_memory_bytes) / 1048576.0);
        } else {
            s.notice = stats.status.message;
            s.notice_tone = "danger";
        }
    }

    // Stat row
    s.dashboard_stats = {
        UiStat{"PROMPT", s.pp_tps > 0 ? one_decimal(s.pp_tps) : "n/a", "tokens/s", 2},
        UiStat{"GENERATION", s.tg_tps > 0 ? one_decimal(s.tg_tps) : "n/a", "tokens/s", 1},
        UiStat{"CONTEXT", s.context ? std::to_string(s.context) : "—",
               s.model_loaded ? "configured" : "no model", 0},
        UiStat{"THREADS", s.threads ? std::to_string(s.threads) : "auto", s.backend_name, 0},
    };
    s.composer = s.model_loaded ? "Ask " + s.model_name + "..." : "Load a model to start";
    if (s.activities.size() > 6) s.activities.resize(6);
    return s;
}

bool tick_notice(UiState& state, uint64_t now_ns) {
    if (state.notice != state.notice_seen) {
        state.notice_seen = state.notice;
        state.notice_since_ns = now_ns;
        return true;
    }
    if (!state.notice.empty() && state.notice_ttl_ns > 0 &&
        now_ns - state.notice_since_ns >= state.notice_ttl_ns) {
        state.notice.clear();
        state.notice_seen.clear();
        state.notice_since_ns = now_ns;
        return true;
    }
    return false;
}

Lang parse_language(const std::string& code) {
    if (code == "de") return Lang::De;
    if (code == "tr") return Lang::Tr;
    return Lang::En;
}

const char* language_name(Lang lang) {
    if (lang == Lang::De) return "Deutsch";
    if (lang == Lang::Tr) return "Türkçe";
    return "English";
}

const char* translate_ui(Lang lang, const char* english, const char* german) {
    if (lang == Lang::De) return german;
    if (lang != Lang::Tr) return english;
    constexpr struct { const char* english; const char* turkish; } strings[] = {
        {"Dashboard", "Ana sayfa"}, {"Setup", "Kurulum"}, {"Chat", "Sohbet"},
        {"Local chat", "Yerel sohbet"}, {"Cloud Chat", "Bulut sohbeti"},
        {"Images", "Görseller"}, {"Image", "Görsel"}, {"Image Studio", "Görsel stüdyosu"},
        {"Video Studio", "Video stüdyosu"}, {"Audio", "Ses"}, {"Audio Studio", "Ses stüdyosu"},
        {"Tools", "Araçlar"}, {"Tools & Docs", "Araçlar ve Belgeler"},
        {"Connectors", "Bağlayıcılar"}, {"MCP Connectors", "MCP Bağlayıcılar"},
        {"Models", "Modeller"}, {"Installed", "Yüklü modeller"},
        {"Installed Models", "Yüklü modeller"}, {"Download Manager", "İndirme yöneticisi"},
        {"Downloads", "İndirmeler"}, {"Extensions", "Uzantılar"}, {"Settings", "Ayarlar"},
        {"Diagnostics", "Tanılama"}, {"Logs", "Günlükler"}, {"Logs & Diagnostics", "Günlükler ve tanılama"},
        {"Sandbox", "Deneme alanı"}, {"Hardware", "Donanım"}, {"Hardware Center", "Donanım"},
        {"Benchmark Center", "Performans testleri"}, {"Benchmarks", "Performans"},
        {"Exit", "Çıkış"}, {"LIBRARY", "KÜTÜPHANE"}, {"SYSTEM", "SİSTEM"},
        {"Language", "Dil"}, {"A  Change language", "A  Dili değiştir"},
        {"GENERAL", "GENEL"}, {"PERFORMANCE", "PERFORMANS"}, {"LOCAL API", "YEREL API"},
        {"STORAGE", "DEPOLAMA"}, {"Theme", "Tema"}, {"Free space", "Boş alan"},
        {"Set up TegraNova", "TegraNova kurulumu"}, {"Step ", "Adım "},
        {"Copy a local model to SD", "Yerel modeli SD karta kopyala"},
        {"Write your first offline message", "İlk çevrimdışı mesajını yaz"},
        {"Connect an optional provider", "Bir sağlayıcı bağla"},
        {"Bring your images into the studio", "Görsellerini aç"},
        {"L / R   Change step     X   Library     B   Back", "L / R  Adım değiştir    X  Kütüphane    B  Geri"},
        {"A  Open models", "A  Modelleri aç"}, {"A  Open local chat", "A  Yerel sohbeti aç"},
        {"A  Open Cloud Chat", "A  Bulut sohbetini aç"},
        {"A  Open image studio", "A  Görsel stüdyosunu aç"},
        {"A  Installed models", "A  Yüklü modeller"}, {"X  Setup guide", "X  Kurulum rehberi"},
        {"Y  Browse Hugging Face", "Y  Hugging Face modelleri"},
        {"No model loaded", "Model yüklü değil"}, {"Start a conversation", "Sohbet başlat"},
        {"Open the library to download a small GGUF that fits this console.",
         "Konsoluna uygun küçük bir GGUF indirmek için kütüphaneyi aç."},
        {"Device", "Cihaz"}, {"Model memory available", "Model için kullanılabilir bellek"}, {"SD storage", "SD depolama"},
        {"local inference runtime", "yerel model çalıştırma"}, {"CPU runtime ready", "CPU hazır"},
        {"X  Write a message", "X  Mesaj yaz"}, {"Y  New chat", "Y  Yeni sohbet"},
        {"Image gallery", "Görsel galerisi"}, {"Image preview", "Görsel önizleme"},
        {"X  Generate with Nano Banana", "X  Nano Banana ile oluştur"},
        {"X  Search", "X  Ara"}, {"Y  Recommended", "Y  Önerilenler"},
        {"ZL  Refresh", "ZL  Yenile"}, {"L/R  Select    A  Resume", "L/R  Seç    A  Devam et"},
        {"A  Files", "A  Dosyalar"}, {"A  Download", "A  İndir"},
        {"L / R  Select", "L / R  Seç"}, {"B  Back", "B  Geri"},
        {"Starter models", "Başlangıç modelleri"}, {"Search results", "Arama sonuçları"},
        {"No results", "Sonuç yok"}, {"Local image assets", "Yerel görsel dosyaları"},
        {"Press X to search the online library.", "Çevrimiçi kütüphanede aramak için X'e bas."},
        {"No single file with a supported format and digest.", "Uygun biçimde ve doğrulanabilir tek dosya bulunamadı."},
        {"A  Export hardware report", "A  Donanım raporunu kaydet"},
        {"Y  Run GPU probe", "Y  GPU testini çalıştır"}, {"A  Diagnostics", "A  Tanılama"},
        {"X  Edit code", "X  Kodu düzenle"}, {"A  Run Lua", "A  Lua çalıştır"},
        {"Y  Draft with local model", "Y  Yerel modelle kod yaz"},
        {"Output", "Çıktı"}, {"Lua workspace", "Lua çalışma alanı"},
        {"Source stays on SD. The interpreter is offline.", "Kod SD kartta kalır. Yorumlayıcı çevrimdışı çalışır."},
    };
    for (const auto& entry : strings)
        if (std::strcmp(entry.english, english) == 0) return entry.turkish;
    return english;
}

}  // namespace tn
