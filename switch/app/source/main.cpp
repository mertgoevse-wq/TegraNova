// TegraNova AI Studio - native Nintendo Switch application (M0/M1/M2 shell).
//
// The UI is rendered by the portable software rasterizer into the libnx
// framebuffer (linear shadow buffer), which keeps the console path independent
// of any GPU driver. Inference runs on the CPU engine with the same code the
// host tests exercise.
// SPDX-License-Identifier: GPL-3.0-or-later
#include <switch.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "tn/agent.hpp"
#include "tn/api.hpp"
#include "tn/autotuner.hpp"
#include "tn/benchmark.hpp"
#include "tn/chat.hpp"
#include "tn/chat_history.hpp"
#include "tn/cinema.hpp"
#include "tn/cloud_chat.hpp"
#include "tn/compat.hpp"
#include "tn/config.hpp"
#include "tn/cpu_plan.hpp"
#include "tn/dev_agent.hpp"
#include "tn/diag.hpp"
#include "tn/engine.hpp"
#include "tn/fs.hpp"
#include "tn/http.hpp"
#include "tn/hub_search.hpp"
#include "tn/hybrid.hpp"
#include "tn/json.hpp"
#include "tn/library.hpp"
#include "tn/log.hpp"
#include "tn/mcp.hpp"
#include "tn/media.hpp"
#include "tn/memory_store.hpp"
#include "tn/pdf.hpp"
#include "tn/platform.hpp"
#include "tn/plugin_installer.hpp"
#include "tn/rag.hpp"
#include "tn/renderers.hpp"
#include "tn/safety.hpp"
#include "tn/sandbox.hpp"
#include "tn/smoke_test.hpp"
#include "tn/studio_image.hpp"
#include "tn/tools.hpp"
#include "tn/thread_pool.hpp"
#include "tn/ui.hpp"
#include "tn/workflows.hpp"
#include "tn/version.hpp"
#include "tn/vkb.hpp"
#include "audio_out.hpp"
#include "gpu_probe.hpp"

namespace {

using namespace tn;

constexpr int kWidth = 1280;
constexpr int kHeight = 720;

Framebuffer g_fb;
bool g_fb_ready = false;
bool g_frame_presented = false;
PadState g_pad;
Font g_font;
std::shared_ptr<Engine> g_engine;
UiState g_state;
Screen g_screen = Screen::Dashboard;
int g_selected_model = 0;
bool g_models_scanned = false;
std::vector<std::string> g_model_paths;
std::vector<UiChatMessage> g_chat;
ChatSession g_session;
std::vector<std::string> g_chat_files;
std::vector<std::string> g_lora_files;
size_t g_lora_selection = 0;
float g_chat_scroll = 0;
std::vector<std::string> g_templates;
size_t g_template_selection = 0;
std::vector<UiWorkflowRow> g_workflows;
size_t g_workflow_selection = 0;
bool g_generating = false;
size_t g_cloud_selection = 0;
std::string g_cloud_model = studio_cloud_provider(0).default_model;
std::vector<UiChatMessage> g_cloud_messages;
ChatSession g_cloud_session;
std::vector<std::string> g_cloud_chat_files;
float g_cloud_scroll = 0;
bool g_chat_delete_armed = false;
bool g_cloud_delete_armed = false;
LibraryCategory g_library_category = LibraryCategory::All;
std::vector<std::string> g_images;
size_t g_image_selection = 0;
std::unique_ptr<StudioRaster> g_image_preview;
MemoryStore g_memory;
McpManager g_mcp;
VirtualKeyboard g_vkb;
RenderedDocument g_viewer_doc;
bool g_viewer_open = false;
float g_viewer_scroll = 0.0f;
size_t g_connector_selection = 0;
int g_mcp_preset_idx = 0;
std::string g_cinema_camera = "bullet_time";
std::string g_cinema_look = "teal_orange";
std::string g_cinema_scene = "cyber_grid";
std::string g_cinema_last_avi;
std::vector<float> g_audio_waveform;
SwitchGpuAccelerator g_gpu_accel;
std::vector<std::string> g_audio_files;
size_t g_audio_selection = 0;
bool g_audio_playing = false;
int g_audio_preset_idx = 0;
int g_image_preset_idx = 0;
std::vector<std::string> g_video_clips;
size_t g_video_selection = 0;
std::vector<StudioRaster> g_video_frames;
size_t g_video_frame_index = 0;
bool g_video_playing = false;
uint64_t g_video_last_tick_ns = 0;
std::vector<std::string> g_doc_files;
size_t g_doc_selection = 0;
std::vector<std::string> g_artifact_files;
const HardwareProfile* g_hw = nullptr;
const Paths* g_paths = nullptr;
const Settings* g_settings = nullptr;
// Hub search results survive refresh_state(), which rebuilds g_state from scratch.
std::vector<UiHubRow> g_hf_rows;
std::vector<UiHubRow> g_civitai_rows;
bool g_safe_mode = false;
bool g_show_perf_hud = false;
bool g_applet_redraw_needed = false;
int g_battery_pct = -1;
bool g_psm_ready = false;
CrashSnapshot g_crash_snap;
HidVibrationDeviceHandle g_vibe_handles[2] = {};
bool g_vibe_ready = false;

void pulse_rumble(bool strong = false) {
    if (!g_vibe_ready) return;
    HidVibrationValue v{};
    v.amp_low = strong ? 0.35f : 0.16f;
    v.freq_low = 160.0f;
    v.amp_high = strong ? 0.25f : 0.12f;
    v.freq_high = 320.0f;
    hidSendVibrationValue(g_vibe_handles[0], &v);
    svcSleepThread(35000000ull);
    HidVibrationValue stop{};
    hidSendVibrationValue(g_vibe_handles[0], &stop);
}

void on_applet_hook(AppletHookType hook, void*) {
    if (hook == AppletHookType_OnFocusState || hook == AppletHookType_OnOperationMode) {
        g_audio_playing = false;
        g_video_playing = false;
        g_applet_redraw_needed = true;
    } else if (hook == AppletHookType_OnResume) {
        g_applet_redraw_needed = true;
    }
}
std::string g_hf_query;
std::string g_civitai_query;
bool g_hub_online = false;
std::vector<LibraryFile> g_library_files;
std::string g_library_title;
bool g_library_open = false;
bool g_show_starters = true;
std::unique_ptr<HttpTransport> g_download_transport;
std::unique_ptr<DownloadManager> g_downloads;
std::string g_sandbox_source = "for i = 1, 5 do print(i, i * i) end";
std::string g_sandbox_output;
// Local API. Poll-driven: it is served from the UI loop, so the console spawns no thread.
std::unique_ptr<ApiServer> g_api;

void blit(Canvas& canvas, u32 stride) {
    auto* dst = static_cast<uint8_t*>(framebufferBegin(&g_fb, &stride));
    if (!dst) return;
    const int w = canvas.width() < kWidth ? canvas.width() : kWidth;
    for (int y = 0; y < canvas.height() && y < kHeight; ++y) {
        std::memcpy(dst + static_cast<size_t>(y) * stride, canvas.pixels().data() + static_cast<size_t>(y) * w * 4,
                    static_cast<size_t>(w) * 4);
    }
    framebufferEnd(&g_fb);
    if (!g_frame_presented) {
        g_frame_presented = true;
        TN_INFO("display", "First frame presented");
    }
}

void draw_frame(Canvas& canvas) {
    g_state.screen = g_screen;
    render_ui_canvas(g_state, g_font, canvas);
    if (g_screen == Screen::Chat) g_chat_scroll = g_state.chat_scroll;
    if (g_screen == Screen::Cloud) g_cloud_scroll = g_state.cloud_scroll;
    u32 stride = 0;
    blit(canvas, stride);
}

bool init_framebuffer() {
    const ::Result created = framebufferCreate(&g_fb, nwindowGetDefault(), kWidth, kHeight,
                                                 PIXEL_FORMAT_RGBA_8888, 2);
    if (R_FAILED(created)) {
        TN_ERROR("display", "framebufferCreate failed: 0x%08x", created);
        return false;
    }
    const ::Result linear = framebufferMakeLinear(&g_fb);
    if (R_FAILED(linear)) {
        TN_ERROR("display", "framebufferMakeLinear failed: 0x%08x", linear);
        framebufferClose(&g_fb);
        return false;
    }
    g_fb_ready = true;
    return true;
}

Canvas* g_modal_canvas = nullptr;

std::string ask_text(const std::string& guide, const std::string& draft = "", bool multiline = false,
                     const std::vector<std::string>& suggestions = {}, bool sensitive = false) {
    if (!g_settings || g_settings->use_builtin_keyboard) {
        if (g_modal_canvas) {
            std::vector<std::string> sugg = suggestions;
            if (sugg.empty() && g_screen == Screen::Chat) {
                sugg = {"/help", "/ask ", "/rag ", "/workflow list", "/compact", "/cinema ", "/pdf ", "/mcp list"};
            }
            const bool de = !g_settings || g_settings->language == "de";
            g_vkb.open(guide, draft, sugg, multiline ? 2000 : 512, de, sensitive);
            g_state.vkb = &g_vkb;
            draw_frame(*g_modal_canvas);

            bool touch_held = true;
            uint64_t last_rep_ns = Clock::monotonic_ns();
            while (g_vkb.is_open() && appletMainLoop()) {
                padUpdate(&g_pad);
                const u64 down = padGetButtonsDown(&g_pad);
                const u64 held = padGetButtons(&g_pad);
                const uint64_t now_ns = Clock::monotonic_ns();

                InputState in;
                const HidAnalogStickState stick = padGetStickPos(&g_pad, 0);
                const bool allow_rep = (now_ns - last_rep_ns) >= 165ull * 1000 * 1000;
                in.a = (down & HidNpadButton_A) != 0;
                in.b = (down & HidNpadButton_B) != 0;
                in.x = (down & HidNpadButton_X) != 0;
                in.y = (down & HidNpadButton_Y) != 0;
                in.l = (down & HidNpadButton_L) != 0;
                in.r = (down & HidNpadButton_R) != 0;
                in.zl = (down & HidNpadButton_ZL) != 0;
                in.zr = (down & HidNpadButton_ZR) != 0;
                in.plus = (down & HidNpadButton_Plus) != 0;
                in.up = (down & HidNpadButton_Up) != 0 ||
                        (allow_rep && ((held & HidNpadButton_Up) || stick.y > 22000));
                in.down = (down & HidNpadButton_Down) != 0 ||
                          (allow_rep && ((held & HidNpadButton_Down) || stick.y < -22000));
                in.left = (down & HidNpadButton_Left) != 0 ||
                          (allow_rep && ((held & HidNpadButton_Left) || stick.x < -22000));
                in.right = (down & HidNpadButton_Right) != 0 ||
                           (allow_rep && ((held & HidNpadButton_Right) || stick.x > 22000));
                if (in.up || in.down || in.left || in.right) last_rep_ns = now_ns;

                HidTouchScreenState touch = {0};
                const bool touching = hidGetTouchScreenStates(&touch, 1) > 0 && touch.count > 0;
                if (touching && !touch_held) {
                    in.touch_down = true;
                    in.touch_x = static_cast<float>(touch.touches[0].x);
                    in.touch_y = static_cast<float>(touch.touches[0].y);
                }
                touch_held = touching;

                if (g_vkb.handle_input(in, kWidth, kHeight)) {
                    draw_frame(*g_modal_canvas);
                }
                svcSleepThread(16666667ull);
            }
            g_state.vkb = nullptr;
            std::string submitted;
            if (g_vkb.consume_submitted(&submitted)) {
                draw_frame(*g_modal_canvas);
                return submitted;
            }
            (void)g_vkb.consume_cancelled();
            draw_frame(*g_modal_canvas);
            return {};
        }
    }

    SwkbdConfig kbd;
    const ::Result opened = swkbdCreate(&kbd, 0);
    if (R_FAILED(opened)) {
        TN_WARN("keyboard", "swkbdCreate failed: 0x%08x", opened);
        g_state.notice = "The system keyboard could not open.";
        g_state.notice_tone = "warn";
        return {};
    }
    if (sensitive) swkbdConfigMakePresetPassword(&kbd);
    else swkbdConfigMakePresetDefault(&kbd);
    swkbdConfigSetGuideText(&kbd, guide.c_str());
    if (!draft.empty()) swkbdConfigSetInitialText(&kbd, draft.c_str());
    swkbdConfigSetReturnButtonFlag(&kbd, multiline);
    swkbdConfigSetStringLenMax(&kbd, multiline ? 2000 : 512);
    char out[kSandboxSourceBytes + 1] = {0};
    const ::Result rc = swkbdShow(&kbd, out, sizeof(out));
    swkbdClose(&kbd);
    if (R_FAILED(rc)) TN_DEBUG("keyboard", "Keyboard dismissed: 0x%08x", rc);
    return R_SUCCEEDED(rc) ? std::string(out) : std::string();
}

void load_settings(Settings* settings, const Paths& paths) {
    const auto loaded = settings->load(fs::join(paths.config, "settings.json"));
    if (!loaded.ok()) TN_WARN("settings", "Load failed (%s)", code_name(loaded.code));
}

void save_settings(const Settings& settings, const Paths& paths) {
    const auto saved = settings.save(fs::join(paths.config, "settings.json"));
    if (!saved.ok()) TN_ERROR("settings", "Save failed (%s)", code_name(saved.code));
}

void refresh_state(const HardwareProfile& hw, const Paths& paths, const Settings& settings) {
    UiStateInput in;
    in.hw = &hw;
    in.paths = &paths;
    in.settings = &settings;
    in.engine = g_engine.get();
    in.api_running = g_api != nullptr;
    if (g_models_scanned) in.installed_models = &g_state.models;
    in.screen = g_screen;
    in.lang = parse_language(settings.language);
    in.docked = hw.mode == OperatingMode::Docked;
    const std::string selected = g_model_paths.empty()
                                     ? std::string()
                                     : fs::join(fs::join(paths.models, "llm"), fs::basename(
                                           g_model_paths[static_cast<size_t>(g_selected_model % g_model_paths.size())]));
    const std::string notice_before = g_state.notice;
    const std::string tone_before = g_state.notice_tone;
    const std::string notice_seen_before = g_state.notice_seen;
    const uint64_t notice_since_before = g_state.notice_since_ns;
    const int setup_page = g_state.setup_page;
    const size_t library_selection = g_state.library_selection;
    g_state = build_ui_state(in);
    g_state.can_exit = true;
    g_state.hf_results = g_show_starters
                             ? library_catalog_starters(hw, settings.context, LibrarySource::HuggingFace,
                                                        g_library_category)
                             : g_hf_rows;
    g_state.civitai_results = g_civitai_rows.empty()
                                  ? library_catalog_starters(hw, settings.context, LibrarySource::Civitai,
                                                             g_library_category)
                                  : g_civitai_rows;
    g_state.hub_query = g_screen == Screen::Civitai ? g_civitai_query : g_show_starters ? "" : g_hf_query;
    g_state.library_category = library_category_name(g_library_category);
    g_state.online = g_hub_online;
    g_state.setup_page = setup_page;
    g_state.hub_files_open = g_library_open;
    g_state.hub_title = g_library_title;
    g_state.library_selection = library_selection;
    for (const auto& file : g_library_files) {
        const char* kind_badge = "File";
        const char* note = "Ready after download";
        if (file.kind == LibraryKind::Text) {
            kind_badge = "GGUF LLM";
            note = "Runs with CPU / Hybrid+Stream";
        } else if (file.kind == LibraryKind::TextAdapter) {
            kind_badge = "GGUF LoRA";
            note = "Installs to loras/llm/";
        } else if (file.kind == LibraryKind::Extension) {
            kind_badge = "Extension";
            note = "Installs to extensions/";
        } else if (file.kind == LibraryKind::ImageAdapter) {
            kind_badge = "Image LoRA";
            note = "Installs to loras/image/";
        } else {
            kind_badge = "Diffusion";
            note = "Installs to models/diffusion/";
        }
        const std::string size = file.bytes >= 1024ull * 1024
                                     ? (std::to_string(file.bytes / (1024 * 1024)) + " MiB")
                                     : (std::to_string(std::max<uint64_t>(1, file.bytes / 1024)) + " KiB");
        g_state.hub_files.push_back({file.name, note, kind_badge, 1, size, "", {}, {}});
    }
    if (g_downloads) {
        g_state.downloads.clear();
        const auto& tasks = g_downloads->tasks();
        for (auto it = tasks.rbegin(); it != tasks.rend(); ++it) {
            const auto& task = *it;
            const auto bytes = task.state == DownloadState::Completed ? task.bytes_done :
                               fs::file_size(DownloadManager::part_path(task.dest_path));
            g_state.downloads.push_back({task.display_name, task.error, bytes,
                                         task.expected_bytes, 0, download_state_name(task.state)});
        }
    }
    g_state.sandbox_source = g_sandbox_source;
    g_state.sandbox_output = g_sandbox_output;
    g_state.cloud_provider = studio_cloud_provider(g_cloud_selection).id;
    g_state.cloud_model = g_cloud_model;
    g_state.cloud_chat = g_cloud_messages;
    g_state.cloud_scroll = g_cloud_scroll;
    g_state.chat_delete_armed = (g_screen == Screen::Cloud) ? g_cloud_delete_armed : g_chat_delete_armed;
    g_state.image_preview = g_image_preview.get();
    g_state.image_count = g_images.size();
    g_state.image_index = g_image_selection;
    if (!g_images.empty()) g_state.image_filename = g_images[g_image_selection];
    g_state.audio_files = g_audio_files;
    g_state.audio_selection = g_audio_selection;
    g_state.audio_playing = g_audio_playing;
    g_state.audio_waveform_peaks = g_audio_waveform;
    g_state.video_clips = g_video_clips;
    g_state.video_selection = g_video_selection;
    g_state.video_frame_count = g_video_frames.size();
    g_state.video_frame_index = g_video_frames.empty() ? 0 : (g_video_frame_index % g_video_frames.size());
    g_state.video_preview = g_video_frames.empty() ? nullptr : &g_video_frames[g_state.video_frame_index];
    g_state.video_playing = g_video_playing;
    g_state.cinema_camera = g_cinema_camera;
    g_state.cinema_look = g_cinema_look;
    g_state.cinema_scene = g_cinema_scene;
    g_state.cinema_last_avi = g_cinema_last_avi;
    g_state.doc_files = g_doc_files;
    g_state.doc_selection = g_doc_selection;
    g_state.artifact_files = g_artifact_files;
    g_state.viewer_open = g_viewer_open;
    g_state.viewer_scroll = g_viewer_scroll;
    g_state.viewer_doc = g_viewer_open ? &g_viewer_doc : nullptr;
    g_state.connector_selection = g_connector_selection;
    g_state.use_builtin_keyboard = settings.use_builtin_keyboard;
    g_state.vkb = &g_vkb;
    g_state.memory_items.clear();
    for (const auto& entry : g_memory.entries()) {
        g_state.memory_items.push_back(entry.key + ": " + entry.value);
    }
    g_state.persona = settings.persona;
    g_state.compute_mode = compute_mode_label(parse_compute_mode(settings.compute_mode));
    g_state.kv_quant = settings.kv_quant;
    g_state.tools_enabled = settings.tools_enabled;
    g_state.memory_enabled = settings.memory_enabled;
    g_state.show_thinking = settings.show_thinking;
    g_state.show_perf_hud = g_show_perf_hud;
    g_state.battery_pct = g_battery_pct;
    g_models_scanned = true;
    if (!notice_before.empty()) {
        g_state.notice = notice_before;
        g_state.notice_tone = tone_before;
        // Keep the TTL running across the rebuild; otherwise every input would
        // restart the seven-second countdown.
        g_state.notice_seen = notice_seen_before;
        g_state.notice_since_ns = notice_since_before;
    }
    if (!selected.empty() && !g_engine) g_state.model_name = fs::basename(selected);
    g_crash_snap.screen = screen_slug(g_screen);
    g_crash_snap.model = g_engine ? fs::basename(g_engine->info().path) : std::string();
    g_crash_snap.safe_mode = g_safe_mode;
    g_crash_snap.battery_pct = g_battery_pct;
    if (hw.memory.heap_measured) g_crash_snap.free_heap_bytes = hw.memory.app_heap_bytes;
    update_crash_snapshot_view(g_crash_snap);
    // build_ui_state() cannot know about the device session or the list cursor,
    // so re-apply them here; otherwise every refresh wipes the conversation.
    // The transient notice is also lost by the rebuild, and that is what shows
    // selection and benchmark results, so carry it across explicitly.
    g_state.chat = g_chat;
    g_state.chat_title = g_session.title();
    g_state.chat_archived = g_chat_files.size();
    g_state.chat_scroll = g_chat_scroll;
    g_state.lora_files = g_lora_files;
    g_state.lora_selection = g_lora_selection;
    g_state.prompt_templates = g_templates;
    g_state.template_selection = g_template_selection;
    g_state.workflows = g_workflows;
    g_state.workflow_selection = g_workflow_selection;
    if (g_engine) g_state.active_lora = g_engine->info().lora_name;
    g_state.selection = g_selected_model;
    if (g_generating) {
        g_state.notice = "generating... B cancels";
        g_state.notice_tone = "info";
    }
}

// The token is written before the listener opens, so a client never holds a token
// that the next start would replace. A corrupt credentials.json is an error: treating
// it as empty would overwrite the Hub tokens on save.
Status api_start(const Paths& paths, const Settings& settings) {
    const std::string path = fs::join(paths.config, "credentials.json");
    Credentials creds;
    const Status loaded = creds.load(path);
    if (!loaded.ok()) return loaded;
    if (creds.api_token.empty()) {
        creds.api_token = ApiServer::generate_token();
        fs::ensure_dirs(paths.config);
        const Status saved = creds.save(path);
        if (!saved.ok()) return saved;
    }
    ApiConfig config;
    config.port = settings.api_port;
    config.lan = settings.api_lan;
    config.require_token = settings.api_token_required;
    config.token = creds.api_token;
    config.data_root = paths.models;
    // The console runs the accept loop on a libnx thread so the UI stays
    // responsive while a phone or laptop talks to the API. The engine is
    // shared, so a model reload cannot free the weights under a request.
    config.poll_driven = false;
    ApiDependencies deps;
    deps.engine = g_engine.get();
    deps.engine_ref = g_engine;
    deps.paths = g_paths ? g_paths : &paths;
    deps.memory = &g_memory;
    auto server = std::make_unique<ApiServer>(config, deps);
    const Status started = server->start();
    if (!started.ok()) return started;
    g_api = std::move(server);
    return Status::success();
}

void api_stop() {
    if (g_api) g_api->stop();
    g_api.reset();
}

void api_toggle(const Paths& paths, Settings& settings) {
    if (g_api) {
        api_stop();
        settings.api_enabled = false;
        g_state.notice = "API server stopped.";
        g_state.notice_tone = "info";
    } else {
        const Status started = api_start(paths, settings);
        settings.api_enabled = started.ok();
        g_state.notice = started.ok() ? "API on port " + std::to_string(settings.api_port) +
                                            ". Token: credentials.json."
                                      : "API not started: " + started.message;
        g_state.notice_tone = started.ok() ? "success" : "danger";
    }
    save_settings(settings, paths);
}

void api_toggle_lan(const Paths& paths, Settings& settings) {
    if (g_api) {
        g_state.notice = "Stop the API before changing LAN access.";
        g_state.notice_tone = "warn";
        return;
    }
    settings.api_lan = !settings.api_lan;
    if (settings.api_lan) settings.api_token_required = true;
    save_settings(settings, paths);
    g_state.notice = settings.api_lan ? "LAN access on: all interfaces, token required." : "LAN access off: loopback only.";
    g_state.notice_tone = settings.api_lan ? "warn" : "info";
}

// Called every frame. The engine pointer is passed on each call because load and
// unload paths replace g_engine in several places.
void api_service() {
    if (!g_api) return;
    g_api->set_engine_shared(g_engine);
    g_api->poll(0);
}

void scan_models(const Paths& paths) {
    g_models_scanned = false;
    g_model_paths.clear();
    auto files = fs::list_dir(fs::join(paths.models, "llm"));
    if (!files.ok()) return;
    for (const auto& name : *files) {
        if (fs::extension(name) == "gguf") g_model_paths.push_back(fs::join(fs::join(paths.models, "llm"), name));
    }
    if (g_selected_model >= static_cast<int>(g_model_paths.size())) g_selected_model = 0;
    // Prefer the model that was last loaded, not index 0.
    if (g_settings && !g_settings->last_model.empty()) {
        const std::string last = fs::basename(g_settings->last_model);
        for (size_t i = 0; i < g_model_paths.size(); ++i) {
            if (fs::basename(g_model_paths[i]) == last) {
                g_selected_model = static_cast<int>(i);
                break;
            }
        }
    }
}

// Persist a measured run in the same schema the host `bench` command writes so
// the Benchmark Center has something to show after a console run.
void record_benchmark(const Paths& paths, const Engine& engine, const GenerationStats& stats, double load_s) {
    Json run = Json::object();
    run["model"] = engine.info().name;
    run["path"] = engine.info().path;
    run["arch"] = engine.info().arch;
    run["quantization"] = engine.info().quantization;
    run["quant"] = engine.info().quantization;
    run["threads"] = static_cast<int64_t>(engine.thread_count());
    run["ctx"] = static_cast<int64_t>(engine.n_ctx());
    run["load_time_s"] = load_s;
    run["prompt_tokens"] = static_cast<int64_t>(stats.prompt_tokens);
    run["generated_tokens"] = static_cast<int64_t>(stats.generated_tokens);
    run["pp_tps"] = stats.prompt_tokens_per_s();
    run["tg_tps"] = stats.gen_tokens_per_s();
    run["peak_memory_bytes"] = static_cast<uint64_t>(stats.peak_memory_bytes);
    run["backend"] = "CPU";
    run["host"] = "Nintendo Switch (reported by the app)";
    run["note"] = "device benchmark";
    run["timestamp"] = Clock::iso8601_now();
    run["version"] = kVersionString;
    record_benchmark_run(paths, run);
}

void show_chat(ChatSession session) {
    g_session = std::move(session);
    g_chat_scroll = 0;
    g_chat.clear();
    for (const auto& entry : g_session.history()) {
        if (entry.role == "user" || entry.role == "assistant")
            g_chat.push_back({entry.role, entry.content, ""});
    }
}

void save_chat(const Paths& paths) {
    const ChatArchive archive(paths.chats);
    const auto status = archive.save(g_session);
    if (!status.ok()) {
        TN_ERROR("chat", "Archive save failed (%s)", code_name(status.code));
        g_state.notice = status.message;
        g_state.notice_tone = "danger";
    }
    auto files = archive.list();
    if (files.ok()) g_chat_files = std::move(*files);
}

void send_message(const Paths& paths, const std::string& text) {
    if (text.empty()) return;
    if (g_engine) g_session.set_model_path(g_engine->info().path);
    g_session.add("user", text);
    g_chat.push_back({"user", text, ""});
    g_chat_scroll = 0;
    save_chat(paths);
    if (!g_engine && g_state.notice_tone != "danger") {
        g_state.notice = "Message saved. Load a model to generate a reply.";
        g_state.notice_tone = "info";
    }
}

void browse_chats(const Paths& paths, bool older) {
    if (g_chat_files.empty()) return;
    const auto current = std::find(g_chat_files.begin(), g_chat_files.end(), g_session.id() + ".json");
    const auto count = g_chat_files.size();
    const auto index = current == g_chat_files.end() ? 0u :
        (static_cast<size_t>(current - g_chat_files.begin()) + (older ? 1 : count - 1)) % count;
    auto opened = ChatArchive(paths.chats).open(g_chat_files[index]);
    if (opened.ok()) {
        show_chat(std::move(*opened));
        save_chat(paths);
    } else {
        g_state.notice = opened.status.message;
        g_state.notice_tone = "danger";
    }
}

void scan_loras(const Paths& paths) {
    g_lora_files.clear();
    auto files = fs::list_dir(fs::join(paths.loras, "llm"));
    if (!files.ok()) return;
    for (const auto& file : *files)
        if (fs::extension(file) == "gguf") g_lora_files.push_back(file);
    std::sort(g_lora_files.begin(), g_lora_files.end());
    if (g_lora_selection >= g_lora_files.size()) g_lora_selection = 0;
}

void scan_templates(const Paths& paths) {
    g_templates.clear();
    const auto template_dir = fs::join(paths.root, "extensions");
    const auto templates = fs::list_dir(template_dir);
    if (templates.ok()) {
        for (const auto& file : *templates) {
            const auto path = fs::join(template_dir, file);
            const auto size = fs::file_size(path);
            if ((fs::extension(file) == "txt" || fs::extension(file) == "lua" || fs::extension(file) == "json") &&
                size > 0 && size <= 16384) {
                g_templates.push_back(file);
            }
        }
        std::sort(g_templates.begin(), g_templates.end());
    }
    if (g_template_selection >= g_templates.size()) g_template_selection = 0;
}

void show_cloud_chat(ChatSession session) {
    g_cloud_session = std::move(session);
    g_cloud_scroll = 0;
    g_cloud_messages.clear();
    for (const auto& entry : g_cloud_session.history()) {
        if (entry.role == "user" || entry.role == "assistant") {
            g_cloud_messages.push_back({entry.role, entry.content, ""});
        }
    }
}

void save_cloud_chat(const Paths& paths) {
    if (g_cloud_session.id().empty()) {
        g_cloud_session =
            ChatSession::create(studio_cloud_provider(g_cloud_selection).id + std::string(":") + g_cloud_model);
    }
    const ChatArchive arc(fs::join(paths.chats, "cloud"));
    const auto status = arc.save(g_cloud_session);
    if (!status.ok()) TN_ERROR("chat", "Cloud archive save failed (%s)", code_name(status.code));
    auto files = arc.list();
    if (files.ok()) g_cloud_chat_files = std::move(*files);
}

void run_autotune_action(Canvas& canvas, const HardwareProfile& hw, const Paths& paths, Settings& settings) {
    g_state.notice = "Auto-Tuner: benchmarking CPU, RAM & compute mode ...";
    g_state.notice_tone = "info";
    draw_frame(canvas);
    auto rep = AutoTuner::run(paths, hw, settings);
    if (!rep.ok()) {
        g_state.notice = rep.status.message;
        g_state.notice_tone = "danger";
        return;
    }
    AutoTuner::apply(settings, *rep);
    save_settings(settings, paths);
    g_state.notice = "Auto-Tuner OK: " + rep->summary;
    g_state.notice_tone = "success";
}

void select_lora(const HardwareProfile& hw, const Paths& paths, const Settings& settings) {
    if (!g_engine || g_lora_files.empty()) {
        g_state.notice = g_engine ? "Copy a GGUF adapter to loras/llm" : "Load a base model in Models first";
        g_state.notice_tone = "warn";
        return;
    }
    const auto base = g_engine->info().path;
    Engine::Options opts;
    opts.n_ctx = g_engine->n_ctx();
    opts.n_threads = settings.threads;
    opts.n_helper_threads = plan_helper_workers(ThreadPool::detect_topology(), settings.cpu_scheduling);
    opts.kv_quant = parse_kv_quant(settings.kv_quant);
    if (parse_compute_mode(settings.compute_mode) == ComputeMode::HybridStreaming) {
        opts.allow_layer_streaming = true;
    }
    const auto adapter = fs::join(fs::join(paths.loras, "llm"), g_lora_files[g_lora_selection]);
    if (g_engine->info().lora_path != adapter) {
        opts.lora_path = adapter;
        const auto size = fs::file_size(adapter);
        if (!size || size > usable_model_memory(hw) / 4) {
            g_state.notice = "Adapter file is missing or exceeds the load budget";
            g_state.notice_tone = "danger";
            return;
        }
    }
    // Application-mode memory is shared. Release the old engine before loading the replacement.
    g_engine.reset();
    auto loaded = Engine::load(base, opts, &hw);
    if (!loaded.ok()) {
        g_state.notice = loaded.status.message;
        g_state.notice_tone = "danger";
        opts.lora_path.clear();
        auto fallback = Engine::load(base, opts, &hw);
        if (fallback.ok()) g_engine = std::shared_ptr<Engine>(std::move(*fallback));
        return;
    }
    g_engine = std::shared_ptr<Engine>(std::move(*loaded));
    g_state.notice = opts.lora_path.empty() ? "Base model restored" : "Loaded " + g_engine->info().lora_name;
    g_state.notice_tone = "success";
}

// Fixed self-test that every freshly loaded model must pass before chat can use it.
// The engine is already resident, so no second copy of the model is loaded.
// The first run on a file stores its output as the reference; later runs compare against it.
bool run_self_test(const Paths& paths, const std::string& path, Engine& engine, const std::string& lang,
                   std::string& message, bool& tone_ok) {
    SmokeOptions opts;
    opts.timeout_s = 120.0;  // A53/A57 are slow; a 16-token greedy run must still finish
    opts.record_observed = true;
    SmokeReport report;
    const Status st = run_smoke_test_loaded(engine, path, paths.root, opts, report);
    const bool de = lang == "de";
    tone_ok = false;
    if (!st.ok() || !report.all_passed()) {
        const std::string why = report.outcomes.empty() ? st.message : report.outcomes.front().error_message;
        message = de ? "Selbsttest fehlgeschlagen, Modell nicht aktiviert: " + why
                     : "Self-test failed, model not activated: " + why;
        return false;
    }
    tone_ok = true;
    const bool recorded = !report.outcomes.empty() && report.outcomes.front().reference_recorded;
    if (recorded) {
        message = de ? "Selbsttest bestanden. Referenz beim ersten Lauf gespeichert (nur Selbstkonsistenz)."
                     : "Self-test passed. Reference stored on first run (self-consistency only).";
    } else {
        message = de ? "Selbsttest bestanden." : "Self-test passed.";
    }
    return true;
}

tn::Result<std::unique_ptr<Engine>> load_selected(const HardwareProfile& hw, const Paths& paths, const Settings& settings) {
    if (g_model_paths.empty())
        return tn::Result<std::unique_ptr<Engine>>::failure(Code::NotFound, "no models installed");
    const std::string& path = g_model_paths[static_cast<size_t>(g_selected_model % g_model_paths.size())];
    (void)paths;
    Engine::Options opts;
    opts.n_ctx = settings.context;
    opts.n_threads = settings.threads;  // 0 uses every core allowed by Horizon
    opts.n_helper_threads = plan_helper_workers(ThreadPool::detect_topology(), settings.cpu_scheduling);
    opts.kv_quant = parse_kv_quant(settings.kv_quant);
    opts.hybrid_gpu_split = 1.0f;

    const ComputeMode mode = parse_compute_mode(settings.compute_mode);
    if (mode != ComputeMode::CpuOnly) {
        auto facts = ModelFacts::inspect(path);
        ModelInfo info;
        if (facts.ok()) {
            info.n_layer = facts->n_layer;
            info.n_head_kv = facts->n_head_kv;
            info.head_dim = facts->head_dim;
            info.weight_bytes = fs::file_size(path);
            info.kv_bytes = kv_cache_bytes(facts->n_layer, facts->n_head_kv, facts->head_dim, settings.context,
                                           opts.kv_quant);
        }
        const HybridPlan plan = plan_hybrid_execution(info, hw, mode);
        if (mode == ComputeMode::HybridStreaming) {
            opts.allow_layer_streaming = true;
            if (plan.layer_streaming_enabled) {
                opts.max_resident_layers = std::max<uint32_t>(1, plan.gpu_layers + plan.ram_layers);
                if (opts.kv_quant == KvQuant::Fp32) opts.kv_quant = plan.recommended_kv_quant;
            }
        }
        opts.hybrid_gpu_split = plan.gpu_split_ratio;
        if (plan.gpu_layers > 0) {
            std::string gpu_reason;
            if (g_gpu_accel.is_ready() || g_gpu_accel.initialize(&gpu_reason)) {
                opts.gpu_layers = plan.gpu_layers;
                opts.matvec_accelerator = [](uint32_t, const char*, gguf::TensorType type, const uint8_t* w,
                                             uint64_t rows, uint64_t cols, const float* x, float* y) {
                    return g_gpu_accel.matvec(type, w, rows, cols, x, y);
                };
                TN_INFO("gpu", "Hybrid/GPU deko3d offload enabled (%u/%u GPU, split=%.2f, kv=%s): %s",
                        static_cast<unsigned>(plan.gpu_layers), static_cast<unsigned>(info.n_layer),
                        static_cast<double>(opts.hybrid_gpu_split), kv_quant_name(opts.kv_quant), gpu_reason.c_str());
            } else {
                TN_WARN("gpu", "deko3d init skipped, falling back to CPU: %s", gpu_reason.c_str());
                g_state.notice = "GPU parity skipped (" + gpu_reason + "), using CPU";
                g_state.notice_tone = "warn";
            }
        }
    }

    TN_INFO("engine", "Loading model (%llu bytes, context %u, gpu_layers %u)",
            static_cast<unsigned long long>(fs::file_size(path)), static_cast<unsigned>(opts.n_ctx),
            static_cast<unsigned>(opts.gpu_layers));
    auto loaded = Engine::load(path, opts, &hw);
    if (!loaded.ok()) TN_ERROR("engine", "Model load failed (%s)", code_name(loaded.status.code));
    else TN_INFO("engine", "Model loaded");
    return loaded;
}

// Text fallback if the framebuffer is unavailable (e.g. applet restrictions).
int console_ui(const HardwareProfile& hw) {
    consoleInit(nullptr);
    std::printf("\x1b[2J");
    const DiagReport report = collect_diagnostics(hw);
    std::printf("%s %s - text mode fallback\n\n", kProductName, kVersionString);
    std::printf("%s\n", report.to_text().c_str());
    std::printf("\nFramebuffer unavailable; press + to exit.\n");
    consoleUpdate(nullptr);
    while (appletMainLoop()) {
        padUpdate(&g_pad);
        if (padGetButtonsDown(&g_pad) & HidNpadButton_Plus) break;
        consoleUpdate(nullptr);
    }
    consoleExit(nullptr);
    return 0;
}

void refresh_audio_waveform(const Paths& paths) {
    g_audio_waveform.clear();
    if (g_audio_files.empty()) return;
    const std::string wav_path =
        fs::join(fs::join(paths.outputs, "audio"), g_audio_files[g_audio_selection % g_audio_files.size()]);
    g_audio_waveform = extract_wav_waveform_peaks(wav_path, 48);
}

void scan_audio(const Paths& paths, const std::string& selected = "") {
    const std::string dir = fs::join(paths.outputs, "audio");
    const auto entries = fs::list_dir(dir);
    g_audio_files.clear();
    g_audio_selection = 0;
    if (!entries.ok()) {
        g_audio_waveform.clear();
        return;
    }
    for (const auto& e : *entries) {
        if (fs::extension(e) == "wav" && !fs::is_dir(fs::join(dir, e))) g_audio_files.push_back(e);
    }
    std::sort(g_audio_files.begin(), g_audio_files.end());
    if (!selected.empty()) {
        for (size_t i = 0; i < g_audio_files.size(); ++i) {
            if (g_audio_files[i] == selected) {
                g_audio_selection = i;
                break;
            }
        }
    }
    refresh_audio_waveform(paths);
}

void load_selected_video(const Paths& paths) {
    g_video_frames.clear();
    g_video_frame_index = 0;
    g_video_playing = false;
    if (g_video_clips.empty()) return;
    g_video_selection = g_video_selection % g_video_clips.size();
    const std::string frames_dir = fs::join(fs::join(paths.outputs, "frames"), g_video_clips[g_video_selection]);
    auto frames = load_video_clip_frames(frames_dir, 48);
    if (frames.ok()) g_video_frames = std::move(*frames);
}

void scan_videos(const Paths& paths, const std::string& selected_clip = "") {
    const std::string dir = fs::join(paths.outputs, "videos");
    const auto entries = fs::list_dir(dir);
    g_video_clips.clear();
    g_video_selection = 0;
    if (entries.ok()) {
        for (const auto& e : *entries) {
            if (fs::extension(e) == "gif") g_video_clips.push_back(fs::stem(e));
        }
        std::sort(g_video_clips.begin(), g_video_clips.end());
    }
    if (!selected_clip.empty()) {
        for (size_t i = 0; i < g_video_clips.size(); ++i) {
            if (g_video_clips[i] == selected_clip) {
                g_video_selection = i;
                break;
            }
        }
    }
    load_selected_video(paths);
}

void scan_docs_and_artifacts(const Paths& paths) {
    g_doc_files.clear();
    if (auto docs = fs::list_dir(fs::join(paths.outputs, "documents")); docs.ok()) {
        for (const auto& f : *docs) {
            const auto ext = fs::extension(f);
            if (ext == "pdf" || ext == "md" || ext == "txt") g_doc_files.push_back(f);
        }
        std::sort(g_doc_files.begin(), g_doc_files.end());
    }
    if (g_doc_selection >= g_doc_files.size()) g_doc_selection = 0;

    g_artifact_files.clear();
    if (auto arts = fs::list_dir(fs::join(paths.outputs, "artifacts")); arts.ok()) {
        for (const auto& f : *arts) {
            if (!f.empty() && f.front() != '.') g_artifact_files.push_back(f);
        }
        std::sort(g_artifact_files.begin(), g_artifact_files.end());
    }
}

void scan_workflows(const Paths& paths) {
    g_workflows.clear();
    WorkflowManager wf;
    if (wf.load(fs::join(paths.root, "workflows")).ok()) {
        for (const auto& item : wf.workflows()) {
            UiWorkflowRow row;
            row.id = item.id;
            row.name = item.name;
            row.description = item.description;
            row.step_count = item.steps.size();
            g_workflows.push_back(std::move(row));
        }
    }
    if (g_workflow_selection >= g_workflows.size()) g_workflow_selection = 0;
}

void generate_reply(Canvas& canvas, const Paths& paths) {
    if (!g_engine) return;
    const Settings& cfg = *g_settings;
    Credentials mcp_creds;
    mcp_creds.load(fs::join(paths.config, "credentials.json"));
    auto mcp_http = make_http_transport();
    ToolRegistry registry(paths, &g_memory);
    registry.set_mcp(&g_mcp, mcp_http.get(), &mcp_creds);
    const std::string mem_prompt = cfg.memory_enabled ? g_memory.format_for_prompt() : std::string();
    std::string plugin_prompt;
    if (!g_safe_mode) {
        PluginRegistry preg(fs::join(paths.config, "plugins.json"));
        preg.load();
        plugin_prompt = preg.active_instructions_prompt(1600);
    }
    std::string sys_prompt =
        persona_system_prompt(cfg.persona, cfg.tools_enabled, mem_prompt, registry.compact_prompt_catalog());
    if (!plugin_prompt.empty()) sys_prompt += "\n" + plugin_prompt;

    for (int tool_step = 0; tool_step < 3; ++tool_step) {
        GenerationParams params;
        params.max_tokens = 180;
        params.temperature = static_cast<float>(cfg.temperature);
        params.top_p = static_cast<float>(cfg.top_p);
        params.top_k = cfg.top_k;
        params.repeat_penalty = static_cast<float>(cfg.repeat_penalty);
        params.speculative_lookup = cfg.speculative_lookup;

        std::vector<ChatMessage> messages;
        messages.push_back({"system", sys_prompt});
        if (params.max_tokens > static_cast<int32_t>(g_engine->n_ctx()) / 3) {
            params.max_tokens = static_cast<int32_t>(g_engine->n_ctx()) / 3;
        }
        int budget = static_cast<int>(g_engine->n_ctx()) - params.max_tokens - 4;
        std::vector<ChatMessage> history;
        for (const auto& m : g_chat)
            if (m.role == "user" || m.role == "assistant") history.push_back(ChatMessage{m.role, m.text});
        auto count_tokens = [&](const std::vector<ChatMessage>& candidate) {
            std::vector<ChatMessage> all;
            all.reserve(candidate.size() + 1);
            all.push_back(messages.front());
            all.insert(all.end(), candidate.begin(), candidate.end());
            return static_cast<int>(g_engine->tokenizer()
                                        .encode(g_engine->chat_template().format(all), true)
                                        .size());
        };
        bool dropped = false;
        const std::vector<ChatMessage> tail = trim_chat_history(history, count_tokens, budget, &dropped);
        if (tail.empty()) {
            TN_WARN("engine", "Insufficient chat context (budget %d tokens)", budget);
            g_state.notice = "Context window too small for this conversation - increase it in Settings";
            g_state.notice_tone = "danger";
            refresh_state(*g_hw, *g_paths, *g_settings);
            draw_frame(canvas);
            return;
        }
        messages.insert(messages.end(), tail.begin(), tail.end());
        const std::string prompt = g_engine->chat_template().format(messages);
        g_chat_scroll = 0;
        g_chat.push_back(UiChatMessage{"assistant", "", ""});
        g_generating = true;
        g_state.chat = g_chat;
        g_state.notice = dropped ? "Generating (older turns dropped)... B cancels" : "generating... B cancels";
        g_state.notice_tone = dropped ? "warn" : "info";
        draw_frame(canvas);
        uint64_t last_draw = 0;
        TN_INFO("engine", "Starting chat generation (up to %d tokens)", params.max_tokens);
        auto stats = g_engine->generate_text(
            prompt, params,
            [&](int32_t, const std::string& piece) {
                g_chat.back().text += piece;
                const uint64_t now = Clock::monotonic_ns();
                if (now - last_draw >= 200ull * 1000 * 1000) {
                    last_draw = now;
                    g_state.chat = g_chat;
                    draw_frame(canvas);
                }
                return true;
            },
            true,
            [] {
                padUpdate(&g_pad);
                return !appletMainLoop() || (padGetButtonsDown(&g_pad) & HidNpadButton_B) != 0;
            });
        if (stats.ok() && !g_chat.back().text.empty()) g_session.add("assistant", g_chat.back().text);
        if (stats.ok() && stats->cancelled) {
            TN_INFO("engine", "Generation cancelled after %u tokens", stats->generated_tokens);
            if (g_chat.back().text.empty()) g_chat.back().text = "(cancelled)";
            g_chat.back().meta = "cancelled";
            char done[96];
            std::snprintf(done, sizeof(done), "Cancelled after %u tokens", stats->generated_tokens);
            g_state.notice = done;
            g_state.notice_tone = "warn";
            break;
        } else if (stats.ok()) {
            char meta[96];
            std::snprintf(meta, sizeof(meta), "%.1f tok/s - %u tokens", stats->gen_tokens_per_s(),
                          stats->generated_tokens);
            g_chat.back().meta = meta;
            TN_INFO("engine", "generated %u tokens at %.2f tok/s", stats->generated_tokens, stats->gen_tokens_per_s());
            char done[96];
            std::snprintf(done, sizeof(done), "Generated %u tokens at %.1f tok/s", stats->generated_tokens,
                          stats->gen_tokens_per_s());
            g_state.notice = done;
            g_state.notice_tone = "success";
        } else {
            TN_ERROR("engine", "Generation failed (%s)", code_name(stats.status.code));
            g_chat.back().text = "Error: " + stats.status.message;
            g_chat.back().meta = "failed";
            g_state.notice = stats.status.message;
            g_state.notice_tone = "danger";
            break;
        }

        const auto calls = cfg.tools_enabled ? extract_local_tool_calls(g_chat.back().text)
                                             : std::vector<ParsedToolCall>{};
        if (calls.empty() || tool_step == 2) break;

        std::string tool_summary;
        for (const auto& call : calls) {
            const auto exec = registry.execute(call.name, call.arguments, g_chat.size());
            tool_summary += "[Tool " + call.name + "] " + exec.output + "\n";
            if (!exec.created_file.empty()) {
                scan_docs_and_artifacts(paths);
                scan_audio(paths);
                scan_videos(paths);
            }
        }
        g_session.add("user", "Tool output:\n" + tool_summary);
        g_chat.push_back(UiChatMessage{"system", tool_summary, "tool"});
    }
    g_generating = false;
    save_chat(paths);
    refresh_state(*g_hw, *g_paths, *g_settings);
    draw_frame(canvas);
}

// X on a hub screen opens the keyboard and runs one blocking search. Only
// the rows are kept; nothing is downloaded from here.
void search_hub(Canvas& canvas, const Paths& paths, const Settings& settings, bool edit_query = true) {
    const bool civitai = g_screen == Screen::Civitai;
    auto& previous_query = civitai ? g_civitai_query : g_hf_query;
    const std::string query = edit_query ?
        ask_text(civitai ? "Search Civitai" : "Search GGUF models on Hugging Face", previous_query) : previous_query;
    if (edit_query && query.empty()) return;
    g_state.notice = "Searching...";
    g_state.notice_tone = "info";
    draw_frame(canvas);
    Credentials creds;
    creds.load(fs::join(paths.config, "credentials.json"));
    auto transport = make_http_transport();
    const bool allow_unfiltered = settings.allow_unfiltered_hub ||
                                  g_library_category == LibraryCategory::Abliterated ||
                                  g_library_category == LibraryCategory::Loras ||
                                  g_library_category == LibraryCategory::Extensions;
    if (civitai) {
        const std::string types = g_library_category == LibraryCategory::Loras ? "LORA,LoCon,DoRA" :
                                  g_library_category == LibraryCategory::Extensions ? "Workflows,VAE" : "";
        auto rows = hub_search_civitai(*transport, settings.civitai_endpoint, creds.civitai_token, query, 16, types,
                                       allow_unfiltered);
        if (rows.ok()) {
            g_civitai_rows = std::move(*rows);
            previous_query = query;
            g_hub_online = true;
            g_state.notice = std::to_string(g_civitai_rows.size()) + " results";
            g_state.notice_tone = "success";
        } else {
            g_state.notice = rows.status.message;
            g_state.notice_tone = "warn";
        }
    } else {
        const std::string lib_filter = g_library_category == LibraryCategory::Extensions ? "" : "gguf";
        const std::string task_filter = (g_library_category == LibraryCategory::Extensions ||
                                         g_library_category == LibraryCategory::Loras) ? "" : "text-generation";
        auto rows = hub_search_hf(*transport, settings.hf_endpoint, creds.hf_token, query, 16, lib_filter, task_filter);
        if (rows.ok()) {
            g_hf_rows = std::move(*rows);
            previous_query = query;
            g_show_starters = false;
            g_hub_online = true;
            g_state.notice = std::to_string(g_hf_rows.size()) + " results";
            g_state.notice_tone = "success";
        } else {
            g_state.notice = rows.status.message;
            g_state.notice_tone = "warn";
        }
    }
    g_state.library_selection = 0;
    if (g_hub_online) {
        Json cache = Json::object();
        cache["hf"] = save_library_rows(g_hf_rows);
        cache["civitai"] = save_library_rows(g_civitai_rows);
        cache["hf_query"] = g_hf_query;
        cache["civitai_query"] = g_civitai_query;
        const auto saved = cache.write_file(fs::join(paths.cache, "library.json"), 2);
        if (!saved.ok()) TN_WARN("library", "Cache save failed (%s)", code_name(saved.code));
    }
    refresh_state(*g_hw, *g_paths, *g_settings);
    draw_frame(canvas);
}

void show_error(const Status& status) {
    g_state.notice = status.message;
    g_state.notice_tone = "danger";
}

bool is_library_screen(Screen screen) {
    return screen == Screen::HuggingFace || screen == Screen::Civitai;
}

void open_library_files(Canvas& canvas, const Paths& paths) {
    const bool civitai = g_screen == Screen::Civitai;
    const auto& rows = civitai ? g_state.civitai_results : g_state.hf_results;
    if (g_state.library_selection >= rows.size()) return;
    const auto row = rows[g_state.library_selection];
    Credentials creds;
    const auto loaded = creds.load(fs::join(paths.config, "credentials.json"));
    if (!loaded.ok()) return show_error(loaded);
    g_state.notice = "Fetching file information …";
    g_state.notice_tone = "info";
    draw_frame(canvas);
    const bool allow_unfiltered =
        (g_settings && g_settings->allow_unfiltered_hub) ||
        g_library_category == LibraryCategory::Abliterated ||
        g_library_category == LibraryCategory::Loras ||
        g_library_category == LibraryCategory::Extensions;
    const auto files = library_files(*g_download_transport, civitai ? LibrarySource::Civitai : LibrarySource::HuggingFace,
                                     civitai ? creds.civitai_token : creds.hf_token, row.catalog_id, allow_unfiltered);
    if (!files.ok()) return show_error(files.status);
    g_library_files = *files;
    g_library_title = row.id;
    g_library_open = true;
    const auto preferred = std::find_if(g_library_files.begin(), g_library_files.end(), [&](const LibraryFile& file) {
        return file.name == row.preferred_file;
    });
    g_state.library_selection = preferred == g_library_files.end() ? 0 :
                                static_cast<size_t>(preferred - g_library_files.begin());
    g_state.notice.clear();
}

void load_model(Canvas& canvas, const HardwareProfile& hw, const Paths& paths, Settings& settings, bool open_chat) {
    if (g_model_paths.empty()) return show_error(Status(Code::NotFound, "No GGUF model found in models/llm."));
    const std::string want = g_model_paths[static_cast<size_t>(g_selected_model)];
    if (g_engine && g_engine->info().path == want) {
        if (open_chat) {
            g_screen = Screen::Chat;
        } else {
            g_engine.reset();
            g_state.notice = "Model unloaded";
            g_state.notice_tone = "info";
        }
        return;
    }
    const auto facts = ModelFacts::inspect(want);
    if (!facts.ok()) return show_error(facts.status);
    const auto verdict = evaluate(*facts, hw, settings.context);
    const bool supported_family = is_supported_llm_arch(facts->family);
    const bool stream_override =
        (parse_compute_mode(settings.compute_mode) == ComputeMode::HybridStreaming) &&
        supported_family && facts->unsupported_tensors.empty() &&
        verdict.state == CompatibilityState::InsufficientMemory &&
        !(hw.applet_mode_measured && hw.applet_mode && !verdict.memory.fits_applet);
    if (!verdict.can_activate && !stream_override)
        return show_error(Status(Code::Unsupported, settings.language == "de" ? verdict.reason_de : verdict.reason_en));
    g_state.notice = "Loading " + fs::basename(want) + " …";
    g_state.notice_tone = "info";
    draw_frame(canvas);
    const uint64_t headroom = hw.applet_mode ? (8ull * 1024 * 1024) : (32ull * 1024 * 1024);
    if (!check_oom_headroom(headroom)) {
        return show_error(Status(Code::Exhausted, "Low Switch heap headroom; free memory or unload first."));
    }
    g_engine.reset();
    auto engine = load_selected(hw, paths, settings);
    if (!engine.ok()) return show_error(engine.status);
    std::string message;
    bool passed = false;
    run_self_test(paths, want, **engine, settings.language, message, passed);
    if (!passed) return show_error(Status(Code::Unsupported, message));
    g_engine = std::shared_ptr<Engine>(std::move(*engine));
    settings.last_model = g_engine->info().path;
    save_settings(settings, paths);
    pulse_rumble(false);
    g_state.notice = message;
    g_state.notice_tone = "success";
    if (open_chat) g_screen = Screen::Chat;
}

void install_library_file(Canvas& canvas, const HardwareProfile& hw, const Paths& paths, Settings& settings) {
    if (g_state.library_selection >= g_library_files.size()) return;
    const auto file = g_library_files[g_state.library_selection];
    const uint64_t memory = hw.memory.app_heap_bytes ? hw.memory.app_heap_bytes : hw.memory.available_bytes;
    if (hw.storage.valid && !hw.storage.large_file_supported && file.bytes >= 4294967295ULL)
        return show_error(Status(Code::Exhausted, "File >= 4 GiB requires an exFAT formatted SD card."));
    if (hw.storage.valid && hw.storage.free_bytes < file.bytes + 64ull * 1024 * 1024)
        return show_error(Status(Code::Exhausted, "Insufficient free SD space for download."));
    bool auto_enabled_stream = false;
    if (file.kind == LibraryKind::Text && (memory <= 96ull * 1024 * 1024 || file.bytes > memory - 96ull * 1024 * 1024)) {
        if (settings.compute_mode != "hybrid_stream") {
            settings.compute_mode = "hybrid_stream";
            settings.kv_quant = "q8_0";
            save_settings(settings, paths);
            auto_enabled_stream = true;
        }
    }
    auto task = make_library_task(file, paths);
    if (!task.ok()) return show_error(task.status);
    Credentials creds;
    const auto loaded = creds.load(fs::join(paths.config, "credentials.json"));
    if (!loaded.ok()) return show_error(loaded);
    const auto& token = file.source == LibrarySource::Civitai ? creds.civitai_token : creds.hf_token;
    if (std::any_of(token.begin(), token.end(), [](unsigned char ch) { return ch <= 32 || ch >= 127; }))
        return show_error(Status(Code::InvalidArgument, "The library key contains invalid characters."));

    auto& tasks = g_downloads->tasks();
    auto queued = std::find_if(tasks.begin(), tasks.end(), [&](const DownloadTask& entry) {
        return entry.dest_path == task->dest_path;
    });
    if (queued != tasks.end()) {
        if (queued->expected_sha256 != task->expected_sha256 && fs::exists(DownloadManager::part_path(task->dest_path)))
            return show_error(Status(Code::Busy, "A different download already owns this partial file."));
        // Use the freshly validated URL and digest. Disk queue data never drives a request.
        tasks.erase(queued);
    }
    const auto index = g_downloads->enqueue(std::move(*task));
    if (!index.ok()) return show_error(index.status);
    auto& job = tasks[*index];
    const auto queue_path = fs::join(paths.downloads, "queue.json");
    const auto persisted = g_downloads->save_queue(queue_path);
    if (!persisted.ok()) return show_error(persisted);
    if (job.state != DownloadState::Completed) {
        g_screen = Screen::Downloads;
        g_state.notice = "Downloading …  B pauses";
        g_state.notice_tone = "info";
        refresh_state(hw, paths, settings);
        draw_frame(canvas);
        const auto result = g_downloads->run(job, [&](const DownloadProgress& progress) {
            if (!g_state.downloads.empty()) {
                auto& row = g_state.downloads.front();
                row.done = progress.bytes_done;
                row.total = progress.bytes_total;
                row.speed_bps = progress.bytes_per_s;
                row.state = download_state_name(progress.state);
            }
            draw_frame(canvas);
        }, [&] {
            padUpdate(&g_pad);
            if (!appletMainLoop() || (padGetButtonsDown(&g_pad) & (HidNpadButton_B | HidNpadButton_Plus)))
                g_downloads->pause(job);
            return false;
        }, token);
        const auto saved = g_downloads->save_queue(queue_path);
        if (!saved.ok()) return show_error(saved);
        if (!result.ok()) {
            if (job.state == DownloadState::Paused) {
                g_state.notice = "Paused. Reopen this file in the library to resume.";
                g_state.notice_tone = "info";
            } else if (result.code == Code::Auth) {
                const auto key_field = file.source == LibrarySource::Civitai ? "civitai_token" : "hf_token";
                show_error(Status(Code::Auth, result.message + " Check config/credentials.json → " + key_field));
            } else {
                show_error(result);
            }
            return;
        }
    }
    g_library_open = false;
    g_library_files.clear();
    if (file.kind == LibraryKind::TextAdapter) {
        scan_loras(paths);
        g_screen = Screen::Lora;
        g_state.notice = "GGUF LoRA ready in LoRA Manager: " + job.display_name;
        g_state.notice_tone = "success";
        return;
    }
    if (file.kind == LibraryKind::Extension) {
        scan_templates(paths);
        scan_workflows(paths);
        g_screen = Screen::Extensions;
        g_state.notice = "Extension ready: " + job.display_name;
        g_state.notice_tone = "success";
        return;
    }
    if (file.kind != LibraryKind::Text) {
        g_state.notice = "Saved " + job.display_name + " (" + fs::dirname(job.dest_path) + ")";
        g_state.notice_tone = "success";
        return;
    }
    g_screen = Screen::Models;
    scan_models(paths);
    const auto selected = std::find(g_model_paths.begin(), g_model_paths.end(), job.dest_path);
    if (selected == g_model_paths.end()) return show_error(Status(Code::NotFound, "Installed file was not found."));
    g_selected_model = static_cast<int>(selected - g_model_paths.begin());
    if (auto_enabled_stream) {
        g_state.notice = "Enabled Hybrid+Stream + Q8_0 KV for large Qwen/LLM; loading ...";
        g_state.notice_tone = "info";
        draw_frame(canvas);
    }
    load_model(canvas, hw, paths, settings, true);
}

void resume_library_download(Canvas& canvas, const HardwareProfile& hw, const Paths& paths, Settings& settings) {
    const auto& tasks = g_downloads->tasks();
    if (g_state.library_selection >= tasks.size()) return;
    const auto& job = tasks[tasks.size() - 1 - g_state.library_selection];
    if (job.state == DownloadState::Completed) {
        g_state.notice = "File already installed.";
        g_state.notice_tone = "info";
        return;
    }
    const auto directory = fs::dirname(job.dest_path);
    const bool text = directory == fs::join(paths.models, "llm");
    const bool adapter = directory == fs::join(paths.loras, "image");
    LibraryFile file{text ? LibrarySource::HuggingFace : LibrarySource::Civitai,
                     text ? LibraryKind::Text : adapter ? LibraryKind::ImageAdapter : LibraryKind::Image,
                     fs::basename(job.dest_path), job.url, job.expected_sha256, job.expected_bytes};
    const auto verified = make_library_task(file, paths);
    if (!verified.ok() || verified->dest_path != job.dest_path)
        return show_error(Status(Code::Permission, "Queue entry is invalid. Reopen the file in the library."));
    g_library_files = {std::move(file)};
    g_state.library_selection = 0;
    install_library_file(canvas, hw, paths, settings);
}

void save_sandbox_source(const Paths& paths, const std::string& source) {
    if (source.empty() || source.size() > kSandboxSourceBytes) return;
    const auto saved = fs::write_file_atomic(fs::join(paths.root, "workflows/sandbox.lua"), source);
    if (!saved.ok()) return show_error(saved);
    g_sandbox_source = source;
    g_sandbox_output.clear();
}

void open_sandbox(const Paths& paths, const std::vector<UiChatMessage>& history) {
    for (auto it = history.rbegin(); it != history.rend(); ++it) {
        if (it->role != "assistant") continue;
        const auto code = sandbox_lua_block(it->text);
        if (!code.empty()) save_sandbox_source(paths, code);
        break;
    }
    g_screen = Screen::Sandbox;
}

void select_cloud_provider(const Paths& paths, bool next) {
    save_cloud_chat(paths);
    const size_t delta = next ? 1 : kStudioCloudProviders - 1;
    g_cloud_selection = (g_cloud_selection + delta) % kStudioCloudProviders;
    g_cloud_model = studio_cloud_provider(g_cloud_selection).default_model;
    g_cloud_session =
        ChatSession::create(studio_cloud_provider(g_cloud_selection).id + std::string(":") + g_cloud_model);
    g_cloud_messages.clear();
    g_cloud_scroll = 0;
    g_cloud_delete_armed = false;
}

void edit_cloud_github_keys(const Paths& paths) {
    Credentials creds;
    creds.load(fs::join(paths.config, "credentials.json"));
    const auto& provider = studio_cloud_provider(g_cloud_selection);
    if (std::strcmp(provider.id, "kilo") != 0) {
        const std::string cur = static_cast<const Json&>(creds.cloud_keys)[provider.id].as_string("");
        const std::string api_key = ask_text(std::string("API key for ") + provider.id + " (saved to credentials.json)", cur, false, {}, true);
        if (!api_key.empty()) {
            if (!creds.cloud_keys.is_object()) creds.cloud_keys = Json::object();
            creds.cloud_keys[provider.id] = api_key;
        }
    }
    const std::string gh_tok = ask_text("GitHub PAT token (optional, ghp_... for Switch push)", creds.github_token, false, {}, true);
    if (!gh_tok.empty()) creds.github_token = gh_tok;
    const std::string gh_repo = ask_text("GitHub repository (owner/name)", creds.github_repo);
    if (!gh_repo.empty()) creds.github_repo = gh_repo;
    const Status sv = creds.save(fs::join(paths.config, "credentials.json"));
    g_state.notice = sv.ok() ? "Saved Cloud & GitHub credentials atomically" : sv.message;
    g_state.notice_tone = sv.ok() ? "success" : "danger";
}

void send_cloud_message(Canvas& canvas, const Paths& paths, Settings& settings) {
    const auto& provider = studio_cloud_provider(g_cloud_selection);
    Credentials creds;
    const auto loaded = creds.load(fs::join(paths.config, "credentials.json"));
    if (!loaded.ok()) return show_error(loaded);
    std::string key = static_cast<const Json&>(creds.cloud_keys)[provider.id].as_string();
    const bool kilo = std::strcmp(provider.id, "kilo") == 0;
    if (key.empty() && !kilo) {
        key = ask_text(std::string("Enter API key for ") + provider.id + " (saved to credentials.json)", "", false, {}, true);
        if (key.empty())
            return show_error(Status(Code::Auth, std::string("config/credentials.json → cloud_keys → ") + provider.id));
        if (!creds.cloud_keys.is_object()) creds.cloud_keys = Json::object();
        creds.cloud_keys[provider.id] = key;
        creds.save(fs::join(paths.config, "credentials.json"));
    }

    const std::string text =
        ask_text(std::string("Send to ") + cloud_provider_display_name(provider.id) + " (online or /command)", "",
                 false, {"/help", "/install ", "/skill ", "/export", "/ask ", "/rag ", "/compact", "/mcp list"});
    if (text.empty()) return;

    ToolRegistry registry(paths, &g_memory);
    auto mcp_http = make_http_transport();
    registry.set_mcp(&g_mcp, mcp_http.get(), &creds);
    std::vector<std::pair<std::string, std::string>> pairs;
    for (const auto& m : g_cloud_messages) pairs.emplace_back(m.role, m.text);
    const auto slash = dispatch_slash_command(text, paths, registry, g_memory, pairs, &settings.persona);
    std::string prompt_text = text;
    if (slash.handled) {
        save_settings(settings, paths);
        if (slash.reload_runtime) {
            g_mcp.load(fs::join(paths.config, "mcp_servers.json"));
            scan_workflows(paths);
            scan_templates(paths);
        }
        if (!slash.created_file.empty()) {
            scan_docs_and_artifacts(paths);
            scan_audio(paths);
            scan_videos(paths);
        }
        if (slash.compact_history) {
            g_cloud_messages.clear();
            g_cloud_session.clear();
            for (const auto& item : slash.compacted_history) {
                g_cloud_session.add(item.first, item.second);
                g_cloud_messages.push_back({item.first, item.second, "compact"});
            }
            save_cloud_chat(paths);
            g_cloud_scroll = 0;
            g_state.notice = slash.notice;
            g_state.notice_tone = "success";
            return;
        }
        if (!slash.should_send_to_llm) {
            g_cloud_session.add("user", text);
            g_cloud_session.add("assistant", slash.response_text);
            g_cloud_messages.push_back({"user", text, ""});
            g_cloud_messages.push_back({"assistant", slash.response_text, "slash"});
            save_cloud_chat(paths);
            g_cloud_scroll = 0;
            g_state.notice = slash.notice;
            g_state.notice_tone = "success";
            return;
        }
        prompt_text = slash.rewritten_prompt;
    }

    std::vector<ChatMessage> messages;
    const std::string mem_prompt = settings.memory_enabled ? g_memory.format_for_prompt() : std::string();
    PluginRegistry preg(fs::join(paths.config, "plugins.json"));
    preg.load();
    const std::string plugin_prompt = preg.active_instructions_prompt(1600);
    std::string cloud_sys = persona_system_prompt(settings.persona, settings.tools_enabled, mem_prompt, "");
    if (!plugin_prompt.empty()) cloud_sys += "\n" + plugin_prompt;
    messages.push_back({"system", std::move(cloud_sys)});
    size_t bytes = prompt_text.size() + messages.front().content.size();
    std::vector<ChatMessage> tail;
    for (size_t i = g_cloud_messages.size(); i >= 2 && tail.size() < 30; i -= 2) {
        const auto& answer = g_cloud_messages[i - 1];
        const auto& question = g_cloud_messages[i - 2];
        const size_t turn_size = answer.text.size() + question.text.size();
        if (turn_size > 65536 - bytes) break;
        bytes += turn_size;
        tail.push_back({answer.role, answer.text});
        tail.push_back({question.role, question.text});
    }
    std::reverse(tail.begin(), tail.end());
    messages.insert(messages.end(), tail.begin(), tail.end());
    messages.push_back({"user", prompt_text});
    g_state.notice = std::string("HTTPS → ") + provider.id + " …";
    g_state.notice_tone = "info";
    draw_frame(canvas);
    auto transport = make_http_transport();
    std::vector<ToolExecution> tool_log;
    if (!settings.tools_enabled) {
        if (g_cloud_messages.size() >= 64) g_cloud_messages.erase(g_cloud_messages.begin(), g_cloud_messages.begin() + 2);
        g_cloud_messages.push_back({"user", text, ""});
        g_cloud_messages.push_back({"assistant", "", g_cloud_model});
        g_state.cloud_chat = g_cloud_messages;
        g_cloud_scroll = 0;
        uint64_t last_draw = 0;
        const auto streamed = cloud_chat(*transport, provider, g_cloud_model, key, messages, 1024, false,
                                         [&](const std::string& delta) {
                                             g_cloud_messages.back().text += delta;
                                             const uint64_t now = Clock::monotonic_ns();
                                             if (now - last_draw >= 100ull * 1000 * 1000) {
                                                 last_draw = now;
                                                 g_state.cloud_chat = g_cloud_messages;
                                                 draw_frame(canvas);
                                             }
                                             padUpdate(&g_pad);
                                             return (padGetButtonsDown(&g_pad) & HidNpadButton_B) == 0;
                                         });
        if (!streamed.ok()) {
            if (streamed.status.code == Code::Cancelled) {
                g_cloud_messages.back().meta = "cancelled";
                if (g_cloud_session.id().empty())
                    g_cloud_session = ChatSession::create(std::string(provider.id) + ":" + g_cloud_model);
                g_cloud_session.add("user", text);
                if (!g_cloud_messages.back().text.empty()) g_cloud_session.add("assistant", g_cloud_messages.back().text);
                save_cloud_chat(paths);
                g_state.cloud_chat = g_cloud_messages;
                g_state.notice = "Cloud response cancelled.";
                g_state.notice_tone = "warn";
            } else {
                g_cloud_messages.resize(g_cloud_messages.size() - 2);
                g_state.cloud_chat = g_cloud_messages;
                show_error(streamed.status);
            }
            draw_frame(canvas);
            return;
        }
        if (g_cloud_session.id().empty())
            g_cloud_session = ChatSession::create(std::string(provider.id) + ":" + g_cloud_model);
        g_cloud_session.add("user", text);
        g_cloud_session.add("assistant", *streamed);
        save_cloud_chat(paths);
        g_state.cloud_chat = g_cloud_messages;
        g_state.notice.clear();
        g_state.notice_tone = "info";
        draw_frame(canvas);
        return;
    }
    auto answer = settings.tools_enabled
                      ? cloud_chat_agent(*transport, provider, g_cloud_model, key, messages, 1024, registry, &tool_log, 8)
                      : cloud_chat(*transport, provider, g_cloud_model, key, messages, 1024);
    if (!answer.ok()) return show_error(answer.status);
    for (const auto& t : tool_log) {
        if (!t.created_file.empty()) {
            scan_docs_and_artifacts(paths);
            scan_audio(paths);
            scan_videos(paths);
        }
    }
    if (g_cloud_messages.size() >= 64) g_cloud_messages.erase(g_cloud_messages.begin(), g_cloud_messages.begin() + 2);
    if (g_cloud_session.id().empty()) {
        g_cloud_session = ChatSession::create(std::string(provider.id) + ":" + g_cloud_model);
    }
    g_cloud_session.add("user", text);
    g_cloud_session.add("assistant", *answer);
    g_cloud_messages.push_back({"user", text, ""});
    g_cloud_messages.push_back({"assistant", std::move(*answer), g_cloud_model});
    save_cloud_chat(paths);
    g_cloud_scroll = 0;
    g_state.notice = tool_log.empty() ? std::string() : ("Tools ran: " + std::to_string(tool_log.size()));
    g_state.notice_tone = tool_log.empty() ? "info" : "success";
}

void open_gallery_image(const Paths& paths) {
    g_image_preview.reset();
    if (g_images.empty()) return;
    auto image = load_studio_image(fs::join(fs::join(paths.outputs, "images"), g_images[g_image_selection]));
    if (!image.ok()) return show_error(image.status);
    g_image_preview = std::make_unique<StudioRaster>(std::move(*image));
}

void scan_gallery(const Paths& paths, const std::string& selected = "") {
    const std::string dir = fs::join(paths.outputs, "images");
    const auto entries = fs::list_dir(dir);
    if (!entries.ok()) return show_error(entries.status);
    g_images.clear();
    g_image_selection = 0;
    for (const auto& entry : *entries) {
        const auto extension = fs::extension(entry);
        if ((extension == "jpg" || extension == "jpeg" || extension == "png") && !fs::is_dir(fs::join(dir, entry))) {
            if (entry == selected) g_image_selection = g_images.size();
            g_images.push_back(entry);
        }
    }
    open_gallery_image(paths);
}

void request_gallery_image(Canvas& canvas, const Paths& paths) {
    Credentials creds;
    const auto loaded = creds.load(fs::join(paths.config, "credentials.json"));
    if (!loaded.ok()) return show_error(loaded);
    if (creds.gemini_api_key.empty())
        return show_error(Status(Code::Auth, "config/credentials.json → gemini_api_key"));
    const auto prompt = ask_text("Send to Google Nano Banana (online, may cost)");
    if (prompt.empty()) return;
    g_state.notice = "HTTPS → Google Nano Banana …";
    g_state.notice_tone = "info";
    draw_frame(canvas);
    auto transport = make_http_transport();
    const auto image = generate_studio_image(*transport, creds.gemini_api_key, prompt);
    if (!image.ok()) return show_error(image.status);
    auto preview = decode_studio_image(image->bytes);
    if (!preview.ok()) return show_error(preview.status);
    const auto dir = fs::join(paths.outputs, "images");
    std::string filename;
    std::string path;
    const std::string prefix = "nano-banana-" + std::to_string(Clock::monotonic_ns());
    unsigned suffix = 0;
    do {
        filename = prefix + "-" + std::to_string(suffix++) + "." + image->extension;
        path = fs::join(dir, filename);
    } while (fs::exists(path));
    const auto saved = fs::write_file_atomic(path, image->bytes);
    if (!saved.ok()) return show_error(saved);
    g_images.push_back(filename);
    std::sort(g_images.begin(), g_images.end());
    g_image_selection = static_cast<size_t>(std::find(g_images.begin(), g_images.end(), filename) - g_images.begin());
    g_image_preview = std::make_unique<StudioRaster>(std::move(*preview));
    g_state.notice = filename;
    g_state.notice_tone = "success";
}

void prompt_install_github_plugin(Canvas& canvas, const Paths& paths) {
    const std::string repo_url = ask_text("Install GitHub Plugin (MCP / Claude / Codex)", "https://github.com/");
    if (repo_url.empty()) return;
    Credentials creds;
    creds.load(fs::join(paths.config, "credentials.json"));
    g_state.notice = "Installing GitHub plugin ...";
    g_state.notice_tone = "info";
    draw_frame(canvas);
    auto http = make_http_transport();
    auto rep = install_github_plugin(paths, *http, creds, repo_url, nullptr, &g_mcp, nullptr, true);
    if (rep.ok()) {
        scan_workflows(paths);
        scan_templates(paths);
        g_state.notice = rep->summary;
        g_state.notice_tone = "success";
    } else {
        g_state.notice = rep.status.message;
        g_state.notice_tone = "danger";
    }
}

void generate_offline_image(Canvas& canvas, const Paths& paths) {
    static const char* kPresets[] = {"aurora", "sunset", "nebula", "terrain", "fractal",
                                     "circuit", "poster", "chart", "pixel_art"};
    const char* suggested = kPresets[g_image_preset_idx % 9];
    const auto prompt = ask_text("Offline procedural art prompt or preset", suggested);
    if (prompt.empty()) return;
    ++g_image_preset_idx;
    g_state.notice = "Rendering procedural PNG offline …";
    g_state.notice_tone = "info";
    draw_frame(canvas);
    ImageGenRequest req;
    req.prompt = prompt;
    req.preset = "auto";
    req.width = 512;
    req.height = 512;
    auto res = generate_local_image(paths, req);
    if (!res.ok()) return show_error(res.status);
    scan_gallery(paths, fs::basename(res->path));
    g_state.notice = fs::basename(res->path) + " (" + res->preset + ")";
    g_state.notice_tone = "success";
}

void generate_offline_video(Canvas& canvas, const Paths& paths, bool from_image) {
    CinemaRequest req;
    req.camera = g_cinema_camera;
    req.look = g_cinema_look;
    req.scene = g_cinema_scene;
    if (from_image) {
        if (g_images.empty())
            return show_error(Status(Code::NotFound, "Generate or add an image in Image Studio first."));
        req.source_image = fs::join(fs::join(paths.outputs, "images"), g_images[g_image_selection]);
        req.title = g_images[g_image_selection];
    } else {
        const auto title = ask_text("Cinema Title / Prompt (optional)", "TEGRANOVA", false,
                                    {"TEGRANOVA", "Cyber Switch", "Neon Shot", "Orbital"});
        if (!title.empty()) req.title = title;
    }
    req.width = 320;
    req.height = 180;
    req.frames = 20;
    req.fps = 12;
    g_state.notice = "Rendering Offline Cinema (" + req.camera + " / " + req.look + ") ...";
    g_state.notice_tone = "info";
    draw_frame(canvas);
    auto res = generate_cinema_video(req, paths);
    if (!res.ok()) return show_error(res.status);
    g_cinema_last_avi = res->avi_path;
    scan_videos(paths, fs::stem(res->gif_path));
    g_video_playing = !g_video_frames.empty();
    g_video_last_tick_ns = Clock::monotonic_ns();
    g_state.notice = res->summary;
    g_state.notice_tone = "success";
}

void generate_offline_audio(Canvas& canvas, const Paths& paths, bool quick_preset) {
    static const struct { const char* mode; const char* content; } kQuick[] = {
        {"melody", "C4 E4 G4 C5 G4 E4 C4"},
        {"sfx", "coin"},
        {"ambient", "rain"},
        {"speech", "hello tegranova switch"},
    };
    AudioGenRequest req;
    if (quick_preset) {
        const auto& q = kQuick[g_audio_preset_idx % 4];
        ++g_audio_preset_idx;
        req.mode = q.mode;
        req.content = q.content;
    } else {
        const auto line = ask_text("Audio ('melody C4 E4 G4', 'sfx coin', 'ambient rain', 'speech hi')",
                                   "melody C4 E4 G4 C5");
        if (line.empty()) return;
        const auto sp = line.find(' ');
        if (sp == std::string::npos) {
            req.mode = "sfx";
            req.content = line;
        } else {
            req.mode = line.substr(0, sp);
            req.content = line.substr(sp + 1);
        }
    }
    g_state.notice = "Synthesizing 16-bit WAV …";
    g_state.notice_tone = "info";
    draw_frame(canvas);
    auto res = generate_local_audio(paths, req);
    if (!res.ok()) return show_error(res.status);
    scan_audio(paths, fs::basename(res->path));
    g_state.notice = fs::basename(res->path) + " (" + res->mode + ")";
    g_state.notice_tone = "success";
}

void play_selected_audio(Canvas& canvas, const Paths& paths) {
    if (g_audio_files.empty()) return;
    const std::string wav_path = fs::join(fs::join(paths.outputs, "audio"), g_audio_files[g_audio_selection]);
    g_audio_playing = true;
    g_state.notice = "Playing " + g_audio_files[g_audio_selection] + " (B stops) …";
    g_state.notice_tone = "info";
    refresh_state(*g_hw, *g_paths, *g_settings);
    draw_frame(canvas);
    const Status st = play_wav_on_switch(wav_path, [] {
        padUpdate(&g_pad);
        return !appletMainLoop() || (padGetButtonsDown(&g_pad) & HidNpadButton_B) != 0;
    });
    g_audio_playing = false;
    if (!st.ok()) return show_error(st);
    g_state.notice = "Finished " + g_audio_files[g_audio_selection];
    g_state.notice_tone = "success";
}

}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    const Paths paths = Paths::from_root("sdmc:/switch/TegraNova");
    auto& log = Log::instance();
    log.set_level(LogLevel::Debug);
    const auto log_dir = fs::ensure_dirs(paths.logs);
    const auto log_open = log_dir.ok() ? log.set_file(fs::join(paths.logs, "tegranova.log"), false) : log_dir;
    struct SessionEnd {
        ~SessionEnd() {
            TN_INFO("app", "Session ended");
            Log::instance().close_file();
        }
    } session_end;
    TN_INFO("app", "Session started: %s %s", kProductName, kVersionString);
    if (!log_open.ok()) {
        TN_ERROR("log", "SD session log is unavailable (%s)", code_name(log_open.code));
    }
    const auto directories = paths.ensure_all();
    if (!directories.ok()) TN_ERROR("app", "Data directories unavailable (%s)", code_name(directories.code));

    padConfigureInput(1, HidNpadStyleSet_NpadStandard);
    padInitializeDefault(&g_pad);
    hidInitializeTouchScreen();
    padUpdate(&g_pad);
    g_safe_mode = (padGetButtons(&g_pad) & HidNpadButton_L) != 0;
    g_psm_ready = R_SUCCEEDED(psmInitialize());
    if (g_psm_ready) {
        u32 pct = 0;
        if (R_SUCCEEDED(psmGetBatteryChargePercentage(&pct))) g_battery_pct = static_cast<int>(pct);
    }
    if (R_SUCCEEDED(hidInitializeVibrationDevices(g_vibe_handles, 2, HidNpadIdType_Handheld,
                                                  HidNpadStyleTag_NpadHandheld))) {
        g_vibe_ready = true;
    }
    AppletHookCookie applet_hook{};
    appletHook(&applet_hook, on_applet_hook, nullptr);

    auto platform = create_platform();
    const HardwareProfile hw = platform->detect();
    TN_INFO("app", "Horizon %s, %s mode, %u usable cores, %llu MiB available in app heap",
            hw.os_version.c_str(), hw.applet_mode ? "applet" : "application",
            static_cast<unsigned>(hw.cpu.usable_cores),
            static_cast<unsigned long long>(hw.memory.app_heap_bytes / (1024 * 1024)));

    Settings settings;
    load_settings(&settings, paths);
    settings.validate();
    // Horizon's boost clock raises the CPU frequency but throttles the GPU.
    // Only ask for it when the GPU is not carrying compute work.
    {
        const bool gpu_compute = settings.compute_mode == "gpu_exp" || settings.compute_mode == "hybrid_exp" ||
                                 settings.compute_mode == "hybrid_stream";
        const bool boosted = horizon_set_cpu_boost(settings.cpu_boost && !gpu_compute);
        TN_INFO("app", "cpu scheduling '%s', boost %s", settings.cpu_scheduling.c_str(),
                boosted ? "on" : "unavailable");
    }
    if (g_safe_mode) {
        settings.theme = "midnight";
        settings.last_model.clear();
    }
    g_crash_snap.safe_mode = g_safe_mode;
    g_crash_snap.battery_pct = g_battery_pct;
    if (hw.memory.heap_measured) g_crash_snap.free_heap_bytes = hw.memory.app_heap_bytes;
    install_crash_hooks(paths, &g_crash_snap);
    if (!settings.setup_seen) g_screen = Screen::Setup;
    g_hw = &hw;
    g_paths = &paths;
    g_settings = &settings;
    g_download_transport = make_http_transport();
    g_downloads = std::make_unique<DownloadManager>(*g_download_transport, paths.downloads);
    const auto queue_path = fs::join(paths.downloads, "queue.json");
    if (fs::exists(queue_path) && fs::file_size(queue_path) <= 512 * 1024) {
        const auto queue = g_downloads->load_queue(queue_path);
        if (!queue.ok()) TN_WARN("library", "Queue restore failed (%s)", code_name(queue.code));
    }
    const auto catalog_path = fs::join(paths.cache, "library.json");
    if (fs::file_size(catalog_path) <= 128 * 1024 && fs::exists(catalog_path)) {
        const auto cache = Json::parse_file(catalog_path);
        if (cache.ok()) {
            g_hf_rows = load_library_rows((*cache)["hf"]);
            g_civitai_rows = load_library_rows((*cache)["civitai"]);
            g_hf_query = (*cache)["hf_query"].as_string();
            g_civitai_query = (*cache)["civitai_query"].as_string();
            g_show_starters = g_hf_query.empty();
        }
    }
    const auto workspace = fs::join(paths.root, "workflows/sandbox.lua");
    if (fs::file_size(workspace) <= kSandboxSourceBytes && fs::exists(workspace)) {
        const auto script = fs::read_file(workspace);
        if (script.ok() && !script->empty()) g_sandbox_source = *script;
    }
    scan_models(paths);
    scan_loras(paths);
    g_memory.load(fs::join(paths.config, "memory.json"));
    g_mcp.load(fs::join(paths.config, "mcp_servers.json"));
    scan_audio(paths);
    scan_videos(paths);
    scan_docs_and_artifacts(paths);
    scan_workflows(paths);
    TN_INFO("library", "Discovered %zu models and %zu adapters", g_model_paths.size(), g_lora_files.size());
    scan_templates(paths);
    const ChatArchive archive(paths.chats);
    auto restored = archive.restore();
    show_chat(restored.ok() ? std::move(*restored) : ChatSession::create(""));
    auto files = archive.list();
    if (files.ok()) g_chat_files = std::move(*files);

    const ChatArchive cloud_archive(fs::join(paths.chats, "cloud"));
    auto cloud_restored = cloud_archive.restore();
    if (cloud_restored.ok()) {
        show_cloud_chat(std::move(*cloud_restored));
    } else {
        g_cloud_session = ChatSession::create(studio_cloud_provider(g_cloud_selection).id + std::string(":") + g_cloud_model);
    }
    auto cloud_files = cloud_archive.list();
    if (cloud_files.ok()) g_cloud_chat_files = std::move(*cloud_files);

    auto font = Font::from_memory(embedded_font_data(), embedded_font_size());
    if (!font.ok()) {
        TN_ERROR("display", "Embedded font load failed (%s)", code_name(font.status.code));
        consoleInit(nullptr);
        std::printf("font error: %s\n", font.status.message.c_str());
        consoleUpdate(nullptr);
        while (appletMainLoop()) {
            padUpdate(&g_pad);
            if (padGetButtonsDown(&g_pad) & HidNpadButton_Plus) break;
            consoleUpdate(nullptr);
        }
        consoleExit(nullptr);
        return 1;
    }
    g_font = std::move(*font);

    if (!init_framebuffer()) return console_ui(hw);

    std::string api_boot_error;
    if (settings.api_enabled) {
        const Status started = api_start(paths, settings);
        if (!started.ok()) {
            TN_ERROR("api", "Startup failed (%s)", code_name(started.code));
            api_boot_error = started.message;
        }
    }

    Canvas canvas(kWidth, kHeight);
    g_modal_canvas = &canvas;
    refresh_state(hw, paths, settings);
    if (!api_boot_error.empty()) {
        g_state.notice = "API not started: " + api_boot_error;
        g_state.notice_tone = "warn";
    }
    if (!log.file_open()) {
        g_state.notice = "SD logging unavailable. Check the SD card.";
        g_state.notice_tone = "warn";
    } else if (g_safe_mode) {
        g_state.notice = "Safe Mode (L held): plugins & auto-load disabled.";
        g_state.notice_tone = "warn";
    } else if (hw.applet_mode_measured && hw.applet_mode) {
        g_state.notice = "Applet Mode (~440 MB RAM): hold R launching a game for full 3.2 GB!";
        g_state.notice_tone = "warn";
    }
    draw_frame(canvas);

    bool running = true;
    bool dirty = false;
    bool touch_held = false;
    uint64_t last_battery_ns = Clock::monotonic_ns();
    while (running && appletMainLoop()) {
        padUpdate(&g_pad);
        api_service();
        if (g_applet_redraw_needed) {
            g_applet_redraw_needed = false;
            dirty = true;
        }
        if (g_psm_ready && Clock::monotonic_ns() - last_battery_ns >= 15000000000ULL) {
            last_battery_ns = Clock::monotonic_ns();
            u32 pct = 0;
            if (R_SUCCEEDED(psmGetBatteryChargePercentage(&pct))) {
                g_battery_pct = static_cast<int>(pct);
                if (g_battery_pct > 0 && g_battery_pct <= 10 && settings.threads > 2) {
                    settings.threads = 2;
                    g_state.notice = "Low battery (" + std::to_string(g_battery_pct) + "%): threads capped to 2";
                    g_state.notice_tone = "warn";
                    dirty = true;
                }
            }
        }
        if (tick_notice(g_state, Clock::monotonic_ns())) draw_frame(canvas);
        if (g_screen == Screen::Video && g_video_playing && g_video_frames.size() > 1) {
            const uint64_t now_ns = Clock::monotonic_ns();
            if (now_ns - g_video_last_tick_ns >= 83ull * 1000 * 1000) {
                g_video_last_tick_ns = now_ns;
                g_video_frame_index = (g_video_frame_index + 1) % g_video_frames.size();
                dirty = true;
            }
        }
        const u64 down = padGetButtonsDown(&g_pad);
        if (down & HidNpadButton_Plus) {
            running = false;
            break;
        }

        if ((down & HidNpadButton_StickR) && g_screen != Screen::Chat && g_screen != Screen::Cloud) {
            scan_models(paths);
            scan_loras(paths);
            scan_templates(paths);
            scan_workflows(paths);
            scan_docs_and_artifacts(paths);
            scan_gallery(paths);
            scan_audio(paths);
            scan_videos(paths);
            g_state.notice = "Library rescan complete.";
            g_state.notice_tone = "success";
            dirty = true;
        }

        InputState in;
        const HidAnalogStickState stick = padGetStickPos(&g_pad, 0);
        in.lx = static_cast<float>(stick.x) / 32768.0f;
        in.ly = static_cast<float>(stick.y) / 32768.0f;
        in.a = (down & HidNpadButton_A) != 0;
        in.b = (down & HidNpadButton_B) != 0;
        in.plus = (down & HidNpadButton_Plus) != 0;
        in.minus = (down & HidNpadButton_Minus) != 0;
        in.up = (down & HidNpadButton_Up) != 0;
        in.down = (down & HidNpadButton_Down) != 0;
        in.left = (down & HidNpadButton_Left) != 0;
        in.right = (down & HidNpadButton_Right) != 0;
        in.l = (down & HidNpadButton_L) != 0;
        in.r = (down & HidNpadButton_R) != 0;
        in.x = (down & HidNpadButton_X) != 0;
        in.y = (down & HidNpadButton_Y) != 0;
        in.zl = (down & HidNpadButton_ZL) != 0;
        in.zr = (down & HidNpadButton_ZR) != 0;
        if (in.b && is_library_screen(g_screen) && g_library_open) {
            g_library_open = false;
            g_library_files.clear();
            g_state.library_selection = 0;
            in.b = false;
            dirty = true;
        }
        HidTouchScreenState touch = {0};
        const bool touching = hidGetTouchScreenStates(&touch, 1) > 0 && touch.count > 0;
        if (touching && !touch_held) {
            in.touch_down = true;
            in.touch_x = static_cast<float>(touch.touches[0].x);
            in.touch_y = static_cast<float>(touch.touches[0].y);
        }
        touch_held = touching;

        const Screen previous_screen = g_screen;
        UiRenderer renderer(g_state, g_font);
        if (renderer.handle_input(in, kWidth, kHeight)) {
            if (g_state.exit_requested) {
                running = false;
                break;
            }
            if (g_screen != g_state.screen)
                TN_DEBUG("ui", "Screen %s -> %s", screen_slug(g_screen), screen_slug(g_state.screen));
            g_screen = g_state.screen;
            if (previous_screen != g_screen) {
                g_library_open = false;
                g_library_files.clear();
                g_state.library_selection = 0;
            }
            if (previous_screen == Screen::Setup && g_screen != Screen::Setup && !settings.setup_seen) {
                settings.setup_seen = true;
                save_settings(settings, paths);
            }
            if (g_screen == Screen::Image && previous_screen != Screen::Image) scan_gallery(paths);
            if (g_screen == Screen::Video && previous_screen != Screen::Video) scan_videos(paths);
            if (g_screen == Screen::Audio && previous_screen != Screen::Audio) scan_audio(paths);
            if (g_screen == Screen::Tools && previous_screen != Screen::Tools) scan_docs_and_artifacts(paths);
            if (g_screen == Screen::Connectors) g_connector_selection = g_state.connector_selection;
            if (g_screen == Screen::Tools) {
                g_viewer_open = g_state.viewer_open;
                g_viewer_scroll = g_state.viewer_scroll;
            }
            dirty = true;
        }
        if (g_state.autotune_requested) {
            g_state.autotune_requested = false;
            run_autotune_action(canvas, hw, paths, settings);
            dirty = true;
        }
        in.a = in.a || g_state.activate_requested;
        g_state.activate_requested = false;

        if (down & HidNpadButton_Minus) {
            if ((padGetButtons(&g_pad) & HidNpadButton_L) != 0) {
                g_show_perf_hud = !g_show_perf_hud;
                g_state.notice = g_show_perf_hud ? "Performance HUD: ON (L+-)" : "Performance HUD: OFF";
                g_state.notice_tone = "info";
            } else {
                settings.simple_mode = !settings.simple_mode;
                save_settings(settings, paths);
            }
            refresh_state(hw, paths, settings);
            dirty = true;
        }

        const bool tapped_composer =
            in.touch_down && (g_screen == Screen::Chat || g_screen == Screen::Cloud) &&
            in.touch_x > 504.0f && in.touch_x < 1240.0f && in.touch_y >= 596.0f && in.touch_y <= 670.0f;
        const bool tapped_delete_chat =
            in.touch_down && (g_screen == Screen::Chat || g_screen == Screen::Cloud) &&
            in.touch_x >= 248.0f && in.touch_x <= 472.0f && in.touch_y >= 146.0f && in.touch_y <= 182.0f;
        if (previous_screen == g_screen && g_screen == Screen::Cloud) {
            if ((down & HidNpadButton_StickR) || tapped_delete_chat) {
                if (!g_cloud_delete_armed) {
                    g_cloud_delete_armed = true;
                    g_state.notice = "Press R3 / Tap Delete again to remove this saved cloud chat.";
                    g_state.notice_tone = "warn";
                } else {
                    g_cloud_delete_armed = false;
                    const ChatArchive carc(fs::join(paths.chats, "cloud"));
                    if (!g_cloud_session.id().empty()) carc.remove(g_cloud_session.id());
                    auto next_c = carc.restore();
                    if (next_c.ok()) {
                        show_cloud_chat(std::move(*next_c));
                    } else {
                        g_cloud_session = ChatSession::create(studio_cloud_provider(g_cloud_selection).id + std::string(":") + g_cloud_model);
                        g_cloud_messages.clear();
                    }
                    g_state.notice = "Cloud chat deleted.";
                    g_state.notice_tone = "success";
                }
                dirty = true;
            } else if (down != 0 || in.touch_down) {
                g_cloud_delete_armed = false;
            }
            if (down & HidNpadButton_StickL) edit_cloud_github_keys(paths);
            if (down & (HidNpadButton_L | HidNpadButton_R)) select_cloud_provider(paths, in.r);
            if (down & HidNpadButton_Y) {
                save_cloud_chat(paths);
                g_cloud_session = ChatSession::create(studio_cloud_provider(g_cloud_selection).id + std::string(":") + g_cloud_model);
                g_cloud_messages.clear();
                save_cloud_chat(paths);
                g_cloud_scroll = 0;
            }
            if (down & HidNpadButton_A) {
                const auto presets = cloud_provider_presets(studio_cloud_provider(g_cloud_selection).id);
                const auto model = ask_text("Model ID (or pick preset)", g_cloud_model, false, presets);
                if (!model.empty() && model != g_cloud_model) {
                    if (g_cloud_selection == 0 && !is_kilo_free_model(model)) {
                        show_error(Status(Code::InvalidArgument, "Kilo requires kilo-auto/free or a :free model."));
                    } else {
                        g_cloud_model = model;
                        g_cloud_session = ChatSession::create(studio_cloud_provider(g_cloud_selection).id + std::string(":") + g_cloud_model);
                        g_cloud_messages.clear();
                        g_cloud_scroll = 0;
                    }
                }
            }
            if (in.x || tapped_composer) send_cloud_message(canvas, paths, settings);
            if (down & (HidNpadButton_ZL | HidNpadButton_ZR))
                g_cloud_scroll = std::max(0.0f, g_cloud_scroll + ((down & HidNpadButton_ZL) ? 250.0f : -250.0f));
            if (down != 0) dirty = true;
        }

        if (previous_screen == g_screen && g_screen == Screen::Image) {
            if (in.a) scan_gallery(paths, g_state.image_filename);
            if ((in.l || in.r) && !g_images.empty()) {
                g_image_selection = (g_image_selection + (in.r ? 1 : g_images.size() - 1)) % g_images.size();
                open_gallery_image(paths);
            }
            if (in.x) request_gallery_image(canvas, paths);
            if (down & HidNpadButton_Y) generate_offline_image(canvas, paths);
            if (down != 0) dirty = true;
        }

        if (previous_screen == g_screen && g_screen == Screen::Video) {
            if (in.x) generate_offline_video(canvas, paths, false);
            if (in.y) generate_offline_video(canvas, paths, true);
            if (in.zl) g_cinema_camera = next_cinema_camera(g_cinema_camera);
            if (in.zr) g_cinema_look = next_cinema_look(g_cinema_look);
            if (in.a && !g_video_frames.empty()) {
                g_video_playing = !g_video_playing;
                g_video_last_tick_ns = Clock::monotonic_ns();
            }
            if ((in.l || in.r) && !g_video_clips.empty()) {
                g_video_selection = (g_video_selection + (in.r ? 1 : g_video_clips.size() - 1)) % g_video_clips.size();
                load_selected_video(paths);
            }
            if (down != 0) dirty = true;
        }

        if (previous_screen == g_screen && g_screen == Screen::Audio) {
            if (in.x) generate_offline_audio(canvas, paths, false);
            if (in.y) generate_offline_audio(canvas, paths, true);
            if (in.a && !g_audio_files.empty()) play_selected_audio(canvas, paths);
            if ((in.l || in.r) && !g_audio_files.empty()) {
                g_audio_selection = (g_audio_selection + (in.r ? 1 : g_audio_files.size() - 1)) % g_audio_files.size();
                refresh_audio_waveform(paths);
            }
            if (down != 0) dirty = true;
        }

        if (previous_screen == g_screen && g_screen == Screen::Tools) {
            if (g_viewer_open) {
                dirty = true;
            } else {
                ToolRegistry registry(paths, &g_memory);
                if (in.r) {
                    std::string target;
                    if (!g_doc_files.empty()) {
                        target = fs::join(fs::join(paths.outputs, "documents"),
                                          g_doc_files[g_doc_selection % g_doc_files.size()]);
                    } else if (!g_artifact_files.empty()) {
                        target = fs::join(fs::join(paths.outputs, "artifacts"), g_artifact_files.front());
                    } else if (!g_audio_files.empty()) {
                        target = fs::join(fs::join(paths.outputs, "audio"), g_audio_files.front());
                    } else if (!g_images.empty()) {
                        target = fs::join(fs::join(paths.outputs, "images"), g_images.front());
                    } else {
                        target = fs::join(paths.logs, "tegranova.log");
                    }
                    auto doc = load_file_for_render(target);
                    if (doc.ok()) {
                        g_viewer_doc = std::move(*doc);
                        g_viewer_open = true;
                        g_viewer_scroll = 0.0f;
                    } else {
                        show_error(doc.status);
                    }
                }
                if (in.x) {
                const auto text = ask_text("PDF content (Markdown)", "# TegraNova Notes\n\n- Offline PDF 1.4", true);
                if (!text.empty()) {
                    Json args = Json::object();
                    args["filename"] = "doc-" + std::to_string(Clock::monotonic_ns() % 1000000ULL) + ".pdf";
                    args["title"] = "TegraNova Document";
                    args["markdown"] = text;
                    const auto exec = registry.execute("generate_pdf", args, g_chat.size());
                    g_state.notice = exec.output;
                    g_state.notice_tone = exec.ok ? "success" : "danger";
                    scan_docs_and_artifacts(paths);
                }
            }
            if (down & HidNpadButton_Y) {
                std::vector<std::pair<std::string, std::string>> pairs;
                for (const auto& m : g_chat) pairs.emplace_back(m.role, m.text);
                const std::string pdf_path = fs::join(
                    fs::join(paths.outputs, "documents"),
                    "chat-" + std::to_string(Clock::monotonic_ns() % 1000000ULL) + ".pdf");
                auto pdf = export_chat_to_pdf(pdf_path, "TegraNova Chat Export", pairs);
                if (pdf.ok()) {
                    g_state.notice = "Exported " + fs::basename(pdf->path);
                    g_state.notice_tone = "success";
                    scan_docs_and_artifacts(paths);
                } else {
                    show_error(pdf.status);
                }
            }
            if (in.a) {
                const auto mem_line = ask_text("Save memory (format 'key: value')");
                if (!mem_line.empty()) {
                    const auto sep = mem_line.find_first_of(": ");
                    const std::string k = sep == std::string::npos ? std::string("note") : mem_line.substr(0, sep);
                    std::string v = sep == std::string::npos ? mem_line : mem_line.substr(sep + 1);
                    while (!v.empty() && (v.front() == ' ' || v.front() == ':')) v.erase(v.begin());
                    const Status st = g_memory.upsert(k, v);
                    g_state.notice = st.ok() ? ("Saved memory: " + k) : st.message;
                    g_state.notice_tone = st.ok() ? "success" : "danger";
                }
            }
            if (down & HidNpadButton_ZL) g_screen = Screen::Sandbox;
            if (down & HidNpadButton_ZR) {
                const auto note = ask_text("Workspace note content", "", true);
                if (!note.empty()) {
                    Json args = Json::object();
                    args["path"] = "note-" + std::to_string(Clock::monotonic_ns() % 1000000ULL) + ".md";
                    args["content"] = note;
                    const auto exec = registry.execute("workspace_write", args, g_chat.size());
                    g_state.notice = exec.output;
                    g_state.notice_tone = exec.ok ? "success" : "danger";
                }
            }
                if ((in.l || in.r) && !g_doc_files.empty()) {
                    g_doc_selection = (g_doc_selection + (in.r ? 1 : g_doc_files.size() - 1)) % g_doc_files.size();
                }
            }
            if (down != 0) dirty = true;
        }

        if (previous_screen == g_screen && g_screen == Screen::Connectors) {
            const auto& srvs = g_mcp.servers();
            if ((in.l || in.r) && !srvs.empty()) {
                g_connector_selection =
                    (g_connector_selection + (in.r ? 1 : srvs.size() - 1)) % srvs.size();
                dirty = true;
            }
            if (!srvs.empty()) {
                const std::string sid = srvs[g_connector_selection % srvs.size()].id;
                if (in.a) {
                    const bool cur = srvs[g_connector_selection % srvs.size()].enabled;
                    const Status st = g_mcp.set_enabled(sid, !cur);
                    g_state.notice = st.ok() ? (sid + (!cur ? " enabled" : " disabled")) : st.message;
                    g_state.notice_tone = st.ok() ? "success" : "danger";
                    dirty = true;
                } else if (in.x) {
                    Credentials creds;
                    creds.load(fs::join(paths.config, "credentials.json"));
                    g_state.notice = "Syncing MCP tools for " + sid + " ...";
                    g_state.notice_tone = "info";
                    draw_frame(canvas);
                    auto http = make_http_transport();
                    auto res = g_mcp.sync_tools(sid, *http, creds);
                    g_state.notice = res.ok() ? ("Synced " + std::to_string(res->size()) + " tools from " + sid)
                                              : res.status.message;
                    g_state.notice_tone = res.ok() ? "success" : "danger";
                    dirty = true;
                } else if (in.y) {
                    McpServerConfig cfg = srvs[g_connector_selection % srvs.size()];
                    const std::string new_url = ask_text("MCP Endpoint URL (HTTPS or LAN HTTP)", cfg.url);
                    if (!new_url.empty()) {
                        cfg.url = new_url;
                        const Status st = g_mcp.upsert_server(cfg);
                        g_state.notice = st.ok() ? ("Updated " + sid + " URL") : st.message;
                        g_state.notice_tone = st.ok() ? "success" : "danger";
                    }
                    dirty = true;
                } else if (in.zl) {
                    Credentials creds;
                    creds.load(fs::join(paths.config, "credentials.json"));
                    const std::string tok = ask_text("Bearer / API Token for " + sid, "", false, {}, true);
                    if (!tok.empty()) {
                        if (!creds.mcp_tokens.is_object()) creds.mcp_tokens = Json::object();
                        creds.mcp_tokens[sid] = tok;
                        const Status st = creds.save(fs::join(paths.config, "credentials.json"));
                        g_state.notice = st.ok() ? ("Saved token for " + sid) : st.message;
                        g_state.notice_tone = st.ok() ? "success" : "danger";
                    }
                    dirty = true;
                }
            }
            if (in.zr) {
                const auto& presets = mcp_presets();
                const auto& p = presets[g_mcp_preset_idx % presets.size()];
                ++g_mcp_preset_idx;
                const Status st = g_mcp.add_preset(p.id);
                g_state.notice = st.ok() ? ("Added MCP preset: " + p.name) : st.message;
                g_state.notice_tone = st.ok() ? "success" : "info";
                dirty = true;
            }
            if (down & HidNpadButton_StickL) {
                prompt_install_github_plugin(canvas, paths);
                dirty = true;
            }
        }

        if (previous_screen == g_screen && g_screen == Screen::Chat) {
            if ((down & HidNpadButton_StickR) || tapped_delete_chat) {
                if (!g_chat_delete_armed) {
                    g_chat_delete_armed = true;
                    g_state.notice = "Press R3 / Tap Delete again to permanently remove this chat.";
                    g_state.notice_tone = "warn";
                } else {
                    g_chat_delete_armed = false;
                    const ChatArchive arc(paths.chats);
                    arc.remove(g_session.id());
                    auto next_c = arc.restore();
                    show_chat(next_c.ok() ? std::move(*next_c) : ChatSession::create(""));
                    if (!next_c.ok()) save_chat(paths);
                    auto list_f = arc.list();
                    g_chat_files = list_f.ok() ? std::move(*list_f) : std::vector<std::string>{};
                    g_state.notice = "Chat deleted.";
                    g_state.notice_tone = "success";
                }
                dirty = true;
            } else if (down != 0 || in.touch_down) {
                g_chat_delete_armed = false;
            }
            if (in.a) {
                open_sandbox(paths, g_chat);
                dirty = true;
            }
            if (down & HidNpadButton_Y) {
                show_chat(ChatSession::create(""));
                save_chat(paths);
                dirty = true;
            } else if (down & (HidNpadButton_L | HidNpadButton_R)) {
                browse_chats(paths, (down & HidNpadButton_R) != 0);
                dirty = true;
            }
            if (down & (HidNpadButton_ZL | HidNpadButton_ZR)) {
                g_chat_scroll = std::max(0.0f, g_chat_scroll + ((down & HidNpadButton_ZL) ? 250.0f : -250.0f));
                dirty = true;
            }
            if ((down & HidNpadButton_X) || tapped_composer) {
                const std::string text = ask_text("Message or /command (/help, /install, /skill, /export)", "", false,
                                                  {"/help", "/install ", "/skill ", "/export", "/ask ", "/rag "});
                if (!text.empty()) {
                    Credentials mcp_creds;
                    mcp_creds.load(fs::join(paths.config, "credentials.json"));
                    auto mcp_http = make_http_transport();
                    ToolRegistry registry(paths, &g_memory);
                    registry.set_mcp(&g_mcp, mcp_http.get(), &mcp_creds);
                    std::vector<std::pair<std::string, std::string>> pairs;
                    for (const auto& m : g_chat) pairs.emplace_back(m.role, m.text);
                    const auto slash = dispatch_slash_command(text, paths, registry, g_memory, pairs, &settings.persona);
                    if (slash.handled) {
                        save_settings(settings, paths);
                        if (slash.reload_runtime) {
                            g_mcp.load(fs::join(paths.config, "mcp_servers.json"));
                            scan_workflows(paths);
                            scan_templates(paths);
                        }
                        if (!slash.created_file.empty()) {
                            scan_docs_and_artifacts(paths);
                            scan_audio(paths);
                            scan_videos(paths);
                        }
                        if (slash.compact_history) {
                            g_session.clear();
                            g_chat.clear();
                            g_chat_scroll = 0;
                            for (const auto& item : slash.compacted_history) {
                                g_session.add(item.first, item.second);
                                g_chat.push_back({item.first, item.second, ""});
                            }
                            save_chat(paths);
                            g_state.notice = slash.notice;
                            g_state.notice_tone = "success";
                        } else if (!slash.should_send_to_llm) {
                            send_message(paths, text);
                            g_session.add("assistant", slash.response_text);
                            g_chat.push_back({"assistant", slash.response_text, "slash"});
                            save_chat(paths);
                            g_state.notice = slash.notice;
                            g_state.notice_tone = "success";
                        } else {
                            send_message(paths, slash.rewritten_prompt);
                            if (g_engine) generate_reply(canvas, paths);
                        }
                    } else {
                        send_message(paths, text);
                        if (g_engine) generate_reply(canvas, paths);
                    }
                }
                dirty = true;
            }
        }

        if (g_screen == Screen::Settings && (in.left || in.right)) {
            settings.use_builtin_keyboard = !settings.use_builtin_keyboard;
            save_settings(settings, paths);
            g_state.notice = settings.use_builtin_keyboard ? "Keyboard: Built-in Pop-Up VKB" : "Keyboard: System swkbd";
            g_state.notice_tone = "info";
            dirty = true;
        }
        if (g_screen == Screen::Settings && (down & HidNpadButton_X)) {
            api_toggle(paths, settings);
            dirty = true;
        }
        if (g_screen == Screen::Settings && (down & HidNpadButton_L)) {
            api_toggle_lan(paths, settings);
            dirty = true;
        }
        if (g_screen == Screen::Settings && in.a) {
            settings.language = next_language(settings.language);
            save_settings(settings, paths);
            dirty = true;
        }
        if (g_screen == Screen::Settings && (down & HidNpadButton_Y)) {
            if (settings.theme == "midnight") settings.theme = "aurora";
            else if (settings.theme == "aurora") settings.theme = "oled";
            else if (settings.theme == "oled") settings.theme = "paper";
            else if (settings.theme == "paper") settings.theme = "contrast";
            else settings.theme = "midnight";
            save_settings(settings, paths);
            dirty = true;
        }
        if (g_screen == Screen::Settings && in.r) {
            const ComputeMode next_m = next_compute_mode(parse_compute_mode(settings.compute_mode));
            settings.compute_mode = compute_mode_name(next_m);
            save_settings(settings, paths);
            g_state.notice = std::string("Compute mode: ") + compute_mode_label(next_m) + " (reload model to apply)";
            g_state.notice_tone = next_m == ComputeMode::CpuOnly ? "info" : "warn";
            dirty = true;
        }
        if (g_screen == Screen::Settings && (down & HidNpadButton_ZL)) {
            settings.persona = next_persona(settings.persona);
            save_settings(settings, paths);
            g_state.notice = "Persona: " + settings.persona;
            g_state.notice_tone = "info";
            dirty = true;
        }
        if (g_screen == Screen::Settings && (down & HidNpadButton_ZR)) {
            settings.tools_enabled = !settings.tools_enabled;
            save_settings(settings, paths);
            g_state.notice = settings.tools_enabled ? "Agent tools enabled" : "Agent tools disabled";
            g_state.notice_tone = "info";
            dirty = true;
        }
        if (g_screen == Screen::Settings && (down & HidNpadButton_StickL)) {
            settings.allow_unfiltered_hub = !settings.allow_unfiltered_hub;
            save_settings(settings, paths);
            g_state.notice = settings.allow_unfiltered_hub
                                 ? "Hub filter: Unfiltered (abliterated, extensions & all Civitai)"
                                 : "Hub filter: Standard safe default";
            g_state.notice_tone = "info";
            dirty = true;
        }
        if (g_screen == Screen::Settings && (in.up || in.down)) {
            if (settings.kv_quant == "fp32") settings.kv_quant = "fp16";
            else if (settings.kv_quant == "fp16") settings.kv_quant = "q8_0";
            else if (settings.kv_quant == "q8_0") settings.kv_quant = "q4_0";
            else settings.kv_quant = "fp32";
            save_settings(settings, paths);
            g_state.notice = "KV cache: " + settings.kv_quant + " (reload model to apply)";
            g_state.notice_tone = "info";
            dirty = true;
        }

        if (previous_screen == g_screen && is_library_screen(g_screen)) {
            const auto& rows = g_screen == Screen::Civitai ? g_state.civitai_results : g_state.hf_results;
            const size_t count = g_library_open ? g_library_files.size() : rows.size();
            if ((in.l || in.r) && count > 0) {
                g_state.library_selection = (g_state.library_selection + (in.r ? 1 : count - 1)) % count;
                dirty = true;
            }
            if (down & HidNpadButton_ZR) {
                g_library_open = false;
                g_library_files.clear();
                g_library_category = next_library_category(g_library_category);
                g_state.library_selection = 0;
                g_show_starters = true;
                g_civitai_rows.clear();
                g_state.notice = std::string("Category: ") + library_category_name(g_library_category);
                g_state.notice_tone = "info";
                dirty = true;
            } else if (down & HidNpadButton_Y) {
                g_library_open = false;
                g_library_files.clear();
                g_show_starters = true;
                g_screen = Screen::HuggingFace;
                g_state.library_selection = 0;
                dirty = true;
            } else if (in.x || (down & HidNpadButton_ZL)) {
                g_library_open = false;
                g_library_files.clear();
                search_hub(canvas, paths, settings, in.x);
                dirty = true;
            } else if (in.a) {
                if (g_library_open) install_library_file(canvas, hw, paths, settings);
                else open_library_files(canvas, paths);
                dirty = true;
            }
        }
        if (previous_screen == g_screen && g_screen == Screen::Downloads) {
            const size_t count = g_downloads->tasks().size();
            if ((in.l || in.r) && count > 0) {
                g_state.library_selection = (g_state.library_selection + (in.r ? 1 : count - 1)) % count;
                dirty = true;
            }
            if (in.a) {
                resume_library_download(canvas, hw, paths, settings);
                dirty = true;
            }
        }

        if (previous_screen == g_screen && g_screen == Screen::Dashboard) {
            if (in.a) {
                g_screen = Screen::Models;
                dirty = true;
            } else if (down & HidNpadButton_Y) {
                g_screen = Screen::HuggingFace;
                dirty = true;
            } else if (in.r) {
                run_autotune_action(canvas, hw, paths, settings);
                dirty = true;
            }
        }
        if (previous_screen == g_screen && g_screen == Screen::Hardware && in.r) {
            run_autotune_action(canvas, hw, paths, settings);
            dirty = true;
        }
        if (previous_screen == g_screen && g_screen == Screen::Logs && in.a) {
            g_screen = Screen::Diagnostics;
            dirty = true;
        }
        if (previous_screen == g_screen && g_screen == Screen::Diagnostics) {
            if (in.a || (down & HidNpadButton_Y)) {
                const bool gpu = (down & HidNpadButton_Y) != 0;
                g_state.notice = gpu ? "Running GPU probe …" : "Collecting hardware report …";
                g_state.notice_tone = "info";
                draw_frame(canvas);
                const auto saved = gpu ? run_gpu_probe().write_file(fs::join(paths.diagnostics, "gpu-probe.json"), 2) :
                                        collect_diagnostics(hw, "devkitA64").write(fs::join(paths.diagnostics, "report.json"));
                if (saved.ok()) {
                    g_state.notice = gpu ? "Saved diagnostics/gpu-probe.json" : "Saved diagnostics/report.json";
                    g_state.notice_tone = "success";
                } else {
                    show_error(saved);
                }
                dirty = true;
            }
        }
        if (previous_screen == g_screen && g_screen == Screen::Sandbox) {
            if (in.x) {
                save_sandbox_source(paths, ask_text("Edit Lua source", g_sandbox_source, true));
                dirty = true;
            } else if (in.a) {
                const auto result = run_sandbox(g_sandbox_source);
                g_sandbox_output = result.ok() ? *result : result.status.message;
                if (g_sandbox_output.empty()) g_sandbox_output = "Program finished without output.";
                dirty = true;
            } else if (down & HidNpadButton_Y) {
                if (!g_engine) {
                    show_error(Status(Code::NotFound, "Load a local model to draft Lua code."));
                } else {
                    const auto request = ask_text("What should the Lua program do?");
                    if (!request.empty()) {
                        g_screen = Screen::Chat;
                        send_message(paths, "Write a short Lua 5.4 program in a fenced lua block. "
                                            "Use print for output. Task: " + request);
                        generate_reply(canvas, paths);
                    }
                }
                dirty = true;
            }
        }
        if (g_screen == Screen::Extensions && in.x) {
            g_screen = Screen::Sandbox;
            dirty = true;
        }
        if (g_screen == Screen::Extensions && (down & HidNpadButton_StickL)) {
            prompt_install_github_plugin(canvas, paths);
            dirty = true;
        }
        if (g_screen == Screen::Extensions && !g_workflows.empty()) {
            if (down & (HidNpadButton_ZL | HidNpadButton_ZR)) {
                const auto count = g_workflows.size();
                g_workflow_selection =
                    (g_workflow_selection + ((down & HidNpadButton_ZR) ? 1 : count - 1)) % count;
                dirty = true;
            }
            if (down & HidNpadButton_Y) {
                const auto& wf_row = g_workflows[g_workflow_selection];
                const std::string topic = ask_text("Workflow topic / prompt (" + wf_row.id + ")", "TegraNova Switch");
                WorkflowManager wf;
                wf.load(fs::join(paths.root, "workflows"));
                ToolRegistry reg(paths, &g_memory);
                const WorkflowRunResult rr =
                    wf.run(wf_row.id, topic, reg, fs::join(paths.root, "workflows/last_run.json"));
                scan_docs_and_artifacts(paths);
                scan_audio(paths);
                scan_videos(paths);
                g_state.notice = rr.summary;
                g_state.notice_tone = rr.ok ? "success" : "danger";
                dirty = true;
            }
        }

        if (g_screen == Screen::Extensions && !g_templates.empty()) {
            if (down & (HidNpadButton_L | HidNpadButton_R)) {
                const auto count = g_templates.size();
                g_template_selection = (g_template_selection + ((down & HidNpadButton_R) ? 1 : count - 1)) % count;
                dirty = true;
            }
            if (down & HidNpadButton_A) {
                const auto draft =
                    fs::read_file(fs::join(fs::join(paths.root, "extensions"), g_templates[g_template_selection]));
                if (draft.ok() && draft->size() <= 512 && draft->find('\0') == std::string::npos) {
                    const auto text = ask_text("Edit prompt before sending", *draft);
                    if (!text.empty()) {
                        g_screen = Screen::Chat;
                        send_message(paths, text);
                        if (g_engine) generate_reply(canvas, paths);
                    }
                } else {
                    g_state.notice = "Could not read the prompt template";
                    g_state.notice_tone = "danger";
                }
                dirty = true;
            }
        }

        if (g_screen == Screen::Lora && (down & (HidNpadButton_L | HidNpadButton_R)) && !g_lora_files.empty()) {
            const size_t count = g_lora_files.size();
            g_lora_selection = (g_lora_selection + ((down & HidNpadButton_R) ? 1 : count - 1)) % count;
            dirty = true;
        }
        if (g_screen == Screen::Lora && (down & HidNpadButton_A)) {
            select_lora(hw, paths, settings);
            dirty = true;
        }

        if (g_screen == Screen::Models && (down & HidNpadButton_X)) {
            scan_models(paths);
            dirty = true;
        }

        if (g_screen == Screen::Models && !g_model_paths.empty() &&
            (down & (HidNpadButton_L | HidNpadButton_R))) {
            const int count = static_cast<int>(g_model_paths.size());
            if (down & HidNpadButton_R) g_selected_model = (g_selected_model + 1) % count;
            if (down & HidNpadButton_L) g_selected_model = (g_selected_model + count - 1) % count;
            g_state.notice = "Selected: " + fs::basename(g_model_paths[static_cast<size_t>(g_selected_model)]) +
                             "  (A loads, L/R changes)";
            g_state.notice_tone = "info";
            refresh_state(hw, paths, settings);
            dirty = true;
        }

        if (previous_screen == g_screen && g_screen == Screen::Models && in.a) {
            load_model(canvas, hw, paths, settings, false);
            dirty = true;
        }

        if (g_screen == Screen::Benchmarks && (down & HidNpadButton_Y)) {
            // Never load a second engine while one is resident: that doubles the
            // memory footprint and is the fastest way to OOM an applet.
            Engine* engine = g_engine.get();
            std::unique_ptr<Engine> temporary;
            Status load_status = Status::success();
            double load_s = 0.0;
            if (!engine) {
                const double t0 = Clock::monotonic_s();
                auto loaded = load_selected(hw, paths, settings);
                load_s = Clock::monotonic_s() - t0;
                if (loaded.ok()) {
                    temporary = std::move(*loaded);
                    engine = temporary.get();
                } else {
                    load_status = loaded.status;
                }
            }
            if (engine) {
                GenerationParams params;
                params.max_tokens = 32;
                params.temperature = 0.0f;
                auto stats = engine->generate_text("The quick brown fox jumps over the lazy dog. ", params, nullptr, true);
                if (stats.ok() && !stats->cancelled) {
                    record_benchmark(paths, *engine, *stats, load_s);
                    g_state.notice = "Benchmark: " + std::to_string(stats->prompt_tokens_per_s()) +
                                     " prompt / " + std::to_string(stats->gen_tokens_per_s()) +
                                     " gen tok/s (saved)";
                    g_state.notice_tone = "success";
                } else {
                    g_state.notice = stats.status.message;
                    g_state.notice_tone = "danger";
                }
            } else {
                g_state.notice = load_status.message;
                g_state.notice_tone = "danger";
            }
            dirty = true;
        }

        if (dirty) {
            refresh_state(hw, paths, settings);
            draw_frame(canvas);
            dirty = false;
        }
        svcSleepThread(16666667ull);  // ~60 Hz input polling
    }

    api_stop();
    appletUnhook(&applet_hook);
    if (g_psm_ready) psmExit();
    g_crash_snap.reason = running ? "system_exit" : "user_exit";
    write_crash_snapshot(paths, g_crash_snap);
    if (g_engine) {
        TN_INFO("app", "unloading model");
        g_engine.reset();
    }
    save_settings(settings, paths);
    TN_INFO("app", "Stopping (%s)", running ? "system exit" : "user exit");
    if (g_fb_ready) framebufferClose(&g_fb);
    return 0;
}
