// Native UI shell: state model, input handling and the shared renderer used by
// the Switch app and by host screenshot rendering.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "tn/canvas.hpp"
#include "tn/config.hpp"
#include "tn/engine.hpp"
#include "tn/font.hpp"
#include "tn/platform.hpp"
#include "tn/theme.hpp"

namespace tn {

enum class Lang { En, De, Tr };

Lang parse_language(const std::string& code);
const char* language_name(Lang lang);
const char* translate_ui(Lang lang, const char* english, const char* german);

enum class Screen : int {
    Dashboard = 0,
    Chat,
    Image,
    Video,
    Audio,
    Tools,
    Connectors,
    HuggingFace,
    Civitai,
    Models,
    Downloads,
    Lora,
    Extensions,
    Hardware,
    Benchmarks,
    Settings,
    Logs,
    Diagnostics,
    Setup,
    Cloud,
    Sandbox,
    Count
};

const char* screen_slug(Screen s);
bool screen_from_slug(const std::string& slug, Screen* out);
const char* screen_title(Screen s, Lang lang);

struct UiChatMessage {
    std::string role;  // user | assistant | system
    std::string text;
    std::string meta;
};

struct UiModelRow {
    std::string name;
    std::string arch;
    std::string quant;
    std::string size_text;
    std::string compat;       // badge text, already localized
    int compat_level = 0;     // 0 verified, 1 expected, 2 experimental, 3 blocked
    std::string path;
    std::string state;
};

struct UiDownloadRow {
    std::string name;
    std::string detail;
    uint64_t done = 0;
    uint64_t total = 0;
    double speed_bps = 0;
    std::string state;
};

struct UiHubRow {
    std::string id;
    std::string meta;
    std::string badge;
    int badge_level = 0;
    std::string size_text;
    std::string license;
    std::string catalog_id;
    std::string preferred_file;
};

struct UiBenchmarkRow {
    std::string model;
    std::string quant;
    std::string backend;
    int threads = 4;
    double pp_tps = 0;
    double tg_tps = 0;
    std::string memory;
    std::string note;
};

struct UiLogRow {
    std::string time;
    std::string level;
    std::string message;
};

struct UiConnectorRow {
    std::string id;
    std::string name;
    std::string url;
    std::string preset;
    std::string status;
    bool enabled = false;
    bool has_token = false;
    size_t tool_count = 0;
    std::vector<std::string> tool_names;
};

struct UiWorkflowRow {
    std::string id;
    std::string name;
    std::string description;
    size_t step_count = 0;
};

struct UiPluginRow {
    std::string id;
    std::string repo;
    std::string name;
    std::string format;
    std::string description;
    size_t skills = 0;
    size_t mcp_servers = 0;
    bool has_bridge = false;
    bool enabled = true;
};

struct UiStat {
    std::string label;
    std::string value;
    std::string note;
    int tone = 0;  // 0 neutral, 1 accent, 2 success, 3 warn, 4 danger
};

struct UiState {
    Lang lang = Lang::En;
    std::string theme_name = "midnight";
    bool simple_mode = false;
    bool can_exit = false;
    bool exit_requested = false;
    bool activate_requested = false;
    bool autotune_requested = false;
    bool docked = false;
    std::string mode_label = "Handheld";
    Screen screen = Screen::Dashboard;
    int focus = 0;
    int selection = 0;
    float scroll = 0.0f;

    // Identity
    std::string app_version = "0.1.0";
    std::string device_name = "Nintendo Switch V1 (Erista)";
    std::string device_note = "Atmosphère / Horizon OS";
    bool hardware_measured = false;

    // Model / engine
    bool model_loaded = false;
    std::string model_name;
    std::string model_arch;
    std::string model_quant;
    std::string model_size_text;
    std::string model_path;
    int context = 0;
    int threads = 0;
    double pp_tps = 0.0;
    double tg_tps = 0.0;
    int prompt_tokens = 0;
    int generated_tokens = 0;
    double last_generation_s = 0.0;

    // Resources
    std::string ram_text = "—";
    std::string ram_free_text = "—";
    std::string storage_text = "—";
    std::string cpu_clock_text = "—";
    std::string temperature_text = "—";
    std::string backend_name = "CPU";
    std::string backend_detail = "ARM NEON / scalar fallback";
    std::string profile = "Balanced";

    // Content
    int setup_page = 0;
    std::string cloud_provider;
    std::string cloud_model;
    std::vector<UiChatMessage> cloud_chat;
    float cloud_scroll = 0;
    std::string library_category = "All";
    std::string autotune_summary;
    bool allow_unfiltered_hub = false;
    bool chatgpt_connected = false;
    bool github_connected = false;
    bool chat_delete_armed = false;
    const struct StudioRaster* image_preview = nullptr;
    std::string image_filename;
    size_t image_index = 0;
    size_t image_count = 0;
    std::vector<std::string> video_clips;
    size_t video_selection = 0;
    const struct StudioRaster* video_preview = nullptr;
    size_t video_frame_index = 0;
    size_t video_frame_count = 0;
    bool video_playing = false;
    std::string cinema_camera = "bullet_time";
    std::string cinema_look = "teal_orange";
    std::string cinema_scene = "cyber_grid";
    std::string cinema_last_avi;
    std::vector<std::string> audio_files;
    size_t audio_selection = 0;
    bool audio_playing = false;
    std::vector<float> audio_waveform_peaks;
    std::vector<std::string> doc_files;
    size_t doc_selection = 0;
    std::vector<std::string> artifact_files;
    bool viewer_open = false;
    float viewer_scroll = 0.0f;
    const struct RenderedDocument* viewer_doc = nullptr;
    std::vector<UiConnectorRow> connectors;
    size_t connector_selection = 0;
    bool use_builtin_keyboard = true;
    class VirtualKeyboard* vkb = nullptr;
    std::vector<std::string> memory_items;
    std::string persona = "agent";
    std::string compute_mode = "CPU";
    std::string kv_quant = "fp32";
    bool tools_enabled = true;
    bool memory_enabled = true;
    bool show_thinking = false;
    std::vector<UiChatMessage> chat;
    std::string chat_title;
    size_t chat_archived = 0;
    float chat_scroll = 0;
    std::vector<std::string> lora_files;
    size_t lora_selection = 0;
    std::string active_lora;
    std::vector<std::string> prompt_templates;
    size_t template_selection = 0;
    std::vector<UiWorkflowRow> workflows;
    size_t workflow_selection = 0;
    std::vector<UiPluginRow> plugins;
    size_t plugin_selection = 0;
    std::string composer = "Ask anything about this build...";
    std::vector<UiModelRow> models;
    std::vector<UiDownloadRow> downloads;
    std::vector<UiHubRow> hf_results;
    std::vector<UiHubRow> civitai_results;
    std::string hub_query;
    bool hub_files_open = false;
    std::string hub_title;
    std::vector<UiHubRow> hub_files;
    size_t library_selection = 0;
    std::string sandbox_source;
    std::string sandbox_output;
    std::vector<UiBenchmarkRow> benchmarks;
    std::vector<UiLogRow> logs;
    bool log_on_disk = false;
    std::vector<UiStat> dashboard_stats;
    std::vector<UiStat> hardware_stats;
    std::vector<UiStat> diagnostic_stats;
    std::vector<std::string> activities;

    // Capability flags (honest: only ever true when implemented and tested)
    bool online = false;
    bool api_running = false;      // the server is listening right now
    int api_port = 11434;
    bool api_lan = false;
    bool api_token_required = true;
    bool show_perf_hud = false;
    int battery_pct = -1;
    bool image_engine = false;
    bool video_engine = false;
    bool hub_configured = false;
    std::string notice;
    std::string notice_tone;  // info | warn | danger | success
    // Internal bookkeeping for notice expiry; set through tick_notice.
    std::string notice_seen;
    uint64_t notice_since_ns = 0;
    uint64_t notice_ttl_ns = 7000000000ULL;
    int tab = 0;
    int dialog = 0;  // 0 none, 1 help, 2 quit
};

struct InputState {
    float lx = 0.0f, ly = 0.0f;
    bool a = false, b = false, plus = false, minus = false;
    bool left = false, right = false, up = false, down = false;
    bool touch_down = false, touch_up = false;
    float touch_x = 0.0f, touch_y = 0.0f;
    bool l = false, r = false;
    bool x = false, y = false;
    bool zl = false, zr = false;
};

class UiRenderer {
public:
    UiRenderer(UiState& state, const Font& font);
    void render(Canvas& canvas);
    // Handles navigation for one input snapshot. Returns true when the state
    // changed and the UI needs a redraw.
    bool handle_input(const InputState& input, float width, float height);

private:
    float S(float v) const { return v * scale_; }
    Rect content_area() const;
    void draw_sidebar(Canvas& c);
    void draw_topbar(Canvas& c);
    Rect exit_button() const;
    void draw_screen(Canvas& c);

    void draw_dashboard(Canvas& c);
    void draw_setup(Canvas& c);
    void draw_chat(Canvas& c);
    void draw_image(Canvas& c);
    void draw_video(Canvas& c);
    void draw_audio(Canvas& c);
    void draw_tools(Canvas& c);
    void draw_connectors(Canvas& c);
    void draw_hub(Canvas& c, bool civitai);
    void draw_models(Canvas& c);
    void draw_downloads(Canvas& c);
    void draw_lora(Canvas& c);
    void draw_extensions(Canvas& c);
    void draw_hardware(Canvas& c);
    void draw_benchmarks(Canvas& c);
    void draw_settings(Canvas& c);
    void draw_logs(Canvas& c);
    void draw_diagnostics(Canvas& c);
    void draw_sandbox(Canvas& c);

    // Widgets
    void card(Canvas& c, Rect r, bool raised = false, bool interactive = false);
    void hline(Canvas& c, float x, float y, float w);
    void vline(Canvas& c, float x, float y, float h);
    float keycap(Canvas& c, float x, float cy, const std::string& cap, bool on_primary = false);
    void section_label(Canvas& c, Rect r, const std::string& text);
    void title(Canvas& c, Rect r, const std::string& text, float size);
    void badge(Canvas& c, Rect r, const std::string& text, int tone);
    void button(Canvas& c, Rect r, const std::string& text, bool primary, bool enabled = true);
    void progress(Canvas& c, Rect r, float t, Color color);
    void empty_state(Canvas& c, Rect r, const std::string& heading, const std::string& sub);
    void paragraph(Canvas& c, Rect r, const std::string& text, Color color, float size);
    void icon(Canvas& c, int id, Rect r, Color color);
    void chip(Canvas& c, Rect r, const std::string& text, bool active, bool small = false);
    void table_header(Canvas& c, Rect r, const std::vector<std::string>& cols, const std::vector<float>& weights);
    void status_dot(Canvas& c, float x, float y, Color color);

    std::string T(const char* en, const char* de) const { return translate_ui(state_.lang, en, de); }
    void draw_sidebar_item(Canvas& c, Rect r, int index, const char* label, int icon_id);

    UiState& state_;
    const Font& font_;
    Theme theme_;
    float scale_ = 1.0f;
    float width_ = 1280.0f;
    float height_ = 720.0f;
};

// Builds the sidebar entries (used by input navigation and tests).
void paint_brand_mark(Canvas& canvas, Rect box);
void paint_chat_background(Canvas& canvas, Rect box);

std::vector<Screen> visible_screens(const UiState& state);

// State assembly shared by the Switch app, the host `ui` command and tests.
struct UiStateInput {
    const HardwareProfile* hw = nullptr;
    const Paths* paths = nullptr;
    const Settings* settings = nullptr;
    const std::vector<UiModelRow>* installed_models = nullptr;
    Engine* engine = nullptr;
    bool api_running = false;  // from the live ApiServer, not from settings
    Screen screen = Screen::Dashboard;
    Lang lang = Lang::En;
    bool docked = false;
    std::string chat_prompt;
    int max_tokens = 64;
};

UiState build_ui_state(const UiStateInput& input);

// Expire a notice after its TTL. Call once per frame; returns true when the
// notice appeared, changed or was cleared, so the caller knows to redraw.
bool tick_notice(UiState& state, uint64_t now_ns);

// Renders one frame with the embedded font and writes a PNG (host only).
bool render_ui_png(UiState& state, int width, int height, const std::string& path, std::string* error = nullptr);
// Renders into an existing canvas (used by the Deko3D texture upload).
void render_ui_canvas(UiState& state, const Font& font, Canvas& canvas);

}  // namespace tn
