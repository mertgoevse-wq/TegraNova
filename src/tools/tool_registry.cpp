// Sandboxed tool registry, recursive-descent math parser, and workspace tools.
// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/tools.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "tn/autotuner.hpp"
#include "tn/cinema.hpp"
#include "tn/config.hpp"
#include "tn/dev_agent.hpp"
#include "tn/diag.hpp"
#include "tn/fs.hpp"
#include "tn/http.hpp"
#include "tn/json.hpp"
#include "tn/mcp.hpp"
#include "tn/media.hpp"
#include "tn/memory_store.hpp"
#include "tn/model_compiler.hpp"
#include "tn/pdf.hpp"
#include "tn/platform.hpp"
#include "tn/plugin_installer.hpp"
#include "tn/rag.hpp"
#include "tn/sandbox.hpp"
#include "tn/workflows.hpp"

namespace tn {
namespace {

std::string to_lower(std::string s) {
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s;
}

std::string trim_copy(std::string s) {
    auto is_sp = [](unsigned char c) { return std::isspace(c) != 0; };
    while (!s.empty() && is_sp(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && is_sp(static_cast<unsigned char>(s.back()))) s.pop_back();
    return s;
}

std::string sanitize_stem(const std::string& raw, const std::string& fallback) {
    std::string out;
    for (unsigned char ch : raw) {
        if (std::isalnum(ch) || ch == '-' || ch == '_' || ch == '.') out.push_back(static_cast<char>(ch));
        else if (ch == ' ') out.push_back('_');
    }
    while (!out.empty() && out.front() == '.') out.erase(out.begin());
    if (out.empty()) return fallback;
    if (out.size() > 64) out.resize(64);
    return out;
}

class MathParser {
public:
    explicit MathParser(const std::string& s) : src_(s) {}

    Result<double> parse() {
        auto val = parse_expr();
        if (!val.ok()) return val;
        skip_ws();
        if (pos_ != src_.size()) {
            return Result<double>::failure(Code::ParseError,
                                           std::string("Unexpected token near: ") + src_.substr(pos_, 16));
        }
        if (!std::isfinite(*val)) return Result<double>::failure(Code::InvalidArgument, "Result is not finite.");
        return val;
    }

private:
    void skip_ws() {
        while (pos_ < src_.size() && std::isspace(static_cast<unsigned char>(src_[pos_]))) ++pos_;
    }

    bool consume(char ch) {
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == ch) {
            ++pos_;
            return true;
        }
        return false;
    }

    Result<double> parse_expr() {
        auto lhs = parse_term();
        if (!lhs.ok()) return lhs;
        while (true) {
            if (consume('+')) {
                auto rhs = parse_term();
                if (!rhs.ok()) return rhs;
                *lhs += *rhs;
            } else if (consume('-')) {
                auto rhs = parse_term();
                if (!rhs.ok()) return rhs;
                *lhs -= *rhs;
            } else {
                break;
            }
        }
        return lhs;
    }

    Result<double> parse_term() {
        auto lhs = parse_power();
        if (!lhs.ok()) return lhs;
        while (true) {
            if (consume('*')) {
                auto rhs = parse_power();
                if (!rhs.ok()) return rhs;
                *lhs *= *rhs;
            } else if (consume('/')) {
                auto rhs = parse_power();
                if (!rhs.ok()) return rhs;
                if (*rhs == 0.0) return Result<double>::failure(Code::InvalidArgument, "Division by zero.");
                *lhs /= *rhs;
            } else if (consume('%')) {
                auto rhs = parse_power();
                if (!rhs.ok()) return rhs;
                if (*rhs == 0.0) return Result<double>::failure(Code::InvalidArgument, "Modulo by zero.");
                *lhs = std::fmod(*lhs, *rhs);
            } else {
                break;
            }
        }
        return lhs;
    }

    Result<double> parse_power() {
        auto base = parse_unary();
        if (!base.ok()) return base;
        if (consume('^')) {
            auto exp = parse_power();
            if (!exp.ok()) return exp;
            const double p = std::pow(*base, *exp);
            if (!std::isfinite(p)) return Result<double>::failure(Code::InvalidArgument, "Power overflow.");
            return Result<double>::success(p);
        }
        return base;
    }

    Result<double> parse_unary() {
        if (consume('+')) return parse_unary();
        if (consume('-')) {
            auto v = parse_unary();
            if (!v.ok()) return v;
            return Result<double>::success(-*v);
        }
        return parse_primary();
    }

    Result<double> parse_primary() {
        skip_ws();
        if (pos_ >= src_.size()) return Result<double>::failure(Code::ParseError, "Unexpected end of expression.");
        if (consume('(')) {
            auto inner = parse_expr();
            if (!inner.ok()) return inner;
            if (!consume(')')) return Result<double>::failure(Code::ParseError, "Missing closing ')'.");
            return inner;
        }
        const unsigned char ch = static_cast<unsigned char>(src_[pos_]);
        if (std::isdigit(ch) || ch == '.') {
            char* end = nullptr;
            const double v = std::strtod(src_.c_str() + pos_, &end);
            if (!end || end == src_.c_str() + pos_)
                return Result<double>::failure(Code::ParseError, "Invalid number.");
            pos_ = static_cast<size_t>(end - src_.c_str());
            return Result<double>::success(v);
        }
        if (std::isalpha(ch) || ch == '_') {
            const size_t start = pos_;
            while (pos_ < src_.size() &&
                   (std::isalnum(static_cast<unsigned char>(src_[pos_])) || src_[pos_] == '_')) {
                ++pos_;
            }
            const std::string ident = to_lower(src_.substr(start, pos_ - start));
            if (consume('(')) {
                std::vector<double> args;
                if (!consume(')')) {
                    while (true) {
                        auto arg = parse_expr();
                        if (!arg.ok()) return arg;
                        args.push_back(*arg);
                        if (consume(',')) continue;
                        if (consume(')')) break;
                        return Result<double>::failure(Code::ParseError, "Expected ',' or ')' in function call.");
                    }
                }
                return eval_fn(ident, args);
            }
            if (ident == "pi") return Result<double>::success(3.14159265358979323846);
            if (ident == "e") return Result<double>::success(2.71828182845904523536);
            if (ident == "tau") return Result<double>::success(6.28318530717958647692);
            return Result<double>::failure(Code::InvalidArgument, "Unknown identifier: " + ident);
        }
        return Result<double>::failure(Code::ParseError, "Unexpected character in math expression.");
    }

    Result<double> eval_fn(const std::string& fn, const std::vector<double>& args) const {
        auto need1 = [&]() -> bool { return args.size() == 1; };
        auto need2 = [&]() -> bool { return args.size() == 2; };
        if (fn == "sin" && need1()) return Result<double>::success(std::sin(args[0]));
        if (fn == "cos" && need1()) return Result<double>::success(std::cos(args[0]));
        if (fn == "tan" && need1()) return Result<double>::success(std::tan(args[0]));
        if (fn == "abs" && need1()) return Result<double>::success(std::fabs(args[0]));
        if (fn == "floor" && need1()) return Result<double>::success(std::floor(args[0]));
        if (fn == "ceil" && need1()) return Result<double>::success(std::ceil(args[0]));
        if (fn == "round" && need1()) return Result<double>::success(std::round(args[0]));
        if (fn == "sqrt" && need1()) {
            if (args[0] < 0.0) return Result<double>::failure(Code::InvalidArgument, "sqrt domain error.");
            return Result<double>::success(std::sqrt(args[0]));
        }
        if (fn == "ln" && need1()) {
            if (args[0] <= 0.0) return Result<double>::failure(Code::InvalidArgument, "ln domain error.");
            return Result<double>::success(std::log(args[0]));
        }
        if (fn == "log" && need1()) {
            if (args[0] <= 0.0) return Result<double>::failure(Code::InvalidArgument, "log domain error.");
            return Result<double>::success(std::log10(args[0]));
        }
        if (fn == "min" && need2()) return Result<double>::success(std::min(args[0], args[1]));
        if (fn == "max" && need2()) return Result<double>::success(std::max(args[0], args[1]));
        if (fn == "pow" && need2()) return Result<double>::success(std::pow(args[0], args[1]));
        return Result<double>::failure(Code::InvalidArgument, "Unsupported math function or argument count: " + fn);
    }

    std::string src_;
    size_t pos_ = 0;
};

Json make_schema(std::initializer_list<std::pair<const char*, const char*>> props,
                 std::initializer_list<const char*> req = {}) {
    Json s = Json::object();
    s["type"] = "object";
    Json p = Json::object();
    for (const auto& kv : props) {
        Json prop = Json::object();
        prop["type"] = kv.second;
        p[kv.first] = std::move(prop);
    }
    s["properties"] = std::move(p);
    if (req.size() > 0) {
        Json r = Json::array();
        for (const char* k : req) r.push_back(k);
        s["required"] = std::move(r);
    }
    s["additionalProperties"] = false;
    return s;
}

void search_workspace_recursive(const std::string& dir, const std::string& rel_prefix, const std::string& needle_lower,
                                int depth, std::vector<std::string>& hits) {
    if (depth > 4 || hits.size() >= 20) return;
    auto list = fs::list_dir(dir);
    if (!list.ok()) return;
    for (const auto& name : *list) {
        if (hits.size() >= 20) break;
        const std::string full = fs::join(dir, name);
        const std::string rel = rel_prefix.empty() ? name : (rel_prefix + "/" + name);
        if (fs::is_dir(full)) {
            search_workspace_recursive(full, rel, needle_lower, depth + 1, hits);
            continue;
        }
        if (to_lower(rel).find(needle_lower) != std::string::npos) {
            hits.push_back(rel + " (filename match)");
        }
        if (fs::file_size(full) <= 64 * 1024) {
            auto txt = fs::read_file(full);
            if (!txt.ok()) continue;
            size_t pos = 0;
            int line_no = 1;
            while (pos <= txt->size() && hits.size() < 20) {
                const size_t nl = txt->find('\n', pos);
                const std::string line =
                    (nl == std::string::npos) ? txt->substr(pos) : txt->substr(pos, nl - pos);
                if (to_lower(line).find(needle_lower) != std::string::npos) {
                    std::string snippet = line;
                    if (snippet.size() > 96) snippet.resize(96);
                    hits.push_back(rel + ":" + std::to_string(line_no) + ": " + snippet);
                }
                if (nl == std::string::npos) break;
                pos = nl + 1;
                ++line_no;
            }
        }
    }
}

}  // namespace

Result<std::string> resolve_sandbox_path(const std::string& base_dir, const std::string& relative) {
    using Out = Result<std::string>;
    if (base_dir.empty()) return Out::failure(Code::InvalidArgument, "Sandbox base directory is empty.");
    if (relative.empty() || relative.size() > 180)
        return Out::failure(Code::InvalidArgument, "Relative path must be 1-180 bytes.");
    if (relative.front() == '/' || relative.front() == '\\')
        return Out::failure(Code::Permission, "Absolute paths are forbidden in sandbox.");
    for (unsigned char ch : relative) {
        if (ch < 0x20 || ch == ':')
            return Out::failure(Code::Permission, "Path contains forbidden characters.");
    }
    std::string normalized = relative;
    std::replace(normalized.begin(), normalized.end(), '\\', '/');

    std::string out = base_dir;
    size_t pos = 0;
    int segments = 0;
    while (pos <= normalized.size()) {
        const size_t slash = normalized.find('/', pos);
        const std::string seg =
            (slash == std::string::npos) ? normalized.substr(pos) : normalized.substr(pos, slash - pos);
        if (seg == ".." || seg == ".")
            return Out::failure(Code::Permission, "Path traversal segments are forbidden.");
        if (!seg.empty()) {
            out = fs::join(out, seg);
            ++segments;
        }
        if (slash == std::string::npos) break;
        pos = slash + 1;
    }
    if (segments == 0) return Out::failure(Code::InvalidArgument, "Empty target path.");
    return Out::success(std::move(out));
}

Result<double> evaluate_math_expression(const std::string& expr) {
    if (expr.empty() || expr.size() > 512)
        return Result<double>::failure(Code::InvalidArgument, "Expression must be 1-512 chars.");
    MathParser parser(expr);
    return parser.parse();
}

ToolRegistry::ToolRegistry(const Paths& paths, MemoryStore* memory) : paths_(paths), memory_(memory) {
    register_defaults();
}

void ToolRegistry::set_mcp(McpManager* mcp, HttpTransport* http, const Credentials* creds) {
    mcp_ = mcp;
    mcp_http_ = http;
    mcp_creds_ = creds;
    refresh_mcp_specs();
}

void ToolRegistry::refresh_mcp_specs() {
    register_defaults();
    mcp_bindings_.clear();
    if (!mcp_) return;
    for (const auto& srv : mcp_->servers()) {
        if (!srv.enabled) continue;
        const std::string sid = sanitize_mcp_ident(srv.id);
        for (const auto& t : srv.cached_tools) {
            const std::string tid = sanitize_mcp_ident(t.name);
            if (sid.empty() || tid.empty()) continue;
            std::string full = "mcp_" + sid + "_" + tid;
            if (has_tool(full)) continue;
            ToolSpec spec = t;
            spec.name = full;
            spec.description = "[MCP:" + srv.id + "] " + t.description;
            specs_.push_back(std::move(spec));
            mcp_bindings_.push_back({full, srv.id, t.name});
        }
    }
}

void ToolRegistry::register_defaults() {
    specs_ = {
        {"generate_pdf", "Render Markdown text into a multi-page PDF 1.4 file under outputs/documents/.",
         make_schema({{"filename", "string"}, {"title", "string"}, {"markdown", "string"}}, {"markdown"})},
        {"generate_image",
         "Generate an offline procedural PNG (aurora, sunset, nebula, terrain, fractal, circuit, poster, chart, "
         "pixel_art).",
         make_schema({{"prompt", "string"}, {"preset", "string"}, {"width", "integer"}, {"height", "integer"}},
                     {"prompt"})},
        {"generate_video",
         "Generate an offline Stage-A GIF89a + PNG frame sequence under outputs/videos/.",
         make_schema({{"preset", "string"}, {"title", "string"}, {"source_image", "string"}, {"frames", "integer"},
                      {"fps", "integer"}})},
        {"generate_cinema_video",
         "Render Higgsfield-style offline Cinema video (.avi MJPEG + .gif + PNG) with virtual camera & LUT look.",
         make_schema({{"camera", "string"},
                      {"look", "string"},
                      {"scene", "string"},
                      {"title", "string"},
                      {"source_image", "string"},
                      {"end_image", "string"},
                      {"frames", "integer"},
                      {"fps", "integer"},
                      {"width", "integer"},
                      {"height", "integer"}})},
        {"generate_audio",
         "Synthesize an offline 16-bit WAV file (modes: melody, sfx, ambient, speech).",
         make_schema({{"mode", "string"}, {"content", "string"}, {"waveform", "string"}, {"duration_s", "number"}},
                     {"content"})},
        {"run_lua", "Execute a sandboxed Lua 5.4 script (no disk/network access, 1 MiB limit).",
         make_schema({{"code", "string"}}, {"code"})},
        {"calculate", "Evaluate a scientific mathematical expression accurately.",
         make_schema({{"expression", "string"}}, {"expression"})},
        {"workspace_list", "List files in workspace/ or outputs/.",
         make_schema({{"area", "string"}, {"subdir", "string"}})},
        {"workspace_read", "Read a UTF-8 text file inside workspace/ (max 16 KiB).",
         make_schema({{"path", "string"}}, {"path"})},
        {"workspace_write", "Write a text file atomically inside workspace/ (max 64 KiB).",
         make_schema({{"path", "string"}, {"content", "string"}}, {"path", "content"})},
        {"workspace_search", "Search text inside workspace/ files.",
         make_schema({{"query", "string"}}, {"query"})},
        {"memory_save", "Persist a concise fact in config/memory.json.",
         make_schema({{"key", "string"}, {"value", "string"}}, {"key", "value"})},
        {"memory_list", "List saved persistent user memories.", make_schema({})},
        {"memory_delete", "Delete a saved memory by key or id.", make_schema({{"key", "string"}}, {"key"})},
        {"save_artifact", "Save code, markdown, html, json, or csv under outputs/artifacts/.",
         make_schema({{"filename", "string"}, {"content", "string"}, {"kind", "string"}}, {"filename", "content"})},
        {"mcp_list_connectors", "List configured MCP connectors and cached external tools.", make_schema({})},
        {"chat_message_count", "Count messages in the active chat session.", make_schema({})},
        {"rag_index_rebuild", "Rebuild offline BM25 index over workspace, PDFs, artifacts, and chats.",
         make_schema({})},
        {"rag_query", "Search local BM25 knowledge base and return top ranked excerpts.",
         make_schema({{"query", "string"}, {"top_k", "integer"}}, {"query"})},
        {"list_workflows", "List built-in and custom multi-step automation workflows.", make_schema({})},
        {"run_workflow",
         "Run a multi-step offline workflow (cinema_trailer, research_report, code_lab, audio_pack, daily_snapshot).",
         make_schema({{"id", "string"}, {"input", "string"}}, {"id"})},
        {"compile_model",
         "Compile a GGUF model + hybrid CPU/GPU/RAM schedule to specialized GLSL, C++, or WebGPU WGSL.",
         make_schema({{"model_path", "string"}, {"target", "string"}, {"mode", "string"}, {"kv_quant", "string"}},
                     {"model_path"})},
        {"hardware_inspect",
         "Inspect CPU, GPU, RAM, storage, settings, AutoTuner state, and installed models on Switch/host.",
         make_schema({})},
        {"run_diagnostics",
         "Run platform diagnostics and save diagnostics/report.json.",
         make_schema({})},
        {"read_app_logs",
         "Read recent application log lines (tokens redacted).",
         make_schema({{"max_lines", "integer"}})},
        {"run_autotune",
         "Benchmark thread scaling, select optimal KV quant and Hybrid/Stream mode, and save settings.",
         make_schema({})},
        {"workspace_patch",
         "Apply an exact search-and-replace patch inside workspace/ with .bak backup.",
         make_schema({{"path", "string"}, {"find", "string"}, {"replace", "string"}}, {"path", "find"})},
        {"github_upload_file",
         "Commit and push a text file/patch to GitHub REST contents API using configured github_token.",
         make_schema({{"repo_path", "string"}, {"content", "string"}, {"commit_message", "string"},
                      {"repo", "string"}, {"branch", "string"}},
                     {"repo_path", "content"})},
        {"install_github_plugin",
         "Download and install a GitHub repository (MCP servers, Claude Code plugins, Codex AGENTS/TOML/skills, workflows, extensions, RAG) into TegraNova.",
         make_schema({{"url", "string"}, {"sync", "boolean"}}, {"url"})},
        {"list_plugins",
         "List installed GitHub plugins, formats, skills/commands, and MCP bridge notes.",
         make_schema({})},
        {"remove_plugin",
         "Uninstall an installed GitHub plugin and clean its MCP connectors/files.",
         make_schema({{"id", "string"}}, {"id"})},
        {"use_skill",
         "Load instructions from an installed Claude Code or Codex SKILL.md / command.",
         make_schema({{"name", "string"}, {"task", "string"}}, {"name"})},
    };
}

bool ToolRegistry::has_tool(const std::string& name) const {
    for (const auto& s : specs_) {
        if (s.name == name) return true;
    }
    return false;
}

ToolExecution ToolRegistry::execute(const std::string& name, const Json& args, size_t chat_message_count) {
    ToolExecution exec;
    exec.name = name;
    auto fail_exec = [&](const std::string& msg) {
        exec.ok = false;
        exec.output = msg;
        return exec;
    };

    if (name == "generate_pdf") {
        std::string raw_name = args["filename"].as_string("document.pdf");
        if (fs::extension(raw_name) != "pdf") raw_name += ".pdf";
        const std::string docs_dir = fs::join(paths_.outputs, "documents");
        auto resolved = resolve_sandbox_path(docs_dir, raw_name);
        if (!resolved.ok()) return fail_exec(resolved.status.message);
        PdfOptions opts;
        opts.title = args["title"].as_string("TegraNova Document");
        opts.subtitle = args["subtitle"].as_string("");
        const std::string markdown = args["markdown"].as_string("");
        auto res = write_pdf_file(*resolved, markdown, opts);
        if (!res.ok()) return fail_exec(res.status.message);
        exec.created_file = res->path;
        exec.data["path"] = res->path;
        exec.data["pages"] = res->pages;
        exec.data["bytes"] = res->bytes;
        exec.output = "PDF created: " + fs::basename(res->path) + " (" + std::to_string(res->pages) + " pages, " +
                      std::to_string(res->bytes) + " bytes)";
        return exec;
    }

    if (name == "generate_image") {
        ImageGenRequest req;
        req.prompt = args["prompt"].as_string("aurora");
        req.preset = args["preset"].as_string("auto");
        req.width = static_cast<int>(args["width"].as_int(512));
        req.height = static_cast<int>(args["height"].as_int(512));
        req.seed = args["seed"].as_uint(0);
        if (args["scene"].is_array()) req.scene = args["scene"];
        auto res = generate_local_image(paths_, req);
        if (!res.ok()) return fail_exec(res.status.message);
        exec.created_file = res->path;
        exec.data["path"] = res->path;
        exec.data["preset"] = res->preset;
        exec.data["width"] = res->width;
        exec.data["height"] = res->height;
        exec.output = "Image created: " + fs::basename(res->path) + " (" + res->preset + " " +
                      std::to_string(res->width) + "x" + std::to_string(res->height) + ")";
        return exec;
    }

    if (name == "generate_video") {
        VideoGenRequest req;
        req.preset = args["preset"].as_string("aurora");
        req.title = args["title"].as_string("TegraNova Clip");
        req.width = static_cast<int>(args["width"].as_int(320));
        req.height = static_cast<int>(args["height"].as_int(180));
        req.frames = static_cast<int>(args["frames"].as_int(24));
        req.fps = static_cast<int>(args["fps"].as_int(12));
        req.seed = args["seed"].as_uint(0);
        const std::string src_rel = args["source_image"].as_string("");
        if (!src_rel.empty()) {
            auto safe_img = resolve_sandbox_path(fs::join(paths_.outputs, "images"), src_rel);
            if (!safe_img.ok()) return fail_exec(safe_img.status.message);
            req.source_image = *safe_img;
        }
        auto res = generate_local_video(paths_, req);
        if (!res.ok()) return fail_exec(res.status.message);
        exec.created_file = res->gif_path;
        exec.data["gif_path"] = res->gif_path;
        exec.data["frames_dir"] = res->frames_dir;
        exec.data["frames"] = res->frames;
        exec.output = "Video created: " + fs::basename(res->gif_path) + " (" + std::to_string(res->frames) +
                      " frames @ " + std::to_string(res->fps) + " fps)";
        return exec;
    }

    if (name == "generate_cinema_video") {
        CinemaRequest req;
        req.camera = args["camera"].as_string("bullet_time");
        req.look = args["look"].as_string("teal_orange");
        req.scene = args["scene"].as_string("cyber_grid");
        req.title = args["title"].as_string("");
        req.subject = args["subject"].as_string("");
        req.action = args["action"].as_string("");
        req.width = static_cast<int>(args["width"].as_int(320));
        req.height = static_cast<int>(args["height"].as_int(180));
        req.frames = static_cast<int>(args["frames"].as_int(24));
        req.fps = static_cast<int>(args["fps"].as_int(12));
        req.lens_mm = static_cast<int>(args["lens_mm"].as_int(35));
        req.seed = args["seed"].as_uint(42);
        const std::string src_rel = args["source_image"].as_string("");
        if (!src_rel.empty()) {
            auto safe_img = resolve_sandbox_path(fs::join(paths_.outputs, "images"), src_rel);
            if (!safe_img.ok()) return fail_exec(safe_img.status.message);
            req.source_image = *safe_img;
        }
        const std::string end_rel = args["end_image"].as_string("");
        if (!end_rel.empty()) {
            auto safe_end = resolve_sandbox_path(fs::join(paths_.outputs, "images"), end_rel);
            if (!safe_end.ok()) return fail_exec(safe_end.status.message);
            req.end_image = *safe_end;
        }
        auto res = generate_cinema_video(req, paths_);
        if (!res.ok()) return fail_exec(res.status.message);
        exec.created_file = res->avi_path;
        exec.data["avi_path"] = res->avi_path;
        exec.data["gif_path"] = res->gif_path;
        exec.data["frames_dir"] = res->frames_dir;
        exec.data["frames"] = res->frame_count;
        exec.output = res->summary;
        return exec;
    }

    if (name == "generate_audio") {
        AudioGenRequest req;
        req.mode = args["mode"].as_string("melody");
        req.content = args["content"].as_string("C4 E4 G4 C5");
        req.waveform = args["waveform"].as_string("chiptune");
        req.bpm = static_cast<int>(args["bpm"].as_int(120));
        req.duration_s = args["duration_s"].as_double(2.5);
        req.sample_rate = static_cast<uint32_t>(args["sample_rate"].as_uint(44100));
        req.seed = args["seed"].as_uint(0);
        auto res = generate_local_audio(paths_, req);
        if (!res.ok()) return fail_exec(res.status.message);
        exec.created_file = res->path;
        exec.data["path"] = res->path;
        exec.data["mode"] = res->mode;
        exec.data["duration_s"] = res->duration_s;
        exec.output = "Audio created: " + fs::basename(res->path) + " (" + res->mode + ")";
        return exec;
    }

    if (name == "run_lua") {
        const std::string code = args["code"].as_string("");
        auto res = run_sandbox(code);
        if (!res.ok()) return fail_exec(res.status.message);
        exec.output = res->empty() ? std::string("(Lua finished with no output)") : *res;
        return exec;
    }

    if (name == "calculate") {
        const std::string expr = args["expression"].as_string("");
        auto res = evaluate_math_expression(expr);
        if (!res.ok()) return fail_exec(res.status.message);
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.12g", *res);
        exec.data["result"] = *res;
        exec.output = std::string(buf);
        return exec;
    }

    if (name == "workspace_list") {
        const std::string area = to_lower(args["area"].as_string("workspace"));
        const std::string subdir = args["subdir"].as_string("");
        const std::string base = (area == "outputs") ? paths_.outputs : fs::join(paths_.root, "workspace");
        Status mk = fs::ensure_dirs(base);
        if (!mk.ok()) return fail_exec(mk.message);
        std::string target = base;
        if (!subdir.empty()) {
            auto r = resolve_sandbox_path(base, subdir);
            if (!r.ok()) return fail_exec(r.status.message);
            target = *r;
        }
        auto list = fs::list_dir(target);
        if (!list.ok()) return fail_exec(list.status.message);
        if (list->empty()) {
            exec.output = "(empty directory)";
            return exec;
        }
        std::string joined;
        for (size_t i = 0; i < list->size() && i < 64; ++i) {
            if (i > 0) joined += "\n";
            joined += (*list)[i];
        }
        exec.output = std::move(joined);
        return exec;
    }

    if (name == "workspace_read") {
        const std::string ws = fs::join(paths_.root, "workspace");
        auto resolved = resolve_sandbox_path(ws, args["path"].as_string(""));
        if (!resolved.ok()) return fail_exec(resolved.status.message);
        if (!fs::exists(*resolved)) return fail_exec("File not found in workspace.");
        if (fs::file_size(*resolved) > 16 * 1024) return fail_exec("Workspace file exceeds 16 KiB read limit.");
        auto txt = fs::read_file(*resolved);
        if (!txt.ok()) return fail_exec(txt.status.message);
        exec.output = std::move(*txt);
        return exec;
    }

    if (name == "workspace_write") {
        const std::string ws = fs::join(paths_.root, "workspace");
        auto resolved = resolve_sandbox_path(ws, args["path"].as_string(""));
        if (!resolved.ok()) return fail_exec(resolved.status.message);
        const std::string content = args["content"].as_string("");
        if (content.size() > 64 * 1024) return fail_exec("Content exceeds 64 KiB write limit.");
        const Status mk = fs::ensure_dirs(fs::dirname(*resolved));
        if (!mk.ok()) return fail_exec(mk.message);
        const Status wr = fs::write_file_atomic(*resolved, content);
        if (!wr.ok()) return fail_exec(wr.message);
        exec.created_file = *resolved;
        exec.output = "Wrote " + std::to_string(content.size()) + " bytes to workspace/" + args["path"].as_string("");
        return exec;
    }

    if (name == "workspace_search") {
        const std::string query = args["query"].as_string("");
        if (query.empty()) return fail_exec("Search query cannot be empty.");
        const std::string ws = fs::join(paths_.root, "workspace");
        fs::ensure_dirs(ws);
        std::vector<std::string> hits;
        search_workspace_recursive(ws, "", to_lower(query), 0, hits);
        if (hits.empty()) {
            exec.output = "No matches in workspace/.";
            return exec;
        }
        std::string out;
        for (size_t i = 0; i < hits.size(); ++i) {
            if (i > 0) out += "\n";
            out += hits[i];
        }
        exec.output = std::move(out);
        return exec;
    }

    if (name == "memory_save") {
        if (!memory_) return fail_exec("Memory store unavailable.");
        const Status st = memory_->upsert(args["key"].as_string(""), args["value"].as_string(""));
        if (!st.ok()) return fail_exec(st.message);
        exec.output = "Saved memory '" + args["key"].as_string("") + "'.";
        return exec;
    }

    if (name == "memory_list") {
        if (!memory_) return fail_exec("Memory store unavailable.");
        if (memory_->entries().empty()) {
            exec.output = "No saved memories.";
            return exec;
        }
        exec.output = memory_->format_for_prompt();
        return exec;
    }

    if (name == "memory_delete") {
        if (!memory_) return fail_exec("Memory store unavailable.");
        const std::string key = args["key"].as_string("");
        if (!memory_->remove(key)) return fail_exec("Memory not found: " + key);
        exec.output = "Deleted memory '" + key + "'.";
        return exec;
    }

    if (name == "save_artifact") {
        const std::string dir = fs::join(paths_.outputs, "artifacts");
        const std::string raw = sanitize_stem(args["filename"].as_string("artifact.txt"), "artifact.txt");
        auto resolved = resolve_sandbox_path(dir, raw);
        if (!resolved.ok()) return fail_exec(resolved.status.message);
        const std::string content = args["content"].as_string("");
        if (content.size() > 128 * 1024) return fail_exec("Artifact exceeds 128 KiB limit.");
        const Status mk = fs::ensure_dirs(dir);
        if (!mk.ok()) return fail_exec(mk.message);
        const Status wr = fs::write_file_atomic(*resolved, content);
        if (!wr.ok()) return fail_exec(wr.message);
        exec.created_file = *resolved;
        exec.data["kind"] = args["kind"].as_string("text");
        exec.output = "Artifact saved: " + fs::basename(*resolved) + " (" + std::to_string(content.size()) + " bytes)";
        return exec;
    }

    if (name == "mcp_list_connectors") {
        if (!mcp_) {
            exec.output = "MCP Manager not attached.";
            return exec;
        }
        exec.output = mcp_->summary();
        return exec;
    }

    if (name == "chat_message_count") {
        exec.output = std::to_string(chat_message_count);
        exec.data["count"] = static_cast<uint64_t>(chat_message_count);
        return exec;
    }

    if (name == "rag_index_rebuild") {
        RagIndex idx;
        RagStats stats;
        const Status st = idx.rebuild(paths_, &stats);
        if (!st.ok()) return fail_exec(st.message);
        const std::string idx_path = fs::join(paths_.cache, "rag_index.json");
        const Status sv = idx.save(idx_path);
        if (!sv.ok()) return fail_exec(sv.message);
        exec.data["documents"] = static_cast<uint64_t>(stats.documents);
        exec.data["chunks"] = static_cast<uint64_t>(stats.chunks);
        exec.data["indexed_bytes"] = stats.indexed_bytes;
        exec.data["index_path"] = idx_path;
        exec.output = "Indexed " + std::to_string(stats.documents) + " files (" + std::to_string(stats.chunks) +
                      " chunks, " + std::to_string(stats.indexed_bytes) + " bytes).";
        return exec;
    }

    if (name == "rag_query") {
        const std::string query = trim_copy(args["query"].as_string(""));
        if (query.empty()) return fail_exec("rag_query requires a non-empty 'query'.");
        const int64_t raw_k = args["top_k"].as_int(4);
        const size_t top_k = static_cast<size_t>(std::max<int64_t>(1, std::min<int64_t>(12, raw_k)));

        RagIndex idx;
        const std::string idx_path = fs::join(paths_.cache, "rag_index.json");
        if (!idx.load(idx_path).ok() || idx.chunk_count() == 0) {
            RagStats stats;
            const Status rb = idx.rebuild(paths_, &stats);
            if (!rb.ok()) return fail_exec(rb.message);
            idx.save(idx_path);
        }

        const auto hits = idx.query(query, top_k);
        Json arr = Json::array();
        for (const auto& h : hits) {
            Json hj = Json::object();
            hj["source"] = h.source;
            hj["line"] = static_cast<uint64_t>(h.line);
            hj["score"] = h.score;
            hj["snippet"] = h.snippet;
            arr.push_back(std::move(hj));
        }
        exec.data["hits"] = std::move(arr);
        exec.data["count"] = static_cast<uint64_t>(hits.size());
        exec.output = hits.empty() ? ("No matching chunks found for '" + query + "'.")
                                   : RagIndex::format_context(hits, 900);
        return exec;
    }

    if (name == "list_workflows") {
        WorkflowManager wf;
        const Status st = wf.load(fs::join(paths_.root, "workflows"));
        if (!st.ok()) return fail_exec(st.message);
        Json arr = Json::array();
        for (const auto& item : wf.workflows()) {
            Json wj = Json::object();
            wj["id"] = item.id;
            wj["name"] = item.name;
            wj["description"] = item.description;
            wj["builtin"] = item.builtin;
            wj["steps"] = static_cast<uint64_t>(item.steps.size());
            arr.push_back(std::move(wj));
        }
        exec.data["workflows"] = std::move(arr);
        exec.output = wf.summary();
        return exec;
    }

    if (name == "run_workflow") {
        const std::string wf_id = trim_copy(args["id"].as_string(""));
        if (wf_id.empty()) return fail_exec("run_workflow requires 'id'.");
        const std::string input = args["input"].as_string("");
        const std::string wf_dir = fs::join(paths_.root, "workflows");

        WorkflowManager wf;
        const Status st = wf.load(wf_dir);
        if (!st.ok()) return fail_exec(st.message);

        const WorkflowRunResult rr = wf.run(wf_id, input, *this, fs::join(wf_dir, "last_run.json"));
        exec.ok = rr.ok;
        exec.output = rr.summary;
        if (!rr.created_files.empty()) {
            exec.created_file = rr.created_files.back();
            exec.output += "\nFiles:";
            for (const auto& f : rr.created_files) exec.output += "\n- " + f;
        }
        Json files = Json::array();
        for (const auto& f : rr.created_files) files.push_back(f);
        exec.data["workflow_id"] = rr.workflow_id;
        exec.data["created_files"] = std::move(files);
        exec.data["total_ms"] = rr.total_ms;
        return exec;
    }

    if (name == "compile_model") {
        const std::string raw_path = trim_copy(args["model_path"].as_string(""));
        if (raw_path.empty()) return fail_exec("compile_model requires 'model_path'.");

        Result<std::string> resolved = resolve_sandbox_path(fs::join(paths_.models, "llm"), raw_path);
        if (!resolved.ok() || !fs::exists(*resolved)) {
            resolved = resolve_sandbox_path(paths_.models, raw_path);
        }
        if (!resolved.ok() || !fs::exists(*resolved)) {
            resolved = resolve_sandbox_path(paths_.root, raw_path);
        }
        if (!resolved.ok()) return fail_exec(resolved.status.message);
        if (!fs::exists(*resolved)) return fail_exec("Model file not found inside sandbox: " + raw_path);

        CompileOptions co;
        co.target = parse_compile_target(args["target"].as_string("glsl"));
        co.mode = parse_compute_mode(args["mode"].as_string("hybrid_stream"));
        co.kv_quant = parse_kv_quant(args["kv_quant"].as_string("q8_0"));
        co.output_dir = fs::join(fs::join(paths_.outputs, "compiled"), fs::stem(*resolved));

        auto res = compile_model_target(*resolved, co);
        if (!res.ok()) return fail_exec(res.status.message);
        exec.created_file = res->plan_json_path;
        exec.output = res->summary + "\nBuild: " + res->build_command;
        Json files = Json::array();
        for (const auto& f : res->emitted_files) files.push_back(f);
        exec.data["emitted_files"] = std::move(files);
        exec.data["target"] = compile_target_name(co.target);
        return exec;
    }

    if (name == "hardware_inspect") {
        auto info = dev_hardware_inspect(paths_);
        if (!info.ok()) return fail_exec(info.status.message);
        exec.data = *info;
        exec.output = info->dump(2);
        return exec;
    }

    if (name == "run_diagnostics") {
        auto platform = create_platform();
        const HardwareProfile hw = platform->detect();
        const DiagReport rep = collect_diagnostics(hw, "tegranova-runtime");
        const std::string out_path = fs::join(paths_.diagnostics, "report.json");
        const Status st = rep.write(out_path);
        if (!st.ok()) return fail_exec(st.message);
        exec.created_file = out_path;
        exec.data = rep.to_json();
        exec.output = rep.to_text();
        return exec;
    }

    if (name == "read_app_logs") {
        const size_t max_lines = static_cast<size_t>(std::max<int64_t>(5, args["max_lines"].as_int(80)));
        auto res = dev_read_logs(paths_, max_lines);
        if (!res.ok()) return fail_exec(res.status.message);
        exec.output = std::move(*res);
        return exec;
    }

    if (name == "run_autotune") {
        auto platform = create_platform();
        const HardwareProfile hw = platform->detect();
        Settings settings;
        settings.load(fs::join(paths_.config, "settings.json"));
        auto res = AutoTuner::run(paths_, hw, settings);
        if (!res.ok()) return fail_exec(res.status.message);
        AutoTuner::apply(settings, *res);
        settings.save(fs::join(paths_.config, "settings.json"));
        exec.created_file = fs::join(paths_.config, "autotuner.json");
        exec.data = res->to_json();
        exec.output = "AutoTuner optimized settings: " + res->summary;
        return exec;
    }

    if (name == "workspace_patch") {
        const std::string rel = args["path"].as_string("");
        const std::string find_str = args["find"].as_string("");
        const std::string rep_str = args["replace"].as_string("");
        auto res = dev_workspace_patch(paths_, rel, find_str, rep_str);
        if (!res.ok()) return fail_exec(res.status.message);
        exec.output = std::move(*res);
        return exec;
    }

    if (name == "github_upload_file") {
        Credentials local_creds;
        if (!mcp_creds_) local_creds.load(fs::join(paths_.config, "credentials.json"));
        const Credentials& creds = mcp_creds_ ? *mcp_creds_ : local_creds;
        std::unique_ptr<HttpTransport> owned_http;
        HttpTransport* http = mcp_http_;
        if (!http) {
            owned_http = make_http_transport();
            http = owned_http.get();
        }
        const std::string repo = args["repo"].as_string("").empty() ? creds.github_repo : args["repo"].as_string("");
        const std::string branch =
            args["branch"].as_string("").empty() ? creds.github_branch : args["branch"].as_string("");
        const std::string repo_path = args["repo_path"].as_string("");
        const std::string content = args["content"].as_string("");
        const std::string msg = args["commit_message"].as_string("tegranova: patch via agent");
        auto res = dev_github_upload(*http, creds.github_token, repo, branch, repo_path, content, msg);
        if (!res.ok()) return fail_exec(res.status.message);
        exec.data["repo"] = res->repo;
        exec.data["path"] = res->path;
        exec.data["branch"] = res->branch;
        exec.data["commit_sha"] = res->commit_sha;
        exec.data["html_url"] = res->html_url;
        exec.output = "Committed " + res->repo + "/" + res->path + " @ " + res->commit_sha;
        return exec;
    }
    if (name == "install_github_plugin") {
        const std::string url = args["url"].as_string("");
        if (url.empty()) return fail_exec("Specify a GitHub URL or owner/repo.");
        const bool sync = args.contains("sync") ? args["sync"].as_bool(true) : true;
        Credentials creds;
        if (mcp_creds_) creds = *mcp_creds_;
        else creds.load(fs::join(paths_.config, "credentials.json"));
        std::unique_ptr<HttpTransport> owned_http;
        HttpTransport* http = mcp_http_;
        if (!http) {
            owned_http = make_http_transport();
            http = owned_http.get();
        }
        auto rep = install_github_plugin(paths_, *http, creds, url, nullptr, mcp_, this, sync);
        if (!rep.ok()) return fail_exec(rep.status.message);
        exec.data["plugin_id"] = rep->plugin.id;
        exec.data["repo"] = rep->plugin.repo;
        exec.data["format"] = rep->plugin.format;
        exec.data["remote_mcp_registered"] = static_cast<int64_t>(rep->remote_mcp_registered);
        exec.data["stdio_mcp_registered"] = static_cast<int64_t>(rep->stdio_mcp_registered);
        exec.data["skills_installed"] = static_cast<int64_t>(rep->skills_installed);
        exec.data["workflows_installed"] = static_cast<int64_t>(rep->workflows_installed);
        exec.data["extensions_installed"] = static_cast<int64_t>(rep->extensions_installed);
        exec.data["bridge_ps1"] = rep->plugin.bridge_ps1;
        exec.output = rep->summary;
        return exec;
    }
    if (name == "list_plugins") {
        PluginRegistry preg(fs::join(paths_.config, "plugins.json"));
        preg.load();
        const auto& list = preg.plugins();
        Json arr = Json::array();
        std::string out = "Installed plugins (" + std::to_string(list.size()) + "):";
        for (const auto& p : list) {
            out += "\n- " + p.id + " (" + p.repo + ", " + p.format + ", " +
                   (p.enabled ? "enabled" : "disabled") + ", skills=" + std::to_string(p.skills.size()) + ")";
            Json item = Json::object();
            item["id"] = p.id;
            item["repo"] = p.repo;
            item["format"] = p.format;
            item["enabled"] = p.enabled;
            item["skills"] = static_cast<int64_t>(p.skills.size());
            arr.push_back(std::move(item));
        }
        if (list.empty()) out += "\n(none installed; use install_github_plugin or /install <github_url>)";
        exec.data["plugins"] = std::move(arr);
        exec.output = std::move(out);
        return exec;
    }
    if (name == "remove_plugin") {
        const std::string id = args["id"].as_string("");
        if (id.empty()) return fail_exec("Specify plugin id.");
        PluginRegistry preg(fs::join(paths_.config, "plugins.json"));
        preg.load();
        const Status st = preg.remove(id, mcp_, true);
        if (!st.ok()) return fail_exec(st.message);
        if (mcp_) refresh_mcp_specs();
        exec.output = "Removed plugin '" + id + "'.";
        return exec;
    }
    if (name == "use_skill") {
        const std::string skill_name = args["name"].as_string("");
        const std::string task = args["task"].as_string("");
        PluginRegistry preg(fs::join(paths_.config, "plugins.json"));
        preg.load();
        const auto* sk = preg.find_skill(skill_name);
        if (!sk) return fail_exec("Installed skill not found: " + skill_name);
        auto body = preg.load_skill_body(skill_name);
        if (!body.ok()) return fail_exec(body.status.message);
        exec.data["skill"] = sk->name;
        exec.data["plugin_id"] = sk->plugin_id;
        exec.output = "[Skill: " + sk->name + " (" + sk->plugin_id + ")]\n" + *body;
        if (!task.empty()) exec.output += "\n\nTask context: " + task;
        return exec;
    }

    for (const auto& b : mcp_bindings_) {
        if (b.full_name == name) {
            if (!mcp_ || !mcp_http_) return fail_exec("MCP HTTP transport unavailable (offline).");
            Credentials empty_creds;
            const Credentials& c = mcp_creds_ ? *mcp_creds_ : empty_creds;
            auto res = mcp_->call_tool(b.server_id, b.tool_name, args, *mcp_http_, c);
            if (!res.ok()) return fail_exec(res.status.message);
            exec.output = std::move(*res);
            exec.data["mcp_server"] = b.server_id;
            exec.data["mcp_tool"] = b.tool_name;
            return exec;
        }
    }

    return fail_exec("Unknown tool: " + name);
}

Json ToolRegistry::openai_tools_schema() const {
    Json tools = Json::array();
    for (const auto& s : specs_) {
        Json fn = Json::object();
        fn["name"] = s.name;
        fn["description"] = s.description;
        fn["parameters"] = s.parameters_schema;
        Json tool = Json::object();
        tool["type"] = "function";
        tool["function"] = std::move(fn);
        tools.push_back(std::move(tool));
    }
    return tools;
}

std::string ToolRegistry::compact_prompt_catalog() const {
    std::string out =
        "Tools (use <tool_call>{\"name\":\"...\",\"arguments\":{...}}</tool_call>):\n"
        "generate_pdf(filename,title,markdown)\n"
        "generate_image(prompt,preset)\n"
        "generate_video(preset,title,frames,fps)\n"
        "generate_cinema_video(camera,look,scene,title,frames,fps)\n"
        "generate_audio(mode,content,duration_s)\n"
        "run_lua(code)\n"
        "calculate(expression)\n"
        "workspace_list(area,subdir)\n"
        "workspace_read(path)\n"
        "workspace_write(path,content)\n"
        "workspace_search(query)\n"
        "memory_save(key,value)\n"
        "memory_list()\n"
        "memory_delete(key)\n"
        "save_artifact(filename,content,kind)\n"
        "mcp_list_connectors()\n"
        "rag_index_rebuild()\n"
        "rag_query(query,top_k)\n"
        "list_workflows()\n"
        "run_workflow(id,input)\n"
        "compile_model(model_path,target,mode,kv_quant)\n"
        "hardware_inspect()\n"
        "run_diagnostics()\n"
        "read_app_logs(max_lines)\n"
        "run_autotune()\n"
        "workspace_patch(path,find,replace)\n"
        "github_upload_file(repo_path,content,commit_message)\n"
        "install_github_plugin(url,sync)\n"
        "list_plugins()\n"
        "remove_plugin(id)\n"
        "use_skill(name,task)";
    for (size_t i = 0; i < mcp_bindings_.size() && i < 12; ++i) {
        out += "\n" + mcp_bindings_[i].full_name + "(...)";
    }
    return out;
}

Status MemoryStore::load(const std::string& path) {
    path_ = path;
    entries_.clear();
    if (!fs::exists(path)) return Status::success();
    auto parsed = Json::parse_file(path);
    if (!parsed.ok()) return parsed.status;
    const Json& arr = (*parsed)["entries"];
    if (!arr.is_array()) return Status::success();
    for (size_t i = 0; i < arr.size() && entries_.size() < kMaxEntries; ++i) {
        const Json& item = arr[i];
        MemoryEntry e;
        e.id = item["id"].as_string("");
        e.key = trim_copy(item["key"].as_string(""));
        e.value = trim_copy(item["value"].as_string(""));
        e.updated_at = item["updated_at"].as_string("");
        if (!e.key.empty() && !e.value.empty()) {
            if (e.id.empty()) e.id = "mem_" + std::to_string(entries_.size() + 1);
            if (e.value.size() > kMaxValueBytes) e.value.resize(kMaxValueBytes);
            entries_.push_back(std::move(e));
        }
    }
    return Status::success();
}

Status MemoryStore::save(const std::string& path) const {
    if (path.empty()) return Status(Code::InvalidArgument, "Memory store path is empty.");
    const std::string dir = fs::dirname(path);
    if (!dir.empty()) {
        const Status mk = fs::ensure_dirs(dir);
        if (!mk.ok()) return mk;
    }
    Json root = Json::object();
    root["schema"] = 1;
    Json arr = Json::array();
    for (const auto& e : entries_) {
        Json item = Json::object();
        item["id"] = e.id;
        item["key"] = e.key;
        item["value"] = e.value;
        item["updated_at"] = e.updated_at;
        arr.push_back(std::move(item));
    }
    root["entries"] = std::move(arr);
    return root.write_file(path, 2);
}

Status MemoryStore::upsert(const std::string& key, const std::string& value) {
    std::string clean_key = trim_copy(key);
    std::string clean_val = trim_copy(value);
    if (clean_key.empty() || clean_val.empty())
        return Status(Code::InvalidArgument, "Memory key and value must not be empty.");
    if (clean_key.size() > kMaxKeyBytes) clean_key.resize(kMaxKeyBytes);
    if (clean_val.size() > kMaxValueBytes) clean_val.resize(kMaxValueBytes);

    const std::string lk = to_lower(clean_key);
    const std::string now = Clock::iso8601_now();
    for (auto& e : entries_) {
        if (to_lower(e.key) == lk) {
            e.key = clean_key;
            e.value = clean_val;
            e.updated_at = now;
            return path_.empty() ? Status::success() : save(path_);
        }
    }
    if (entries_.size() >= kMaxEntries) entries_.erase(entries_.begin());
    MemoryEntry added;
    added.id = "mem_" + std::to_string(Clock::monotonic_ns() % 1000000ULL) + "_" + std::to_string(entries_.size() + 1);
    added.key = std::move(clean_key);
    added.value = std::move(clean_val);
    added.updated_at = now;
    entries_.push_back(std::move(added));
    return path_.empty() ? Status::success() : save(path_);
}

bool MemoryStore::remove(const std::string& key_or_id) {
    const std::string target = to_lower(trim_copy(key_or_id));
    if (target.empty()) return false;
    const auto before = entries_.size();
    entries_.erase(std::remove_if(entries_.begin(), entries_.end(),
                                  [&](const MemoryEntry& e) {
                                      return to_lower(e.key) == target || to_lower(e.id) == target;
                                  }),
                   entries_.end());
    if (entries_.size() == before) return false;
    if (!path_.empty()) save(path_);
    return true;
}

void MemoryStore::clear() {
    entries_.clear();
    if (!path_.empty()) save(path_);
}

std::string MemoryStore::format_for_prompt() const {
    if (entries_.empty()) return {};
    std::string out = "Memory:\n";
    for (const auto& e : entries_) {
        const std::string line = "- " + e.key + ": " + e.value + "\n";
        if (out.size() + line.size() > 1100) break;
        out += line;
    }
    return out;
}

}  // namespace tn
