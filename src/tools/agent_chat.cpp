// Personas, thinking parser, local <tool_call> parser and slash command dispatcher.
// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/agent.hpp"

#include <algorithm>
#include <cctype>
#include <string>
#include <vector>

#include "tn/chat.hpp"
#include "tn/diag.hpp"
#include "tn/fs.hpp"
#include "tn/mcp.hpp"
#include "tn/pdf.hpp"
#include "tn/platform.hpp"
#include "tn/plugin_installer.hpp"
#include "tn/rag.hpp"
#include "tn/safety.hpp"
#include "tn/workflows.hpp"

namespace tn {
namespace {

std::string trim_copy(std::string s) {
    auto is_sp = [](unsigned char c) { return std::isspace(c) != 0; };
    while (!s.empty() && is_sp(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && is_sp(static_cast<unsigned char>(s.back()))) s.pop_back();
    return s;
}

std::string to_lower(std::string s) {
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s;
}

void split_first_word(const std::string& input, std::string* head, std::string* rest) {
    const std::string t = trim_copy(input);
    const size_t sp = t.find_first_of(" \t\r\n");
    if (sp == std::string::npos) {
        *head = t;
        *rest = "";
    } else {
        *head = t.substr(0, sp);
        *rest = trim_copy(t.substr(sp + 1));
    }
}

void parse_tool_json_block(const std::string& json_text, std::vector<ParsedToolCall>& out) {
    const auto parsed = Json::parse(trim_copy(json_text));
    if (!parsed.ok() || !parsed->is_object()) return;
    const std::string name = (*parsed)["name"].as_string("");
    if (name.empty()) return;
    ParsedToolCall call;
    call.name = name;
    if ((*parsed)["arguments"].is_object()) {
        call.arguments = (*parsed)["arguments"];
    } else if ((*parsed)["arguments"].is_string()) {
        auto inner = Json::parse((*parsed)["arguments"].as_string(""));
        if (inner.ok() && inner->is_object()) call.arguments = std::move(*inner);
    }
    out.push_back(std::move(call));
}

}  // namespace

const std::vector<std::string>& persona_list() {
    static const std::vector<std::string> kPersonas = {"agent", "default", "coder", "planner", "creative", "fast"};
    return kPersonas;
}

std::string next_persona(const std::string& current) {
    const auto& list = persona_list();
    for (size_t i = 0; i < list.size(); ++i) {
        if (list[i] == current) return list[(i + 1) % list.size()];
    }
    return list.front();
}

std::string persona_system_prompt(const std::string& persona, bool tools_enabled, const std::string& memory_prompt,
                                  const std::string& tool_catalog) {
    std::string base;
    if (persona == "coder") {
        base = "You are TegraNova Coder on Nintendo Switch. Write clean, concise C++17, Python, or fenced Lua 5.4 code.";
    } else if (persona == "planner") {
        base = "You are TegraNova Planner. Break tasks into concise numbered steps with clear risks and acceptance checks.";
    } else if (persona == "creative") {
        base = "You are TegraNova Creative Studio. Craft vivid prompts, markdown reports, procedural scenes, and melodies.";
    } else if (persona == "fast") {
        base = "Answer directly in the fewest accurate words possible.";
    } else if (persona == "default") {
        base = "You are TegraNova, a helpful offline AI assistant running on Nintendo Switch.";
    } else {
        base = "You are TegraNova Agent on Nintendo Switch. Be concise, accurate, and use tools only when needed.";
    }

    if (!memory_prompt.empty()) base += "\n\n" + memory_prompt;
    if (tools_enabled && !tool_catalog.empty() && persona != "fast") {
        base += "\n\n" + tool_catalog;
    }
    return base;
}

ParsedAssistantMessage split_thinking_message(const std::string& text) {
    ParsedAssistantMessage out;
    constexpr char open_tag[] = "<think>";
    constexpr char close_tag[] = "</think>";
    const size_t open = text.find(open_tag);
    if (open == std::string::npos) {
        out.answer = text;
        return out;
    }
    const size_t body_start = open + sizeof(open_tag) - 1;
    const size_t close = text.find(close_tag, body_start);
    if (close == std::string::npos) {
        out.has_thought = true;
        out.thought = trim_copy(text.substr(body_start));
        out.answer = trim_copy(text.substr(0, open));
        return out;
    }
    out.thought = trim_copy(text.substr(body_start, close - body_start));
    out.has_thought = !out.thought.empty();
    const std::string before = trim_copy(text.substr(0, open));
    const std::string after = trim_copy(text.substr(close + sizeof(close_tag) - 1));
    if (before.empty()) out.answer = after;
    else if (after.empty()) out.answer = before;
    else out.answer = before + "\n" + after;
    return out;
}

std::vector<ParsedToolCall> extract_local_tool_calls(const std::string& text) {
    std::vector<ParsedToolCall> calls;
    size_t pos = 0;
    while (calls.size() < 4 && pos < text.size()) {
        const size_t open = text.find("<tool_call>", pos);
        if (open == std::string::npos) break;
        const size_t start = open + 11;
        const size_t close = text.find("</tool_call>", start);
        if (close == std::string::npos) break;
        parse_tool_json_block(text.substr(start, close - start), calls);
        pos = close + 12;
    }

    pos = 0;
    while (calls.size() < 4 && pos < text.size()) {
        const size_t open = text.find("```tool_call", pos);
        if (open == std::string::npos) break;
        const size_t nl = text.find('\n', open + 12);
        if (nl == std::string::npos) break;
        const size_t close = text.find("```", nl + 1);
        if (close == std::string::npos) break;
        parse_tool_json_block(text.substr(nl + 1, close - (nl + 1)), calls);
        pos = close + 3;
    }
    return calls;
}

SlashResult dispatch_slash_command(const std::string& input, const Paths& paths, ToolRegistry& registry,
                                   MemoryStore& memory,
                                   const std::vector<std::pair<std::string, std::string>>& chat_history,
                                   std::string* active_persona) {
    SlashResult res;
    const std::string trimmed = trim_copy(input);
    if (trimmed.empty()) return res;

    GithubRepoRef detected_ref;
    if (trimmed[0] != '/' && detect_github_install_intent(trimmed, &detected_ref)) {
        res.handled = true;
        Json args = Json::object();
        args["url"] = detected_ref.html_url();
        args["sync"] = true;
        const auto exec = registry.execute("install_github_plugin", args, chat_history.size());
        res.response_text = exec.ok ? exec.output : ("GitHub plugin install failed: " + exec.output);
        res.reload_runtime = exec.ok;
        res.notice = exec.ok ? ("Installed plugin: " + detected_ref.full_name()) : res.response_text;
        return res;
    }

    if (trimmed[0] != '/') return res;

    std::string cmd;
    std::string arg;
    split_first_word(trimmed, &cmd, &arg);
    cmd = to_lower(cmd);
    res.handled = true;

    if (cmd == "/help") {
        res.response_text =
            "Slash commands:\n"
            "/pdf <markdown>  - Create PDF in outputs/documents/\n"
            "/pdf-chat        - Export current chat to PDF\n"
            "/md-chat         - Export current chat to Markdown\n"
            "/img <prompt>    - Generate offline procedural PNG\n"
            "/vid <preset>    - Generate Stage-A GIF + PNG frames\n"
            "/cinema <cam> [look] [title] - Render offline Cinema AVI + GIF\n"
            "/audio <mode>    - Generate WAV (melody|sfx|ambient|speech)\n"
            "/lua <code>      - Run sandboxed Lua 5.4\n"
            "/calc <expr>     - Evaluate scientific math\n"
            "/remember <k> <v> | /memory | /forget <k>\n"
            "/ls | /read <p> | /write <p> <txt> | /artifact <f> <txt>\n"
            "/persona [name]  - Switch persona (agent/coder/planner/creative/fast)\n"
            "/plan <goal>     - Draft structured step-by-step plan via LLM\n"
            "/mcp [list|add|enable|disable|sync|call] - Manage & run MCP connectors\n"
            "/tools           - List all active agent tools\n"
            "/reindex         - Rebuild offline BM25 RAG index\n"
            "/rag <query>     - Search local knowledge base excerpts\n"
            "/ask <question>  - Grounded LLM prompt with top RAG context\n"
            "/workflow [...]  - List or run offline multi-step workflows\n"
            "/install <url>   - Install GitHub MCP / Claude / Codex plugin repo\n"
            "/plugin [list|enable|disable|remove] - Manage installed plugins\n"
            "/skill <name> [task] - Run or inspect an installed plugin skill\n"
            "/export [name]   - Save transcript to Markdown + PDF\n"
            "/compact         - Compact older chat turns to save context tokens\n"
            "/compile <tgt> <model> - Compile GGUF + hybrid schedule to glsl/cpp/wgsl";
        res.notice = "Displayed slash command reference.";
        return res;
    }

    if (cmd == "/mcp") {
        McpManager* mgr = registry.mcp();
        if (!mgr) {
            res.response_text = "MCP Manager unavailable.";
            return res;
        }
        std::string sub, rest;
        split_first_word(arg, &sub, &rest);
        const std::string lsub = to_lower(sub);
        if (lsub.empty() || lsub == "list") {
            res.response_text = mgr->summary();
            res.notice = "Listed MCP connectors.";
            return res;
        }
        if (lsub == "add") {
            std::string id, url_and_preset;
            split_first_word(rest, &id, &url_and_preset);
            std::string url, preset;
            split_first_word(url_and_preset, &url, &preset);
            if (id.empty() || url.empty()) {
                res.response_text = "Usage: /mcp add <id> <url> [preset]";
                return res;
            }
            McpServerConfig cfg;
            cfg.id = id;
            cfg.name = id;
            cfg.url = url;
            cfg.preset = preset.empty() ? "custom" : preset;
            const Status st = mgr->upsert_server(cfg);
            if (st.ok()) registry.refresh_mcp_specs();
            res.response_text = st.ok() ? ("Added MCP server '" + id + "' -> " + url) : ("Error: " + st.message);
            res.notice = res.response_text;
            return res;
        }
        if (lsub == "catalog") {
            const auto& cat = starter_github_plugins();
            std::string out = "Starter GitHub plugins (/install <url>):";
            for (const auto& s : cat) {
                out += "\n- " + s.name + " [" + s.format + "] -> " + s.repo + " (" + s.summary + ")";
            }
            res.response_text = std::move(out);
            res.notice = "Listed starter plugin catalog.";
            return res;
        }
        if (lsub == "export" || lsub == "import") {
            PluginRegistry preg(fs::join(paths.config, "plugins.json"));
            preg.load();
            McpManager local_mcp;
            McpManager* mcp = registry.mcp() ? registry.mcp() : &local_mcp;
            if (!registry.mcp()) mcp->load(fs::join(paths.config, "mcp_servers.json"));
            const std::string name = trim_copy(rest).empty() ? "plugins_bundle.json" : sanitize_fat32_filename(rest);
            const std::string bpath = fs::join(paths.outputs, name);
            if (lsub == "export") {
                const Status st = export_plugin_bundle(preg, *mcp, bpath);
                if (st.ok()) res.created_file = bpath;
                res.response_text = st.ok() ? ("Exported plugin bundle (no secrets): " + bpath) : st.message;
                res.notice = res.response_text;
                return res;
            }
            const Status st = import_plugin_bundle(bpath, preg, *mcp);
            res.reload_runtime = st.ok();
            if (st.ok()) registry.refresh_mcp_specs();
            res.response_text = st.ok() ? ("Imported plugin bundle from " + bpath) : st.message;
            res.notice = res.response_text;
            return res;
        }
        if (lsub == "enable" || lsub == "disable") {
            const bool en = (lsub == "enable");
            const Status st = mgr->set_enabled(rest, en);
            if (st.ok()) registry.refresh_mcp_specs();
            res.response_text = st.ok() ? ("MCP '" + rest + "' " + (en ? "enabled." : "disabled.")) : ("Error: " + st.message);
            res.notice = res.response_text;
            return res;
        }
        if (lsub == "sync-all") {
            HttpTransport* http = registry.mcp_http();
            if (!http) {
                res.response_text = "MCP HTTP transport unavailable (offline).";
                return res;
            }
            Credentials empty_creds;
            const Credentials& c = registry.mcp_creds() ? *registry.mcp_creds() : empty_creds;
            const auto results = mgr->sync_all_enabled(*http, c);
            registry.refresh_mcp_specs();
            std::string out = "Synced " + std::to_string(results.size()) + " enabled MCP server(s):";
            for (const auto& kv : results) {
                out += "\n- " + kv.first + ": " + (kv.second.ok() ? "OK" : kv.second.message);
            }
            res.response_text = std::move(out);
            res.notice = "Batch MCP sync finished.";
            return res;
        }
        if (lsub == "sync") {
            HttpTransport* http = registry.mcp_http();
            if (!http) {
                res.response_text = "MCP HTTP transport unavailable (offline).";
                return res;
            }
            Credentials empty_creds;
            const Credentials& c = registry.mcp_creds() ? *registry.mcp_creds() : empty_creds;
            auto tools = mgr->sync_tools(rest, *http, c);
            if (!tools.ok()) {
                res.response_text = "MCP sync error: " + tools.status.message;
                return res;
            }
            registry.refresh_mcp_specs();
            res.response_text = "Synced " + std::to_string(tools->size()) + " tools from MCP '" + rest + "'.";
            res.notice = res.response_text;
            return res;
        }
        if (lsub == "call") {
            std::string sid, t_and_args;
            split_first_word(rest, &sid, &t_and_args);
            std::string tname, jstr;
            split_first_word(t_and_args, &tname, &jstr);
            if (sid.empty() || tname.empty()) {
                res.response_text = "Usage: /mcp call <server_id> <tool_name> [json_args]";
                return res;
            }
            HttpTransport* http = registry.mcp_http();
            if (!http) {
                res.response_text = "MCP HTTP transport unavailable (offline).";
                return res;
            }
            Json jargs = Json::object();
            if (!jstr.empty()) {
                auto parsed = Json::parse(jstr);
                if (parsed.ok() && parsed->is_object()) jargs = std::move(*parsed);
            }
            Credentials empty_creds;
            const Credentials& c = registry.mcp_creds() ? *registry.mcp_creds() : empty_creds;
            auto out = mgr->call_tool(sid, tname, jargs, *http, c);
            res.response_text = out.ok() ? *out : ("MCP error: " + out.status.message);
            res.notice = out.ok() ? ("MCP call " + tname + " ok.") : out.status.message;
            return res;
        }
        res.response_text = "Usage: /mcp [list|add|enable|disable|sync|call]";
        return res;
    }

    if (cmd == "/tools") {
        std::string list = "Available tools (" + std::to_string(registry.specs().size()) + "):\n";
        for (const auto& s : registry.specs()) {
            list += "- " + s.name + ": " + s.description + "\n";
        }
        res.response_text = std::move(list);
        res.notice = std::to_string(registry.specs().size()) + " tools registered.";
        return res;
    }

    if (cmd == "/calc") {
        Json args = Json::object();
        args["expression"] = arg;
        const auto exec = registry.execute("calculate", args, chat_history.size());
        res.response_text = exec.ok ? (arg + " = " + exec.output) : ("Error: " + exec.output);
        res.notice = exec.ok ? ("= " + exec.output) : exec.output;
        return res;
    }

    if (cmd == "/lua") {
        Json args = Json::object();
        args["code"] = arg;
        const auto exec = registry.execute("run_lua", args, chat_history.size());
        res.response_text = exec.ok ? exec.output : ("Lua error: " + exec.output);
        res.notice = exec.ok ? "Lua executed." : "Lua error.";
        return res;
    }

    if (cmd == "/remember") {
        std::string k, v;
        split_first_word(arg, &k, &v);
        const Status st = memory.upsert(k, v);
        res.response_text = st.ok() ? ("Remembered [" + k + "] = " + v) : ("Error: " + st.message);
        res.notice = st.ok() ? ("Saved memory: " + k) : st.message;
        return res;
    }

    if (cmd == "/memory") {
        const auto exec = registry.execute("memory_list", Json::object(), chat_history.size());
        res.response_text = exec.output;
        res.notice = std::to_string(memory.entries().size()) + " memories.";
        return res;
    }

    if (cmd == "/forget") {
        const bool ok = memory.remove(arg);
        res.response_text = ok ? ("Forgot '" + arg + "'.") : ("Memory not found: " + arg);
        res.notice = res.response_text;
        return res;
    }

    if (cmd == "/pdf") {
        if (arg.empty()) {
            res.response_text = "Usage: /pdf <markdown text>";
            return res;
        }
        Json args = Json::object();
        args["filename"] = "note-" + std::to_string(Clock::monotonic_ns() % 1000000ULL) + ".pdf";
        args["title"] = "TegraNova Note";
        args["markdown"] = arg;
        const auto exec = registry.execute("generate_pdf", args, chat_history.size());
        res.response_text = exec.output;
        res.created_file = exec.created_file;
        res.notice = exec.output;
        return res;
    }

    if (cmd == "/pdf-chat") {
        const std::string out_path = fs::join(fs::join(paths.outputs, "documents"),
                                              "chat-" + std::to_string(Clock::monotonic_ns() % 1000000ULL) + ".pdf");
        auto pdf = export_chat_to_pdf(out_path, "TegraNova Chat Transcript", chat_history);
        if (pdf.ok()) {
            res.created_file = pdf->path;
            res.response_text = "Exported chat to PDF: " + fs::basename(pdf->path) + " (" +
                                std::to_string(pdf->pages) + " pages)";
            res.notice = res.response_text;
        } else {
            res.response_text = "Export failed: " + pdf.status.message;
            res.notice = pdf.status.message;
        }
        return res;
    }

    if (cmd == "/md-chat") {
        const std::string out_path = fs::join(fs::join(paths.outputs, "documents"),
                                              "chat-" + std::to_string(Clock::monotonic_ns() % 1000000ULL) + ".md");
        auto md = export_chat_to_markdown(out_path, "TegraNova Chat Transcript", chat_history);
        if (md.ok()) {
            res.created_file = out_path;
            res.response_text = "Exported chat to Markdown: " + fs::basename(out_path) + " (" +
                                std::to_string(*md) + " bytes)";
            res.notice = res.response_text;
        } else {
            res.response_text = "Export failed: " + md.status.message;
            res.notice = md.status.message;
        }
        return res;
    }

    if (cmd == "/img") {
        Json args = Json::object();
        args["prompt"] = arg.empty() ? std::string("aurora") : arg;
        args["preset"] = "auto";
        const auto exec = registry.execute("generate_image", args, chat_history.size());
        res.response_text = exec.output;
        res.created_file = exec.created_file;
        res.notice = exec.output;
        return res;
    }

    if (cmd == "/vid") {
        std::string head, rest;
        split_first_word(arg, &head, &rest);
        const std::string lhead = to_lower(head);
        const bool is_preset = lhead == "aurora" || lhead == "plasma" || lhead == "starfield" || lhead == "waves" ||
                               lhead == "orbit" || lhead == "matrix" || lhead == "title_card";
        Json args = Json::object();
        args["preset"] = is_preset ? lhead : std::string("aurora");
        args["title"] = is_preset ? (rest.empty() ? std::string("TegraNova") : rest)
                                  : (arg.empty() ? std::string("TegraNova") : arg);
        const auto exec = registry.execute("generate_video", args, chat_history.size());
        res.response_text = exec.output;
        res.created_file = exec.created_file;
        res.notice = exec.output;
        return res;
    }

    if (cmd == "/cinema") {
        std::string cam, rest, look, title;
        split_first_word(arg, &cam, &rest);
        split_first_word(rest, &look, &title);
        Json args = Json::object();
        args["camera"] = cam.empty() ? std::string("bullet_time") : to_lower(cam);
        args["look"] = look.empty() ? std::string("teal_orange") : to_lower(look);
        args["scene"] = "cyber_grid";
        args["title"] = title;
        args["frames"] = 16;
        const auto exec = registry.execute("generate_cinema_video", args, chat_history.size());
        res.response_text = exec.output;
        res.created_file = exec.created_file;
        res.notice = exec.output;
        return res;
    }

    if (cmd == "/audio") {
        std::string head, rest;
        split_first_word(arg, &head, &rest);
        const std::string lhead = to_lower(head);
        Json args = Json::object();
        if (lhead == "melody" || lhead == "sfx" || lhead == "ambient" || lhead == "speech" || lhead == "tts") {
            args["mode"] = lhead;
            args["content"] = rest.empty() ? std::string("C4 E4 G4 C5") : rest;
        } else if (lhead == "coin" || lhead == "laser" || lhead == "jump" || lhead == "retro_jump" ||
                   lhead == "chime") {
            args["mode"] = "sfx";
            args["content"] = lhead;
        } else if (lhead == "rain" || lhead == "ocean" || lhead == "drone" || lhead == "cyber_drone") {
            args["mode"] = "ambient";
            args["content"] = lhead;
        } else {
            args["mode"] = "melody";
            args["content"] = arg.empty() ? std::string("C4 E4 G4 C5 G4 E4 C4") : arg;
        }
        const auto exec = registry.execute("generate_audio", args, chat_history.size());
        res.response_text = exec.output;
        res.created_file = exec.created_file;
        res.notice = exec.output;
        return res;
    }

    if (cmd == "/ls") {
        Json args = Json::object();
        args["area"] = "workspace";
        args["subdir"] = arg;
        const auto exec = registry.execute("workspace_list", args, chat_history.size());
        res.response_text = exec.output;
        res.notice = "Listed workspace.";
        return res;
    }

    if (cmd == "/read") {
        Json args = Json::object();
        args["path"] = arg;
        const auto exec = registry.execute("workspace_read", args, chat_history.size());
        res.response_text = exec.output;
        res.notice = exec.ok ? ("Read " + arg) : exec.output;
        return res;
    }

    if (cmd == "/write") {
        std::string path, content;
        split_first_word(arg, &path, &content);
        Json args = Json::object();
        args["path"] = path;
        args["content"] = content;
        const auto exec = registry.execute("workspace_write", args, chat_history.size());
        res.response_text = exec.output;
        res.created_file = exec.created_file;
        res.notice = exec.output;
        return res;
    }

    if (cmd == "/artifact") {
        std::string file, content;
        split_first_word(arg, &file, &content);
        Json args = Json::object();
        args["filename"] = file;
        args["content"] = content;
        const auto exec = registry.execute("save_artifact", args, chat_history.size());
        res.response_text = exec.output;
        res.created_file = exec.created_file;
        res.notice = exec.output;
        return res;
    }

    if (cmd == "/persona") {
        const auto& list = persona_list();
        const std::string target = to_lower(arg);
        std::string chosen = active_persona ? next_persona(*active_persona) : std::string("agent");
        if (!target.empty()) {
            if (std::find(list.begin(), list.end(), target) == list.end()) {
                res.response_text = "Unknown persona '" + arg + "'. Choices: agent, default, coder, planner, creative, fast.";
                res.notice = res.response_text;
                return res;
            }
            chosen = target;
        }
        if (active_persona) *active_persona = chosen;
        res.response_text = "Active persona: " + chosen;
        res.notice = res.response_text;
        return res;
    }

    if (cmd == "/reindex") {
        const auto ex = registry.execute("rag_index_rebuild", Json::object(), chat_history.size());
        res.response_text = ex.output;
        res.notice = ex.ok ? "Rebuilt local BM25 knowledge index." : ex.output;
        return res;
    }

    if (cmd == "/rag") {
        if (arg.empty()) {
            res.response_text = "Usage: /rag <query>";
            return res;
        }
        Json args = Json::object();
        args["query"] = arg;
        args["top_k"] = 4;
        const auto ex = registry.execute("rag_query", args, chat_history.size());
        res.response_text = ex.output;
        res.notice = "Local BM25 knowledge search finished.";
        return res;
    }

    if (cmd == "/ask") {
        if (arg.empty()) {
            res.response_text = "Usage: /ask <question>";
            return res;
        }
        RagIndex idx;
        const std::string idx_path = fs::join(paths.cache, "rag_index.json");
        if (!idx.load(idx_path).ok() || idx.chunk_count() == 0) {
            RagStats stats;
            idx.rebuild(paths, &stats);
            idx.save(idx_path);
        }
        const auto hits = idx.query(arg, 3);
        const std::string ctx = RagIndex::format_context(hits, 720);
        res.should_send_to_llm = true;
        if (ctx.empty()) {
            res.rewritten_prompt = arg;
            res.notice = "No local RAG hits; sending question directly.";
        } else {
            res.rewritten_prompt =
                "Use the following local TegraNova knowledge excerpts when relevant:\n" + ctx + "\n\nQuestion: " + arg;
            res.notice = "Grounded prompt with " + std::to_string(hits.size()) + " local RAG excerpts.";
        }
        return res;
    }

    if (cmd == "/workflow") {
        std::string sub;
        std::string tail;
        split_first_word(arg, &sub, &tail);
        const std::string sub_low = to_lower(sub);
        if (sub_low.empty() || sub_low == "list") {
            const auto ex = registry.execute("list_workflows", Json::object(), chat_history.size());
            res.response_text = ex.output;
            res.notice = "Listed offline workflows.";
            return res;
        }
        std::string wf_id = sub;
        std::string wf_input = tail;
        if (sub_low == "run") {
            split_first_word(tail, &wf_id, &wf_input);
        }
        if (wf_id.empty()) {
            res.response_text = "Usage: /workflow [list | run <id> [input]]";
            return res;
        }
        Json args = Json::object();
        args["id"] = wf_id;
        args["input"] = wf_input;
        const auto ex = registry.execute("run_workflow", args, chat_history.size());
        res.created_file = ex.created_file;
        res.response_text = ex.output;
        res.notice = ex.ok ? ("Workflow finished: " + wf_id) : ex.output;
        return res;
    }

    if (cmd == "/compact") {
        auto compacted = compact_chat_history(chat_history, 4);
        if (compacted.size() >= chat_history.size()) {
            res.response_text =
                "History already compact (" + std::to_string(chat_history.size()) + " messages).";
            res.notice = res.response_text;
            return res;
        }
        res.compact_history = true;
        res.compacted_history = std::move(compacted);
        res.response_text = "Compacted chat history from " + std::to_string(chat_history.size()) + " to " +
                            std::to_string(res.compacted_history.size()) + " messages.";
        res.notice = res.response_text;
        return res;
    }

    if (cmd == "/compile") {
        std::string target = "glsl";
        std::string model_path;
        std::string sub, tail;
        split_first_word(arg, &sub, &tail);
        const std::string sub_low = to_lower(sub);
        if (sub_low == "glsl" || sub_low == "cpp" || sub_low == "wgsl" || sub_low == "webgpu") {
            target = sub_low;
            model_path = trim_copy(tail);
        } else {
            model_path = trim_copy(arg);
        }
        if (model_path.empty()) {
            res.response_text = "Usage: /compile [glsl|cpp|wgsl] <model_filename_or_path>";
            return res;
        }
        Json args = Json::object();
        args["target"] = target;
        args["model_path"] = model_path;
        args["mode"] = "hybrid_stream";
        args["kv_quant"] = "q8_0";
        const auto ex = registry.execute("compile_model", args, chat_history.size());
        res.created_file = ex.created_file;
        res.response_text = ex.output;
        res.notice = ex.ok ? ("Compiled model target: " + target) : ex.output;
        return res;
    }

    if (cmd == "/install") {
        if (arg.empty()) {
            res.response_text = "Usage: /install <https://github.com/owner/repo | owner/repo>";
            return res;
        }
        Json args = Json::object();
        args["url"] = arg;
        args["sync"] = true;
        const auto exec = registry.execute("install_github_plugin", args, chat_history.size());
        res.response_text = exec.ok ? exec.output : ("Install failed: " + exec.output);
        res.reload_runtime = exec.ok;
        res.notice = exec.ok ? "Installed GitHub plugin." : res.response_text;
        return res;
    }

    if (cmd == "/plugin") {
        std::string sub, rest;
        split_first_word(arg, &sub, &rest);
        const std::string lsub = to_lower(sub);
        if (lsub.empty() || lsub == "list") {
            const auto exec = registry.execute("list_plugins", Json::object(), chat_history.size());
            res.response_text = exec.output;
            res.notice = "Listed plugins.";
            return res;
        }
        if (lsub == "remove" || lsub == "uninstall" || lsub == "rm") {
            Json args = Json::object();
            args["id"] = trim_copy(rest);
            const auto exec = registry.execute("remove_plugin", args, chat_history.size());
            res.response_text = exec.output;
            res.reload_runtime = exec.ok;
            res.notice = exec.output;
            return res;
        }
        if (lsub == "catalog") {
            const auto& cat = starter_github_plugins();
            std::string out = "Starter GitHub plugins (/install <url>):";
            for (const auto& s : cat) {
                out += "\n- " + s.name + " [" + s.format + "] -> " + s.repo + " (" + s.summary + ")";
            }
            res.response_text = std::move(out);
            res.notice = "Listed starter plugin catalog.";
            return res;
        }
        if (lsub == "export" || lsub == "import") {
            PluginRegistry preg(fs::join(paths.config, "plugins.json"));
            preg.load();
            McpManager local_mcp;
            McpManager* mcp = registry.mcp() ? registry.mcp() : &local_mcp;
            if (!registry.mcp()) mcp->load(fs::join(paths.config, "mcp_servers.json"));
            const std::string name = trim_copy(rest).empty() ? "plugins_bundle.json" : sanitize_fat32_filename(rest);
            const std::string bpath = fs::join(paths.outputs, name);
            if (lsub == "export") {
                const Status st = export_plugin_bundle(preg, *mcp, bpath);
                if (st.ok()) res.created_file = bpath;
                res.response_text = st.ok() ? ("Exported plugin bundle (no secrets): " + bpath) : st.message;
                res.notice = res.response_text;
                return res;
            }
            const Status st = import_plugin_bundle(bpath, preg, *mcp);
            res.reload_runtime = st.ok();
            if (st.ok()) registry.refresh_mcp_specs();
            res.response_text = st.ok() ? ("Imported plugin bundle from " + bpath) : st.message;
            res.notice = res.response_text;
            return res;
        }
        if (lsub == "enable" || lsub == "disable") {
            const bool en = (lsub == "enable");
            PluginRegistry preg(fs::join(paths.config, "plugins.json"));
            preg.load();
            const Status st = preg.set_enabled(trim_copy(rest), en);
            if (st.ok()) preg.save();
            res.response_text =
                st.ok() ? ("Plugin '" + trim_copy(rest) + "' " + (en ? "enabled." : "disabled.")) : st.message;
            res.reload_runtime = st.ok();
            res.notice = res.response_text;
            return res;
        }
        res.response_text = "Usage: /plugin [list | catalog | export [f] | import <f> | enable <id> | disable <id> | remove <id>]";
        return res;
    }

    if (cmd == "/search") {
        if (arg.empty()) {
            res.response_text = "Usage: /search <query>";
            return res;
        }
        const auto local_hits = ChatArchive(paths.chats).search(arg, 6);
        const auto cloud_hits = ChatArchive(fs::join(paths.chats, "cloud")).search(arg, 6);
        std::string out = "Chat search results for '" + arg + "':";
        for (const auto& s : local_hits) {
            out += "\n- [local] " + s.title + " (" + std::to_string(s.message_count) + " msgs) [" + s.id + "]";
        }
        for (const auto& s : cloud_hits) {
            out += "\n- [cloud] " + s.title + " (" + std::to_string(s.message_count) + " msgs) [" + s.id + "]";
        }
        if (local_hits.empty() && cloud_hits.empty()) out += "\n(no matching chats found)";
        res.response_text = std::move(out);
        res.notice = "Chat search complete.";
        return res;
    }

    if (cmd == "/cache-prune") {
        const size_t removed = prune_cache_dir(paths.cache, 64ull * 1024 * 1024);
        res.response_text = "Cache pruned cleanly: removed " + std::to_string(removed) + " old file(s).";
        res.notice = res.response_text;
        return res;
    }

    if (cmd == "/preflight") {
        auto plat = create_platform();
        const HardwareProfile hw = plat->detect();
        const PreflightReport pf = run_preflight_selftest(hw, paths, registry.mcp_http(), false);
        res.response_text = pf.to_text();
        res.notice = pf.has_fail() ? "Pre-flight found issues." : "Pre-flight selftest OK.";
        return res;
    }

    if (cmd == "/skill") {
        PluginRegistry preg(fs::join(paths.config, "plugins.json"));
        preg.load();
        std::string skill_name, task;
        split_first_word(arg, &skill_name, &task);
        const std::string lskill = to_lower(skill_name);
        if (lskill.empty() || lskill == "list") {
            const auto skills = preg.all_skills();
            std::string out = "Installed plugin skills (" + std::to_string(skills.size()) + "):";
            for (const auto& sk : skills) {
                out += "\n- " + sk.name + " [" + sk.plugin_id + " / " + sk.source_kind + "]";
                if (!sk.description.empty()) out += ": " + sk.description;
            }
            if (skills.empty()) out += "\n(none installed; use /install <github_url>)";
            res.response_text = std::move(out);
            res.notice = "Listed installed skills.";
            return res;
        }
        const auto* sk = preg.find_skill(skill_name);
        auto body = preg.load_skill_body(skill_name);
        if (!sk || !body.ok()) {
            res.response_text = body.ok() ? ("Skill not found: " + skill_name) : body.status.message;
            res.notice = res.response_text;
            return res;
        }
        if (trim_copy(task).empty()) {
            res.response_text = "[Skill: " + sk->name + " (" + sk->plugin_id + ")]\n" + *body;
            res.notice = "Loaded skill " + sk->name;
            return res;
        }
        res.should_send_to_llm = true;
        res.rewritten_prompt = "Apply installed skill '" + sk->name + "' instructions:\n" + *body +
                               "\n\nUser task: " + trim_copy(task);
        res.notice = "Running skill " + sk->name + "...";
        return res;
    }

    if (cmd == "/export") {
        std::string stem = sanitize_mcp_ident(trim_copy(arg));
        if (stem.empty()) stem = "chat-" + std::to_string(Clock::monotonic_ns() % 1000000ULL);
        const std::string md_path = fs::join(paths.outputs, stem + ".md");
        const std::string pdf_path = fs::join(fs::join(paths.outputs, "documents"), stem + ".pdf");
        auto md = export_chat_to_markdown(md_path, "TegraNova Chat Transcript", chat_history);
        auto pdf = export_chat_to_pdf(pdf_path, "TegraNova Chat Transcript", chat_history);
        if (md.ok() && pdf.ok()) {
            res.created_file = pdf->path;
            res.response_text = "Exported transcript -> " + fs::basename(md_path) + " & documents/" +
                                fs::basename(pdf->path) + " (" + std::to_string(pdf->pages) + " pages)";
            res.notice = res.response_text;
        } else {
            res.response_text =
                "Export failed: " + (!md.ok() ? md.status.message : pdf.status.message);
            res.notice = res.response_text;
        }
        return res;
    }

    if (cmd == "/plan") {
        if (arg.empty()) {
            res.response_text = "Usage: /plan <goal>";
            return res;
        }
        res.should_send_to_llm = true;
        res.rewritten_prompt =
            "Create a concise step-by-step implementation plan with concrete verification checks for: " + arg;
        res.notice = "Drafting structured plan...";
        return res;
    }

    res.response_text = "Unknown command '" + cmd + "'. Type /help for commands.";
    res.notice = res.response_text;
    return res;
}

std::vector<std::pair<std::string, std::string>> compact_chat_history(
    const std::vector<std::pair<std::string, std::string>>& history, size_t keep_recent) {
    if (history.size() <= keep_recent || history.size() <= 1) return history;

    const size_t split = history.size() - keep_recent;
    std::string recap = "Context recap (" + std::to_string(split) + " compacted turns):";
    constexpr size_t kMaxRecapChars = 640;

    for (size_t i = 0; i < split; ++i) {
        const std::string tag = (history[i].first == "assistant") ? "A" : "U";
        std::string snippet = trim_copy(history[i].second);
        for (char& ch : snippet) {
            if (ch == '\r' || ch == '\n' || ch == '\t') ch = ' ';
        }
        if (snippet.size() > 96) snippet = snippet.substr(0, 93) + "...";
        if (snippet.empty()) continue;

        const std::string line = "\n- " + tag + ": " + snippet;
        if (recap.size() + line.size() > kMaxRecapChars) {
            recap += "\n- ...";
            break;
        }
        recap += line;
    }

    std::vector<std::pair<std::string, std::string>> out;
    out.reserve(keep_recent + 1);
    out.emplace_back("assistant", std::move(recap));
    for (size_t i = split; i < history.size(); ++i) {
        out.push_back(history[i]);
    }
    return out;
}

}  // namespace tn
