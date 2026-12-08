// Declarative multi-step workflow & skill runner over the sandboxed ToolRegistry.
// Stores workflow specs under <root>/workflows/*.json and last run telemetry.
// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/workflows.hpp"

#include <algorithm>
#include <cctype>

#include "tn/fs.hpp"
#include "tn/platform.hpp"

namespace tn {
namespace {

std::string replace_all(std::string src, const std::string& from, const std::string& to) {
    if (from.empty()) return src;
    size_t pos = 0;
    while ((pos = src.find(from, pos)) != std::string::npos) {
        src.replace(pos, from.size(), to);
        pos += to.size();
    }
    return src;
}

std::string sanitize_id(const std::string& raw) {
    std::string out;
    for (unsigned char ch : raw) {
        if (std::isalnum(ch) || ch == '_' || ch == '-') {
            out.push_back(static_cast<char>(std::tolower(ch)));
        } else if ((ch == ' ' || ch == '.') && !out.empty() && out.back() != '_') {
            out.push_back('_');
        }
    }
    while (!out.empty() && out.back() == '_') out.pop_back();
    return out;
}

std::string sanitize_lua_literal(std::string s) {
    for (char& ch : s) {
        if (ch == '\'' || ch == '"' || ch == '\\' || ch == '\r' || ch == '\n') ch = ' ';
    }
    if (s.size() > 160) s.resize(160);
    return s;
}

Json substitute_json(const Json& node, const std::string& input, const std::string& prev_output,
                     const std::string& prev_file, bool lua_code_mode = false) {
    if (node.is_string()) {
        const std::string safe_in = lua_code_mode ? sanitize_lua_literal(input) : input;
        const std::string safe_prev = lua_code_mode ? sanitize_lua_literal(prev_output) : prev_output;
        std::string s = node.as_string();
        s = replace_all(std::move(s), "{{input}}", safe_in);
        s = replace_all(std::move(s), "{{prev_output}}", safe_prev);
        s = replace_all(std::move(s), "{{prev_file}}", prev_file);
        return Json(std::move(s));
    }
    if (node.is_array()) {
        Json arr = Json::array();
        for (size_t i = 0; i < node.size(); ++i) {
            arr.push_back(substitute_json(node[i], input, prev_output, prev_file, lua_code_mode));
        }
        return arr;
    }
    if (node.is_object()) {
        Json obj = Json::object();
        for (const auto& kv : node.members()) {
            const bool is_lua_field = lua_code_mode && kv.first == "code";
            obj[kv.first] = substitute_json(kv.second, input, prev_output, prev_file, is_lua_field);
        }
        return obj;
    }
    return node;
}

Json spec_to_json(const WorkflowSpec& spec) {
    Json steps = Json::array();
    for (const auto& st : spec.steps) {
        Json sj = Json::object();
        sj["tool"] = st.tool;
        sj["args"] = st.args.is_object() ? st.args : Json::object();
        if (st.continue_on_error) sj["continue_on_error"] = true;
        steps.push_back(std::move(sj));
    }
    Json root = Json::object();
    root["id"] = spec.id;
    root["name"] = spec.name;
    root["description"] = spec.description;
    root["builtin"] = spec.builtin;
    root["steps"] = std::move(steps);
    return root;
}

bool spec_from_json(const Json& j, WorkflowSpec& out) {
    if (!j.is_object()) return false;
    out.id = sanitize_id(j["id"].as_string());
    if (out.id.empty()) return false;
    out.name = j["name"].as_string(out.id);
    out.description = j["description"].as_string();
    out.builtin = j["builtin"].as_bool(false);
    out.steps.clear();
    const Json& arr = j["steps"];
    if (!arr.is_array() || arr.size() == 0) return false;
    for (size_t i = 0; i < arr.size(); ++i) {
        const Json& sj = arr[i];
        if (!sj.is_object()) continue;
        WorkflowStep st;
        st.tool = sj["tool"].as_string();
        if (st.tool.empty()) continue;
        const Json& a = sj["args"];
        st.args = a.is_object() ? a : Json::object();
        st.continue_on_error = sj["continue_on_error"].as_bool(false);
        out.steps.push_back(std::move(st));
    }
    return !out.steps.empty();
}

WorkflowSpec make_cinema_trailer() {
    WorkflowSpec wf;
    wf.id = "cinema_trailer";
    wf.name = "Cinema Trailer";
    wf.description = "Generate hero keyframe PNG, Higgsfield cinema sequence, and ambient WAV score.";
    wf.builtin = true;

    WorkflowStep s1;
    s1.tool = "generate_image";
    s1.args["prompt"] = "{{input}}";
    s1.args["preset"] = "nebula";
    s1.args["width"] = 256;
    s1.args["height"] = 144;

    WorkflowStep s2;
    s2.tool = "generate_cinema_video";
    s2.args["camera"] = "dolly_in";
    s2.args["look"] = "teal_orange";
    s2.args["scene"] = "nebula";
    s2.args["title"] = "{{input}}";
    s2.args["source_image"] = "{{prev_file}}";
    s2.args["frames"] = 8;
    s2.args["fps"] = 10;
    s2.args["width"] = 160;
    s2.args["height"] = 90;

    WorkflowStep s3;
    s3.tool = "generate_audio";
    s3.args["mode"] = "ambient";
    s3.args["content"] = "{{input}}";
    s3.args["waveform"] = "sine";
    s3.args["duration_s"] = 1.6;

    wf.steps = {std::move(s1), std::move(s2), std::move(s3)};
    return wf;
}

WorkflowSpec make_research_report() {
    WorkflowSpec wf;
    wf.id = "research_report";
    wf.name = "Research Report";
    wf.description = "Index workspace docs, query BM25 hits, and render a PDF 1.4 summary brief.";
    wf.builtin = true;

    WorkflowStep s1;
    s1.tool = "rag_index_rebuild";
    s1.continue_on_error = true;

    WorkflowStep s2;
    s2.tool = "rag_query";
    s2.args["query"] = "{{input}}";
    s2.args["top_k"] = 4;
    s2.continue_on_error = true;

    WorkflowStep s3;
    s3.tool = "generate_pdf";
    s3.args["filename"] = "research_brief";
    s3.args["title"] = "Research Brief: {{input}}";
    s3.args["markdown"] = "# Research Brief: {{input}}\n\n## Knowledge Base Excerpts\n\n{{prev_output}}\n";

    wf.steps = {std::move(s1), std::move(s2), std::move(s3)};
    return wf;
}

WorkflowSpec make_code_lab() {
    WorkflowSpec wf;
    wf.id = "code_lab";
    wf.name = "Code Lab";
    wf.description = "Run sandboxed Lua 5.4 diagnostic probe, write workspace note, and archive Markdown report.";
    wf.builtin = true;

    WorkflowStep s1;
    s1.tool = "run_lua";
    s1.args["code"] = "local target = '{{input}}'; print('probe:' .. target .. ' len=' .. #target .. ' ans=' .. (6*7))";

    WorkflowStep s2;
    s2.tool = "workspace_write";
    s2.args["path"] = "code_lab/probe_output.txt";
    s2.args["content"] = "Target: {{input}}\nProbe Output: {{prev_output}}\n";

    WorkflowStep s3;
    s3.tool = "save_artifact";
    s3.args["filename"] = "code_lab_report.md";
    s3.args["kind"] = "markdown";
    s3.args["content"] = "# Code Lab Report\n\nSubject: {{input}}\n\n{{prev_output}}\n";

    wf.steps = {std::move(s1), std::move(s2), std::move(s3)};
    return wf;
}

WorkflowSpec make_audio_pack() {
    WorkflowSpec wf;
    wf.id = "audio_pack";
    wf.name = "Audio Pack";
    wf.description = "Synthesize paired retro SFX and ambient drone 16-bit WAV audio tracks.";
    wf.builtin = true;

    WorkflowStep s1;
    s1.tool = "generate_audio";
    s1.args["mode"] = "sfx";
    s1.args["content"] = "coin {{input}}";
    s1.args["waveform"] = "square";
    s1.args["duration_s"] = 0.6;

    WorkflowStep s2;
    s2.tool = "generate_audio";
    s2.args["mode"] = "ambient";
    s2.args["content"] = "{{input}}";
    s2.args["waveform"] = "triangle";
    s2.args["duration_s"] = 1.2;

    wf.steps = {std::move(s1), std::move(s2)};
    return wf;
}

WorkflowSpec make_daily_snapshot() {
    WorkflowSpec wf;
    wf.id = "daily_snapshot";
    wf.name = "Daily Snapshot";
    wf.description = "Rebuild local BM25 index, gather user memory notes, and export a snapshot PDF.";
    wf.builtin = true;

    WorkflowStep s1;
    s1.tool = "rag_index_rebuild";
    s1.continue_on_error = true;

    WorkflowStep s2;
    s2.tool = "memory_list";
    s2.continue_on_error = true;

    WorkflowStep s3;
    s3.tool = "generate_pdf";
    s3.args["filename"] = "daily_snapshot";
    s3.args["title"] = "TegraNova Daily Snapshot";
    s3.args["markdown"] = "# TegraNova Snapshot: {{input}}\n\n## Saved Context\n\n{{prev_output}}\n";

    wf.steps = {std::move(s1), std::move(s2), std::move(s3)};
    return wf;
}

}  // namespace

Status WorkflowManager::seed_defaults() {
    workflows_ = {
        make_cinema_trailer(),
        make_research_report(),
        make_code_lab(),
        make_audio_pack(),
        make_daily_snapshot(),
    };
    if (dir_.empty()) return Status::success();
    const Status mk = fs::ensure_dirs(dir_);
    if (!mk.ok()) return mk;
    for (const auto& wf : workflows_) {
        const std::string p = fs::join(dir_, wf.id + ".json");
        if (!fs::exists(p)) {
            const Status wr = fs::write_file_atomic(p, spec_to_json(wf).dump(2));
            if (!wr.ok()) return wr;
        }
    }
    return Status::success();
}

Status WorkflowManager::load(const std::string& dir) {
    dir_ = dir;
    workflows_.clear();
    const Status st = seed_defaults();
    if (!st.ok()) return st;

    auto entries = fs::list_dir(dir_);
    if (!entries.ok()) return Status::success();
    std::sort(entries->begin(), entries->end());
    for (const auto& name : *entries) {
        if (name == "last_run.json" || fs::extension(name) != "json") continue;
        const std::string full = fs::join(dir_, name);
        if (fs::is_dir(full)) continue;
        auto txt = fs::read_file(full);
        if (!txt.ok()) continue;
        auto parsed = Json::parse(*txt);
        if (!parsed.ok()) continue;
        WorkflowSpec spec;
        if (!spec_from_json(*parsed, spec)) continue;

        bool replaced = false;
        for (auto& existing : workflows_) {
            if (existing.id == spec.id) {
                existing = std::move(spec);
                replaced = true;
                break;
            }
        }
        if (!replaced) workflows_.push_back(std::move(spec));
    }
    return Status::success();
}

Status WorkflowManager::save_workflow(const WorkflowSpec& spec) {
    WorkflowSpec clean = spec;
    clean.id = sanitize_id(spec.id);
    if (clean.id.empty()) return Status::error(Code::InvalidArgument, "Workflow id cannot be empty.");
    if (clean.name.empty()) clean.name = clean.id;
    if (clean.steps.empty()) return Status::error(Code::InvalidArgument, "Workflow must contain at least one step.");

    if (!dir_.empty()) {
        const Status mk = fs::ensure_dirs(dir_);
        if (!mk.ok()) return mk;
        const Status wr = fs::write_file_atomic(fs::join(dir_, clean.id + ".json"), spec_to_json(clean).dump(2));
        if (!wr.ok()) return wr;
    }

    for (auto& existing : workflows_) {
        if (existing.id == clean.id) {
            existing = std::move(clean);
            return Status::success();
        }
    }
    workflows_.push_back(std::move(clean));
    return Status::success();
}

const WorkflowSpec* WorkflowManager::find(const std::string& id) const {
    const std::string target = sanitize_id(id);
    for (const auto& wf : workflows_) {
        if (wf.id == id || (!target.empty() && wf.id == target)) return &wf;
    }
    return nullptr;
}

std::string WorkflowManager::summary() const {
    if (workflows_.empty()) return "No workflows registered.";
    std::string out;
    for (size_t i = 0; i < workflows_.size(); ++i) {
        const auto& wf = workflows_[i];
        out += wf.id + " (" + std::to_string(wf.steps.size()) + " steps) - " + wf.description;
        if (i + 1 < workflows_.size()) out += "\n";
    }
    return out;
}

WorkflowRunResult WorkflowManager::run(const std::string& id, const std::string& input, ToolRegistry& registry,
                                       const std::string& run_log_path) {
    WorkflowRunResult result;
    result.workflow_id = id;

    const WorkflowSpec* spec = find(id);
    if (!spec) {
        result.ok = false;
        result.summary = "Unknown workflow '" + id + "'.";
        return result;
    }

    result.workflow_id = spec->id;
    const std::string effective_input = input.empty() ? std::string("TegraNova Studio") : input;
    std::string prev_output;
    std::string prev_file;
    const double t_all_start = Clock::monotonic_s();

    for (size_t i = 0; i < spec->steps.size(); ++i) {
        const WorkflowStep& step = spec->steps[i];
        const bool is_lua = (step.tool == "run_lua");
        const Json resolved_args = substitute_json(step.args, effective_input, prev_output, prev_file, is_lua);

        const double t0 = Clock::monotonic_s();
        ToolExecution exec = registry.execute(step.tool, resolved_args);
        const double elapsed_ms = (Clock::monotonic_s() - t0) * 1000.0;

        WorkflowStepResult sr;
        sr.index = i;
        sr.tool = step.tool;
        sr.ok = exec.ok;
        sr.output = exec.output;
        sr.created_file = exec.created_file;
        sr.elapsed_ms = elapsed_ms;
        result.steps.push_back(sr);

        if (!exec.created_file.empty()) {
            prev_file = exec.created_file;
            result.created_files.push_back(exec.created_file);
        }
        if (!exec.output.empty()) {
            prev_output = exec.output;
        }
        if (!exec.ok && !step.continue_on_error) {
            result.ok = false;
            result.summary = "Workflow '" + spec->id + "' failed at step " + std::to_string(i + 1) + " (" +
                             step.tool + "): " + exec.output;
            break;
        }
    }

    result.total_ms = (Clock::monotonic_s() - t_all_start) * 1000.0;
    if (result.ok) {
        result.summary = "Workflow '" + spec->id + "' completed (" + std::to_string(result.steps.size()) +
                         " steps, " + std::to_string(result.created_files.size()) + " files).";
    }

    if (!run_log_path.empty()) {
        Json log = Json::object();
        log["workflow_id"] = result.workflow_id;
        log["ok"] = result.ok;
        log["input"] = effective_input;
        log["summary"] = result.summary;
        log["total_ms"] = result.total_ms;
        log["timestamp"] = Clock::iso8601_now();

        Json files = Json::array();
        for (const auto& f : result.created_files) files.push_back(f);
        log["created_files"] = std::move(files);

        Json steps_arr = Json::array();
        for (const auto& st : result.steps) {
            Json sj = Json::object();
            sj["index"] = static_cast<uint64_t>(st.index);
            sj["tool"] = st.tool;
            sj["ok"] = st.ok;
            sj["output"] = st.output;
            sj["created_file"] = st.created_file;
            sj["elapsed_ms"] = st.elapsed_ms;
            steps_arr.push_back(std::move(sj));
        }
        log["steps"] = std::move(steps_arr);

        fs::ensure_dirs(fs::dirname(run_log_path));
        fs::write_file_atomic(run_log_path, log.dump(2));
    }

    return result;
}

}  // namespace tn
