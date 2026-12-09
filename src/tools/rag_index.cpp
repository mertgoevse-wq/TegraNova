// Offline local BM25 knowledge base indexer & retriever over workspace, documents,
// artifacts, and archived chats. Bounded for Nintendo Switch RAM and exception-free.
// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/rag.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <unordered_map>

#include "tn/fs.hpp"
#include "tn/json.hpp"
#include "tn/renderers.hpp"

namespace tn {
namespace {

std::string to_lower_ascii(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

std::string trim_ws(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

bool is_supported_extension(const std::string& ext) {
    static const char* const kExts[] = {
        "md",  "txt", "c",   "cpp", "cc",  "cxx", "h",   "hpp", "py",  "lua", "json", "yaml",
        "yml", "toml","ps1", "csv", "tsv", "svg", "xml", "htm", "html","css", "js",   "ts",
        "ini", "cfg", "log", "sh",  "cmake", "pdf",
    };
    for (const char* k : kExts) {
        if (ext == k) return true;
    }
    return false;
}

std::vector<std::string> tokenize_bm25(const std::string& text) {
    std::vector<std::string> tokens;
    std::string cur;
    for (unsigned char ch : text) {
        if (std::isalnum(ch) || ch == '_') {
            cur.push_back(static_cast<char>(std::tolower(ch)));
        } else if (!cur.empty()) {
            if (cur.size() >= 2) tokens.push_back(cur);
            cur.clear();
        }
    }
    if (cur.size() >= 2) tokens.push_back(cur);
    return tokens;
}

std::string make_snippet(const std::string& text, size_t max_chars = 180) {
    std::string flat;
    flat.reserve(std::min(text.size(), max_chars + 16));
    bool prev_space = false;
    for (unsigned char ch : text) {
        if (ch == '\r' || ch == '\n' || ch == '\t' || ch == ' ') {
            if (!prev_space && !flat.empty()) {
                flat.push_back(' ');
                prev_space = true;
            }
        } else if (ch >= 32) {
            flat.push_back(static_cast<char>(ch));
            prev_space = false;
        }
        if (flat.size() >= max_chars + 8) break;
    }
    flat = trim_ws(flat);
    if (flat.size() > max_chars) {
        if (max_chars > 3) {
            flat = flat.substr(0, max_chars - 3) + "...";
        } else {
            flat = flat.substr(0, max_chars);
        }
    }
    return flat;
}

struct CollectedFile {
    std::string abs_path;
    std::string rel_path;
    std::string ext;
    uint64_t bytes = 0;
};

bool is_allowed_plugin_dotentry(const std::string& name) {
    return name == ".claude" || name == ".claude-plugin" || name == ".agents" || name == ".codex" ||
           name == ".mcp.json";
}

void collect_dir_files(const std::string& abs_dir, const std::string& rel_prefix, int depth,
                       std::vector<CollectedFile>& out, size_t max_files, bool allow_plugin_dotfiles = false) {
    if (depth > 6 || out.size() >= max_files || !fs::is_dir(abs_dir)) return;
    auto entries = fs::list_dir(abs_dir);
    if (!entries.ok()) return;
    std::sort(entries->begin(), entries->end());
    for (const auto& name : *entries) {
        if (out.size() >= max_files) break;
        if (name.empty() || name == "." || name == "..") continue;
        if (name[0] == '.' && !(allow_plugin_dotfiles && is_allowed_plugin_dotentry(name))) continue;
        const std::string full = fs::join(abs_dir, name);
        const std::string rel = rel_prefix.empty() ? name : (rel_prefix + "/" + name);
        if (fs::is_dir(full)) {
            collect_dir_files(full, rel, depth + 1, out, max_files, allow_plugin_dotfiles);
            continue;
        }
        const std::string ext = fs::extension(full);
        if (!is_supported_extension(ext)) continue;
        const uint64_t sz = fs::file_size(full);
        if (sz == 0 || sz > RagIndex::kMaxFileBytes) continue;
        CollectedFile cf;
        cf.abs_path = full;
        cf.rel_path = rel;
        cf.ext = ext;
        cf.bytes = sz;
        out.push_back(std::move(cf));
    }
}

Result<std::string> extract_indexable_text(const CollectedFile& cf) {
    if (cf.ext == "pdf") {
        auto doc = load_file_for_render(cf.abs_path);
        if (!doc.ok()) return Result<std::string>::failure(doc.status);
        std::string joined;
        for (const auto& line : doc->lines) {
            const std::string t = trim_ws(line.text);
            if (!t.empty()) {
                if (!joined.empty()) joined.push_back('\n');
                joined += t;
            }
        }
        return Result<std::string>::success(std::move(joined));
    }
    return fs::read_file(cf.abs_path);
}

void split_into_chunks(const std::string& source, const std::string& content, std::vector<RagChunk>& chunks,
                       size_t max_chunks) {
    if (chunks.size() >= max_chunks || content.empty()) return;
    std::vector<std::string> lines;
    size_t pos = 0;
    while (pos <= content.size()) {
        size_t nl = content.find('\n', pos);
        if (nl == std::string::npos) {
            std::string tail = content.substr(pos);
            if (!tail.empty() && tail.back() == '\r') tail.pop_back();
            lines.push_back(std::move(tail));
            break;
        }
        std::string line = content.substr(pos, nl - pos);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        lines.push_back(std::move(line));
        pos = nl + 1;
        if (pos == content.size()) break;
    }

    size_t i = 0;
    while (i < lines.size() && chunks.size() < max_chunks) {
        while (i < lines.size() && trim_ws(lines[i]).empty()) ++i;
        if (i >= lines.size()) break;

        const uint32_t start_line = static_cast<uint32_t>(i + 1);
        std::string block;
        size_t block_lines = 0;
        while (i < lines.size() && block_lines < 10) {
            const std::string t = trim_ws(lines[i]);
            if (t.empty() && !block.empty()) {
                ++i;
                break;
            }
            if (!t.empty()) {
                if (!block.empty()) block.push_back('\n');
                block += t;
                ++block_lines;
            }
            ++i;
            if (block.size() >= 340) break;
        }

        block = trim_ws(block);
        if (block.size() > 420) block.resize(420);
        if (!block.empty()) {
            RagChunk c;
            c.id = static_cast<uint32_t>(chunks.size() + 1);
            c.source = source;
            c.line = start_line;
            c.text = std::move(block);
            chunks.push_back(std::move(c));
        }
    }
}

}  // namespace

Status RagIndex::rebuild(const Paths& paths, RagStats* stats) {
    doc_count_ = 0;
    chunks_.clear();

    std::vector<CollectedFile> files;
    files.reserve(kMaxFiles);
    const struct RootSpec {
        std::string abs;
        std::string rel;
        bool allow_dotfiles;
    } roots[] = {
        {fs::join(paths.root, "workspace"), "workspace", false},
        {fs::join(paths.root, "plugins"), "plugins", true},
        {fs::join(paths.outputs, "documents"), "outputs/documents", false},
        {fs::join(paths.outputs, "artifacts"), "outputs/artifacts", false},
        {paths.chats, "chats", false},
    };
    for (const auto& r : roots) {
        collect_dir_files(r.abs, r.rel, 0, files, kMaxFiles, r.allow_dotfiles);
    }

    uint64_t total_bytes = 0;
    for (const auto& cf : files) {
        if (chunks_.size() >= kMaxChunks) break;
        auto txt = extract_indexable_text(cf);
        if (!txt.ok()) continue;
        const size_t before = chunks_.size();
        split_into_chunks(cf.rel_path, *txt, chunks_, kMaxChunks);
        if (chunks_.size() > before) {
            ++doc_count_;
            total_bytes += cf.bytes;
        }
    }

    if (stats) {
        stats->documents = doc_count_;
        stats->chunks = chunks_.size();
        stats->indexed_bytes = total_bytes;
    }
    return Status::success();
}

Status RagIndex::save(const std::string& path) const {
    Json arr = Json::array();
    for (const auto& c : chunks_) {
        Json item = Json::object();
        item["id"] = static_cast<int64_t>(c.id);
        item["source"] = c.source;
        item["line"] = static_cast<int64_t>(c.line);
        item["text"] = c.text;
        arr.push_back(std::move(item));
    }
    Json root = Json::object();
    root["version"] = 1;
    root["documents"] = static_cast<int64_t>(doc_count_);
    root["chunks"] = std::move(arr);

    const Status mk = fs::ensure_dirs(fs::dirname(path));
    if (!mk.ok()) return mk;
    return fs::write_file_atomic(path, root.dump(2));
}

Status RagIndex::load(const std::string& path) {
    auto raw = fs::read_file(path);
    if (!raw.ok()) return raw.status;
    auto parsed = Json::parse(*raw);
    if (!parsed.ok() || !parsed->is_object()) {
        return Status::error(Code::ParseError, "Invalid RAG index JSON.");
    }

    const Json& j = *parsed;
    doc_count_ = static_cast<size_t>(std::max<int64_t>(0, j["documents"].as_int(0)));
    chunks_.clear();
    const Json& arr = j["chunks"];
    if (arr.is_array()) {
        const size_t limit = std::min(arr.size(), kMaxChunks);
        chunks_.reserve(limit);
        for (size_t i = 0; i < limit; ++i) {
            const Json& item = arr[i];
            if (!item.is_object()) continue;
            RagChunk c;
            c.id = static_cast<uint32_t>(std::max<int64_t>(0, item["id"].as_int(static_cast<int64_t>(i + 1))));
            c.source = item["source"].as_string();
            c.line = static_cast<uint32_t>(std::max<int64_t>(1, item["line"].as_int(1)));
            c.text = item["text"].as_string();
            if (!c.source.empty() && !c.text.empty()) {
                chunks_.push_back(std::move(c));
            }
        }
    }
    return Status::success();
}

std::vector<RagHit> RagIndex::query(const std::string& text, size_t top_k) const {
    std::vector<RagHit> hits;
    if (chunks_.empty() || top_k == 0) return hits;

    const std::vector<std::string> q_all = tokenize_bm25(text);
    if (q_all.empty()) return hits;

    std::vector<std::string> q_terms;
    q_terms.reserve(q_all.size());
    for (const auto& t : q_all) {
        if (std::find(q_terms.begin(), q_terms.end(), t) == q_terms.end()) {
            q_terms.push_back(t);
        }
    }

    const size_t n_docs = chunks_.size();
    std::vector<std::vector<std::string>> doc_tokens(n_docs);
    std::vector<size_t> df(q_terms.size(), 0);
    double total_len = 0.0;

    for (size_t di = 0; di < n_docs; ++di) {
        doc_tokens[di] = tokenize_bm25(chunks_[di].text + " " + chunks_[di].source);
        total_len += static_cast<double>(doc_tokens[di].size());
        for (size_t qi = 0; qi < q_terms.size(); ++qi) {
            if (std::find(doc_tokens[di].begin(), doc_tokens[di].end(), q_terms[qi]) != doc_tokens[di].end()) {
                ++df[qi];
            }
        }
    }

    const double avgdl = total_len > 0.0 ? (total_len / static_cast<double>(n_docs)) : 1.0;
    constexpr double k1 = 1.5;
    constexpr double b = 0.75;
    const std::string lower_query = to_lower_ascii(trim_ws(text));

    hits.reserve(n_docs);
    for (size_t di = 0; di < n_docs; ++di) {
        const auto& toks = doc_tokens[di];
        if (toks.empty()) continue;

        double score = 0.0;
        const double dl = static_cast<double>(toks.size());
        for (size_t qi = 0; qi < q_terms.size(); ++qi) {
            if (df[qi] == 0) continue;
            size_t tf_count = 0;
            for (const auto& dt : toks) {
                if (dt == q_terms[qi]) ++tf_count;
            }
            if (tf_count == 0) continue;

            const double n = static_cast<double>(n_docs);
            const double dfv = static_cast<double>(df[qi]);
            const double idf = std::log((n - dfv + 0.5) / (dfv + 0.5) + 1.0);
            const double tf = static_cast<double>(tf_count);
            const double denom = tf + k1 * (1.0 - b + b * (dl / avgdl));
            score += std::max(0.01, idf) * ((tf * (k1 + 1.0)) / denom);
        }

        if (score == 0.0 && lower_query.size() >= 4) {
            const std::string lower_doc = to_lower_ascii(chunks_[di].text + " " + chunks_[di].source);
            size_t tri_total = 0;
            size_t tri_hits = 0;
            for (size_t i = 0; i + 3 <= lower_query.size(); ++i) {
                const std::string tri = lower_query.substr(i, 3);
                bool has_sp = false;
                for (char ch : tri) {
                    if (std::isspace(static_cast<unsigned char>(ch))) { has_sp = true; break; }
                }
                if (has_sp) continue;
                ++tri_total;
                if (lower_doc.find(tri) != std::string::npos) ++tri_hits;
            }
            if (tri_total > 0) {
                const double ratio = static_cast<double>(tri_hits) / static_cast<double>(tri_total);
                if (ratio >= 0.25) score = ratio * 0.6;
            }
        }

        if (score > 0.0) {
            if (lower_query.size() >= 4 && to_lower_ascii(chunks_[di].text).find(lower_query) != std::string::npos) {
                score += 0.35;
            }
            RagHit h;
            h.source = chunks_[di].source;
            h.line = chunks_[di].line;
            h.score = score;
            h.snippet = make_snippet(chunks_[di].text);
            hits.push_back(std::move(h));
        }
    }

    std::sort(hits.begin(), hits.end(), [](const RagHit& a, const RagHit& b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.source != b.source) return a.source < b.source;
        return a.line < b.line;
    });

    if (hits.size() > top_k) hits.resize(top_k);
    return hits;
}

std::string RagIndex::format_context(const std::vector<RagHit>& hits, size_t max_chars) {
    if (hits.empty() || max_chars == 0) return {};
    std::string out;
    for (size_t i = 0; i < hits.size(); ++i) {
        std::string entry = "[" + std::to_string(i + 1) + "] " + hits[i].source + ":" + std::to_string(hits[i].line) +
                            ": " + hits[i].snippet;
        if (!out.empty()) entry = "\n" + entry;
        if (out.size() + entry.size() <= max_chars) {
            out += entry;
        } else if (out.empty()) {
            out = entry.substr(0, max_chars);
            break;
        } else {
            break;
        }
    }
    return out;
}

}  // namespace tn
