// Offline local BM25 knowledge base indexer & retriever over workspace, documents,
// artifacts, and archived chats. Bounded for Nintendo Switch RAM and exception-free.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "tn/config.hpp"
#include "tn/status.hpp"

namespace tn {

struct RagChunk {
    uint32_t id = 0;
    std::string source;  // relative path under Paths::root
    uint32_t line = 1;
    std::string text;
};

struct RagHit {
    std::string source;
    uint32_t line = 1;
    double score = 0.0;
    std::string snippet;
};

struct RagStats {
    size_t documents = 0;
    size_t chunks = 0;
    uint64_t indexed_bytes = 0;
};

class RagIndex {
public:
    static constexpr size_t kMaxFiles = 64;
    static constexpr size_t kMaxFileBytes = 128 * 1024;
    static constexpr size_t kMaxChunks = 600;

    Status rebuild(const Paths& paths, RagStats* stats = nullptr);
    Status save(const std::string& path) const;
    Status load(const std::string& path);

    std::vector<RagHit> query(const std::string& text, size_t top_k = 4) const;
    static std::string format_context(const std::vector<RagHit>& hits, size_t max_chars = 900);

    size_t document_count() const { return doc_count_; }
    size_t chunk_count() const { return chunks_.size(); }
    const std::vector<RagChunk>& chunks() const { return chunks_; }

private:
    size_t doc_count_ = 0;
    std::vector<RagChunk> chunks_;
};

}  // namespace tn
