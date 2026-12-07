// Download manager: resume, verification, atomic completion, preflight.
// SPDX-License-Identifier: GPL-3.0-or-later
#include <cstdint>
#include <string>

#include "test_framework.hpp"
#include "tn/download.hpp"
#include "tn/fs.hpp"
#include "tn/platform.hpp"
#include "tn/sha256.hpp"

using namespace tn;

namespace {

// Records the HttpOptions the manager uses (MockTransport itself only records
// the request), so the Range header behaviour is observable.
class RecordingTransport : public MockTransport {
public:
    std::vector<HttpOptions> options;
    Result<HttpResponse> request(const HttpRequest& req, const HttpOptions& opt, const ChunkSink& sink,
                                 const CancelFn& cancelled) override {
        options.push_back(opt);
        return MockTransport::request(req, opt, sink, cancelled);
    }
};

MockTransport::Route file_route(int status, const std::string& body, bool honor_range,
                                std::vector<size_t> chunks = {}) {
    MockTransport::Route r;
    r.method = "GET";
    r.url_prefix = "https://cdn.test/";
    r.response.status = status;
    r.response.body = body;
    r.honor_range = honor_range;
    r.chunk_sizes = std::move(chunks);
    return r;
}

std::string unique_dir(const char* tag) {
    return "build/testdata/" + std::string(tag) + "_" + std::to_string(Clock::monotonic_ns());
}

std::string sha(const std::string& s) { return Sha256::hex(s.data(), s.size()); }

}  // namespace

TEST_CASE(download_storage_preflight) {
    const std::string dir = unique_dir("dl_space");
    REQUIRE_OK(fs::ensure_dirs(dir));
    std::string err;
    CHECK(DownloadManager::storage_preflight(dir, 1024, 0, &err));
    CHECK(err.empty());
    // A request far beyond any real disk must be rejected before downloading.
    CHECK(!DownloadManager::storage_preflight(dir, 1ull << 60, 0, &err));
    CHECK(!err.empty());
    CHECK(err.find("not enough space") != std::string::npos);
}

TEST_CASE(download_enqueue_rejects_when_disk_too_small) {
    const std::string dir = unique_dir("dl_enqueue");
    REQUIRE_OK(fs::ensure_dirs(dir));
    MockTransport t;
    DownloadManager mgr(t, dir);
    DownloadTask task;
    task.url = "https://cdn.test/huge.gguf";
    task.dest_path = fs::join(dir, "huge.gguf");
    task.expected_bytes = 1ull << 60;
    auto idx = mgr.enqueue(std::move(task));
    CHECK(!idx.ok());
    CHECK_EQ(static_cast<int>(idx.status.code), static_cast<int>(Code::Exhausted));
    CHECK_EQ(mgr.tasks().size(), static_cast<size_t>(1));
    CHECK_EQ(static_cast<int>(mgr.tasks()[0].state), static_cast<int>(DownloadState::Failed));
    CHECK(!mgr.tasks()[0].error.empty());
    CHECK(t.requests().empty());
}

TEST_CASE(download_resume_uses_range_and_finishes_atomically) {
    const std::string dir = unique_dir("dl_resume");
    REQUIRE_OK(fs::ensure_dirs(dir));
    const std::string body = "resume-me-please-0123456789";
    RecordingTransport t;
    t.add_route(file_route(200, body, true, {4}));
    DownloadManager mgr(t, dir);
    DownloadTask task;
    task.id = "resume-test";
    task.url = "https://cdn.test/model.gguf";
    task.dest_path = fs::join(dir, "model.gguf");
    task.expected_bytes = body.size();
    task.expected_sha256 = sha(body);
    // Pretend an earlier run wrote the first 9 bytes.
    REQUIRE_OK(fs::write_file(DownloadManager::part_path(task.dest_path), body.substr(0, 9)));
    auto idx = mgr.enqueue(std::move(task));
    REQUIRE_OK(idx);
    DownloadTask& live = mgr.tasks()[*idx];
    Status st = mgr.run(live);
    CHECK_OK(st);
    CHECK_EQ(static_cast<int>(live.state), static_cast<int>(DownloadState::Completed));
    CHECK_EQ(live.bytes_done, static_cast<uint64_t>(body.size()));
    CHECK(t.requests().size() == 1);
    CHECK(t.options[0].has_range);
    CHECK_EQ(t.options[0].range_start, static_cast<uint64_t>(9));
    CHECK(!fs::exists(DownloadManager::part_path(live.dest_path)));
    auto content = fs::read_file(live.dest_path);
    REQUIRE_OK(content);
    CHECK_EQ(*content, body);
}

TEST_CASE(download_sha256_mismatch_removes_partial) {
    const std::string dir = unique_dir("dl_sha");
    REQUIRE_OK(fs::ensure_dirs(dir));
    const std::string body = "corrupted payload";
    MockTransport t;
    t.add_route(file_route(200, body, false));
    DownloadManager mgr(t, dir);
    DownloadTask task;
    task.url = "https://cdn.test/bad.gguf";
    task.dest_path = fs::join(dir, "bad.gguf");
    task.expected_bytes = body.size();
    task.expected_sha256 = std::string(64, 'a');
    auto idx = mgr.enqueue(std::move(task));
    REQUIRE_OK(idx);
    DownloadTask& live = mgr.tasks()[*idx];
    Status st = mgr.run(live);
    CHECK(!st.ok());
    CHECK_EQ(static_cast<int>(live.state), static_cast<int>(DownloadState::Failed));
    CHECK(live.error.find("SHA-256 mismatch") != std::string::npos);
    CHECK(!fs::exists(live.dest_path));
    CHECK(!fs::exists(DownloadManager::part_path(live.dest_path)));
}

TEST_CASE(download_size_mismatch_keeps_partial_for_resume) {
    const std::string dir = unique_dir("dl_size");
    REQUIRE_OK(fs::ensure_dirs(dir));
    const std::string body = "short body";
    MockTransport t;
    t.add_route(file_route(200, body, false));
    DownloadManager mgr(t, dir);
    DownloadTask task;
    task.url = "https://cdn.test/short.gguf";
    task.dest_path = fs::join(dir, "short.gguf");
    task.expected_bytes = body.size() + 5;
    auto idx = mgr.enqueue(std::move(task));
    REQUIRE_OK(idx);
    DownloadTask& live = mgr.tasks()[*idx];
    CHECK(!mgr.run(live).ok());
    CHECK_EQ(static_cast<int>(live.state), static_cast<int>(DownloadState::Failed));
    CHECK(live.error.find("size mismatch") != std::string::npos);
    CHECK(!fs::exists(live.dest_path));
    CHECK(fs::exists(DownloadManager::part_path(live.dest_path)));
}

TEST_CASE(download_cancel_removes_partial) {
    const std::string dir = unique_dir("dl_cancel");
    REQUIRE_OK(fs::ensure_dirs(dir));
    MockTransport t;
    t.add_route(file_route(200, "will never be written", false));
    DownloadManager mgr(t, dir);
    DownloadTask task;
    task.url = "https://cdn.test/cancel.gguf";
    task.dest_path = fs::join(dir, "cancel.gguf");
    auto idx = mgr.enqueue(std::move(task));
    REQUIRE_OK(idx);
    DownloadTask& live = mgr.tasks()[*idx];
    Status st = mgr.run(live, nullptr, [] { return true; });
    CHECK(!st.ok());
    CHECK_EQ(static_cast<int>(live.state), static_cast<int>(DownloadState::Cancelled));
    CHECK(!fs::exists(DownloadManager::part_path(live.dest_path)));
    CHECK(!fs::exists(live.dest_path));
}

TEST_CASE(download_completed_file_is_detected_without_transfer) {
    const std::string dir = unique_dir("dl_existing");
    REQUIRE_OK(fs::ensure_dirs(dir));
    const std::string body = "already here";
    const std::string dest = fs::join(dir, "done.gguf");
    REQUIRE_OK(fs::write_file(dest, body));
    MockTransport t;
    DownloadManager mgr(t, dir);
    DownloadTask task;
    task.url = "https://cdn.test/done.gguf";
    task.dest_path = dest;
    task.expected_bytes = body.size();
    task.expected_sha256 = sha(body);
    auto idx = mgr.enqueue(std::move(task));
    REQUIRE_OK(idx);
    CHECK_EQ(static_cast<int>(mgr.tasks()[*idx].state), static_cast<int>(DownloadState::Completed));
    CHECK_EQ(mgr.tasks()[*idx].bytes_done, static_cast<uint64_t>(body.size()));
    CHECK(t.requests().empty());
}

TEST_CASE(download_queue_roundtrip_and_validation) {
    const std::string dir = unique_dir("dl_queue");
    REQUIRE_OK(fs::ensure_dirs(dir));
    MockTransport t;
    DownloadManager mgr(t, dir);
    DownloadTask a;
    a.id = "a";
    a.display_name = "SmolLM2 Q8_0";
    a.url = "https://cdn.test/a.gguf";
    a.dest_path = fs::join(dir, "a.gguf");
    a.expected_bytes = 123;
    a.bytes_done = 45;
    REQUIRE_OK(mgr.enqueue(std::move(a)));
    DownloadTask b;
    b.id = "b";
    b.url = "https://cdn.test/b.gguf";
    b.dest_path = fs::join(dir, "b.gguf");
    REQUIRE_OK(mgr.enqueue(std::move(b)));
    const std::string queue = fs::join(dir, "queue.json");
    REQUIRE_OK(mgr.save_queue(queue));

    DownloadManager restored(t, dir);
    REQUIRE_OK(restored.load_queue(queue));
    CHECK_EQ(restored.tasks().size(), static_cast<size_t>(2));
    CHECK_EQ(restored.tasks()[0].display_name, std::string("SmolLM2 Q8_0"));
    CHECK_EQ(restored.tasks()[0].bytes_done, static_cast<uint64_t>(45));
    CHECK_EQ(restored.tasks()[1].id, std::string("b"));

    auto bad = Json::parse(R"({"id":"x"})");
    REQUIRE_OK(bad);
    auto parsed = DownloadTask::from_json(*bad);
    CHECK(!parsed.ok());
    CHECK_EQ(static_cast<int>(parsed.status.code), static_cast<int>(Code::ParseError));

    DownloadManager reloaded(t, dir);
    CHECK(!reloaded.load_queue(fs::join(dir, "missing.json")).ok());
    // clear_finished() drops only completed/cancelled entries.
    restored.tasks()[0].state = DownloadState::Completed;
    restored.tasks()[1].state = DownloadState::Cancelled;
    restored.clear_finished();
    CHECK(restored.tasks().empty());
}
