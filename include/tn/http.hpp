// Minimal HTTP client abstraction.
//
// Two real transports exist:
//   * Windows: WinHTTP (TLS included, verified on the development host)
//   * POSIX/Horizon: BSD sockets, plain HTTP; HTTPS reports a clear error
//     unless the build provides mbedTLS (see docs/upstream-research.md).
// A MockTransport drives the provider and download-manager tests without a
// network, so CI is deterministic.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "tn/status.hpp"

namespace tn {

struct Url {
    bool tls = true;
    std::string host;
    uint16_t port = 443;
    std::string path = "/";
    std::string query;  // without '?'
    std::string userinfo;

    std::string path_and_query() const { return query.empty() ? path : path + "?" + query; }
    std::string origin() const;
};

Result<Url> parse_url(const std::string& url);
std::string url_encode(const std::string& value);
std::string url_decode(const std::string& value);
using QueryPairs = std::vector<std::pair<std::string, std::string>>;
std::string build_query(const QueryPairs& pairs);
std::string join_url(const std::string& base, const std::string& path, const QueryPairs& query = {});

struct HttpRequest {
    std::string method = "GET";
    std::string url;
    std::vector<std::pair<std::string, std::string>> headers;
    std::string body;
    std::string content_type;
};

struct HttpResponse {
    int status = 0;
    std::vector<std::pair<std::string, std::string>> headers;
    std::string body;
    bool truncated = false;

    std::string header(const std::string& name) const;
    bool ok() const { return status >= 200 && status < 300; }
    // Parses a Content-Range: bytes 0-99/1000 header. Returns false if absent.
    bool content_range(uint64_t& start, uint64_t& end, uint64_t& total) const;
};

struct HttpOptions {
    bool follow_redirects = true;
    bool has_range = false;
    uint64_t range_start = 0;
    uint64_t range_end = 0;  // inclusive; ignored when has_range_end == false
    bool has_range_end = false;
    int timeout_ms = 30000;
    std::string user_agent = "TegraNova/0.1";
    uint64_t max_body_bytes = 512ull * 1024 * 1024;  // guard against runaway bodies
};

using ChunkSink = std::function<bool(const void* data, size_t len)>;
using CancelFn = std::function<bool()>;
using HttpReadFn = std::function<int(char*, size_t)>;
using HttpRequestFn = std::function<Result<HttpResponse>(const HttpRequest&)>;

bool accepts_stream_body(const HttpResponse& response, const HttpOptions& options);
Result<HttpResponse> follow_http_redirects(HttpRequest request, const HttpOptions& options,
                                          const HttpRequestFn& once);
Result<HttpResponse> read_http_stream(const HttpReadFn& read, const HttpOptions& options,
                                      const ChunkSink& sink, const CancelFn& cancelled);

class HttpTransport {
public:
    virtual ~HttpTransport() = default;
    // When `sink` is set, body bytes are streamed to it and HttpResponse::body
    // stays empty. Returning false from the sink aborts the transfer.
    virtual Result<HttpResponse> request(const HttpRequest& request, const HttpOptions& options,
                                         const ChunkSink& sink = nullptr, const CancelFn& cancelled = nullptr) = 0;
    virtual bool supports_tls() const = 0;
    virtual std::string name() const = 0;
};

std::unique_ptr<HttpTransport> make_http_transport();

// Deterministic transport for tests. Routes match method + URL prefix.
class MockTransport : public HttpTransport {
public:
    struct Route {
        std::string method;
        std::string url_prefix;
        HttpResponse response;
        // When non-empty, the body is served in these chunk sizes (tests resume).
        std::vector<size_t> chunk_sizes;
        bool honor_range = false;
    };
    void add_route(Route route);
    void set_fail_next_times(int times, Code code, const std::string& message);

    Result<HttpResponse> request(const HttpRequest& request, const HttpOptions& options, const ChunkSink& sink,
                                 const CancelFn& cancelled) override;
    bool supports_tls() const override { return true; }
    std::string name() const override { return "mock"; }

    const std::vector<HttpRequest>& requests() const { return requests_; }
    void clear_history() { requests_.clear(); }

private:
    std::vector<Route> routes_;
    std::vector<HttpRequest> requests_;
    int failures_left_ = 0;
    Code failure_code_ = Code::Network;
    std::string failure_message_;
};

}  // namespace tn
