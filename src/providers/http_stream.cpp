// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/http.hpp"

#include <algorithm>
#include <charconv>
#include <cctype>
#include <string_view>

namespace tn {
namespace {

bool read_number(std::string_view text, uint64_t& value, int base = 10) {
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value, base);
    return parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size();
}

}  // namespace

bool accepts_stream_body(const HttpResponse& response, const HttpOptions& options) {
    if (!response.ok()) return false;
    if (!options.has_range) return response.status == 200;
    uint64_t start = 0, end = 0, total = 0;
    return response.status == 206 && response.content_range(start, end, total) &&
           start == options.range_start && end >= start && end < total &&
           (!options.has_range_end || end <= options.range_end);
}

Result<HttpResponse> follow_http_redirects(HttpRequest request, const HttpOptions& options,
                                          const HttpRequestFn& once) {
    using Response = Result<HttpResponse>;
    for (int redirect = 0; redirect <= 5; ++redirect) {
        const auto url = parse_url(request.url);
        if (!url.ok()) return Response::failure(url.status);
        if (!url->userinfo.empty()) return Response::failure(Code::InvalidArgument, "HTTP userinfo is unsupported");
        auto response = once(request);
        if (!response.ok() || !options.follow_redirects || (request.method != "GET" && request.method != "HEAD"))
            return response;
        const int status = response->status;
        if (status != 301 && status != 302 && status != 303 && status != 307 && status != 308) return response;
        auto location = response->header("Location");
        if (location.empty()) return response;
        if (location.rfind("//", 0) == 0) location = (url->tls ? "https:" : "http:") + location;
        else if (location.front() == '/') location = url->origin() + location;
        const auto target = parse_url(location);
        if (!target.ok() || !target->userinfo.empty() || (url->tls && !target->tls))
            return Response::failure(Code::Network, "Invalid or insecure redirect");
        if (target->origin() != url->origin()) request.headers.clear();
        request.url = std::move(location);
    }
    return Response::failure(Code::Network, "Too many HTTP redirects");
}

Result<HttpResponse> read_http_stream(const HttpReadFn& read, const HttpOptions& options,
                                      const ChunkSink& sink, const CancelFn& cancelled) {
    using Response = Result<HttpResponse>;
    HttpResponse response;
    char buffer[8192];
    std::string pending;
    auto refill = [&]() {
        if (cancelled && cancelled()) return -2;
        const int n = read(buffer, sizeof(buffer));
        if (n > 0) pending.append(buffer, static_cast<size_t>(n));
        return n;
    };
    auto read_failure = [&](int n) {
        return n == -2 ? Response::failure(Code::Cancelled, "cancelled") :
                         Response::failure(Code::Network, "HTTP response ended before it was complete");
    };
    size_t header_end = pending.find("\r\n\r\n");
    while (header_end == std::string::npos) {
        if (pending.size() >= 32768) return Response::failure(Code::Exhausted, "HTTP headers exceed 32 KiB");
        const int n = refill();
        if (n <= 0) return read_failure(n);
        header_end = pending.find("\r\n\r\n");
    }
    if (header_end > 32768) return Response::failure(Code::Exhausted, "HTTP headers exceed 32 KiB");
    const auto first_space = pending.find(' ');
    uint64_t status = 0;
    if (pending.compare(0, 5, "HTTP/") != 0 || first_space == std::string::npos ||
        first_space + 4 > header_end || !read_number(std::string_view(pending).substr(first_space + 1, 3), status) ||
        status < 100 || status > 599)
        return Response::failure(Code::ParseError, "Invalid HTTP status");
    response.status = static_cast<int>(status);
    size_t pos = pending.find("\r\n") + 2;
    while (pos < header_end) {
        const auto end = pending.find("\r\n", pos);
        const auto colon = pending.find(':', pos);
        if (colon >= end) return Response::failure(Code::ParseError, "Invalid HTTP header");
        const auto value = std::min(pending.find_first_not_of(" \t", colon + 1), end);
        response.headers.emplace_back(pending.substr(pos, colon - pos), pending.substr(value, end - value));
        pos = end + 2;
    }
    pending.erase(0, header_end + 4);
    if (response.status < 200 || response.status == 204 || response.status == 304 ||
        (response.status >= 300 && response.status < 400) || (sink && !accepts_stream_body(response, options)))
        return Response::success(std::move(response));

    uint64_t total = 0;
    auto emit = [&](size_t count) {
        const auto bounded = static_cast<size_t>(std::min<uint64_t>(count, options.max_body_bytes - total));
        if (bounded > 0) {
            if (sink) {
                if (!sink(pending.data(), bounded)) return false;
            } else {
                response.body.append(pending.data(), bounded);
            }
        }
        total += bounded;
        response.truncated = bounded != count;
        pending.erase(0, count);
        return true;
    };

    auto transfer = response.header("Transfer-Encoding");
    std::transform(transfer.begin(), transfer.end(), transfer.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    const bool chunked = transfer == "chunked";
    if (!transfer.empty() && !chunked)
        return Response::failure(Code::Unsupported, "Unsupported HTTP transfer encoding");
    const auto length = response.header("Content-Length");
    uint64_t remaining = 0;
    if (!chunked && !length.empty() && !read_number(length, remaining))
        return Response::failure(Code::ParseError, "Invalid HTTP content length");
    if (!chunked) {
        while (length.empty() || remaining > 0) {
            if (pending.empty()) {
                const int n = refill();
                if (n == 0 && length.empty()) break;
                if (n <= 0) return read_failure(n);
            }
            const auto count = length.empty() ? pending.size() : static_cast<size_t>(std::min<uint64_t>(pending.size(), remaining));
            if (!emit(count)) return Response::failure(Code::Cancelled, "sink aborted");
            if (response.truncated) break;
            if (!length.empty()) remaining -= count;
        }
        return Response::success(std::move(response));
    }

    for (;;) {
        auto end = pending.find("\r\n");
        while (end == std::string::npos) {
            if (pending.size() > 1024) return Response::failure(Code::ParseError, "Invalid HTTP chunk header");
            const int n = refill();
            if (n <= 0) return read_failure(n);
            end = pending.find("\r\n");
        }
        const std::string_view size_line(pending.data(), std::min(end, pending.find(';')));
        if (end > 1024 || !read_number(size_line, remaining, 16))
            return Response::failure(Code::ParseError, "Invalid HTTP chunk size");
        pending.erase(0, end + 2);
        if (remaining == 0) return Response::success(std::move(response));
        while (remaining > 0) {
            if (pending.empty()) {
                const int n = refill();
                if (n <= 0) return read_failure(n);
            }
            const auto count = static_cast<size_t>(std::min<uint64_t>(remaining, pending.size()));
            if (!emit(count)) return Response::failure(Code::Cancelled, "sink aborted");
            if (response.truncated) return Response::success(std::move(response));
            remaining -= count;
        }
        while (pending.size() < 2) {
            const int n = refill();
            if (n <= 0) return read_failure(n);
        }
        if (pending.compare(0, 2, "\r\n") != 0)
            return Response::failure(Code::ParseError, "Invalid HTTP chunk delimiter");
        pending.erase(0, 2);
    }
}

}  // namespace tn
