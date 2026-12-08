// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/http.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstring>
#include <string_view>

#include "tn/log.hpp"

namespace tn {
namespace {

bool read_number(std::string_view text, uint64_t& value, int base = 10) {
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value, base);
    return parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size();
}

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(::tolower(c)); });
    return s;
}

std::string trim(const std::string& s) {
    size_t b = 0, e = s.size();
    while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

bool parse_uint(const std::string& s, uint64_t& out) {
    if (s.empty()) return false;
    uint64_t v = 0;
    for (char c : s) {
        if (c < '0' || c > '9') return false;
        v = v * 10 + static_cast<uint64_t>(c - '0');
    }
    out = v;
    return true;
}

}  // namespace

std::string Url::origin() const {
    std::string o = tls ? "https://" : "http://";
    o += host;
    const uint16_t default_port = tls ? 443 : 80;
    if (port != default_port) o += ":" + std::to_string(port);
    return o;
}

Result<Url> parse_url(const std::string& url) {
    if (std::any_of(url.begin(), url.end(), [](unsigned char ch) { return ch <= 32 || ch == 127 || ch == '\\'; }))
        return Result<Url>::failure(Code::InvalidArgument, "Invalid characters in URL");
    Url u;
    std::string rest = url;
    if (rest.rfind("https://", 0) == 0) {
        u.tls = true;
        u.port = 443;
        rest = rest.substr(8);
    } else if (rest.rfind("http://", 0) == 0) {
        u.tls = false;
        u.port = 80;
        rest = rest.substr(7);
    } else {
        return Result<Url>::failure(Code::InvalidArgument, "url must start with http:// or https://");
    }
    const size_t slash = rest.find('/');
    std::string authority = slash == std::string::npos ? rest : rest.substr(0, slash);
    u.path = slash == std::string::npos ? "/" : rest.substr(slash);
    const size_t at = authority.find('@');
    if (at != std::string::npos) {
        u.userinfo = authority.substr(0, at);
        authority = authority.substr(at + 1);
    }
    // IPv6 literals are not needed for the supported providers.
    const size_t colon = authority.rfind(':');
    if (colon != std::string::npos && authority.find(']') == std::string::npos) {
        const std::string port = authority.substr(colon + 1);
        uint64_t p = 0;
        if (!parse_uint(port, p) || p == 0 || p > 65535) {
            return Result<Url>::failure(Code::InvalidArgument, "invalid port in url");
        }
        u.port = static_cast<uint16_t>(p);
        authority = authority.substr(0, colon);
    }
    if (authority.empty()) return Result<Url>::failure(Code::InvalidArgument, "url has no host");
    u.host = authority;
    const size_t q = u.path.find('?');
    if (q != std::string::npos) {
        u.query = u.path.substr(q + 1);
        u.path = u.path.substr(0, q);
    }
    if (u.path.empty()) u.path = "/";
    return Result<Url>::success(u);
}

std::string url_encode(const std::string& value) {
    static const char* hex = "0123456789ABCDEF";
    std::string out;
    out.reserve(value.size() * 3);
    for (unsigned char c : value) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('%');
            out.push_back(hex[c >> 4]);
            out.push_back(hex[c & 0xF]);
        }
    }
    return out;
}

std::string url_decode(const std::string& value) {
    std::string out;
    out.reserve(value.size());
    for (size_t i = 0; i < value.size(); ++i) {
        if (value[i] == '%' && i + 2 < value.size()) {
            auto hexval = [](char c) -> int {
                if (c >= '0' && c <= '9') return c - '0';
                if (c >= 'a' && c <= 'f') return c - 'a' + 10;
                if (c >= 'A' && c <= 'F') return c - 'A' + 10;
                return -1;
            };
            const int hi = hexval(value[i + 1]);
            const int lo = hexval(value[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out.push_back(static_cast<char>((hi << 4) | lo));
                i += 2;
                continue;
            }
        }
        out.push_back(value[i]);
    }
    return out;
}

std::string build_query(const QueryPairs& pairs) {
    std::string out;
    for (const auto& kv : pairs) {
        if (kv.second.empty()) continue;
        if (!out.empty()) out.push_back('&');
        out += url_encode(kv.first) + "=" + url_encode(kv.second);
    }
    return out;
}

std::string join_url(const std::string& base, const std::string& path, const QueryPairs& query) {
    std::string out = base;
    if (!out.empty() && out.back() == '/') out.pop_back();
    if (path.empty() || path[0] != '/') out += '/';
    out += path;
    const std::string q = build_query(query);
    if (!q.empty()) out += "?" + q;
    return out;
}

std::string HttpResponse::header(const std::string& name) const {
    const std::string want = lower(name);
    for (const auto& kv : headers) {
        if (lower(kv.first) == want) return kv.second;
    }
    return {};
}

bool HttpResponse::content_range(uint64_t& start, uint64_t& end, uint64_t& total) const {
    std::string v = header("content-range");
    if (v.empty()) return false;
    if (lower(v).rfind("bytes ", 0) != 0) return false;
    v = v.substr(6);
    const size_t dash = v.find('-');
    const size_t slash = v.find('/');
    if (dash == std::string::npos || slash == std::string::npos) return false;
    if (!parse_uint(trim(v.substr(0, dash)), start)) return false;
    if (!parse_uint(trim(v.substr(dash + 1, slash - dash - 1)), end)) return false;
    if (!parse_uint(trim(v.substr(slash + 1)), total)) total = 0;
    return true;
}

void MockTransport::add_route(Route route) { routes_.push_back(std::move(route)); }

void MockTransport::set_fail_next_times(int times, Code code, const std::string& message) {
    failures_left_ = times;
    failure_code_ = code;
    failure_message_ = message;
}

Result<HttpResponse> MockTransport::request(const HttpRequest& request, const HttpOptions& options,
                                            const ChunkSink& sink, const CancelFn& cancelled) {
    requests_.push_back(request);
    if (failures_left_ > 0) {
        --failures_left_;
        return Result<HttpResponse>::failure(failure_code_, failure_message_);
    }
    const Route* match = nullptr;
    for (const auto& r : routes_) {
        if (request.method != r.method) continue;
        if (request.url.rfind(r.url_prefix, 0) != 0) continue;
        match = &r;
        break;
    }
    if (!match) {
        HttpResponse nf;
        nf.status = 404;
        nf.body = "{\"error\":\"no mock route for " + request.method + " " + request.url + "\"}";
        return Result<HttpResponse>::success(nf);
    }
    HttpResponse resp = match->response;
    if (match->honor_range && options.has_range) {
        const uint64_t total = resp.body.size();
        if (options.range_start >= total) {
            resp.status = 416;
            resp.body.clear();
            return Result<HttpResponse>::success(resp);
        }
        uint64_t end = options.has_range_end ? std::min<uint64_t>(options.range_end, total - 1) : total - 1;
        std::string slice = resp.body.substr(options.range_start, end - options.range_start + 1);
        resp.status = 206;
        resp.body = slice;
        resp.headers.emplace_back("Content-Range", "bytes " + std::to_string(options.range_start) + "-" +
                                                       std::to_string(end) + "/" + std::to_string(total));
    }
    if (cancelled && cancelled()) return Result<HttpResponse>::failure(Code::Cancelled, "cancelled");
    if (sink) {
        if (!accepts_stream_body(resp, options)) {
            resp.body.clear();
            return Result<HttpResponse>::success(std::move(resp));
        }
        if (match->chunk_sizes.empty()) {
            if (!resp.body.empty() && !sink(resp.body.data(), resp.body.size())) {
                return Result<HttpResponse>::failure(Code::Cancelled, "sink aborted");
            }
        } else {
            size_t offset = 0;
            size_t idx = 0;
            while (offset < resp.body.size()) {
                const size_t n = std::min(match->chunk_sizes[idx % match->chunk_sizes.size()], resp.body.size() - offset);
                if (!sink(resp.body.data() + offset, n)) {
                    return Result<HttpResponse>::failure(Code::Cancelled, "sink aborted");
                }
                offset += n;
                ++idx;
                if (cancelled && cancelled()) return Result<HttpResponse>::failure(Code::Cancelled, "cancelled");
            }
        }
        resp.body.clear();
    }
    return Result<HttpResponse>::success(resp);
}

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
