// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/http.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>

#include "tn/log.hpp"

namespace tn {
namespace {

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

}  // namespace tn
