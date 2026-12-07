// BSD-socket HTTP transport for POSIX hosts and Horizon.
//
// Plain HTTP works everywhere. HTTPS needs a TLS stack: the Switch build links
// mbedTLS when TEGRANOVA_WITH_MBEDTLS is defined (devkitPro package
// switch-mbedtls). Without it the transport fails with an explicit reason
// instead of silently pretending to download.
// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef _WIN32

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <string>

#include "tn/http.hpp"
#include "tn/log.hpp"
#include "cacert_data.hpp"

#if defined(__SWITCH__)
#include <switch.h>
#endif

#ifdef TEGRANOVA_WITH_MBEDTLS
#include <mbedtls/ctr_drbg.h>
#include <mbedtls/entropy.h>
#include <mbedtls/net_sockets.h>
#include <mbedtls/ssl.h>
#include <mbedtls/x509_crt.h>
#endif

namespace tn {
namespace {

[[maybe_unused]] int last_error() { return errno; }

class PosixTransport : public HttpTransport {
public:
    Result<HttpResponse> request(const HttpRequest& req, const HttpOptions& opt, const ChunkSink& sink,
                                 const CancelFn& cancelled) override {
        auto url = parse_url(req.url);
        if (!url.ok()) return Result<HttpResponse>::failure(url.status);
        if (url->tls) {
#ifndef TEGRANOVA_WITH_MBEDTLS
            return Result<HttpResponse>::failure(
                Code::Unsupported,
                "HTTPS requires a TLS stack; this build has no mbedTLS (see docs/upstream-research.md). "
                "Use the Windows harness or rebuild with TEGRANOVA_WITH_MBEDTLS.");
#else
            return request_tls(req, opt, *url, sink, cancelled);
#endif
        }
        return request_plain(req, opt, *url, sink, cancelled);
    }

    bool supports_tls() const override {
#ifdef TEGRANOVA_WITH_MBEDTLS
        return true;
#else
        return false;
#endif
    }
    std::string name() const override {
#ifdef TEGRANOVA_WITH_MBEDTLS
        return "socket+mbedtls";
#else
        return "socket";
#endif
    }

private:
    Result<HttpResponse> request_plain(const HttpRequest& req, const HttpOptions& opt, const Url& url,
                                       const ChunkSink& sink, const CancelFn& cancelled) {
        addrinfo hints{};
        hints.ai_family = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;
        addrinfo* res = nullptr;
        const std::string port = std::to_string(url.port);
        if (getaddrinfo(url.host.c_str(), port.c_str(), &hints, &res) != 0 || !res) {
            return Result<HttpResponse>::failure(Code::Network, "DNS lookup failed for " + url.host);
        }
        int fd = -1;
        for (addrinfo* it = res; it; it = it->ai_next) {
            fd = static_cast<int>(::socket(it->ai_family, it->ai_socktype, it->ai_protocol));
            if (fd < 0) continue;
            if (::connect(fd, it->ai_addr, static_cast<socklen_t>(it->ai_addrlen)) == 0) break;
            ::close(fd);
            fd = -1;
        }
        freeaddrinfo(res);
        if (fd < 0) return Result<HttpResponse>::failure(Code::Network, "connect failed to " + url.host);

        std::string head = req.method + " " + url.path_and_query() + " HTTP/1.1\r\n";
        head += "Host: " + url.host + "\r\n";
        head += "User-Agent: " + opt.user_agent + "\r\n";
        head += "Accept: */*\r\n";
        head += "Connection: close\r\n";
        for (const auto& kv : req.headers) head += kv.first + ": " + kv.second + "\r\n";
        if (!req.content_type.empty()) head += "Content-Type: " + req.content_type + "\r\n";
        if (opt.has_range) {
            head += "Range: bytes=" + std::to_string(opt.range_start) + "-";
            if (opt.has_range_end) head += std::to_string(opt.range_end);
            head += "\r\n";
        }
        if (!req.body.empty()) head += "Content-Length: " + std::to_string(req.body.size()) + "\r\n";
        head += "\r\n";
        if (!send_all(fd, head.data(), head.size()) ||
            (!req.body.empty() && !send_all(fd, req.body.data(), req.body.size()))) {
            ::close(fd);
            return Result<HttpResponse>::failure(Code::Network, "send failed");
        }
        Result<HttpResponse> result = read_response(fd, opt, sink, cancelled, false);
        ::close(fd);
        return result;
    }

#ifdef TEGRANOVA_WITH_MBEDTLS
    Result<HttpResponse> request_tls(const HttpRequest& req, const HttpOptions& opt, const Url& url,
                                     const ChunkSink& sink, const CancelFn& cancelled) {
        mbedtls_ssl_context ssl;
        mbedtls_ssl_config conf;
        mbedtls_x509_crt cacert;
        mbedtls_ctr_drbg_context ctr_drbg;
        mbedtls_entropy_context entropy;
        mbedtls_ssl_init(&ssl);
        mbedtls_ssl_config_init(&conf);
        mbedtls_x509_crt_init(&cacert);
        mbedtls_ctr_drbg_init(&ctr_drbg);
        mbedtls_entropy_init(&entropy);
        auto cleanup = [&] {
            mbedtls_ssl_free(&ssl);
            mbedtls_ssl_config_free(&conf);
            mbedtls_x509_crt_free(&cacert);
            mbedtls_ctr_drbg_free(&ctr_drbg);
            mbedtls_entropy_free(&entropy);
        };
        const char* pers = "tegranova";
        if (mbedtls_ctr_drbg_seed(&ctr_drbg, mbedtls_entropy_func, &entropy,
                                  reinterpret_cast<const unsigned char*>(pers), std::strlen(pers)) != 0) {
            cleanup();
            return Result<HttpResponse>::failure(Code::Auth, "mbedtls RNG seed failed");
        }
        // The CA bundle is compiled into the binary (scripts/embed_cacert.py). A parse
        // error aborts the connection instead of downgrading it. A positive return
        // means some roots were skipped; the remaining roots still verify the peer.
        const int ca_rc = mbedtls_x509_crt_parse(&cacert, kCaBundlePem, static_cast<size_t>(kCaBundlePemSize));
        if (ca_rc < 0) {
            cleanup();
            return Result<HttpResponse>::failure(Code::Unsupported,
                                                 "embedded CA bundle could not be parsed; refusing an unverified TLS connection");
        }
        if (ca_rc > 0) {
            Log::instance().logf(LogLevel::Debug, "tls", "%d CA certificates in the bundle were skipped", ca_rc);
        }
        mbedtls_net_context net;
        mbedtls_net_init(&net);
        if (mbedtls_ssl_config_defaults(&conf, MBEDTLS_SSL_IS_CLIENT, MBEDTLS_SSL_TRANSPORT_STREAM,
                                        MBEDTLS_SSL_PRESET_DEFAULT) != 0) {
            mbedtls_net_free(&net);
            cleanup();
            return Result<HttpResponse>::failure(Code::Internal, "mbedtls config failed");
        }
        mbedtls_ssl_conf_ca_chain(&conf, &cacert, nullptr);
        mbedtls_ssl_conf_rng(&conf, mbedtls_ctr_drbg_random, &ctr_drbg);
        mbedtls_ssl_conf_authmode(&conf, MBEDTLS_SSL_VERIFY_REQUIRED);
        if (mbedtls_ssl_setup(&ssl, &conf) != 0) {
            mbedtls_net_free(&net);
            cleanup();
            return Result<HttpResponse>::failure(Code::Internal, "mbedtls setup failed");
        }
        mbedtls_ssl_set_hostname(&ssl, url.host.c_str());
        if (mbedtls_net_connect(&net, url.host.c_str(), std::to_string(url.port).c_str(), MBEDTLS_NET_PROTO_TCP) != 0) {
            mbedtls_net_free(&net);
            cleanup();
            return Result<HttpResponse>::failure(Code::Network, "TLS connect failed");
        }
        mbedtls_ssl_set_bio(&ssl, &net, mbedtls_net_send, mbedtls_net_recv, nullptr);
        int rc = 0;
        while ((rc = mbedtls_ssl_handshake(&ssl)) != 0) {
            if (rc != MBEDTLS_ERR_SSL_WANT_READ && rc != MBEDTLS_ERR_SSL_WANT_WRITE) {
                mbedtls_net_free(&net);
                cleanup();
                return Result<HttpResponse>::failure(Code::Auth, "TLS handshake failed");
            }
        }
        std::string head = req.method + " " + url.path_and_query() + " HTTP/1.1\r\n";
        head += "Host: " + url.host + "\r\nUser-Agent: " + opt.user_agent + "\r\nAccept: */*\r\n";
        for (const auto& kv : req.headers) head += kv.first + ": " + kv.second + "\r\n";
        if (!req.content_type.empty()) head += "Content-Type: " + req.content_type + "\r\n";
        if (opt.has_range) {
            head += "Range: bytes=" + std::to_string(opt.range_start) + "-";
            if (opt.has_range_end) head += std::to_string(opt.range_end);
            head += "\r\n";
        }
        if (!req.body.empty()) head += "Content-Length: " + std::to_string(req.body.size()) + "\r\n";
        head += "\r\n";
        if (mbedtls_ssl_write(&ssl, reinterpret_cast<const unsigned char*>(head.data()), head.size()) < 0) {
            mbedtls_net_free(&net);
            cleanup();
            return Result<HttpResponse>::failure(Code::Network, "TLS send failed");
        }
        std::string raw;
        unsigned char buf[8192];
        while (true) {
            const int n = mbedtls_ssl_read(&ssl, buf, sizeof(buf));
            if (n == 0) break;
            if (n < 0) {
                if (n == MBEDTLS_ERR_SSL_WANT_READ || n == MBEDTLS_ERR_SSL_WANT_WRITE) continue;
                break;
            }
            raw.append(reinterpret_cast<char*>(buf), static_cast<size_t>(n));
        }
        mbedtls_net_free(&net);
        cleanup();
        // Reuse the same parsing path by feeding the buffered response.
        return parse_buffer(raw, opt, sink, cancelled);
    }
#endif

    static bool send_all(int fd, const void* data, size_t len) {
        const char* p = static_cast<const char*>(data);
        while (len > 0) {
            const ssize_t n = ::send(fd, p, len, 0);
            if (n <= 0) return false;
            p += n;
            len -= static_cast<size_t>(n);
        }
        return true;
    }

    static Result<HttpResponse> parse_buffer(const std::string& raw, const HttpOptions& opt, const ChunkSink& sink,
                                             const CancelFn& cancelled) {
        HttpResponse out;
        const size_t head_end = raw.find("\r\n\r\n");
        if (head_end == std::string::npos) return Result<HttpResponse>::failure(Code::ParseError, "no header end");
        const std::string head = raw.substr(0, head_end);
        std::string body = raw.substr(head_end + 4);
        size_t pos = head.find("\r\n");
        const std::string status_line = head.substr(0, pos);
        const size_t sp = status_line.find(' ');
        out.status = sp == std::string::npos ? 0 : std::atoi(status_line.c_str() + sp + 1);
        while (pos != std::string::npos && pos + 2 < head.size()) {
            pos += 2;
            const size_t line_end = head.find("\r\n", pos);
            if (line_end == std::string::npos) break;
            const std::string line = head.substr(pos, line_end - pos);
            const size_t colon = line.find(':');
            if (colon != std::string::npos) out.headers.emplace_back(line.substr(0, colon), line.substr(colon + 2));
            pos = line_end;
        }
        // Chunked decoding
        std::string decoded;
        const std::string te = out.header("transfer-encoding");
        if (te.find("chunked") != std::string::npos) {
            size_t i = 0;
            while (i < body.size()) {
                size_t line_end = body.find("\r\n", i);
                if (line_end == std::string::npos) break;
                const std::string hex = body.substr(i, line_end - i);
                const size_t chunk = static_cast<size_t>(std::strtoul(hex.c_str(), nullptr, 16));
                i = line_end + 2;
                if (chunk == 0) break;
                if (i + chunk > body.size()) break;
                decoded.append(body, i, chunk);
                i += chunk + 2;
            }
            body.swap(decoded);
        }
        if (body.size() > opt.max_body_bytes) {
            body.resize(static_cast<size_t>(opt.max_body_bytes));
            out.truncated = true;
        }
        if (sink) {
            if (!body.empty() && !sink(body.data(), body.size())) {
                return Result<HttpResponse>::failure(Code::Cancelled, "sink aborted");
            }
        } else {
            out.body = std::move(body);
        }
        if (cancelled && cancelled()) return Result<HttpResponse>::failure(Code::Cancelled, "cancelled");
        return Result<HttpResponse>::success(std::move(out));
    }

    Result<HttpResponse> read_response(int fd, const HttpOptions& opt, const ChunkSink& sink, const CancelFn& cancelled,
                                       bool /*tls*/) {
        std::string raw;
        char buf[16384];
        while (true) {
            if (cancelled && cancelled()) return Result<HttpResponse>::failure(Code::Cancelled, "cancelled");
            fd_set set;
            FD_ZERO(&set);
            FD_SET(fd, &set);
            timeval tv{};
            tv.tv_sec = 30;
            const int ready = ::select(fd + 1, &set, nullptr, nullptr, &tv);
            if (ready <= 0) break;
            const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            raw.append(buf, static_cast<size_t>(n));
            if (raw.size() > opt.max_body_bytes) break;
            // Stop once the announced Content-Length arrived (no keep-alive).
            const size_t head_end = raw.find("\r\n\r\n");
            if (head_end != std::string::npos) {
                std::string lower_head = raw.substr(0, head_end);
                std::transform(lower_head.begin(), lower_head.end(), lower_head.begin(),
                               [](unsigned char c) { return static_cast<char>(::tolower(c)); });
                const size_t cl = lower_head.find("content-length: ");
                const bool chunked = lower_head.find("transfer-encoding: chunked") != std::string::npos;
                if (cl != std::string::npos && !chunked) {
                    const size_t len = static_cast<size_t>(
                        std::strtoul(lower_head.c_str() + cl + 16, nullptr, 10));
                    if (raw.size() >= head_end + 4 + len) break;
                }
                if (chunked && raw.size() >= head_end + 4 + 5 && raw.find("0\r\n\r\n") != std::string::npos) break;
            }
        }
        return parse_buffer(raw, opt, sink, cancelled);
    }
};

}  // namespace

std::unique_ptr<HttpTransport> make_http_transport() { return std::make_unique<PosixTransport>(); }

}  // namespace tn

#endif  // !_WIN32
