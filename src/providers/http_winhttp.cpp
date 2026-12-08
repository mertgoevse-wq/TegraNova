// WinHTTP transport: real TLS for the Windows development host.
// SPDX-License-Identifier: GPL-3.0-or-later
#ifdef _WIN32

#include <windows.h>
#include <winhttp.h>

#include <algorithm>
#include <cstring>
#include <string>

#include "tn/http.hpp"
#include "tn/log.hpp"

namespace tn {
namespace {

struct WinHttpHandles {
    HINTERNET session = nullptr;
    HINTERNET connect = nullptr;
    HINTERNET request = nullptr;
    ~WinHttpHandles() {
        if (request) WinHttpCloseHandle(request);
        if (connect) WinHttpCloseHandle(connect);
        if (session) WinHttpCloseHandle(session);
    }
};

std::wstring widen(const std::string& s) {
    if (s.empty()) return {};
    const int len = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring out(static_cast<size_t>(len), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), len);
    return out;
}

std::string narrow(const std::wstring& s) {
    if (s.empty()) return {};
    const int len = WideCharToMultiByte(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0, nullptr, nullptr);
    std::string out(static_cast<size_t>(len), '\0');
    WideCharToMultiByte(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), len, nullptr, nullptr);
    return out;
}

class WinHttpTransport : public HttpTransport {
public:
    Result<HttpResponse> request(const HttpRequest& req, const HttpOptions& opt, const ChunkSink& sink,
                                 const CancelFn& cancelled) override {
        return follow_http_redirects(req, opt, [&](const HttpRequest& next) {
            return request_once(next, opt, sink, cancelled);
        });
    }

private:
    Result<HttpResponse> request_once(const HttpRequest& req, const HttpOptions& opt, const ChunkSink& sink,
                                      const CancelFn& cancelled) {
        auto url = parse_url(req.url);
        if (!url.ok()) return Result<HttpResponse>::failure(url.status);
        WinHttpHandles h;
        const DWORD access = url->host == "127.0.0.1" ? WINHTTP_ACCESS_TYPE_NO_PROXY : WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY;
        h.session = WinHttpOpen(L"TegraNova/0.1", access, WINHTTP_NO_PROXY_NAME,
                                WINHTTP_NO_PROXY_BYPASS, 0);
        if (!h.session) return Result<HttpResponse>::failure(Code::Network, "WinHttpOpen failed");
        const int timeout = opt.timeout_ms > 0 ? opt.timeout_ms : 30000;
        WinHttpSetTimeouts(h.session, timeout, timeout, timeout, timeout);
        const std::wstring host = widen(url->host);
        h.connect = WinHttpConnect(h.session, host.c_str(), url->port, 0);
        if (!h.connect) return Result<HttpResponse>::failure(Code::Network, "WinHttpConnect failed: " + url->host);
        const std::wstring path = widen(url->path_and_query());
        const std::wstring method = widen(req.method);
        h.request = WinHttpOpenRequest(h.connect, method.c_str(), path.c_str(), nullptr, WINHTTP_NO_REFERER,
                                       WINHTTP_DEFAULT_ACCEPT_TYPES, url->tls ? WINHTTP_FLAG_SECURE : 0);
        if (!h.request) return Result<HttpResponse>::failure(Code::Network, "WinHttpOpenRequest failed");
        DWORD policy = WINHTTP_OPTION_REDIRECT_POLICY_NEVER;
        if (!WinHttpSetOption(h.request, WINHTTP_OPTION_REDIRECT_POLICY, &policy, sizeof(policy)))
            return Result<HttpResponse>::failure(Code::Network, "Could not disable WinHTTP's automatic redirects");

        std::wstring headers = widen("User-Agent: " + opt.user_agent + "\r\nAccept: application/json\r\n");
        for (const auto& kv : req.headers) headers += widen(kv.first + ": " + kv.second + "\r\n");
        if (!req.content_type.empty()) headers += widen("Content-Type: " + req.content_type + "\r\n");
        if (opt.has_range) {
            std::string range = "Range: bytes=" + std::to_string(opt.range_start) + "-";
            if (opt.has_range_end) range += std::to_string(opt.range_end);
            range += "\r\n";
            headers += widen(range);
        }
        BOOL sent = WinHttpSendRequest(h.request, headers.c_str(), static_cast<DWORD>(-1L),
                                       req.body.empty() ? WINHTTP_NO_REQUEST_DATA : const_cast<char*>(req.body.data()),
                                       static_cast<DWORD>(req.body.size()), static_cast<DWORD>(req.body.size()), 0);
        if (!sent) {
            return Result<HttpResponse>::failure(Code::Network,
                                                 "WinHttpSendRequest failed (" + std::to_string(GetLastError()) + ")");
        }
        if (!WinHttpReceiveResponse(h.request, nullptr)) {
            return Result<HttpResponse>::failure(Code::Network, "WinHttpReceiveResponse failed");
        }
        HttpResponse out;
        DWORD status = 0, status_size = sizeof(status);
        WinHttpQueryHeaders(h.request, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                            WINHTTP_HEADER_NAME_BY_INDEX, &status, &status_size, WINHTTP_NO_HEADER_INDEX);
        out.status = static_cast<int>(status);

        DWORD raw_size = 0;
        WinHttpQueryHeaders(h.request, WINHTTP_QUERY_RAW_HEADERS_CRLF, WINHTTP_HEADER_NAME_BY_INDEX, nullptr,
                            &raw_size, WINHTTP_NO_HEADER_INDEX);
        if (raw_size > 0) {
            std::wstring raw(raw_size / sizeof(wchar_t), L'\0');
            if (WinHttpQueryHeaders(h.request, WINHTTP_QUERY_RAW_HEADERS_CRLF, WINHTTP_HEADER_NAME_BY_INDEX,
                                    raw.data(), &raw_size, WINHTTP_NO_HEADER_INDEX)) {
                const std::string text = narrow(raw);
                size_t pos = text.find("\r\n");
                pos = pos == std::string::npos ? text.size() : pos + 2;
                while (pos < text.size()) {
                    const size_t line_end = text.find("\r\n", pos);
                    if (line_end == std::string::npos || line_end == pos) break;
                    const std::string line = text.substr(pos, line_end - pos);
                    const size_t colon = line.find(':');
                    if (colon != std::string::npos) {
                        out.headers.emplace_back(line.substr(0, colon), line.substr(colon + 2));
                    }
                    pos = line_end + 2;
                }
            }
        }

        if (sink && !accepts_stream_body(out, opt)) return Result<HttpResponse>::success(std::move(out));
        uint64_t total = 0;
        std::vector<char> buf(64 * 1024);
        while (true) {
            if (cancelled && cancelled()) return Result<HttpResponse>::failure(Code::Cancelled, "cancelled");
            DWORD available = 0;
            if (!WinHttpQueryDataAvailable(h.request, &available))
                return Result<HttpResponse>::failure(Code::Network, "WinHTTP response read failed");
            if (available == 0) break;
            DWORD read = 0;
            if (!WinHttpReadData(h.request, buf.data(), std::min<DWORD>(available, static_cast<DWORD>(buf.size())),
                                 &read)) {
                return Result<HttpResponse>::failure(Code::Network, "WinHTTP response read failed");
            }
            if (read == 0) break;
            total += read;
            if (total > opt.max_body_bytes) {
                out.truncated = true;
                break;
            }
            if (sink) {
                if (!sink(buf.data(), read)) return Result<HttpResponse>::failure(Code::Cancelled, "sink aborted");
            } else {
                out.body.append(buf.data(), read);
            }
        }
        return Result<HttpResponse>::success(std::move(out));
    }

public:
    bool supports_tls() const override { return true; }
    std::string name() const override { return "winhttp"; }
};

}  // namespace

std::unique_ptr<HttpTransport> make_http_transport() { return std::make_unique<WinHttpTransport>(); }

}  // namespace tn

#endif  // _WIN32
