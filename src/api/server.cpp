// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/api.hpp"

#include <algorithm>
#include <cstring>
#include <random>

#ifdef TEGRANOVA_SWITCH
// libnx headers carry no extern "C" guard; without it randomGet links as a C++ symbol.
extern "C" {
#include <switch/kernel/random.h>
}
#endif

#include "tn/autotuner.hpp"
#include "tn/chat.hpp"
#include "tn/dev_agent.hpp"
#include "tn/diag.hpp"
#include "tn/fs.hpp"
#include "tn/http.hpp"
#include "tn/log.hpp"
#include "tn/mcp.hpp"
#include "tn/memory_store.hpp"
#include "tn/plugin_installer.hpp"
#include "tn/rag.hpp"
#include "tn/tools.hpp"
#include "tn/version.hpp"
#include "tn/workflows.hpp"

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#endif

namespace tn {
namespace {

// The engine bound to the request that the current thread is serving. Each
// request runs on its own thread, so the binding is thread local. The shared
// owner is kept for the duration of the request, so a model reload on the UI
// thread cannot pull the weights out from under a running completion.
std::shared_ptr<Engine>& active_engine_ref() {
    static thread_local std::shared_ptr<Engine> engine;
    return engine;
}

// Raw fallback for owners that only have an Engine* (the host tests and the
// CLI). The pointer is captured under the engine mutex at request start.
Engine*& active_engine_raw() {
    static thread_local Engine* engine = nullptr;
    return engine;
}

Engine* active_engine() {
    if (auto& shared = active_engine_ref()) return shared.get();
    return active_engine_raw();
}

constexpr size_t kMaxBody = 8u * 1024 * 1024;

Json error_body(const std::string& message, int status) {
    Json j = Json::object();
    j["error"] = message;
    j["status"] = status;
    return j;
}

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(::tolower(c)); });
    return s;
}

bool constant_time_equals(const std::string& a, const std::string& b) {
    if (a.size() != b.size()) return false;
    unsigned char diff = 0;
    for (size_t i = 0; i < a.size(); ++i) diff |= static_cast<unsigned char>(a[i] ^ b[i]);
    return diff == 0;
}

std::string now_iso() { return Clock::iso8601_now(); }

#ifdef _WIN32
using socket_t = SOCKET;
constexpr socket_t kInvalidSocket = INVALID_SOCKET;
void close_socket(socket_t s) { closesocket(s); }
bool socket_would_block() { return WSAGetLastError() == WSAEWOULDBLOCK; }
#else
using socket_t = int;
constexpr socket_t kInvalidSocket = -1;
void close_socket(socket_t s) { ::close(s); }
#endif

// Bounds recv() so one stalled client cannot pin a worker thread or, on the
// console, the whole UI loop.
constexpr int kRecvTimeoutMs = 3000;
// How often the accept thread re-checks the stop flag.
constexpr int kAcceptPollMs = 200;

void set_recv_timeout(socket_t fd, int timeout_ms) {
#ifdef _WIN32
    const DWORD ms = static_cast<DWORD>(timeout_ms);
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&ms), sizeof(ms));
#else
    timeval tv{};
    tv.tv_sec = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
#endif
}

// True when a connection is pending on the listener, false after the timeout.
// poll() rather than select(): libnx ships no sys/select.h.
bool wait_readable(socket_t fd, int timeout_ms) {
#ifdef _WIN32
    WSAPOLLFD pfd{};
    pfd.fd = fd;
    pfd.events = POLLRDNORM;
    return WSAPoll(&pfd, 1, timeout_ms) > 0;
#else
    pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLIN;
    return ::poll(&pfd, 1, timeout_ms) > 0;
#endif
}

std::string peer_address(const sockaddr_in& peer) {
    char ip[64] = {0};
    inet_ntop(AF_INET, &peer.sin_addr, ip, sizeof(ip));
    return ip;
}

#ifdef _WIN32
// Winsock must stay initialised for as long as any socket lives. A scoped guard
// that called WSACleanup() at the end of start() invalidated the listening
// socket before accept_loop() ran, so initialise once per process instead.
bool ensure_winsock() {
    static const bool ok = [] {
        WSADATA data;
        return WSAStartup(MAKEWORD(2, 2), &data) == 0;
    }();
    return ok;
}
#endif

}  // namespace

GenerationParams params_from_json(const Json& o, const GenerationParams& d) {
    GenerationParams p = d;
    if (o.is_null()) return p;
    if (o["num_predict"].is_number()) p.max_tokens = static_cast<int32_t>(o["num_predict"].as_int(p.max_tokens));
    if (o["max_tokens"].is_number()) p.max_tokens = static_cast<int32_t>(o["max_tokens"].as_int(p.max_tokens));
    if (o["temperature"].is_number()) p.temperature = static_cast<float>(o["temperature"].as_double(p.temperature));
    if (o["top_p"].is_number()) p.top_p = static_cast<float>(o["top_p"].as_double(p.top_p));
    if (o["top_k"].is_number()) p.top_k = static_cast<int>(o["top_k"].as_int(p.top_k));
    if (o["min_p"].is_number()) p.min_p = static_cast<float>(o["min_p"].as_double(p.min_p));
    if (o["seed"].is_number()) p.seed = o["seed"].as_uint(p.seed);
    if (o["repeat_penalty"].is_number()) p.repeat_penalty = static_cast<float>(o["repeat_penalty"].as_double(p.repeat_penalty));
    if (o["repeat_last_n"].is_number()) p.repeat_last_n = static_cast<int32_t>(o["repeat_last_n"].as_int(p.repeat_last_n));
    if (o["stop"].is_array()) {
        p.stop_strings.clear();
        for (size_t i = 0; i < o["stop"].size(); ++i) p.stop_strings.push_back(o["stop"][i].as_string(""));
    }
    if (o["num_ctx"].is_number() || o["n_ctx"].is_number()) {
        // Context is fixed at load time; the server reports this honestly.
    }
    return p;
}

ApiServer::ApiServer(ApiConfig config, ApiDependencies deps) : config_(std::move(config)), deps_(deps) {
    if (config_.lan) config_.require_token = true;
    if (config_.token.empty()) config_.token = generate_token();
}

ApiServer::~ApiServer() { stop(); }

std::string ApiServer::generate_token() {
    // 256 bits straight from the OS: the kernel RNG on the console, the platform
    // entropy source (random_device) on the host.
    unsigned char bytes[32];
#ifdef TEGRANOVA_SWITCH
    randomGet(bytes, sizeof(bytes));
#else
    std::random_device rd;
    for (unsigned char& b : bytes) b = static_cast<unsigned char>(rd() & 0xffu);
#endif
    static const char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(sizeof(bytes) * 2);
    for (unsigned char b : bytes) {
        out += kHex[b >> 4];
        out += kHex[b & 0x0fu];
    }
    return out;
}

bool ApiServer::is_loopback_address(const std::string& ip) {
    return ip == "127.0.0.1" || ip == "::1" || ip.rfind("127.", 0) == 0 || ip == "::ffff:127.0.0.1";
}

Status ApiServer::start() {
    if (running_.load()) return Status(Code::Busy, "API server already running");
#ifdef _WIN32
    if (!ensure_winsock()) return Status(Code::Network, "WSAStartup failed");
#endif
    stop_.store(false);
    socket_t fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd == kInvalidSocket) return Status(Code::Network, "socket() failed");
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&one), sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(config_.port);
    addr.sin_addr.s_addr = config_.lan ? htonl(INADDR_ANY) : htonl(INADDR_LOOPBACK);
    if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        close_socket(fd);
        return Status(Code::Network, "cannot bind port " + std::to_string(config_.port) +
                                         (config_.lan ? " on all interfaces" : " on loopback"));
    }
    if (::listen(fd, 8) != 0) {
        close_socket(fd);
        return Status(Code::Network, "listen() failed");
    }
    // Discover the actual port when 0 was requested.
    sockaddr_in bound{};
    socklen_t len = sizeof(bound);
    if (getsockname(fd, reinterpret_cast<sockaddr*>(&bound), &len) == 0) {
        port_ = ntohs(bound.sin_port);
    } else {
        port_ = config_.port;
    }
    listen_fd_ = static_cast<int>(fd);
    running_.store(true);
    // The accept loop runs on a platform thread unless the owner drives it
    // from its own loop (poll_driven). On the console this keeps the UI
    // responsive while a phone or laptop talks to the API.
    if (!config_.poll_driven) {
        if (!accept_thread_.start([this, listen_fd = listen_fd_] { accept_loop(listen_fd); })) {
            // No thread available: fall back to the poll-driven mode so the
            // server is still usable.
            config_.poll_driven = true;
            TN_WARN("api", "could not start the accept thread, falling back to poll-driven mode");
        }
    }
    TN_INFO("api", "listening on %s:%u (token %s)", config_.lan ? "0.0.0.0" : "127.0.0.1", port_,
            config_.require_token ? "required" : "not required");
    return Status::success();
}

void ApiServer::stop() {
    // Order matters: the accept loop notices stop_ within kAcceptPollMs, so the
    // join is bounded and the listener is only closed once nothing reads it.
    stop_.store(true);
    accept_thread_.join();
    {
        std::lock_guard<std::mutex> lock(workers_mutex_);
        for (auto& t : workers_)
            if (t) t->join();
        workers_.clear();
    }
    if (listen_fd_ >= 0) {
        close_socket(static_cast<socket_t>(listen_fd_));
        listen_fd_ = -1;
    }
    running_.store(false);
}

void ApiServer::set_engine(Engine* engine) {
    std::lock_guard<std::mutex> lock(engine_mutex_);
    deps_.engine = engine;
    engine_shared_.reset();
    config_.model_name = engine ? fs::basename(engine->info().path) : "none";
}

void ApiServer::set_engine_shared(std::shared_ptr<Engine> engine) {
    std::lock_guard<std::mutex> lock(engine_mutex_);
    engine_shared_ = std::move(engine);
    deps_.engine = engine_shared_.get();
    config_.model_name = deps_.engine ? fs::basename(deps_.engine->info().path) : "none";
}

bool ApiServer::poll(int timeout_ms) {
    if (!running_.load() || !config_.poll_driven || listen_fd_ < 0) return false;
    const socket_t listener = static_cast<socket_t>(listen_fd_);
    if (!wait_readable(listener, timeout_ms)) return false;
    sockaddr_in peer{};
    socklen_t peer_len = sizeof(peer);
    const socket_t client = ::accept(listener, reinterpret_cast<sockaddr*>(&peer), &peer_len);
    if (client == kInvalidSocket) return false;
    set_recv_timeout(client, kRecvTimeoutMs);
    serve_connection(static_cast<int>(client), peer_address(peer));
    return true;
}

void ApiServer::accept_loop(int listen_fd) {
    const socket_t listener = static_cast<socket_t>(listen_fd);
    while (!stop_.load()) {
        if (!wait_readable(listener, kAcceptPollMs)) continue;
        sockaddr_in peer{};
        socklen_t peer_len = sizeof(peer);
        const socket_t client = ::accept(listener, reinterpret_cast<sockaddr*>(&peer), &peer_len);
        if (client == kInvalidSocket) continue;
        set_recv_timeout(client, kRecvTimeoutMs);
        const std::string peer_ip = peer_address(peer);
        auto worker = std::make_unique<BackgroundThread>();
        worker->set_name("api-worker");
        const bool started = worker->start([this, client, peer_ip] { serve_connection(static_cast<int>(client), peer_ip); });
        std::lock_guard<std::mutex> lock(workers_mutex_);
        if (started) {
            workers_.push_back(std::move(worker));
        } else {
            // No worker thread available: serve inline so the request is not
            // silently dropped.
            serve_connection(static_cast<int>(client), peer_ip);
        }
    }
}

void ApiServer::serve_connection(int fd_raw, const std::string& peer_ip) {
    socket_t fd = static_cast<socket_t>(fd_raw);
    std::string raw;
    char buf[8192];
    size_t header_end = std::string::npos;
    while ((header_end = raw.find("\r\n\r\n")) == std::string::npos) {
        const int n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) {
            close_socket(fd);
            return;
        }
        raw.append(buf, static_cast<size_t>(n));
        if (raw.size() > 64 * 1024) {
            close_socket(fd);
            return;
        }
    }
    const std::string head = raw.substr(0, header_end);
    std::string body = raw.substr(header_end + 4);
    // Request line
    const size_t line_end = head.find("\r\n");
    const std::string request_line = head.substr(0, line_end);
    const size_t sp1 = request_line.find(' ');
    const size_t sp2 = request_line.find(' ', sp1 + 1);
    std::string method = sp1 == std::string::npos ? "GET" : request_line.substr(0, sp1);
    std::string target = sp1 == std::string::npos ? "/" : request_line.substr(sp1 + 1, sp2 - sp1 - 1);
    std::vector<std::pair<std::string, std::string>> headers;
    size_t pos = line_end == std::string::npos ? head.size() : line_end + 2;
    size_t content_length = 0;
    while (pos < head.size()) {
        const size_t end = head.find("\r\n", pos);
        const std::string line = head.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
        const size_t colon = line.find(':');
        if (colon != std::string::npos) {
            const std::string name = line.substr(0, colon);
            const std::string value = line.substr(colon + 2);
            headers.emplace_back(name, value);
            if (lower(name) == "content-length") content_length = static_cast<size_t>(std::strtoul(value.c_str(), nullptr, 10));
        }
        if (end == std::string::npos) break;
        pos = end + 2;
    }
    if (content_length > kMaxBody) {
        close_socket(fd);
        return;
    }
    while (body.size() < content_length) {
        const int n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        body.append(buf, static_cast<size_t>(n));
    }
    std::string path = target;
    std::string query;
    const size_t q = target.find('?');
    if (q != std::string::npos) {
        query = target.substr(q + 1);
        path = target.substr(0, q);
    }
    const bool loopback = is_loopback_address(peer_ip);
    ApiExchange ex = route(method, path, query, headers, body, loopback);

    std::string out = "HTTP/1.1 " + std::to_string(ex.status) + " " +
                      (ex.status == 200 ? "OK" : (ex.status == 401 ? "Unauthorized" : (ex.status == 403 ? "Forbidden" : (ex.status == 404 ? "Not Found" : (ex.status == 501 ? "Not Implemented" : "Error"))))) +
                      "\r\nContent-Type: " + ex.content_type + "\r\n";
    if (ex.stream) {
        out += "Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
    } else {
        out += "Content-Length: " + std::to_string(ex.body.size()) + "\r\nConnection: close\r\n\r\n" + ex.body;
    }
    ::send(fd, out.data(), static_cast<int>(out.size()), 0);
    if (ex.stream) {
        for (const auto& chunk : ex.chunks) {
            if (chunk.empty()) continue;
            char header[32];
            std::snprintf(header, sizeof(header), "%zx\r\n", chunk.size());
            std::string c = header + chunk + "\r\n";
            if (::send(fd, c.data(), static_cast<int>(c.size()), 0) <= 0) break;
        }
        const char* tail = "0\r\n\r\n";
        ::send(fd, tail, 5, 0);
    }
    close_socket(fd);
}

ApiExchange ApiServer::handle(const std::string& method, const std::string& path, const std::string& query,
                              const std::vector<std::pair<std::string, std::string>>& headers, const std::string& body,
                              bool is_loopback) {
    return route(method, path, query, headers, body, is_loopback);
}

ApiExchange ApiServer::route(const std::string& method, const std::string& path, const std::string& query,
                             const std::vector<std::pair<std::string, std::string>>& headers, const std::string& body,
                             bool is_loopback) {
    ApiExchange ex;
    // Bind the engine for the duration of this request. When the owner used
    // set_engine_shared, the shared owner keeps the weights alive even if the
    // UI thread swaps the model mid-request.
    {
        std::lock_guard<std::mutex> lock(engine_mutex_);
        active_engine_ref() = engine_shared_;
        if (!active_engine_ref()) active_engine_ref() = deps_.engine_ref;
        active_engine_raw() = active_engine_ref() ? nullptr : deps_.engine;
    }
    struct EngineUnpin {
        ~EngineUnpin() {
            active_engine_ref().reset();
            active_engine_raw() = nullptr;
        }
    } engine_unpin;
    if (!is_loopback && !config_.lan) {
        ex.status = 403;
        ex.body = error_body("LAN access is disabled (loopback only)", 403).dump();
        return ex;
    }
    if (method == "GET" && (path == "/ui" || path == "/ui/")) return handle_web_ui();
    if (method == "GET" && path == "/openapi.json") return handle_openapi_spec();
    if (config_.require_token) {
        std::string provided;
        for (const auto& kv : headers) {
            if (lower(kv.first) == "authorization" && kv.second.rfind("Bearer ", 0) == 0) {
                provided = kv.second.substr(7);
            }
        }
        if (!constant_time_equals(provided, config_.token)) {
            ex.status = 401;
            ex.body = error_body("missing or invalid bearer token", 401).dump();
            return ex;
        }
    }
    if (method == "GET" && path == "/api/version") return handle_version();
    if (method == "GET" && path == "/api/tags") return handle_tags();
    if (method == "GET" && path == "/api/ps") return handle_ps();
    if (method == "POST" && path == "/api/show") return handle_show(body);
    if (method == "POST" && path == "/api/generate") return handle_generate(body);
    if (method == "POST" && path == "/api/chat") return handle_chat(body);
    if (method == "POST" && path == "/api/pull") return handle_pull(body);
    if (method == "DELETE" && path == "/api/delete") return handle_delete(body);
    if (method == "GET" && path == "/v1/models") return handle_openai_models();
    if (method == "POST" && path == "/v1/chat/completions") return handle_openai_chat(body);
    if (method == "POST" && path == "/v1/completions") return handle_openai_completions(body);
    if (method == "POST" && path == "/v1/images/generations") return handle_openai_images(body);
    if (method == "POST" && path == "/v1/messages") return handle_anthropic_messages(body);
    if (method == "POST" && path == "/v1/messages/count_tokens") return handle_anthropic_count_tokens(body);
    if (method == "GET" && path == "/api/tools") return handle_tools_list();
    if (method == "POST" && path == "/api/tools/run") return handle_tools_run(body);
    if (method == "POST" && path == "/api/rag/reindex") return handle_rag_reindex();
    if (method == "POST" && path == "/api/rag/query") return handle_rag_query(body);
    if (method == "GET" && path == "/api/workflows") return handle_workflows_list();
    if (method == "POST" && path == "/api/workflows/run") return handle_workflows_run(body);
    if (method == "GET" && path == "/api/dev/inspect") return handle_dev_inspect();
    if (method == "POST" && path == "/api/dev/diagnose") return handle_dev_diagnose();
    if (method == "POST" && path == "/api/dev/preflight") return handle_dev_preflight(body);
    if (method == "POST" && path == "/api/dev/autotune") return handle_dev_autotune();
    if (method == "GET" && path == "/api/dev/logs") return handle_dev_logs();
    if (method == "POST" && path == "/api/dev/patch") return handle_dev_patch(body);
    if (method == "POST" && path == "/api/dev/github-sync") return handle_dev_github_sync(body);
    if (method == "GET" && path == "/api/chats") return handle_chats_list();
    if (method == "GET" && path == "/api/chats/search") return handle_chats_search(query);
    if (method == "DELETE" && path.rfind("/api/chats/", 0) == 0) return handle_chats_delete(path.substr(11));
    if (method == "GET" && path == "/api/plugins") return handle_plugins_list();
    if (method == "POST" && path == "/api/plugins/install") return handle_plugins_install(body);
    if (method == "POST" && path == "/api/plugins/remove") return handle_plugins_remove(body);
    if (method == "POST" && path == "/api/plugins/toggle") return handle_plugins_toggle(body);
    if (method == "GET" && path == "/api/skills") return handle_skills_list();
    if (method == "GET" && path == "/") {
        Json root = Json::object();
        root["name"] = "TegraNova AI Studio";
        root["version"] = kVersionString;
        root["web_companion"] = "/ui";
        root["openapi_schema"] = "/openapi.json";
        root["ollama_compatible_endpoints"] =
            Json::array({"/api/tags", "/api/show", "/api/generate", "/api/chat", "/api/ps", "/api/version"});
        root["openai_compatible_endpoints"] =
            Json::array({"/v1/models", "/v1/chat/completions", "/v1/completions", "/v1/images/generations"});
        root["anthropic_compatible_endpoints"] = Json::array({"/v1/messages", "/v1/messages/count_tokens"});
        root["studio_endpoints"] = Json::array(
            {"/ui", "/openapi.json", "/api/tools", "/api/tools/run", "/api/rag/reindex", "/api/rag/query",
             "/api/workflows", "/api/workflows/run", "/api/plugins", "/api/plugins/install", "/api/plugins/remove",
             "/api/plugins/toggle", "/api/skills", "/api/dev/inspect", "/api/dev/diagnose", "/api/dev/preflight",
             "/api/dev/autotune", "/api/dev/logs", "/api/dev/patch", "/api/dev/github-sync", "/api/chats",
             "/api/chats/search"});
        ex.body = root.dump();
        return ex;
    }
    ex.status = 404;
    ex.body = error_body("no such endpoint: " + path, 404).dump();
    return ex;
}

ApiExchange ApiServer::handle_version() {
    ApiExchange ex;
    Json j = Json::object();
    j["version"] = kVersionString;
    ex.body = j.dump();
    return ex;
}

ApiExchange ApiServer::handle_tags() {
    ApiExchange ex;
    Json arr = Json::array();
    if (active_engine()) {
        const ModelInfo& info = active_engine()->info();
        Json m = Json::object();
        m["name"] = config_.model_name;
        m["model"] = config_.model_name;
        m["modified_at"] = Clock::iso8601_now();
        m["size"] = info.weight_bytes;
        Json details = Json::object();
        details["format"] = "gguf";
        details["family"] = info.arch;
        details["parameter_size"] = std::to_string(info.n_layer) + "L";
        details["quantization_level"] = info.quantization;
        m["details"] = details;
        arr.push_back(m);
    }
    Json j = Json::object();
    j["models"] = arr;
    ex.body = j.dump();
    return ex;
}

ApiExchange ApiServer::handle_ps() {
    ApiExchange ex;
    Json arr = Json::array();
    if (active_engine()) {
        Json m = Json::object();
        m["name"] = config_.model_name;
        m["model"] = config_.model_name;
        m["size"] = active_engine()->memory_bytes();
        m["digest"] = "";
        m["details"] = Json::object();
        m["expires_at"] = "never (process lifetime)";
        arr.push_back(m);
    }
    Json j = Json::object();
    j["models"] = arr;
    ex.body = j.dump();
    return ex;
}

ApiExchange ApiServer::handle_show(const std::string& body) {
    ApiExchange ex;
    auto req = Json::parse(body);
    if (!req.ok()) {
        ex.status = 400;
        ex.body = error_body("invalid JSON body", 400).dump();
        return ex;
    }
    if (!active_engine()) {
        ex.status = 503;
        ex.body = error_body("no model loaded", 503).dump();
        return ex;
    }
    const ModelInfo& info = active_engine()->info();
    Json j = Json::object();
    j["modelfile"] = "# TegraNova: model loaded directly from GGUF\nFROM " + info.path;
    j["parameters"] = "temperature 0.7\ntop_k 40\ntop_p 0.95";
    j["template"] = active_engine()->tokenizer().chat_template_source();
    Json details = Json::object();
    details["format"] = "gguf";
    details["family"] = info.arch;
    details["families"] = Json::array({Json(info.arch)});
    details["parameter_size"] = std::to_string(info.n_layer) + " layers";
    details["quantization_level"] = info.quantization;
    j["details"] = details;
    j["model_info"] = info.to_json();
    ex.body = j.dump();
    return ex;
}

ApiExchange ApiServer::handle_generate(const std::string& body) {
    ApiExchange ex;
    auto parsed = Json::parse(body);
    if (!parsed.ok()) {
        ex.status = 400;
        ex.body = error_body("invalid JSON body", 400).dump();
        return ex;
    }
    if (!active_engine()) {
        ex.status = 503;
        ex.body = error_body("no model loaded", 503).dump();
        return ex;
    }
    const Json& req = *parsed;
    std::string prompt = req["prompt"].as_string("");
    if (prompt.empty()) {
        ex.status = 400;
        ex.body = error_body("prompt is required", 400).dump();
        return ex;
    }
    const bool stream = req["stream"].as_bool(true);
    GenerationParams params = params_from_json(req["options"], GenerationParams{});
    if (params.max_tokens <= 0) params.max_tokens = 128;
    if (!req["system"].as_string("").empty()) {
        prompt = active_engine()->chat_template().format({{"system", req["system"].as_string("")}, {"user", prompt}});
    }
    std::lock_guard<std::mutex> lock(generation_mutex_);
    if (stream) {
        ex.stream = true;
        ex.content_type = "application/x-ndjson";
        std::vector<std::string> chunks;
        const std::string model = config_.model_name;
        auto stats = active_engine()->generate_text(
            prompt, params,
            [&](int32_t, const std::string& piece) {
                Json line = Json::object();
                line["model"] = model;
                line["created_at"] = now_iso();
                line["response"] = piece;
                line["done"] = false;
                chunks.push_back(line.dump(-1) + "\n");
                return true;
            },
            true);
        if (!stats.ok()) {
            Json line = Json::object();
            line["error"] = stats.status.message;
            chunks.push_back(line.dump(-1) + "\n");
        } else {
            Json line = Json::object();
            line["model"] = model;
            line["created_at"] = now_iso();
            line["response"] = "";
            line["done"] = true;
            line["done_reason"] = stats->context_full ? "length" : "stop";
            Json metrics = stats->to_json();
            for (const auto& kv : metrics.members()) line[kv.first] = kv.second;
            chunks.push_back(line.dump(-1) + "\n");
        }
        ex.chunks = std::move(chunks);
        return ex;
    }
    std::string text;
    auto stats = active_engine()->generate_text(
        prompt, params,
        [&](int32_t, const std::string& piece) {
            text += piece;
            return true;
        },
        true);
    if (!stats.ok()) {
        ex.status = 500;
        ex.body = error_body(stats.status.message, 500).dump();
        return ex;
    }
    Json j = Json::object();
    j["model"] = config_.model_name;
    j["created_at"] = now_iso();
    j["response"] = text;
    j["done"] = true;
    const Json stats_json = stats->to_json();
    for (const auto& kv : stats_json.members()) j[kv.first] = kv.second;
    ex.body = j.dump();
    return ex;
}

ApiExchange ApiServer::handle_chat(const std::string& body) {
    ApiExchange ex;
    auto parsed = Json::parse(body);
    if (!parsed.ok() || !(*parsed)["messages"].is_array()) {
        ex.status = 400;
        ex.body = error_body("messages[] is required", 400).dump();
        return ex;
    }
    if (!active_engine()) {
        ex.status = 503;
        ex.body = error_body("no model loaded", 503).dump();
        return ex;
    }
    std::vector<ChatMessage> messages;
    const Json& arr = (*parsed)["messages"];
    for (size_t i = 0; i < arr.size(); ++i) {
        messages.push_back(ChatMessage{arr[i]["role"].as_string("user"), arr[i]["content"].as_string("")});
    }
    const std::string prompt = active_engine()->chat_template().format(messages);
    const bool stream = (*parsed)["stream"].as_bool(true);
    GenerationParams params = params_from_json((*parsed)["options"], GenerationParams{});
    if (params.max_tokens <= 0) params.max_tokens = 256;
    std::lock_guard<std::mutex> lock(generation_mutex_);
    if (stream) {
        ex.stream = true;
        ex.content_type = "application/x-ndjson";
        std::vector<std::string> chunks;
        const std::string model = config_.model_name;
        std::string emitted;
        auto stats = active_engine()->generate_text(
            prompt, params,
            [&](int32_t, const std::string& piece) {
                emitted += piece;
                Json line = Json::object();
                line["model"] = model;
                line["created_at"] = now_iso();
                Json msg = Json::object();
                msg["role"] = "assistant";
                msg["content"] = piece;
                line["message"] = msg;
                line["done"] = false;
                chunks.push_back(line.dump(-1) + "\n");
                return true;
            },
            true);
        Json last = Json::object();
        last["model"] = model;
        last["created_at"] = now_iso();
        Json msg = Json::object();
        msg["role"] = "assistant";
        msg["content"] = "";
        last["message"] = msg;
        last["done"] = true;
        if (stats.ok()) {
            last["done_reason"] = stats->context_full ? "length" : "stop";
            const Json stats_json = stats->to_json();
            for (const auto& kv : stats_json.members()) last[kv.first] = kv.second;
        } else {
            last["error"] = stats.status.message;
        }
        chunks.push_back(last.dump(-1) + "\n");
        ex.chunks = std::move(chunks);
        return ex;
    }
    std::string text;
    auto stats = active_engine()->generate_text(
        prompt, params,
        [&](int32_t, const std::string& piece) {
            text += piece;
            return true;
        },
        true);
    if (!stats.ok()) {
        ex.status = 500;
        ex.body = error_body(stats.status.message, 500).dump();
        return ex;
    }
    Json j = Json::object();
    j["model"] = config_.model_name;
    j["created_at"] = now_iso();
    Json msg = Json::object();
    msg["role"] = "assistant";
    msg["content"] = text;
    j["message"] = msg;
    j["done"] = true;
    const Json stats_json = stats->to_json();
    for (const auto& kv : stats_json.members()) j[kv.first] = kv.second;
    ex.body = j.dump();
    return ex;
}

ApiExchange ApiServer::handle_pull(const std::string& body) {
    ApiExchange ex;
    auto parsed = Json::parse(body);
    if (!parsed.ok()) {
        ex.status = 400;
        ex.body = error_body("invalid JSON body", 400).dump();
        return ex;
    }
    // Read into locals: a non-const operator[] on a missing key inserts into the
    // member vector and may reallocate it, invalidating the other reference.
    std::string name = (*parsed)["name"].as_string("");
    if (name.empty()) name = (*parsed)["model"].as_string("");
    if (name.empty()) {
        ex.status = 400;
        ex.body = error_body("name is required", 400).dump();
        return ex;
    }
    if (!deps_.hf || !deps_.downloads) {
        // Ollama-compatible shape but honest about the missing piece.
        Json line = Json::object();
        line["status"] = "pull requires a Hugging Face client and a download manager (not configured)";
        line["error"] = line["status"];
        ex.status = 501;
        ex.body = line.dump(-1);
        return ex;
    }
    // Accept "hf:repo/file.gguf", "repo/file.gguf" or "repo".
    std::string spec = name;
    if (spec.rfind("hf:", 0) == 0) spec = spec.substr(3);
    const size_t slash = spec.find('/');
    if (slash == std::string::npos) {
        ex.status = 400;
        ex.body = error_body("expected 'user/repo/file.gguf'", 400).dump();
        return ex;
    }
    const size_t second = spec.find('/', slash + 1);
    std::string repo = spec;
    std::string file;
    if (second != std::string::npos) {
        repo = spec.substr(0, second);
        file = spec.substr(second + 1);
    }
    auto info = deps_.hf->model_info(repo);
    if (!info.ok()) {
        Json line = Json::object();
        line["status"] = info.status.message;
        line["error"] = info.status.message;
        ex.status = info.status.code == Code::Auth || info.status.code == Code::Permission ? 403 : 502;
        ex.body = line.dump(-1);
        return ex;
    }
    if (file.empty()) {
        // Choose the smallest GGUF file as a sane default.
        uint64_t best = UINT64_MAX;
        for (const auto& f : info->files) {
            if (fs::extension(f.name) != "gguf") continue;
            if (f.size_bytes < best) {
                best = f.size_bytes;
                file = f.name;
            }
        }
    }
    if (file.empty()) {
        ex.status = 404;
        ex.body = error_body("no .gguf files in " + repo, 404).dump();
        return ex;
    }
    HubFile chosen;
    for (const auto& f : info->files)
        if (f.name == file) chosen = f;
    if (chosen.name.empty()) {
        ex.status = 404;
        ex.body = error_body("file not found in repo: " + file, 404).dump();
        return ex;
    }
    DownloadTask task;
    task.display_name = repo + "/" + file;
    task.url = chosen.download_url.empty() ? deps_.hf->download_url(repo, "main", file) : chosen.download_url;
    task.expected_sha256 = chosen.sha256;
    task.expected_bytes = chosen.size_bytes;
    task.model_id = repo;
    task.file_name = file;
    task.state = DownloadState::Queued;
    auto enq = deps_.downloads->enqueue(std::move(task));
    if (!enq.ok()) {
        ex.status = 507;
        ex.body = error_body(enq.status.message, 507).dump();
        return ex;
    }
    ex.stream = true;
    ex.content_type = "application/x-ndjson";
    DownloadTask& stored = deps_.downloads->tasks()[*enq];
    auto emit = [&](const std::string& status) {
        Json line = Json::object();
        line["status"] = status;
        line["digest"] = repo + "/" + file;
        line["total"] = stored.expected_bytes;
        line["completed"] = stored.bytes_done;
        ex.chunks.push_back(line.dump(-1) + "\n");
    };
    emit("pulling manifest");
    Status run = deps_.downloads->run(stored, [&](const DownloadProgress& p) {
        Json line = Json::object();
        line["status"] = "downloading";
        line["total"] = p.bytes_total;
        line["completed"] = p.bytes_done;
        ex.chunks.push_back(line.dump(-1) + "\n");
    });
    if (!run.ok()) {
        Json line = Json::object();
        line["status"] = "error: " + run.message;
        line["error"] = run.message;
        ex.chunks.push_back(line.dump(-1) + "\n");
        return ex;
    }
    emit("verifying sha256 digest");
    emit("writing manifest");
    emit("success");
    return ex;
}

ApiExchange ApiServer::handle_delete(const std::string& body) {
    ApiExchange ex;
    auto parsed = Json::parse(body);
    if (!parsed.ok()) {
        ex.status = 400;
        ex.body = error_body("invalid JSON body", 400).dump();
        return ex;
    }
    std::string name = (*parsed)["model"].as_string("");
    if (name.empty()) name = (*parsed)["name"].as_string("");
    if (name.empty() || !active_engine()) {
        ex.status = 400;
        ex.body = error_body("model is required", 400).dump();
        return ex;
    }
    const std::string target = active_engine()->info().path;
    const std::string base = fs::basename(target);
    // Never delete a file the caller did not name: the loaded engine is the only
    // model this endpoint may remove.
    if (name != config_.model_name && name != base) {
        ex.status = 400;
        ex.body = error_body("only the loaded model can be deleted: " + base, 400).dump();
        return ex;
    }
    // Only delete files inside the configured model root and only GGUF files.
    // Compare with a separator so <root>Evil/x.gguf cannot pass a prefix test.
    std::string root = config_.data_root;
    if (!root.empty() && root.back() != '/') root.push_back('/');
    if (root.empty() || target.rfind(root, 0) != 0 || target.find("..") != std::string::npos ||
        fs::extension(target) != "gguf") {
        ex.status = 403;
        ex.body = error_body("refusing to delete a file outside the model directory", 403).dump();
        return ex;
    }
    Status st = fs::remove_file(target);
    if (!st.ok()) {
        ex.status = 500;
        ex.body = error_body(st.message, 500).dump();
        return ex;
    }
    Json j = Json::object();
    j["status"] = "deleted " + target;
    ex.body = j.dump();
    return ex;
}

ApiExchange ApiServer::handle_openai_models() {
    ApiExchange ex;
    Json j = Json::object();
    j["object"] = "list";
    Json data = Json::array();
    if (active_engine()) {
        Json m = Json::object();
        m["id"] = config_.model_name;
        m["object"] = "model";
        m["created"] = 0;
        m["owned_by"] = "tegranova";
        data.push_back(m);
    }
    j["data"] = data;
    ex.body = j.dump();
    return ex;
}

ApiExchange ApiServer::handle_openai_chat(const std::string& body) {
    ApiExchange ex;
    auto parsed = Json::parse(body);
    if (!parsed.ok() || !(*parsed)["messages"].is_array()) {
        ex.status = 400;
        ex.body = error_body("messages[] is required", 400).dump();
        return ex;
    }
    if (!active_engine()) {
        ex.status = 503;
        ex.body = error_body("no model loaded", 503).dump();
        return ex;
    }
    std::vector<ChatMessage> messages;
    for (size_t i = 0; i < (*parsed)["messages"].size(); ++i) {
        messages.push_back(ChatMessage{(*parsed)["messages"][i]["role"].as_string("user"),
                                       (*parsed)["messages"][i]["content"].as_string("")});
    }
    const std::string prompt = active_engine()->chat_template().format(messages);
    GenerationParams params = params_from_json((*parsed)["options"], GenerationParams{});
    if ((*parsed)["max_tokens"].is_number()) params.max_tokens = static_cast<int32_t>((*parsed)["max_tokens"].as_int(128));
    if ((*parsed)["temperature"].is_number()) params.temperature = static_cast<float>((*parsed)["temperature"].as_double(0.7));
    const bool stream = (*parsed)["stream"].as_bool(false);
    std::lock_guard<std::mutex> lock(generation_mutex_);
    if (!stream) {
        std::string text;
        auto stats = active_engine()->generate_text(
            prompt, params,
            [&](int32_t, const std::string& piece) {
                text += piece;
                return true;
            },
            true);
        if (!stats.ok()) {
            ex.status = 500;
            ex.body = error_body(stats.status.message, 500).dump();
            return ex;
        }
        Json j = Json::object();
        j["id"] = "chatcmpl-tegranova";
        j["object"] = "chat.completion";
        j["created"] = 0;
        j["model"] = config_.model_name;
        Json choice = Json::object();
        choice["index"] = 0;
        Json msg = Json::object();
        msg["role"] = "assistant";
        msg["content"] = text;
        choice["message"] = msg;
        choice["finish_reason"] = stats->context_full ? "length" : "stop";
        j["choices"] = Json::array({choice});
        Json usage = Json::object();
        usage["prompt_tokens"] = stats->prompt_tokens;
        usage["completion_tokens"] = stats->generated_tokens;
        usage["total_tokens"] = stats->prompt_tokens + stats->generated_tokens;
        j["usage"] = usage;
        ex.body = j.dump();
        return ex;
    }
    ex.stream = true;
    ex.content_type = "text/event-stream";
    auto stats = active_engine()->generate_text(
        prompt, params,
        [&](int32_t, const std::string& piece) {
            Json j = Json::object();
            j["id"] = "chatcmpl-tegranova";
            j["object"] = "chat.completion.chunk";
            j["model"] = config_.model_name;
            Json choice = Json::object();
            choice["index"] = 0;
            Json delta = Json::object();
            delta["content"] = piece;
            choice["delta"] = delta;
            choice["finish_reason"] = nullptr;
            j["choices"] = Json::array({choice});
            ex.chunks.push_back("data: " + j.dump(-1) + "\n\n");
            return true;
        },
        true);
    Json done = Json::object();
    Json choice = Json::object();
    choice["index"] = 0;
    choice["delta"] = Json::object();
    choice["finish_reason"] = stats.ok() && stats->context_full ? "length" : "stop";
    done["choices"] = Json::array({choice});
    ex.chunks.push_back("data: " + done.dump(-1) + "\n\n");
    ex.chunks.push_back("data: [DONE]\n\n");
    return ex;
}

ApiExchange ApiServer::handle_openai_images(const std::string&) {
    ApiExchange ex;
    ex.status = 501;
    Json j = Json::object();
    Json err = Json::object();
    err["message"] =
        "Image generation is not implemented yet (milestone M7). TegraNova does not fake image output.";
    err["type"] = "not_implemented";
    j["error"] = err;
    ex.body = j.dump();
    return ex;
}

ApiExchange ApiServer::handle_openai_completions(const std::string& body) {
    // Legacy OpenAI text completion endpoint. The prompt is a plain string
    // (or an array of strings); the answer is returned in the same shape the
    // OpenAI clients expect.
    ApiExchange ex;
    auto parsed = Json::parse(body);
    if (!parsed.ok()) {
        ex.status = 400;
        ex.body = error_body("invalid JSON body", 400).dump();
        return ex;
    }
    if (!active_engine()) {
        ex.status = 503;
        ex.body = error_body("no model loaded", 503).dump();
        return ex;
    }
    std::string prompt;
    if ((*parsed)["prompt"].is_string()) {
        prompt = (*parsed)["prompt"].as_string();
    } else if ((*parsed)["prompt"].is_array()) {
        for (size_t i = 0; i < (*parsed)["prompt"].size(); ++i) {
            if (i) prompt += "\n";
            prompt += (*parsed)["prompt"][i].as_string();
        }
    } else {
        ex.status = 400;
        ex.body = error_body("prompt is required", 400).dump();
        return ex;
    }
    GenerationParams params = params_from_json((*parsed)["options"], GenerationParams{});
    if ((*parsed)["max_tokens"].is_number()) params.max_tokens = static_cast<int32_t>((*parsed)["max_tokens"].as_int(128));
    if ((*parsed)["temperature"].is_number()) params.temperature = static_cast<float>((*parsed)["temperature"].as_double(0.7));
    const bool stream = (*parsed)["stream"].as_bool(false);

    std::lock_guard<std::mutex> lock(generation_mutex_);
    if (!stream) {
        std::string text;
        auto stats = active_engine()->generate_text(
            prompt, params,
            [&](int32_t, const std::string& piece) {
                text += piece;
                return true;
            },
            true);
        if (!stats.ok()) {
            ex.status = 500;
            ex.body = error_body(stats.status.message, 500).dump();
            return ex;
        }
        Json j = Json::object();
        j["id"] = "cmpl-tegranova";
        j["object"] = "text_completion";
        j["created"] = 0;
        j["model"] = config_.model_name;
        Json choice = Json::object();
        choice["index"] = 0;
        choice["text"] = text;
        choice["finish_reason"] = stats->context_full ? "length" : "stop";
        j["choices"] = Json::array({choice});
        Json usage = Json::object();
        usage["prompt_tokens"] = stats->prompt_tokens;
        usage["completion_tokens"] = stats->generated_tokens;
        usage["total_tokens"] = stats->prompt_tokens + stats->generated_tokens;
        j["usage"] = usage;
        ex.body = j.dump();
        return ex;
    }
    ex.stream = true;
    ex.content_type = "text/event-stream";
    auto stats = active_engine()->generate_text(
        prompt, params,
        [&](int32_t, const std::string& piece) {
            Json j = Json::object();
            j["id"] = "cmpl-tegranova";
            j["object"] = "text_completion";
            j["created"] = 0;
            j["model"] = config_.model_name;
            Json choice = Json::object();
            choice["index"] = 0;
            choice["text"] = piece;
            choice["finish_reason"] = nullptr;
            j["choices"] = Json::array({choice});
            ex.chunks.push_back("data: " + j.dump(-1) + "\n\n");
            return true;
        },
        true);
    Json done = Json::object();
    Json choice = Json::object();
    choice["index"] = 0;
    choice["text"] = "";
    choice["finish_reason"] = stats.ok() && stats->context_full ? "length" : "stop";
    done["choices"] = Json::array({choice});
    ex.chunks.push_back("data: " + done.dump(-1) + "\n\n");
    ex.chunks.push_back("data: [DONE]\n\n");
    return ex;
}

namespace {

// Anthropic sends the system prompt as a top-level field, the turns as an
// array of {role, content} blocks. The content may be a plain string or an
// array of blocks with a "text" field.
std::vector<ChatMessage> anthropic_messages_from_json(const Json& parsed) {
    std::vector<ChatMessage> messages;
    if (parsed["system"].is_string()) {
        messages.push_back(ChatMessage{"system", parsed["system"].as_string()});
    } else if (parsed["system"].is_array()) {
        std::string sys;
        for (size_t i = 0; i < parsed["system"].size(); ++i) {
            if (parsed["system"][i].is_string()) {
                sys += parsed["system"][i].as_string();
            } else if (parsed["system"][i]["text"].is_string()) {
                sys += parsed["system"][i]["text"].as_string();
            }
        }
        if (!sys.empty()) messages.push_back(ChatMessage{"system", sys});
    }
    const Json& arr = parsed["messages"];
    for (size_t i = 0; i < arr.size(); ++i) {
        ChatMessage m;
        m.role = arr[i]["role"].as_string("user");
        if (arr[i]["content"].is_string()) {
            m.content = arr[i]["content"].as_string();
        } else if (arr[i]["content"].is_array()) {
            for (size_t b = 0; b < arr[i]["content"].size(); ++b) {
                const Json& block = arr[i]["content"][b];
                if (block["type"].as_string("text") == "text" && block["text"].is_string()) {
                    if (!m.content.empty()) m.content += "\n";
                    m.content += block["text"].as_string();
                }
            }
        }
        messages.push_back(m);
    }
    return messages;
}

}  // namespace

ApiExchange ApiServer::handle_anthropic_count_tokens(const std::string& body) {
    ApiExchange ex;
    auto parsed = Json::parse(body);
    if (!parsed.ok() || !(*parsed)["messages"].is_array()) {
        ex.status = 400;
        ex.body = error_body("messages[] is required", 400).dump();
        return ex;
    }
    if (!active_engine()) {
        ex.status = 503;
        ex.body = error_body("no model loaded", 503).dump();
        return ex;
    }
    const auto messages = anthropic_messages_from_json(*parsed);
    const std::string prompt = active_engine()->chat_template().format(messages);
    const uint32_t tokens = static_cast<uint32_t>(active_engine()->tokenizer().encode(prompt).size());
    Json j = Json::object();
    j["input_tokens"] = tokens;
    ex.body = j.dump();
    return ex;
}

ApiExchange ApiServer::handle_anthropic_messages(const std::string& body) {
    ApiExchange ex;
    auto parsed = Json::parse(body);
    if (!parsed.ok() || !(*parsed)["messages"].is_array()) {
        ex.status = 400;
        ex.body = error_body("messages[] is required", 400).dump();
        return ex;
    }
    if (!active_engine()) {
        ex.status = 503;
        ex.body = error_body("no model loaded", 503).dump();
        return ex;
    }
    const auto messages = anthropic_messages_from_json(*parsed);
    if (messages.empty()) {
        ex.status = 400;
        ex.body = error_body("messages[] must not be empty", 400).dump();
        return ex;
    }
    const std::string prompt = active_engine()->chat_template().format(messages);
    GenerationParams params = params_from_json((*parsed)["options"], GenerationParams{});
    if ((*parsed)["max_tokens"].is_number()) params.max_tokens = static_cast<int32_t>((*parsed)["max_tokens"].as_int(256));
    if ((*parsed)["temperature"].is_number()) params.temperature = static_cast<float>((*parsed)["temperature"].as_double(0.7));
    if ((*parsed)["top_p"].is_number()) params.top_p = static_cast<float>((*parsed)["top_p"].as_double(0.95));
    const bool stream = (*parsed)["stream"].as_bool(false);
    const std::string model = (*parsed)["model"].is_string() ? (*parsed)["model"].as_string() : config_.model_name;

    std::lock_guard<std::mutex> lock(generation_mutex_);
    if (!stream) {
        std::string text;
        auto stats = active_engine()->generate_text(
            prompt, params,
            [&](int32_t, const std::string& piece) {
                text += piece;
                return true;
            },
            true);
        if (!stats.ok()) {
            ex.status = 500;
            ex.body = error_body(stats.status.message, 500).dump();
            return ex;
        }
        Json j = Json::object();
        j["id"] = "msg_tegranova";
        j["type"] = "message";
        j["role"] = "assistant";
        j["model"] = model;
        Json block = Json::object();
        block["type"] = "text";
        block["text"] = text;
        j["content"] = Json::array({block});
        j["stop_reason"] = stats->context_full ? "max_tokens" : "end_turn";
        j["stop_sequence"] = nullptr;
        Json usage = Json::object();
        usage["input_tokens"] = stats->prompt_tokens;
        usage["output_tokens"] = stats->generated_tokens;
        j["usage"] = usage;
        ex.body = j.dump();
        return ex;
    }
    ex.stream = true;
    ex.content_type = "text/event-stream";
    auto stats = active_engine()->generate_text(
        prompt, params,
        [&](int32_t, const std::string& piece) {
            Json start = Json::object();
            start["type"] = "message_start";
            Json message = Json::object();
            message["id"] = "msg_tegranova";
            message["type"] = "message";
            message["role"] = "assistant";
            message["model"] = model;
            Json content = Json::array();
            Json block = Json::object();
            block["type"] = "text";
            block["text"] = "";
            content.push_back(block);
            message["content"] = content;
            Json usage = Json::object();
            usage["input_tokens"] = 0;
            usage["output_tokens"] = 0;
            message["usage"] = usage;
            start["message"] = message;
            ex.chunks.push_back("event: message_start\ndata: " + start.dump(-1) + "\n\n");

            Json delta = Json::object();
            delta["type"] = "content_block_delta";
            Json d = Json::object();
            d["type"] = "text_delta";
            d["text"] = piece;
            delta["delta"] = d;
            ex.chunks.push_back("event: content_block_delta\ndata: " + delta.dump(-1) + "\n\n");
            return true;
        },
        true);
    Json stop = Json::object();
    stop["type"] = "message_delta";
    Json delta = Json::object();
    delta["stop_reason"] = stats.ok() && stats->context_full ? "max_tokens" : "end_turn";
    delta["stop_sequence"] = nullptr;
    stop["delta"] = delta;
    Json usage = Json::object();
    usage["output_tokens"] = stats.ok() ? stats->generated_tokens : 0;
    stop["usage"] = usage;
    ex.chunks.push_back("event: message_delta\ndata: " + stop.dump(-1) + "\n\n");

    Json end = Json::object();
    end["type"] = "message_stop";
    ex.chunks.push_back("event: message_stop\ndata: " + end.dump(-1) + "\n\n");
    return ex;
}

ApiExchange ApiServer::handle_web_ui() {
    ApiExchange ex;
    ex.content_type = "text/html; charset=utf-8";
    ex.body =
        R"HTML(<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>TegraNova Studio Companion</title><style>
:root{color-scheme:dark;--bg:#0E1013;--sf:#15181D;--bd:#262B34;--fg:#E6EDF3;--mt:#8B949E;--ac:#3B82F6;--ok:#22C55E}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 -apple-system,Segoe UI,Roboto,sans-serif}
header{display:flex;flex-wrap:wrap;gap:12px;align-items:center;justify-content:space-between;padding:12px 20px;border-bottom:1px solid var(--bd);background:var(--sf)}
.brand{font-weight:600;letter-spacing:.3px}.brand b{color:var(--ac)}
.tok{display:flex;gap:8px;align-items:center}input,textarea,select,button{font:inherit;color:var(--fg);background:#0B0D10;border:1px solid var(--bd);border-radius:6px;padding:7px 10px}
button{background:var(--ac);border-color:var(--ac);color:#fff;cursor:pointer;font-weight:500}button.sec{background:var(--sf);border-color:var(--bd);color:var(--fg)}
main{max-width:1080px;margin:0 auto;padding:18px}.tabs{display:flex;gap:8px;margin-bottom:14px;border-bottom:1px solid var(--bd);padding-bottom:10px}
.tab.act{background:var(--ac);border-color:var(--ac);color:#fff}.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}@media(max-width:800px){.grid{grid-template-columns:1fr}}
.card{background:var(--sf);border:1px solid var(--bd);border-radius:8px;padding:14px}.item{padding:9px;border:1px solid var(--bd);border-radius:6px;margin-bottom:8px;cursor:pointer}
.item:hover{border-color:var(--ac)}.mono{font:12px/1.45 ui-monospace,Consolas,monospace;white-space:pre-wrap;word-break:break-word;background:#0B0D10;border:1px solid var(--bd);border-radius:6px;padding:10px;max-height:360px;overflow:auto}
.muted{color:var(--mt);font-size:12px}.hide{display:none}
</style></head><body><header><div class="brand"><b>TegraNova</b> AI Studio &mdash; Web Companion</div>
<div class="tok"><input id="tok" type="password" placeholder="Bearer token" size="22"><button onclick="saveTok()">Connect</button><span id="st" class="muted">Offline</span></div></header>
<main><div class="tabs"><button class="tab sec act" onclick="showTab('rag',this)">Knowledge RAG</button><button class="tab sec" onclick="showTab('wf',this)">Workflows</button>
<button class="tab sec" onclick="showTab('tools',this)">Tools</button><button class="tab sec" onclick="showTab('plugins',this)">GitHub Plugins</button><button class="tab sec" onclick="showTab('chat',this)">Local Chat</button><button class="tab sec" onclick="showTab('dev',this)">Dev / ChatGPT / AutoTune</button></div>
<section id="rag" class="grid"><div class="card"><div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px">
<strong>BM25 Workspace &amp; PDF Search</strong><button class="sec" onclick="ragReindex()">Reindex Switch</button></div>
<div style="display:flex;gap:8px;margin-bottom:10px"><input id="rq" style="flex:1" placeholder="Search workspace, PDFs, artifacts..." value="TegraNova"><button onclick="ragQuery()">Query</button></div>
<div id="rhits"></div></div><div class="card"><strong>Formatted Prompt Context</strong><pre id="rctx" class="mono">Run a query to inspect BM25 chunks.</pre></div></section>
<section id="wf" class="grid hide"><div class="card"><strong>Offline Workflows</strong><div id="wlist" style="margin-top:10px"></div></div>
<div class="card"><strong>Run Selected Workflow</strong><div style="display:flex;gap:8px;margin:10px 0"><input id="wid" style="width:160px" value="research_report"><input id="win" style="flex:1" placeholder="Topic / prompt" value="TegraNova Switch AI">
<button onclick="runWf()">Run</button></div><pre id="wout" class="mono">Select or enter a workflow ID to execute.</pre></div></section>
<section id="tools" class="grid hide"><div class="card"><strong>Built-in Tools</strong><div id="tlist" style="margin-top:10px;max-height:380px;overflow:auto"></div></div>
<div class="card"><strong>Execute Tool</strong><div style="display:flex;gap:8px;margin:10px 0"><input id="tname" style="flex:1" value="calculate"><button onclick="runTool()">Run Tool</button></div>
<textarea id="targs" rows="6" style="width:100%">{"expression":"(6 * 7) + 100"}</textarea><pre id="tout" class="mono" style="margin-top:10px">Output appears here.</pre></div></section>
<section id="chat" class="card hide"><strong>Direct Model Chat (/api/chat)</strong><div style="display:flex;gap:8px;margin:10px 0">
<input id="cmsg" style="flex:1" placeholder="Ask local GGUF model..."><button onclick="sendChat()">Send</button></div><pre id="cout" class="mono">Load a GGUF model on Switch first to chat via LAN API.</pre></section>
<section id="dev" class="grid hide"><div class="card"><strong>ChatGPT Action &amp; Switch Self-Tuning</strong>
<div class="muted" style="margin:6px 0">Import <code>/openapi.json</code> into ChatGPT Custom GPT Actions or Developer Mode with your Bearer token.</div>
<div style="display:flex;gap:8px;flex-wrap:wrap;margin:10px 0">
<button onclick="devCall('/api/dev/inspect','GET')">Inspect Hardware</button>
<button onclick="devCall('/api/dev/autotune','POST')">Run Auto-Tuner</button>
<button class="sec" onclick="devCall('/api/dev/diagnose','POST')">Save Diagnostics</button>
<button class="sec" onclick="loadChats()">Refresh Chats</button></div>
<div id="clist" style="margin-top:8px"></div></div>
<div class="card"><strong>Dev &amp; Auto-Tuner Telemetry</strong><pre id="dout" class="mono">Run Inspect Hardware or Auto-Tuner.</pre></div></section>
<section id="plugins" class="grid hide"><div class="card"><strong>Install GitHub Plugin (MCP / Claude Code / Codex)</strong>
<div class="muted" style="margin:6px 0">Supports <code>.mcp.json</code>, <code>.claude-plugin/plugin.json</code>, <code>.codex/config.toml</code>, <code>CLAUDE.md</code>, <code>AGENTS.md</code>, skills &amp; workflows.</div>
<div style="display:flex;gap:8px;margin:10px 0"><input id="purl" style="flex:1" placeholder="https://github.com/owner/repo"><button onclick="installPlugin()">Install</button></div>
<div id="plist"></div></div>
<div class="card"><strong>Plugin Install Output &amp; Bridge Notes</strong><pre id="pout" class="mono">Installed plugins and MCP bridges appear here.</pre></div></section>
</main>)HTML"
        R"HTML(<script>
const $=id=>document.getElementById(id);$('tok').value=localStorage.getItem('tn_tok')||'';
function esc(s){return String(s||'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
function hdr(){const t=$('tok').value.trim();return t?{'Authorization':'Bearer '+t,'Content-Type':'application/json'}:{'Content-Type':'application/json'};}
async function api(p,opt={}){const r=await fetch(p,{headers:hdr(),...opt});const tx=await r.text();let j={};try{j=JSON.parse(tx)}catch{j={raw:tx}}return{status:r.status,ok:r.ok,data:j};}
function saveTok(){localStorage.setItem('tn_tok',$('tok').value.trim());boot();}
function showTab(id,el){['rag','wf','tools','plugins','chat','dev'].forEach(t=>$(t).classList.toggle('hide',t!==id));document.querySelectorAll('.tab').forEach(b=>b.classList.remove('act'));el.classList.add('act');if(id==='plugins')loadPlugins();}
async function boot(){const v=await api('/api/version');$('st').textContent=v.ok?('Connected v'+(v.data.version||'?')):'HTTP '+v.status;
const w=await api('/api/workflows');if(w.ok&&w.data.workflows){$('wlist').innerHTML=w.data.workflows.map(x=>`<div class="item" onclick="$('wid').value='${x.id}'"><b>${x.id}</b> <span class="muted">(${x.steps} steps)</span><div class="muted">${x.description||''}</div></div>`).join('');}
const tl=await api('/api/tools');if(tl.ok&&tl.data.tools){$('tlist').innerHTML=tl.data.tools.map(x=>`<div class="item" onclick="$('tname').value='${x.name}'"><b>${x.name}</b><div class="muted">${x.description||''}</div></div>`).join('');}
loadPlugins();}
async function loadPlugins(){const r=await api('/api/plugins');if(r.ok&&r.data.plugins){$('plist').innerHTML=r.data.plugins.map(p=>`<div class="item"><div style="display:flex;justify-content:space-between;align-items:center"><b>${esc(p.name)} <span class="muted">[${esc(p.format)}]</span></b><span><button class="sec" onclick="togglePlugin('${esc(p.id)}',${!p.enabled})">${p.enabled?'Disable':'Enable'}</button> <button class="sec" onclick="removePlugin('${esc(p.id)}')">Remove</button></span></div><div class="muted">${esc(p.repo)} &middot; ${p.skills?.length||0} skills &middot; ${p.mcp_servers?.length||0} MCP</div></div>`).join('')||'<div class="muted">No plugins installed yet.</div>';}}
async function installPlugin(){const url=$('purl').value.trim();if(!url)return;$('pout').textContent='Installing '+url+'...';const r=await api('/api/plugins/install',{method:'POST',body:JSON.stringify({url})});$('pout').textContent=r.data.summary||JSON.stringify(r.data,null,2);loadPlugins();}
async function togglePlugin(id,en){await api('/api/plugins/toggle',{method:'POST',body:JSON.stringify({id,enabled:en})});loadPlugins();}
async function removePlugin(id){await api('/api/plugins/remove',{method:'POST',body:JSON.stringify({id})});loadPlugins();}
async function devCall(p,m){const r=await api(p,{method:m,body:m==='POST'?'{}':undefined});$('dout').textContent=JSON.stringify(r.data,null,2);}
async function loadChats(){const r=await api('/api/chats');if(r.ok&&r.data.chats){$('clist').innerHTML=r.data.chats.map(c=>`<div class="item" style="display:flex;justify-content:space-between;align-items:center"><span><b>${c.title}</b> <span class="muted">(${c.scope}, ${c.messages} msgs)</span></span><button class="sec" onclick="delChat('${c.id}')">Delete</button></div>`).join('');}}
async function delChat(id){await api('/api/chats/'+encodeURIComponent(id),{method:'DELETE'});loadChats();}
async function ragReindex(){const r=await api('/api/rag/reindex',{method:'POST',body:'{}'});$('rctx').textContent=JSON.stringify(r.data,null,2);}
async function ragQuery(){const r=await api('/api/rag/query',{method:'POST',body:JSON.stringify({query:$('rq').value,top_k:4})});
$('rctx').textContent=r.data.context||JSON.stringify(r.data,null,2);
$('rhits').innerHTML=(r.data.hits||[]).map(h=>`<div class="item"><b>${h.source}:${h.line}</b> <span class="muted">score ${Number(h.score).toFixed(2)}</span><div class="muted">${h.snippet}</div></div>`).join('');}
async function runWf(){const r=await api('/api/workflows/run',{method:'POST',body:JSON.stringify({id:$('wid').value,input:$('win').value})});$('wout').textContent=JSON.stringify(r.data,null,2);}
async function runTool(){let a={};try{a=JSON.parse($('targs').value||'{}')}catch(e){$('tout').textContent='Invalid JSON args';return;}
const r=await api('/api/tools/run',{method:'POST',body:JSON.stringify({name:$('tname').value,arguments:a})});$('tout').textContent=JSON.stringify(r.data,null,2);}
async function sendChat(){const r=await api('/api/chat',{method:'POST',body:JSON.stringify({messages:[{role:'user',content:$('cmsg').value}],stream:false})});
$('cout').textContent=r.data.message?.content||JSON.stringify(r.data,null,2);}
boot();
</script></body></html>)HTML";
    return ex;
}

ApiExchange ApiServer::handle_tools_list() {
    ApiExchange ex;
    const Paths paths = deps_.paths ? *deps_.paths : Paths::from_root(!config_.data_root.empty() ? fs::dirname(config_.data_root) : "data");
    ToolRegistry reg(paths, deps_.memory);
    Json arr = Json::array();
    for (const auto& sp : reg.specs()) {
        Json tj = Json::object();
        tj["name"] = sp.name;
        tj["description"] = sp.description;
        tj["parameters"] = sp.parameters_schema;
        arr.push_back(std::move(tj));
    }
    Json out = Json::object();
    out["tools"] = std::move(arr);
    out["count"] = static_cast<uint64_t>(reg.specs().size());
    ex.body = out.dump();
    return ex;
}

ApiExchange ApiServer::handle_tools_run(const std::string& body) {
    ApiExchange ex;
    auto req = Json::parse(body);
    if (!req.ok() || !req->is_object()) {
        ex.status = 400;
        ex.body = error_body("invalid JSON body", 400).dump();
        return ex;
    }
    const Json& r = *req;
    const std::string name = r["name"].as_string();
    if (name.empty()) {
        ex.status = 400;
        ex.body = error_body("missing required 'name'", 400).dump();
        return ex;
    }
    const Json& args_val = r["arguments"];
    const Json args = args_val.is_object() ? args_val : Json::object();

    const Paths paths = deps_.paths ? *deps_.paths : Paths::from_root(!config_.data_root.empty() ? fs::dirname(config_.data_root) : "data");
    ToolRegistry reg(paths, deps_.memory);
    const ToolExecution exec = reg.execute(name, args);

    Json out = Json::object();
    out["ok"] = exec.ok;
    out["name"] = exec.name;
    out["output"] = exec.output;
    out["created_file"] = exec.created_file;
    out["data"] = exec.data;
    if (!exec.ok) ex.status = 400;
    ex.body = out.dump();
    return ex;
}

ApiExchange ApiServer::handle_rag_reindex() {
    ApiExchange ex;
    const Paths paths = deps_.paths ? *deps_.paths : Paths::from_root(!config_.data_root.empty() ? fs::dirname(config_.data_root) : "data");
    RagIndex idx;
    RagStats stats;
    const Status st = idx.rebuild(paths, &stats);
    if (!st.ok()) {
        ex.status = 500;
        ex.body = error_body(st.message, 500).dump();
        return ex;
    }
    const std::string idx_path = fs::join(paths.cache, "rag_index.json");
    idx.save(idx_path);

    Json out = Json::object();
    out["ok"] = true;
    out["documents"] = static_cast<uint64_t>(stats.documents);
    out["chunks"] = static_cast<uint64_t>(stats.chunks);
    out["indexed_bytes"] = stats.indexed_bytes;
    out["index_path"] = idx_path;
    ex.body = out.dump();
    return ex;
}

ApiExchange ApiServer::handle_rag_query(const std::string& body) {
    ApiExchange ex;
    auto req = Json::parse(body);
    if (!req.ok() || !req->is_object()) {
        ex.status = 400;
        ex.body = error_body("invalid JSON body", 400).dump();
        return ex;
    }
    const Json& r = *req;
    const std::string query = r["query"].as_string();
    if (query.empty()) {
        ex.status = 400;
        ex.body = error_body("missing required 'query'", 400).dump();
        return ex;
    }
    const size_t top_k = static_cast<size_t>(std::max<int64_t>(1, std::min<int64_t>(12, r["top_k"].as_int(4))));
    const Paths paths = deps_.paths ? *deps_.paths : Paths::from_root(!config_.data_root.empty() ? fs::dirname(config_.data_root) : "data");
    RagIndex idx;
    const std::string idx_path = fs::join(paths.cache, "rag_index.json");
    if (!idx.load(idx_path).ok() || idx.chunk_count() == 0) {
        RagStats stats;
        idx.rebuild(paths, &stats);
        idx.save(idx_path);
    }

    const auto hits = idx.query(query, top_k);
    Json arr = Json::array();
    for (const auto& h : hits) {
        Json hj = Json::object();
        hj["source"] = h.source;
        hj["line"] = static_cast<uint64_t>(h.line);
        hj["score"] = h.score;
        hj["snippet"] = h.snippet;
        arr.push_back(std::move(hj));
    }

    Json out = Json::object();
    out["ok"] = true;
    out["query"] = query;
    out["context"] = RagIndex::format_context(hits, 900);
    out["hits"] = std::move(arr);
    ex.body = out.dump();
    return ex;
}

ApiExchange ApiServer::handle_workflows_list() {
    ApiExchange ex;
    const Paths paths = deps_.paths ? *deps_.paths : Paths::from_root(!config_.data_root.empty() ? fs::dirname(config_.data_root) : "data");
    WorkflowManager wf;
    wf.load(fs::join(paths.root, "workflows"));

    Json arr = Json::array();
    for (const auto& item : wf.workflows()) {
        Json wj = Json::object();
        wj["id"] = item.id;
        wj["name"] = item.name;
        wj["description"] = item.description;
        wj["builtin"] = item.builtin;
        wj["steps"] = static_cast<uint64_t>(item.steps.size());
        arr.push_back(std::move(wj));
    }

    Json out = Json::object();
    out["workflows"] = std::move(arr);
    out["count"] = static_cast<uint64_t>(wf.workflows().size());
    ex.body = out.dump();
    return ex;
}

ApiExchange ApiServer::handle_workflows_run(const std::string& body) {
    ApiExchange ex;
    auto req = Json::parse(body);
    if (!req.ok() || !req->is_object()) {
        ex.status = 400;
        ex.body = error_body("invalid JSON body", 400).dump();
        return ex;
    }
    const Json& r = *req;
    const std::string id = r["id"].as_string();
    if (id.empty()) {
        ex.status = 400;
        ex.body = error_body("missing required 'id'", 400).dump();
        return ex;
    }
    const std::string input = r["input"].as_string();

    const Paths paths = deps_.paths ? *deps_.paths : Paths::from_root(!config_.data_root.empty() ? fs::dirname(config_.data_root) : "data");
    const std::string wf_dir = fs::join(paths.root, "workflows");
    WorkflowManager wf;
    wf.load(wf_dir);
    ToolRegistry reg(paths, deps_.memory);
    const WorkflowRunResult rr = wf.run(id, input, reg, fs::join(wf_dir, "last_run.json"));

    Json files = Json::array();
    for (const auto& f : rr.created_files) files.push_back(f);
    Json steps = Json::array();
    for (const auto& st : rr.steps) {
        Json sj = Json::object();
        sj["index"] = static_cast<uint64_t>(st.index);
        sj["tool"] = st.tool;
        sj["ok"] = st.ok;
        sj["output"] = st.output;
        sj["created_file"] = st.created_file;
        sj["elapsed_ms"] = st.elapsed_ms;
        steps.push_back(std::move(sj));
    }

    Json out = Json::object();
    out["ok"] = rr.ok;
    out["workflow_id"] = rr.workflow_id;
    out["summary"] = rr.summary;
    out["total_ms"] = rr.total_ms;
    out["created_files"] = std::move(files);
    out["steps"] = std::move(steps);
    if (!rr.ok) ex.status = 400;
    ex.body = out.dump();
    return ex;
}

ApiExchange ApiServer::handle_openapi_spec() {
    ApiExchange ex;
    Json spec = Json::object();
    spec["openapi"] = "3.1.0";
    Json info = Json::object();
    info["title"] = "TegraNova Switch Dev & AI Bridge";
    info["version"] = kVersionString;
    info["description"] = "Direct ChatGPT Custom GPT / MCP Action bridge to Nintendo Switch V1 hardware, logs, AutoTuner, sandbox patching, and GitHub sync.";
    spec["info"] = std::move(info);

    Json paths = Json::object();
    auto add_op = [&](const char* path, const char* method, const char* op_id, const char* summary) {
        if (!paths.contains(path)) paths[path] = Json::object();
        Json op = Json::object();
        op["operationId"] = op_id;
        op["summary"] = summary;
        Json resp = Json::object();
        Json ok = Json::object();
        ok["description"] = "JSON response";
        resp["200"] = std::move(ok);
        op["responses"] = std::move(resp);
        paths[path][method] = std::move(op);
    };
    add_op("/api/dev/inspect", "get", "inspectHardware", "Inspect Switch CPU, GPU, RAM, storage, settings, AutoTuner state, and installed assets.");
    add_op("/api/dev/diagnose", "post", "runDiagnostics", "Run full hardware/software diagnostics and save report.json.");
    add_op("/api/dev/preflight", "post", "runPreflight", "Run Pre-Flight Switch memory, SD I/O, CA bundle, and TLS connectivity selftests.");
    add_op("/api/dev/autotune", "post", "runAutoTune", "Benchmark CPU thread scaling, tune KV cache & Hybrid+Stream settings, and persist.");
    add_op("/api/dev/logs", "get", "readLogs", "Read recent Switch log lines with secrets redacted.");
    add_op("/api/dev/patch", "post", "patchWorkspaceFile", "Apply a search-and-replace patch to a workspace source file.");
    add_op("/api/dev/github-sync", "post", "githubSyncFile", "Commit and push a file/patch to GitHub REST API (triggers NRO CI rebuild).");
    add_op("/api/tools", "get", "listTools", "List all available built-in and MCP tools.");
    add_op("/api/tools/run", "post", "runTool", "Execute any sandboxed TegraNova tool by name.");
    add_op("/api/rag/query", "post", "queryRag", "Query offline BM25 index across workspace, docs, and chats.");
    add_op("/api/workflows/run", "post", "runWorkflow", "Execute an offline multi-step workflow.");
    add_op("/api/chats", "get", "listChats", "List persistent local and Cloud/ChatGPT chats.");
    add_op("/api/chats/search", "get", "searchChats", "Search across persisted local and cloud chat transcripts via ?q=...");
    add_op("/api/chats/{id}", "delete", "deleteChat", "Explicitly delete a persisted chat archive by ID.");
    add_op("/api/plugins", "get", "listPlugins", "List installed GitHub MCP, Claude Code, and Codex plugins.");
    add_op("/api/plugins/install", "post", "installPlugin", "Download and wire a GitHub MCP, Claude Code, or Codex plugin repository into TegraNova.");
    add_op("/api/plugins/remove", "post", "removePlugin", "Uninstall a GitHub plugin and detach its MCP servers.");
    add_op("/api/plugins/toggle", "post", "togglePlugin", "Enable or disable an installed GitHub plugin.");
    add_op("/api/skills", "get", "listSkills", "List installed skills and commands from enabled GitHub plugins.");
    add_op("/api/chat", "post", "localChat", "Send a prompt to the loaded local GGUF engine.");
    spec["paths"] = std::move(paths);

    Json bearer = Json::object();
    bearer["type"] = "http";
    bearer["scheme"] = "bearer";
    Json schemes = Json::object();
    schemes["bearerAuth"] = std::move(bearer);
    Json comps = Json::object();
    comps["securitySchemes"] = std::move(schemes);
    spec["components"] = std::move(comps);
    ex.body = spec.dump(2);
    return ex;
}

ApiExchange ApiServer::handle_dev_inspect() {
    const Paths paths = deps_.paths ? *deps_.paths : Paths::from_root(!config_.data_root.empty() ? fs::dirname(config_.data_root) : "data");
    auto res = dev_hardware_inspect(paths);
    ApiExchange ex;
    if (!res.ok()) {
        ex.status = 500;
        ex.body = error_body(res.status.message, 500).dump();
        return ex;
    }
    ex.body = res->dump(2);
    return ex;
}

ApiExchange ApiServer::handle_dev_diagnose() {
    const Paths paths = deps_.paths ? *deps_.paths : Paths::from_root(!config_.data_root.empty() ? fs::dirname(config_.data_root) : "data");
    auto platform = create_platform();
    const HardwareProfile hw = platform->detect();
    const DiagReport rep = collect_diagnostics(hw, "tegranova-api");
    const std::string out_path = fs::join(paths.diagnostics, "report.json");
    rep.write(out_path);
    ApiExchange ex;
    Json out = rep.to_json();
    out["saved_path"] = out_path;
    ex.body = out.dump(2);
    return ex;
}

ApiExchange ApiServer::handle_dev_autotune() {
    const Paths paths = deps_.paths ? *deps_.paths : Paths::from_root(!config_.data_root.empty() ? fs::dirname(config_.data_root) : "data");
    auto platform = create_platform();
    const HardwareProfile hw = platform->detect();
    Settings settings;
    settings.load(fs::join(paths.config, "settings.json"));
    auto res = AutoTuner::run(paths, hw, settings);
    ApiExchange ex;
    if (!res.ok()) {
        ex.status = 500;
        ex.body = error_body(res.status.message, 500).dump();
        return ex;
    }
    AutoTuner::apply(settings, *res);
    settings.save(fs::join(paths.config, "settings.json"));
    ex.body = res->to_json().dump(2);
    return ex;
}

ApiExchange ApiServer::handle_dev_logs() {
    const Paths paths = deps_.paths ? *deps_.paths : Paths::from_root(!config_.data_root.empty() ? fs::dirname(config_.data_root) : "data");
    auto res = dev_read_logs(paths, 120);
    ApiExchange ex;
    Json out = Json::object();
    out["ok"] = res.ok();
    out["logs"] = res.ok() ? *res : res.status.message;
    ex.body = out.dump(2);
    return ex;
}

ApiExchange ApiServer::handle_dev_patch(const std::string& body) {
    ApiExchange ex;
    auto parsed = Json::parse(body);
    if (!parsed.ok() || !parsed->is_object()) {
        ex.status = 400;
        ex.body = error_body("invalid JSON body", 400).dump();
        return ex;
    }
    const Paths paths = deps_.paths ? *deps_.paths : Paths::from_root(!config_.data_root.empty() ? fs::dirname(config_.data_root) : "data");
    const std::string path = (*parsed)["path"].as_string("");
    const std::string find_s = (*parsed)["find"].as_string("");
    const std::string rep_s = (*parsed)["replace"].as_string("");
    auto res = dev_workspace_patch(paths, path, find_s, rep_s);
    if (!res.ok()) {
        ex.status = 400;
        ex.body = error_body(res.status.message, 400).dump();
        return ex;
    }
    Json out = Json::object();
    out["ok"] = true;
    out["message"] = *res;
    ex.body = out.dump();
    return ex;
}

ApiExchange ApiServer::handle_dev_github_sync(const std::string& body) {
    ApiExchange ex;
    auto parsed = Json::parse(body);
    if (!parsed.ok() || !parsed->is_object()) {
        ex.status = 400;
        ex.body = error_body("invalid JSON body", 400).dump();
        return ex;
    }
    const Paths paths = deps_.paths ? *deps_.paths : Paths::from_root(!config_.data_root.empty() ? fs::dirname(config_.data_root) : "data");
    Credentials creds;
    creds.load(fs::join(paths.config, "credentials.json"));
    auto http = make_http_transport();
    const std::string repo = (*parsed)["repo"].as_string("").empty() ? creds.github_repo : (*parsed)["repo"].as_string("");
    const std::string branch = (*parsed)["branch"].as_string("").empty() ? creds.github_branch : (*parsed)["branch"].as_string("");
    const std::string repo_path = (*parsed)["repo_path"].as_string("");
    const std::string content = (*parsed)["content"].as_string("");
    const std::string msg = (*parsed)["commit_message"].as_string("tegranova: sync via api");
    auto res = dev_github_upload(*http, creds.github_token, repo, branch, repo_path, content, msg);
    if (!res.ok()) {
        ex.status = res.status.code == Code::Auth ? 401 : 400;
        ex.body = error_body(res.status.message, ex.status).dump();
        return ex;
    }
    Json out = Json::object();
    out["ok"] = true;
    out["repo"] = res->repo;
    out["path"] = res->path;
    out["branch"] = res->branch;
    out["commit_sha"] = res->commit_sha;
    out["html_url"] = res->html_url;
    ex.body = out.dump();
    return ex;
}

ApiExchange ApiServer::handle_chats_list() {
    const Paths paths = deps_.paths ? *deps_.paths : Paths::from_root(!config_.data_root.empty() ? fs::dirname(config_.data_root) : "data");
    Json arr = Json::array();
    auto append_scope = [&](const std::string& dir, const char* scope) {
        ChatArchive arc(dir);
        auto sums = arc.summaries();
        if (!sums.ok()) return;
        for (const auto& s : *sums) {
            Json cj = Json::object();
            cj["id"] = s.id;
            cj["file"] = s.file;
            cj["title"] = s.title;
            cj["model"] = s.model_path;
            cj["updated_at"] = s.updated_at;
            cj["messages"] = static_cast<uint64_t>(s.message_count);
            cj["scope"] = scope;
            arr.push_back(std::move(cj));
        }
    };
    append_scope(paths.chats, "local");
    append_scope(fs::join(paths.chats, "cloud"), "cloud");
    ApiExchange ex;
    Json out = Json::object();
    out["chats"] = std::move(arr);
    ex.body = out.dump();
    return ex;
}

ApiExchange ApiServer::handle_chats_delete(const std::string& id) {
    const Paths paths = deps_.paths ? *deps_.paths : Paths::from_root(!config_.data_root.empty() ? fs::dirname(config_.data_root) : "data");
    Status st = ChatArchive(paths.chats).remove(id);
    if (st.code == Code::NotFound) {
        st = ChatArchive(fs::join(paths.chats, "cloud")).remove(id);
    }
    ApiExchange ex;
    if (!st.ok()) {
        ex.status = st.code == Code::NotFound ? 404 : 400;
        ex.body = error_body(st.message, ex.status).dump();
        return ex;
    }
    Json out = Json::object();
    out["ok"] = true;
    out["deleted"] = id;
    ex.body = out.dump();
    return ex;
}

ApiExchange ApiServer::handle_plugins_list() {
    const Paths paths =
        deps_.paths ? *deps_.paths : Paths::from_root(!config_.data_root.empty() ? fs::dirname(config_.data_root) : "data");
    PluginRegistry preg(fs::join(paths.config, "plugins.json"));
    preg.load();

    Json arr = Json::array();
    for (const auto& p : preg.plugins()) {
        Json o = Json::object();
        o["id"] = p.id;
        o["repo"] = p.repo;
        o["url"] = p.url;
        o["branch"] = p.branch;
        o["name"] = p.name;
        o["description"] = p.description;
        o["format"] = p.format;
        o["enabled"] = p.enabled;
        o["bridge_ps1"] = p.bridge_ps1;
        o["bridge_sh"] = p.bridge_sh;
        Json mcps = Json::array();
        for (const auto& m : p.mcp_servers) mcps.push_back(m);
        o["mcp_servers"] = std::move(mcps);
        Json notes = Json::array();
        for (const auto& n : p.stdio_mcp_notes) notes.push_back(n);
        o["stdio_mcp_notes"] = std::move(notes);
        Json sks = Json::array();
        for (const auto& s : p.skills) {
            Json sj = Json::object();
            sj["id"] = s.id;
            sj["name"] = s.name;
            sj["description"] = s.description;
            sj["source_kind"] = s.source_kind;
            sks.push_back(std::move(sj));
        }
        o["skills"] = std::move(sks);
        arr.push_back(std::move(o));
    }
    Json out = Json::object();
    out["plugins"] = std::move(arr);
    out["count"] = static_cast<uint64_t>(preg.plugins().size());
    ApiExchange ex;
    ex.body = out.dump();
    return ex;
}

ApiExchange ApiServer::handle_plugins_install(const std::string& body) {
    ApiExchange ex;
    auto parsed = Json::parse(body);
    if (!parsed.ok() || !parsed->is_object()) {
        ex.status = 400;
        ex.body = error_body("invalid JSON body", 400).dump();
        return ex;
    }
    const std::string url = (*parsed)["url"].as_string("");
    if (url.empty()) {
        ex.status = 400;
        ex.body = error_body("missing required 'url'", 400).dump();
        return ex;
    }
    const bool sync = parsed->contains("sync") ? (*parsed)["sync"].as_bool(true) : true;
    const Paths paths =
        deps_.paths ? *deps_.paths : Paths::from_root(!config_.data_root.empty() ? fs::dirname(config_.data_root) : "data");

    Credentials local_creds;
    if (!deps_.creds) local_creds.load(fs::join(paths.config, "credentials.json"));
    const Credentials& creds = deps_.creds ? *deps_.creds : local_creds;

    std::unique_ptr<HttpTransport> owned_http;
    HttpTransport* http = deps_.http;
    if (!http) {
        owned_http = make_http_transport();
        http = owned_http.get();
    }

    auto rep = install_github_plugin(paths, *http, creds, url, nullptr, deps_.mcp, nullptr, sync);
    if (!rep.ok()) {
        ex.status = 400;
        ex.body = error_body(rep.status.message, 400).dump();
        return ex;
    }
    Json out = Json::object();
    out["ok"] = true;
    out["id"] = rep->plugin.id;
    out["repo"] = rep->plugin.repo;
    out["format"] = rep->plugin.format;
    out["remote_mcp_registered"] = static_cast<int64_t>(rep->remote_mcp_registered);
    out["stdio_mcp_registered"] = static_cast<int64_t>(rep->stdio_mcp_registered);
    out["skills_installed"] = static_cast<int64_t>(rep->skills_installed);
    out["workflows_installed"] = static_cast<int64_t>(rep->workflows_installed);
    out["extensions_installed"] = static_cast<int64_t>(rep->extensions_installed);
    out["summary"] = rep->summary;
    ex.body = out.dump();
    return ex;
}

ApiExchange ApiServer::handle_plugins_remove(const std::string& body) {
    ApiExchange ex;
    auto parsed = Json::parse(body);
    if (!parsed.ok() || !parsed->is_object()) {
        ex.status = 400;
        ex.body = error_body("invalid JSON body", 400).dump();
        return ex;
    }
    const std::string id = (*parsed)["id"].as_string("");
    if (id.empty()) {
        ex.status = 400;
        ex.body = error_body("missing required 'id'", 400).dump();
        return ex;
    }
    const Paths paths =
        deps_.paths ? *deps_.paths : Paths::from_root(!config_.data_root.empty() ? fs::dirname(config_.data_root) : "data");
    PluginRegistry preg(fs::join(paths.config, "plugins.json"));
    preg.load();
    McpManager local_mcp;
    McpManager* mcp = deps_.mcp;
    if (!mcp) {
        mcp = &local_mcp;
        mcp->load(fs::join(paths.config, "mcp_servers.json"));
    }
    const Status st = preg.remove(id, mcp, true);
    if (!st.ok()) {
        ex.status = st.code == Code::NotFound ? 404 : 400;
        ex.body = error_body(st.message, ex.status).dump();
        return ex;
    }
    Json out = Json::object();
    out["ok"] = true;
    out["removed"] = id;
    ex.body = out.dump();
    return ex;
}

ApiExchange ApiServer::handle_plugins_toggle(const std::string& body) {
    ApiExchange ex;
    auto parsed = Json::parse(body);
    if (!parsed.ok() || !parsed->is_object()) {
        ex.status = 400;
        ex.body = error_body("invalid JSON body", 400).dump();
        return ex;
    }
    const std::string id = (*parsed)["id"].as_string("");
    const bool enabled = (*parsed)["enabled"].as_bool(true);
    const Paths paths =
        deps_.paths ? *deps_.paths : Paths::from_root(!config_.data_root.empty() ? fs::dirname(config_.data_root) : "data");
    PluginRegistry preg(fs::join(paths.config, "plugins.json"));
    preg.load();
    const Status st = preg.set_enabled(id, enabled);
    if (!st.ok()) {
        ex.status = st.code == Code::NotFound ? 404 : 400;
        ex.body = error_body(st.message, ex.status).dump();
        return ex;
    }
    preg.save();
    Json out = Json::object();
    out["ok"] = true;
    out["id"] = id;
    out["enabled"] = enabled;
    ex.body = out.dump();
    return ex;
}

ApiExchange ApiServer::handle_skills_list() {
    const Paths paths =
        deps_.paths ? *deps_.paths : Paths::from_root(!config_.data_root.empty() ? fs::dirname(config_.data_root) : "data");
    PluginRegistry preg(fs::join(paths.config, "plugins.json"));
    preg.load();
    const auto skills = preg.all_skills();
    Json arr = Json::array();
    for (const auto& s : skills) {
        Json sj = Json::object();
        sj["id"] = s.id;
        sj["plugin_id"] = s.plugin_id;
        sj["name"] = s.name;
        sj["description"] = s.description;
        sj["source_kind"] = s.source_kind;
        arr.push_back(std::move(sj));
    }
    Json out = Json::object();
    out["skills"] = std::move(arr);
    out["count"] = static_cast<uint64_t>(skills.size());
    ApiExchange ex;
    ex.body = out.dump();
    return ex;
}

ApiExchange ApiServer::handle_chats_search(const std::string& query_str) {
    std::string needle;
    size_t pos = 0;
    while (pos < query_str.size()) {
        const size_t amp = query_str.find('&', pos);
        const std::string part =
            (amp == std::string::npos) ? query_str.substr(pos) : query_str.substr(pos, amp - pos);
        const size_t eq = part.find('=');
        if (eq != std::string::npos) {
            const std::string k = part.substr(0, eq);
            if (k == "q" || k == "query") {
                needle = url_decode(part.substr(eq + 1));
                break;
            }
        }
        if (amp == std::string::npos) break;
        pos = amp + 1;
    }
    const Paths paths =
        deps_.paths ? *deps_.paths : Paths::from_root(!config_.data_root.empty() ? fs::dirname(config_.data_root) : "data");
    Json arr = Json::array();
    auto push_hits = [&](const std::string& dir, const char* scope) {
        const auto hits = ChatArchive(dir).search(needle, 12);
        for (const auto& s : hits) {
            Json cj = Json::object();
            cj["id"] = s.id;
            cj["file"] = s.file;
            cj["title"] = s.title;
            cj["model"] = s.model_path;
            cj["messages"] = static_cast<uint64_t>(s.message_count);
            cj["scope"] = scope;
            arr.push_back(std::move(cj));
        }
    };
    push_hits(paths.chats, "local");
    push_hits(fs::join(paths.chats, "cloud"), "cloud");
    Json out = Json::object();
    out["query"] = needle;
    out["hits"] = std::move(arr);
    ApiExchange ex;
    ex.body = out.dump();
    return ex;
}

ApiExchange ApiServer::handle_dev_preflight(const std::string& body) {
    bool online = false;
    if (!body.empty()) {
        auto parsed = Json::parse(body);
        if (parsed.ok() && parsed->is_object()) online = (*parsed)["online"].as_bool(false);
    }
    const Paths paths =
        deps_.paths ? *deps_.paths : Paths::from_root(!config_.data_root.empty() ? fs::dirname(config_.data_root) : "data");
    auto plat = create_platform();
    const HardwareProfile hw = plat->detect();
    std::unique_ptr<HttpTransport> owned_http;
    HttpTransport* http = deps_.http;
    if (!http && online) {
        owned_http = make_http_transport();
        http = owned_http.get();
    }
    const PreflightReport pf = run_preflight_selftest(hw, paths, http, online);
    ApiExchange ex;
    ex.body = pf.to_json().dump(2);
    return ex;
}

}  // namespace tn
