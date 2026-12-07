// Socket-level smoke tests for the local API.
//
// These start a real listener on an ephemeral port and speak HTTP over a socket,
// which is exactly the path the previous release got wrong (the listening socket
// was invalidated by WSACleanup before accept() ran).
// SPDX-License-Identifier: GPL-3.0-or-later
#include <string>
#include <thread>

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include "test_framework.hpp"
#include "tn/api.hpp"

using namespace tn;

namespace {

#ifdef _WIN32
using test_socket = SOCKET;
bool net_init() {
    static const bool ok = [] {
        WSADATA data;
        return WSAStartup(MAKEWORD(2, 2), &data) == 0;
    }();
    return ok;
}
void close_test_socket(test_socket s) { closesocket(s); }
constexpr test_socket kBadSocket = INVALID_SOCKET;
#else
using test_socket = int;
bool net_init() { return true; }
void close_test_socket(test_socket s) { ::close(s); }
constexpr test_socket kBadSocket = -1;
#endif

std::string http_request(uint16_t port, const std::string& request) {
    if (!net_init()) return {};
    test_socket fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd == kBadSocket) return {};
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        close_test_socket(fd);
        return {};
    }
    ::send(fd, request.data(), static_cast<int>(request.size()), 0);
    std::string response;
    char buf[4096];
    for (;;) {
        const int n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        response.append(buf, static_cast<size_t>(n));
        if (response.size() > 1u << 20) break;
    }
    close_test_socket(fd);
    return response;
}

std::string get(uint16_t port, const std::string& path, const std::string& auth = "") {
    std::string req = "GET " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n";
    if (!auth.empty()) req += "Authorization: Bearer " + auth + "\r\n";
    req += "\r\n";
    return http_request(port, req);
}

}  // namespace

TEST_CASE(api_socket_serves_version_and_tags) {
    ApiConfig cfg;
    cfg.port = 0;  // ephemeral
    cfg.require_token = false;
    ApiDependencies deps;
    ApiServer server(cfg, deps);
    const Status started = server.start();
    CHECK(started.ok());
    CHECK(server.running());
    CHECK(server.port() != 0);

    const std::string version = get(server.port(), "/api/version");
    CHECK(version.find("200") != std::string::npos);
    CHECK(version.find("\"version\"") != std::string::npos);
    CHECK(version.find("0.1.0") != std::string::npos);

    const std::string tags = get(server.port(), "/api/tags");
    CHECK(tags.find("200") != std::string::npos);
    CHECK(tags.find("\"models\"") != std::string::npos);

    const std::string missing = get(server.port(), "/api/does-not-exist");
    CHECK(missing.find("404") != std::string::npos);

    server.stop();
    CHECK(!server.running());
}

TEST_CASE(api_socket_requires_token_off_loopback_setting) {
    ApiConfig cfg;
    cfg.port = 0;
    cfg.require_token = true;
    cfg.token = "socket-test-token";
    ApiDependencies deps;
    ApiServer server(cfg, deps);
    CHECK(server.start().ok());

    const std::string denied = get(server.port(), "/api/version");
    CHECK(denied.find("401") != std::string::npos);
    CHECK(denied.find("socket-test-token") == std::string::npos);

    const std::string allowed = get(server.port(), "/api/version", "socket-test-token");
    CHECK(allowed.find("200") != std::string::npos);
    CHECK(allowed.find("\"version\"") != std::string::npos);

    server.stop();
}

TEST_CASE(api_socket_restarts_after_stop) {
    ApiConfig cfg;
    cfg.port = 0;
    cfg.require_token = false;
    ApiDependencies deps;
    ApiServer server(cfg, deps);
    CHECK(server.start().ok());
    server.stop();
    CHECK(!server.running());
    CHECK(!server.poll(0));

    CHECK(server.start().ok());
    const std::string version = get(server.port(), "/api/version");
    CHECK(version.find("200") != std::string::npos);
    server.stop();
}

TEST_CASE(api_poll_driven_serves_on_caller_thread) {
    // Console builds run no accept thread: the UI loop calls poll() between frames.
    ApiConfig cfg;
    cfg.port = 0;
    cfg.require_token = false;
    cfg.poll_driven = true;
    ApiDependencies deps;
    ApiServer server(cfg, deps);
    CHECK(server.start().ok());
    CHECK(!server.poll(0));  // nothing pending yet

    std::string response;
    std::thread client([&] { response = get(server.port(), "/api/version"); });
    bool served = false;
    for (int i = 0; i < 100 && !served; ++i) served = server.poll(100);
    client.join();

    CHECK(served);
    CHECK(response.find("200") != std::string::npos);
    server.stop();
}
