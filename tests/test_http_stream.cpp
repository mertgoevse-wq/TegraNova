// SPDX-License-Identifier: GPL-3.0-or-later
#include <algorithm>
#include <cstring>

#include "test_framework.hpp"
#include "tn/http.hpp"

using namespace tn;

TEST_CASE(http_chunked_body_streams_across_reads_and_keeps_final_header) {
    const std::string wire = "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nX-Test:yes\r\n\r\n"
                             "5;ext=1\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
    size_t read = 0;
    std::string output;
    const auto response = read_http_stream([&](char* buffer, size_t size) {
        const auto count = std::min({size, size_t{3}, wire.size() - read});
        std::memcpy(buffer, wire.data() + read, count);
        read += count;
        return static_cast<int>(count);
    }, {}, [&](const void* bytes, size_t size) {
        output.append(static_cast<const char*>(bytes), size);
        return true;
    }, {});
    REQUIRE_OK(response);
    CHECK_EQ(response->status, 200);
    CHECK_EQ(response->header("X-Test"), std::string("yes"));
    CHECK_EQ(output, std::string("hello world"));
}

TEST_CASE(http_refuses_to_stream_a_bad_range_or_error_to_disk) {
    HttpOptions options;
    options.has_range = true;
    options.range_start = 8;
    const std::string wire = "HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\nbody";
    bool wrote = false;
    const auto response = read_http_stream([&](char* buffer, size_t) {
        std::memcpy(buffer, wire.data(), wire.size());
        return static_cast<int>(wire.size());
    }, options, [&](const void*, size_t) {
        wrote = true;
        return true;
    }, {});
    REQUIRE_OK(response);
    CHECK_EQ(response->status, 200);
    CHECK(!wrote);
}

TEST_CASE(http_rejects_incomplete_content_length) {
    const std::string wire = "HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\nshort";
    bool first = true;
    const auto response = read_http_stream([&](char* buffer, size_t) {
        if (!first) return 0;
        first = false;
        std::memcpy(buffer, wire.data(), wire.size());
        return static_cast<int>(wire.size());
    }, {}, {}, {});
    CHECK(!response.ok());
}

TEST_CASE(http_redirects_preserve_origin_keys_and_strip_them_at_the_cdn) {
    HttpRequest first;
    first.url = "https://hub.test/start";
    first.headers.emplace_back("Authorization", "Bearer test-key");
    int calls = 0;
    const auto response = follow_http_redirects(first, {}, [&](const HttpRequest& request) {
        ++calls;
        if (calls == 1) return Result<HttpResponse>::success({302, {{"Location", "/next"}}, ""});
        if (calls == 2) {
            CHECK_EQ(request.url, std::string("https://hub.test/next"));
            CHECK_EQ(request.headers.size(), size_t{1});
            return Result<HttpResponse>::success({302, {{"Location", "https://cdn.test/model"}}, ""});
        }
        CHECK_EQ(request.url, std::string("https://cdn.test/model"));
        CHECK(request.headers.empty());
        return Result<HttpResponse>::success({200, {}, "data"});
    });
    REQUIRE_OK(response);
    CHECK_EQ(calls, 3);
    const auto insecure = follow_http_redirects(first, {}, [](const HttpRequest&) {
        return Result<HttpResponse>::success({302, {{"Location", "http://cdn.test/model"}}, ""});
    });
    CHECK(!insecure.ok());
}
