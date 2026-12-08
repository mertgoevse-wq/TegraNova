// SPDX-License-Identifier: GPL-3.0-or-later
#include "test_framework.hpp"

#include <cstdio>

#include "tn/fs.hpp"
#include "tn/log.hpp"

TEST_CASE(log_flushes_and_redacts_every_destination) {
    auto& log = tn::Log::instance();
    static tn::LogRecord observed{};
    log.add_sink([](const tn::LogRecord& record) { observed = record; });
    const auto path = tn::fs::join("test-scratch", "session.log");
    REQUIRE_OK(tn::fs::ensure_dirs(tn::fs::dirname(path)));
    REQUIRE_OK(log.set_file(path, true));
    log.add_secret("example-api-secret");
    log.log(tn::LogLevel::Info, "hf_tag123456", "Bearer example-api-secret\nexample-api-secret");
    const auto written = tn::fs::read_file(path);
    log.close_file();
    std::remove(path.c_str());
    REQUIRE_OK(written);
    CHECK(written->find("example-api-secret") == std::string::npos);
    CHECK(written->find("hf_tag123456") == std::string::npos);
    CHECK(written->find("] Bearer [REDACTED]\\n[REDACTED]\n") != std::string::npos);
    CHECK_EQ(observed.tag, "hf_[REDACTED]");
    CHECK_EQ(observed.message, "Bearer [REDACTED]\\n[REDACTED]");
    const auto recent = log.recent(1);
    CHECK_EQ(recent.front().timestamp_s, observed.timestamp_s);
}

TEST_CASE(log_preserves_previous_sessions_and_reports_open_failure) {
    auto& log = tn::Log::instance();
    const auto path = tn::fs::join("test-scratch", "append.log");
    REQUIRE_OK(tn::fs::ensure_dirs(tn::fs::dirname(path)));
    REQUIRE_OK(tn::fs::write_file(path, "previous session\n"));
    REQUIRE_OK(log.set_file(path, false));
    TN_INFO("app", "current session");
    log.close_file();
    const auto written = tn::fs::read_file(path);
    std::remove(path.c_str());
    REQUIRE_OK(written);
    CHECK(written->find("previous session\n") == 0);
    CHECK(written->find("[app] current session") != std::string::npos);
    CHECK(!log.file_open());
    CHECK_EQ(log.set_file(tn::fs::dirname(path), false).code, tn::Code::IoError);
    CHECK(!log.file_open());
}
