// Tiny dependency-free test framework (no gtest on the Switch toolchain).
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cmath>
#include <cstdio>
#include <string>
#include <type_traits>
#include <vector>

#include "tn/status.hpp"

namespace tn_test {

struct Case {
    const char* name;
    void (*fn)();
};

std::vector<Case>& registry();
int& failure_count();
int& check_count();

struct Registrar {
    Registrar(const char* name, void (*fn)()) { registry().push_back(Case{name, fn}); }
};

void report_failure(const char* file, int line, const std::string& message);

inline std::string status_message(const tn::Status& s) { return s.message; }
template <class T>
std::string status_message(const tn::Result<T>& r) {
    return r.status.message;
}

inline void check(bool cond, const char* expr, const char* file, int line) {
    ++check_count();
    if (!cond) report_failure(file, line, std::string("CHECK failed: ") + expr);
}

template <class A, class B>
void check_eq(const A& a, const B& b, const char* ea, const char* eb, const char* file, int line) {
    ++check_count();
    if (!(a == b)) {
        std::string msg = std::string("CHECK_EQ failed: ") + ea + " == " + eb;
        if constexpr (std::is_arithmetic<A>::value && std::is_arithmetic<B>::value) {
            char buf[160];
            std::snprintf(buf, sizeof(buf), " (%.17g vs %.17g)", static_cast<double>(a), static_cast<double>(b));
            msg += buf;
        }
        report_failure(file, line, msg);
    }
}

inline void check_near(double a, double b, double tolerance, const char* expr, const char* file, int line) {
    ++check_count();
    double diff = std::fabs(a - b);
    if (!(diff <= tolerance)) {
        char buf[256];
        std::snprintf(buf, sizeof(buf), "CHECK_NEAR failed: %s (%.9g vs %.9g, diff %.3g > %.3g)", expr, a, b, diff,
                      tolerance);
        report_failure(file, line, buf);
    }
}

}  // namespace tn_test

#define TEST_CASE(name)                                                    \
    static void name();                                                    \
    static ::tn_test::Registrar registrar_##name(#name, name);             \
    static void name()

#define CHECK(cond) ::tn_test::check((cond), #cond, __FILE__, __LINE__)
#define CHECK_EQ(a, b) ::tn_test::check_eq((a), (b), #a, #b, __FILE__, __LINE__)
#define CHECK_NEAR(a, b, tol) ::tn_test::check_near((a), (b), (tol), #a, __FILE__, __LINE__)
#define CHECK_OK(expr)                                                     \
    do {                                                                   \
        auto _st = (expr);                                                 \
        ::tn_test::check(_st.ok(), #expr, __FILE__, __LINE__);              \
        if (!_st.ok()) ::tn_test::report_failure(__FILE__, __LINE__, std::string(#expr " failed: ") + ::tn_test::status_message(_st)); \
    } while (0)
#define REQUIRE_OK(expr)                                                   \
    do {                                                                   \
        auto _st = (expr);                                                 \
        if (!_st.ok()) {                                                   \
            ::tn_test::report_failure(__FILE__, __LINE__, std::string(#expr " failed: ") + ::tn_test::status_message(_st)); \
            return;                                                        \
        }                                                                  \
    } while (0)
