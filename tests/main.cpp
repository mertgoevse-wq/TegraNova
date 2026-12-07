// SPDX-License-Identifier: GPL-3.0-or-later
#include <cstring>
#include <string>

#include "test_framework.hpp"

namespace tn_test {

std::vector<Case>& registry() {
    static std::vector<Case> cases;
    return cases;
}
int& failure_count() {
    static int count = 0;
    return count;
}
int& check_count() {
    static int count = 0;
    return count;
}

void report_failure(const char* file, int line, const std::string& message) {
    ++failure_count();
    std::fprintf(stderr, "  FAIL %s:%d: %s\n", file, line, message.c_str());
}

}  // namespace tn_test

int main(int argc, char** argv) {
    const char* filter = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--filter") == 0 && i + 1 < argc) filter = argv[++i];
        if (std::strcmp(argv[i], "--list") == 0) {
            for (const auto& c : tn_test::registry()) std::printf("%s\n", c.name);
            return 0;
        }
    }
    int executed = 0;
    for (const auto& c : tn_test::registry()) {
        if (filter && std::strstr(c.name, filter) == nullptr) continue;
        int before = tn_test::failure_count();
        std::printf("[ RUN  ] %s\n", c.name);
        c.fn();
        ++executed;
        std::printf("[ %s ] %s\n", tn_test::failure_count() == before ? " OK " : "FAIL", c.name);
    }
    std::printf("\n%zu checks in %d tests, %d failures\n", static_cast<size_t>(tn_test::check_count()), executed,
                tn_test::failure_count());
    return tn_test::failure_count() == 0 ? 0 : 1;
}
