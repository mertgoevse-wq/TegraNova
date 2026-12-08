// SPDX-License-Identifier: GPL-3.0-or-later
#include "test_framework.hpp"
#include "tn/sandbox.hpp"

using namespace tn;

TEST_CASE(sandbox_runs_real_lua_programs) {
    const auto run = run_sandbox("local s = 0; for i = 1, 5 do s = s + i end; print('total', s)");
    REQUIRE_OK(run);
    CHECK_EQ(*run, std::string("total\t15\n"));
}

TEST_CASE(sandbox_has_no_file_network_or_code_loading_globals) {
    const auto run = run_sandbox("print(io, os, package, require, debug, load, loadfile, dofile, pcall)");
    REQUIRE_OK(run);
    CHECK_EQ(*run, std::string("nil\tnil\tnil\tnil\tnil\tnil\tnil\tnil\tnil\n"));
    CHECK(!run_sandbox("return io.open('file', 'w')").ok());
}

TEST_CASE(sandbox_stops_runaway_programs_and_bounds_memory) {
    CHECK(!run_sandbox("while true do end").ok());
    CHECK(!run_sandbox("local big = string.rep('x', 10000000)").ok());
    CHECK(!run_sandbox(std::string("\x1bLua") + "bytecode").ok());
}

TEST_CASE(sandbox_imports_explicit_lua_fences_without_running_them) {
    CHECK_EQ(sandbox_lua_block("Example:\n```lua\r\nprint(42)\n```\nDone"), std::string("print(42)\n"));
    CHECK(sandbox_lua_block("```python\nprint(42)\n```").empty());
    CHECK(sandbox_lua_block("```lua\nunfinished").empty());
}
