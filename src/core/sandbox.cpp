// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/sandbox.hpp"

#include <cstdlib>

extern "C" {
#include "lauxlib.h"
#include "lua.h"
#include "lualib.h"
}

namespace tn {
namespace {

constexpr size_t kMemoryLimit = 1024 * 1024;
constexpr size_t kOutputLimit = 8192;
constexpr int kInstructionStep = 1000;

struct Workspace {
    std::string output;
    size_t allocated = 0;
    int instruction_blocks = 200;
};

Workspace& workspace(lua_State* state) {
    return **static_cast<Workspace**>(lua_getextraspace(state));
}

void* allocate(void* context, void* pointer, size_t old_size, size_t new_size) {
    auto& run = *static_cast<Workspace*>(context);
    if (!pointer) old_size = 0;
    if (new_size == 0) {
        std::free(pointer);
        run.allocated -= old_size;
        return nullptr;
    }
    if (new_size > kMemoryLimit - (run.allocated - old_size)) return nullptr;
    void* result = std::realloc(pointer, new_size);
    if (result) run.allocated = run.allocated - old_size + new_size;
    return result;
}

void instruction_hook(lua_State* state, lua_Debug*) {
    if (--workspace(state).instruction_blocks <= 0) luaL_error(state, "Instruction limit reached");
}

int capture_print(lua_State* state) {
    auto& output = workspace(state).output;
    const int count = lua_gettop(state);
    for (int i = 1; i <= count; ++i) {
        size_t length = 0;
        const char* text = luaL_tolstring(state, i, &length);
        if (length + 1 > kOutputLimit - output.size()) return luaL_error(state, "Output limit reached");
        if (i > 1) output.push_back('\t');
        output.append(text, length);
        lua_pop(state, 1);
    }
    if (output.size() == kOutputLimit) return luaL_error(state, "Output limit reached");
    output.push_back('\n');
    return 0;
}

int configure_lua(lua_State* state) {
    luaL_requiref(state, "_G", luaopen_base, 1);
    lua_pop(state, 1);
    luaL_requiref(state, LUA_MATHLIBNAME, luaopen_math, 1);
    lua_pop(state, 1);
    luaL_requiref(state, LUA_TABLIBNAME, luaopen_table, 1);
    lua_pop(state, 1);
    luaL_requiref(state, LUA_STRLIBNAME, luaopen_string, 1);
    lua_pushnil(state);
    lua_setfield(state, -2, "dump");
    lua_pop(state, 1);
    luaL_requiref(state, LUA_UTF8LIBNAME, luaopen_utf8, 1);
    lua_pop(state, 1);
    for (const char* global : {"load", "loadfile", "dofile", "pcall", "xpcall", "warn"}) {
        lua_pushnil(state);
        lua_setglobal(state, global);
    }
    lua_pushcfunction(state, capture_print);
    lua_setglobal(state, "print");
    return 0;
}

}  // namespace

Result<std::string> run_sandbox(const std::string& source) {
    using Output = Result<std::string>;
    if (source.empty() || source.size() > kSandboxSourceBytes)
        return Output::failure(Code::InvalidArgument, "Enter between 1 byte and 8 KiB of Lua source.");
    Workspace run;
    auto* state = lua_newstate(allocate, &run);
    if (!state) return Output::failure(Code::OutOfMemory, "Unable to initialize the Lua workspace.");
    *static_cast<Workspace**>(lua_getextraspace(state)) = &run;
    lua_pushcfunction(state, configure_lua);
    int status = lua_pcall(state, 0, 0, 0);
    if (status == LUA_OK) {
        lua_sethook(state, instruction_hook, LUA_MASKCOUNT, kInstructionStep);
        status = luaL_loadbufferx(state, source.data(), source.size(), "workspace", "t");
    }
    if (status == LUA_OK) status = lua_pcall(state, 0, 0, 0);
    const char* error = status == LUA_OK ? nullptr : lua_tostring(state, -1);
    auto result = status == LUA_OK ? Output::success(std::move(run.output)) :
        Output::failure(status == LUA_ERRMEM ? Code::OutOfMemory : Code::InvalidArgument,
                        run.output + (error ? error : "Lua execution failed"));
    lua_close(state);
    return result;
}

std::string sandbox_lua_block(const std::string& message) {
    constexpr char fence[] = "```lua";
    const auto open = message.find(fence);
    if (open == std::string::npos) return {};
    const size_t marker_end = open + sizeof(fence) - 1;
    const auto first = message.find('\n', marker_end);
    if (first == std::string::npos || first - marker_end > 1 ||
        (first != marker_end && message[marker_end] != '\r')) return {};
    const auto close = message.find("\n```", first + 1);
    if (close == std::string::npos || close - first > kSandboxSourceBytes) return {};
    return message.substr(first + 1, close - first);
}

}  // namespace tn
