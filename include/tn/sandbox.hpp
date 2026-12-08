// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "tn/status.hpp"

namespace tn {
constexpr size_t kSandboxSourceBytes = 8192;
Result<std::string> run_sandbox(const std::string& source);
std::string sandbox_lua_block(const std::string& message);
}  // namespace tn
