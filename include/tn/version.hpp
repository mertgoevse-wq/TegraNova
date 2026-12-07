// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#define TN_VERSION_MAJOR 0
#define TN_VERSION_MINOR 1
#define TN_VERSION_PATCH 0
#define TN_VERSION_STRING "0.1.0"

namespace tn {
constexpr const char* kVersionString = TN_VERSION_STRING;
constexpr const char* kProductName = "TegraNova AI Studio";
// Bumped whenever the on-disk layout or settings schema changes.
constexpr int kStateSchema = 1;
}  // namespace tn
