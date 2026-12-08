// Switch libnx audout WAV playback helper.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <functional>
#include <string>

#include "tn/status.hpp"

namespace tn {

// Decodes a 16-bit PCM WAV file, resamples to Switch 48 kHz stereo if needed,
// and plays it over libnx audout. Returns early if should_cancel() returns true.
Status play_wav_on_switch(const std::string& path, const std::function<bool()>& should_cancel = nullptr);

}  // namespace tn
