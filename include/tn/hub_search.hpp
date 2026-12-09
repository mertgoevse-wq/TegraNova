// Hub search shared by the host CLI and the Switch UI.
//
// Turns Hugging Face / Civitai search responses into UI list rows. Tokens are
// passed through to the transport only; they never appear in rows or errors.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <string>
#include <vector>

#include "tn/http.hpp"
#include "tn/status.hpp"
#include "tn/ui.hpp"

namespace tn {

// Approximate parameter count from a repo name ("~135M"). Display only; never
// used for memory decisions.
std::string hub_param_hint(const std::string& id);

// GGUF/LLM/LoRA search on Hugging Face.
Result<std::vector<UiHubRow>> hub_search_hf(HttpTransport& transport, const std::string& endpoint,
                                            const std::string& token, const std::string& query, int limit = 8,
                                            const std::string& library_filter = "gguf",
                                            const std::string& task_filter = "text-generation");

// Checkpoint/LoRA/Workflow search on Civitai.
Result<std::vector<UiHubRow>> hub_search_civitai(HttpTransport& transport, const std::string& endpoint,
                                                 const std::string& token, const std::string& query,
                                                 int limit = 8, const std::string& types = "",
                                                 bool include_nsfw = false);

}  // namespace tn
