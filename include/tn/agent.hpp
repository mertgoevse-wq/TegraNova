// Agent personas, thinking tag splitting, local <tool_call> parsing and slash commands.
// Designed for token efficiency on 0.5B-3B local GGUFs and rich agentic workflows.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <string>
#include <utility>
#include <vector>

#include "tn/config.hpp"
#include "tn/json.hpp"
#include "tn/memory_store.hpp"
#include "tn/tools.hpp"

namespace tn {

const std::vector<std::string>& persona_list();
std::string next_persona(const std::string& current);
std::string persona_system_prompt(const std::string& persona, bool tools_enabled, const std::string& memory_prompt,
                                  const std::string& tool_catalog);

struct ParsedAssistantMessage {
    std::string thought;
    std::string answer;
    bool has_thought = false;
};

ParsedAssistantMessage split_thinking_message(const std::string& text);

struct ParsedToolCall {
    std::string name;
    Json arguments = Json::object();
};

// Extracts `<tool_call>{"name":...,"arguments":{...}}</tool_call>` or fenced ```tool_call blocks.
std::vector<ParsedToolCall> extract_local_tool_calls(const std::string& text);

struct SlashResult {
    bool handled = false;
    bool should_send_to_llm = false;
    bool compact_history = false;
    bool reload_runtime = false;
    std::string rewritten_prompt;
    std::string response_text;
    std::string notice;
    std::string created_file;
    std::vector<std::pair<std::string, std::string>> compacted_history;
};

// Distills older chat turns into one concise recap entry while preserving the last `keep_recent` turns verbatim.
std::vector<std::pair<std::string, std::string>> compact_chat_history(
    const std::vector<std::pair<std::string, std::string>>& history, size_t keep_recent = 4);

SlashResult dispatch_slash_command(const std::string& input, const Paths& paths, ToolRegistry& registry,
                                   MemoryStore& memory,
                                   const std::vector<std::pair<std::string, std::string>>& chat_history,
                                   std::string* active_persona = nullptr);

}  // namespace tn
