// Declarative multi-step workflow & skill runner over the sandboxed ToolRegistry.
// Stores workflow specs under <root>/workflows/*.json and last run telemetry.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "tn/json.hpp"
#include "tn/status.hpp"
#include "tn/tools.hpp"

namespace tn {

struct WorkflowStep {
    std::string tool;
    Json args = Json::object();
    bool continue_on_error = false;
};

struct WorkflowSpec {
    std::string id;
    std::string name;
    std::string description;
    bool builtin = false;
    std::vector<WorkflowStep> steps;
};

struct WorkflowStepResult {
    size_t index = 0;
    std::string tool;
    bool ok = true;
    std::string output;
    std::string created_file;
    double elapsed_ms = 0.0;
};

struct WorkflowRunResult {
    std::string workflow_id;
    bool ok = true;
    std::string summary;
    std::vector<WorkflowStepResult> steps;
    std::vector<std::string> created_files;
    double total_ms = 0.0;
};

class WorkflowManager {
public:
    Status load(const std::string& dir);
    Status save_workflow(const WorkflowSpec& spec);
    const WorkflowSpec* find(const std::string& id) const;
    const std::vector<WorkflowSpec>& workflows() const { return workflows_; }
    std::string summary() const;

    WorkflowRunResult run(const std::string& id, const std::string& input, ToolRegistry& registry,
                          const std::string& run_log_path = "");

private:
    Status seed_defaults();

    std::string dir_;
    std::vector<WorkflowSpec> workflows_;
};

}  // namespace tn
