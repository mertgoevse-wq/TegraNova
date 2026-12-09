// M0 diagnostics: structured, honest platform report.
//
// Every field carries its source so a report can never be mistaken for a
// measurement it is not. On the host harness the source is "host"; on hardware
// it is "measured" only when the value came from a real API call.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <string>
#include <vector>

#include "tn/backend.hpp"
#include "tn/config.hpp"
#include "tn/http.hpp"
#include "tn/json.hpp"
#include "tn/platform.hpp"
#include "tn/status.hpp"

namespace tn {

struct DiagField {
    std::string key;
    std::string label;
    std::string value;
    std::string source;  // measured | documented | assumed | host | unavailable
};

struct DiagReport {
    std::string generated_at;
    std::string app_version;
    std::string platform;
    std::string build;
    std::vector<DiagField> fields;
    std::vector<BackendCapabilities> backends;
    std::vector<std::string> services;
    std::vector<std::string> denied_services;
    std::vector<std::string> limitations;

    Json to_json() const;
    std::string to_text() const;
    Status write(const std::string& path) const;
};

struct PreflightCheck {
    std::string id;
    std::string name;
    std::string status;  // pass | warn | fail
    std::string detail;
};

struct PreflightReport {
    std::string generated_at;
    bool online_tested = false;
    std::vector<PreflightCheck> checks;

    bool has_fail() const;
    Json to_json() const;
    std::string to_text() const;
};

DiagReport collect_diagnostics(const HardwareProfile& hw, const std::string& build_info = "");
PreflightReport run_preflight_selftest(const HardwareProfile& hw, const Paths& paths,
                                       HttpTransport* http = nullptr, bool test_online = false);

}  // namespace tn
