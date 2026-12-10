// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/diag.hpp"

#include <algorithm>
#include <cstdio>

#include "tn/cpu_plan.hpp"
#include "tn/fs.hpp"
#include "tn/memory.hpp"
#include "tn/safety.hpp"
#include "tn/version.hpp"

namespace tn {
extern const unsigned long kCaBundlePemSize;
namespace {

std::string human_bytes(uint64_t bytes) {
    char buf[64];
    if (bytes >= 1024ull * 1024 * 1024) {
        std::snprintf(buf, sizeof(buf), "%.2f GiB", static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0));
    } else {
        std::snprintf(buf, sizeof(buf), "%.1f MiB", static_cast<double>(bytes) / (1024.0 * 1024.0));
    }
    return buf;
}

std::string human_hz(uint64_t hz) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.0f MHz", static_cast<double>(hz) / 1e6);
    return buf;
}

std::string yes_no(bool v) { return v ? "yes" : "no"; }

}  // namespace

DiagReport collect_diagnostics(const HardwareProfile& hw, const std::string& build_info) {
    DiagReport r;
    r.generated_at = Clock::iso8601_now();
    r.app_version = kVersionString;
    r.platform = hw.platform_name;
    r.build = build_info;
    const bool measured = hw.platform == PlatformKind::Horizon;
    const std::string measured_src = measured ? "measured" : (hw.platform == PlatformKind::Desktop ? "host" : "assumed");

    auto add = [&](const char* key, const char* label, const std::string& value, const std::string& source) {
        r.fields.push_back(DiagField{key, label, value, source});
    };

    add("soc", "SoC", hw.soc.empty() ? "unknown" : hw.soc, measured ? "documented" : "host");
    add("revision", "Hardware revision", hw.hardware_revision, hw.revision_measured ? "measured" : "documented");
    add("mode", "Operating mode",
        hw.mode == OperatingMode::Handheld ? "handheld" : (hw.mode == OperatingMode::Docked ? "docked" : "unknown"),
        measured_src);
    add("applet", "Applet vs application mode", hw.applet_mode ? "applet" : "application",
        hw.applet_mode_measured ? "measured" : "assumed");
    add("cpu", "CPU", hw.cpu.model_name, measured_src);
    add("cpu_cores", "Logical cores", std::to_string(hw.cpu.logical_cores), measured ? "documented" : measured_src);
    add("cpu_usable", "Usable homebrew cores", std::to_string(hw.cpu.usable_cores),
        measured && !hw.cpu.allowed_core_mask ? "assumed" : measured_src);
    if (measured) {
        char mask[24];
        std::snprintf(mask, sizeof(mask), "0x%llx", static_cast<unsigned long long>(hw.cpu.allowed_core_mask));
        add("cpu_core_mask", "Allowed core mask", hw.cpu.allowed_core_mask ? mask : "unavailable",
            hw.cpu.allowed_core_mask ? "measured" : "unavailable");

        // Core classes of the Tegra X1 and what this process may use.
        CoreTopology topo;
        topo.fast_core_count = 4;  // Cortex-A57 application cores
        topo.slow_core_count = 4;  // Cortex-A53 system cores
        topo.process_mask = hw.cpu.allowed_core_mask;
        topo.mask_known = hw.cpu.allowed_core_mask != 0;
        add("cpu_fast_cores", "Fast cores (A57) in mask", format_core_mask(topo.fast_mask()),
            topo.mask_known ? "measured" : "unavailable");
        add("cpu_slow_cores", "Slow cores (A53) in mask", format_core_mask(topo.slow_mask()),
            topo.mask_known ? "measured" : "unavailable");
        add("cpu_slow_usable", "A53 cores usable by this title", yes_no(topo.slow_cores_usable()),
            topo.mask_known ? "measured" : "unavailable");
        add("cpu_plan", "Core plan", describe_topology(topo), topo.mask_known ? "measured" : "assumed");
    }
    add("cpu_freq", "CPU clock", hw.cpu.frequency_hz ? human_hz(hw.cpu.frequency_hz) : "unknown",
        hw.cpu.frequency_measured ? "measured" : "unavailable");
    add("isa", "Instruction set", hw.cpu.isa.empty() ? "unknown" : hw.cpu.isa, measured_src);
    add("neon", "NEON", yes_no(hw.cpu.neon), measured_src);
    add("fp16_arith", "FP16 arithmetic (ARMv8.2)", yes_no(hw.cpu.fp16_arithmetic), measured_src);
    add("fp16_conv", "FP16 conversion", yes_no(hw.cpu.fp16_conversion), measured_src);
    add("dotprod", "Dot product (SDOT/UDOT)", yes_no(hw.cpu.dotprod), measured_src);
    add("memory_total", "System memory", human_bytes(hw.memory.total_bytes), measured_src);
    add("memory_available", "Available memory", human_bytes(hw.memory.available_bytes), measured_src);
    add("app_heap", "Application heap",
        hw.memory.app_heap_bytes ? human_bytes(hw.memory.app_heap_bytes) : "not probed",
        hw.memory.heap_measured ? "measured" : "unavailable");
    add("model_budget", "Model memory budget", human_bytes(usable_model_memory(hw)), "derived");
    add("storage_mount", "SD mount", hw.storage.mount, measured_src);
    add("storage_fs", "SD filesystem", hw.storage.fs_type, measured_src);
    add("storage_total", "SD capacity", human_bytes(hw.storage.total_bytes), measured_src);
    add("storage_free", "SD free", human_bytes(hw.storage.free_bytes), measured_src);
    add("storage_large", "Files > 4 GiB", yes_no(hw.storage.large_file_supported), measured_src);
    add("display", "Display",
        std::to_string(hw.display.width) + "x" + std::to_string(hw.display.height) +
            (hw.display.docked ? " docked" : " handheld"),
        measured_src);
    add("touch", "Touchscreen", yes_no(hw.display.touch), measured_src);
    add("thermal", "Temperature",
        hw.thermal.available ? std::to_string(static_cast<int>(hw.thermal.cpu_c)) + " C" : "unavailable",
        hw.thermal.available ? "measured" : "unavailable");
    add("gpu_api", "GPU API", hw.gpu.api.empty() ? "none" : hw.gpu.api, measured_src);
    add("gpu_name", "GPU", hw.gpu.name, measured_src);
    add("gpu_sm", "GPU SM count", std::to_string(hw.gpu.sm_count), measured_src);
    add("gpu_workgroup", "Max workgroup", std::to_string(hw.gpu.max_workgroup), measured_src);
    add("gpu_fp16", "GPU FP16 arithmetic", yes_no(hw.gpu.fp16_arithmetic), measured_src);

    r.backends = enumerate_backends(hw);
    r.services = hw.services;
    r.denied_services = hw.denied_services;

    r.limitations.push_back("Retail Horizon exposes no public temperature or clock API for homebrew.");
    r.limitations.push_back("Homebrew runs as an applet by default; the full application heap needs a title override.");
    r.limitations.push_back("CUDA is not available under Horizon OS even though the SoC has CUDA cores.");
    r.limitations.push_back("No GPU inference backend is implemented or verified in this build.");
    if (!measured) r.limitations.push_back("This report was generated on a host harness, not on Nintendo Switch hardware.");
    if (hw.storage.valid && !hw.storage.large_file_supported)
        r.limitations.push_back("The SD filesystem cannot store single files larger than 4 GiB.");
    return r;
}

Json DiagReport::to_json() const {
    Json j = Json::object();
    j["schema"] = "tegranova.diagnostics/1";
    j["generated_at"] = generated_at;
    j["app_version"] = app_version;
    j["platform"] = platform;
    j["build"] = build;
    Json fields_json = Json::array();
    for (const auto& f : fields) {
        Json o = Json::object();
        o["key"] = f.key;
        o["label"] = f.label;
        o["value"] = f.value;
        o["source"] = f.source;
        fields_json.push_back(o);
    }
    j["fields"] = fields_json;
    Json backends_json = Json::array();
    for (const auto& b : backends) {
        Json o = Json::object();
        o["kind"] = backend_kind_name(b.kind);
        o["name"] = b.name;
        o["level"] = support_level_name(b.level);
        o["compute"] = b.compute;
        o["fp32"] = b.fp32;
        o["fp16_storage"] = b.fp16_storage;
        o["fp16_arithmetic"] = b.fp16_arithmetic;
        o["int8_dot"] = b.int8_dot;
        o["max_workgroup"] = b.max_workgroup;
        o["max_storage_buffer"] = b.max_storage_buffer_bytes;
        o["reason"] = b.reason;
        o["operators"] = static_cast<int64_t>(b.operators.size());
        o["notes"] = b.notes;
        backends_json.push_back(o);
    }
    j["backends"] = backends_json;
    Json services_json = Json::array();
    for (const auto& s : services) services_json.push_back(Json(s));
    j["services"] = services_json;
    Json denied_json = Json::array();
    for (const auto& s : denied_services) denied_json.push_back(Json(s));
    j["denied_services"] = denied_json;
    Json limits_json = Json::array();
    for (const auto& s : limitations) limits_json.push_back(Json(s));
    j["limitations"] = limits_json;
    return j;
}

std::string DiagReport::to_text() const {
    std::string out;
    out += kProductName;
    out += " ";
    out += app_version;
    out += " diagnostics\n";
    out += "generated: " + generated_at + "\n";
    out += "platform : " + platform + "\n";
    out += "build    : " + build + "\n\n";
    size_t key_w = 0;
    for (const auto& f : fields) key_w = std::max(key_w, f.key.size());
    for (const auto& f : fields) {
        out += f.key;
        out.append(key_w - f.key.size(), ' ');
        out += "  ";
        out += f.value;
        out += "  [";
        out += f.source;
        out += "]\n";
    }
    out += "\nbackends:\n";
    for (const auto& b : backends) {
        out += "  ";
        out += backend_kind_name(b.kind);
        out += ": ";
        out += support_level_name(b.level);
        if (!b.reason.empty()) {
            out += " - ";
            out += b.reason;
        }
        out += "\n";
    }
    if (!limitations.empty()) {
        out += "\nlimitations:\n";
        for (const auto& l : limitations) {
            out += "  - " + l + "\n";
        }
    }
    return out;
}

Status DiagReport::write(const std::string& path) const {
    Status st = fs::ensure_dirs(fs::dirname(path));
    if (!st.ok()) return st;
    return to_json().write_file(path, 2);
}

bool PreflightReport::has_fail() const {
    for (const auto& c : checks) {
        if (c.status == "fail") return true;
    }
    return false;
}

Json PreflightReport::to_json() const {
    Json root = Json::object();
    root["generated_at"] = generated_at;
    root["online_tested"] = online_tested;
    root["ok"] = !has_fail();
    Json arr = Json::array();
    for (const auto& c : checks) {
        Json cj = Json::object();
        cj["id"] = c.id;
        cj["name"] = c.name;
        cj["status"] = c.status;
        cj["detail"] = c.detail;
        arr.push_back(std::move(cj));
    }
    root["checks"] = std::move(arr);
    return root;
}

std::string PreflightReport::to_text() const {
    std::string out = "TegraNova Pre-Flight Hardware & TLS Selftest (" + generated_at + ")\n";
    for (const auto& c : checks) {
        out += "[" + c.status + "] " + c.name + ": " + c.detail + "\n";
    }
    return out;
}

PreflightReport run_preflight_selftest(const HardwareProfile& hw, const Paths& paths,
                                       HttpTransport* http, bool test_online) {
    PreflightReport rep;
    rep.generated_at = Clock::iso8601_now();
    rep.online_tested = test_online && http != nullptr;

    // 1. Applet vs Application RAM budget check
    {
        PreflightCheck c;
        c.id = "applet_mode";
        c.name = "Memory Mode";
        if (hw.platform == PlatformKind::Horizon && hw.applet_mode_measured && hw.applet_mode) {
            c.status = "warn";
            c.detail = "Applet Mode (~440 MiB RAM). Hold R while launching a game for full 3.2 GiB.";
        } else {
            c.status = "pass";
            const uint64_t mib = (hw.memory.app_heap_bytes ? hw.memory.app_heap_bytes : hw.memory.available_bytes) /
                                 (1024ull * 1024);
            c.detail = std::string(hw.platform == PlatformKind::Horizon ? "Application Mode" : "Desktop Host") +
                       " (" + std::to_string(mib) + " MiB available)";
        }
        rep.checks.push_back(std::move(c));
    }

    // 2. OOM reserve probe
    {
        const uint64_t want = (hw.platform == PlatformKind::Horizon && hw.applet_mode) ? (8ull * 1024 * 1024)
                                                                                       : (32ull * 1024 * 1024);
        const bool ok = check_oom_headroom(want);
        PreflightCheck c;
        c.id = "oom_headroom";
        c.name = "OOM Reserve Probe";
        c.status = ok ? "pass" : "fail";
        c.detail = ok ? ("Reserved & freed " + std::to_string(want / (1024 * 1024)) + " MiB safely")
                      : "Allocation headroom probe failed";
        rep.checks.push_back(std::move(c));
    }

    // 3. Storage write/read probe with clean teardown
    {
        PreflightCheck c;
        c.id = "storage_io";
        c.name = "SD / Disk Write+Read";
        const Status dir_st = fs::ensure_dirs(paths.cache);
        const std::string probe_path = fs::join(paths.cache, "preflight_io.tmp");
        const std::string payload(262144, 'T');
        const uint64_t t0 = Clock::monotonic_ns();
        const Status wr = dir_st.ok() ? fs::write_file(probe_path, payload) : dir_st;
        const auto rd = wr.ok() ? fs::read_file(probe_path) : Result<std::string>::failure(wr);
        const uint64_t t1 = Clock::monotonic_ns();
        fs::remove_file(probe_path);
        if (wr.ok() && rd.ok() && rd->size() == payload.size()) {
            const double secs = std::max(1e-4, static_cast<double>(t1 - t0) / 1e9);
            const double mb_s = (0.5 / secs);  // 256 KiB write + 256 KiB read
            char buf[96];
            std::snprintf(buf, sizeof(buf), "OK (512 KiB roundtrip @ %.1f MB/s)", mb_s);
            c.status = "pass";
            c.detail = buf;
        } else {
            c.status = "fail";
            c.detail = !wr.ok() ? wr.message : "Read verification failed";
        }
        rep.checks.push_back(std::move(c));
    }

    // 4. FAT32 4 GiB boundary status
    {
        PreflightCheck c;
        c.id = "fat32_limit";
        c.name = "Storage Filesystem";
        const bool fat32 = hw.storage.valid && !hw.storage.large_file_supported;
        c.status = fat32 ? "warn" : "pass";
        c.detail = fat32 ? "FAT32 (<4 GiB per file; use split GGUFs or exFAT)"
                         : ("Large files OK (" + (hw.storage.fs_type.empty() ? std::string("host") : hw.storage.fs_type) + ")");
        rep.checks.push_back(std::move(c));
    }

    // 5. Embedded TLS CA bundle
    {
        PreflightCheck c;
        c.id = "ca_bundle";
        c.name = "Embedded TLS CA Bundle";
        const bool ok = kCaBundlePemSize > 10000;
        c.status = ok ? "pass" : "fail";
        c.detail = ok ? (std::to_string(kCaBundlePemSize / 1024) + " KiB Mozilla CA store linked")
                      : "Embedded CA bundle missing";
        rep.checks.push_back(std::move(c));
    }

    // 6. Optional TLS connectivity check
    if (test_online && http) {
        const char* targets[] = {
            "https://api.github.com/",
            "https://huggingface.co/",
            "https://integrate.api.nvidia.com/",
        };
        HttpOptions opts;
        opts.timeout_ms = 8000;
        opts.max_body_bytes = 64 * 1024;
        for (const char* url : targets) {
            HttpRequest req;
            req.method = "GET";
            req.url = url;
            req.headers.emplace_back("User-Agent", "TegraNova-Preflight");
            auto resp = http->request(req, opts);
            PreflightCheck c;
            c.id = std::string("tls_") + (url[8] == 'a' ? "github" : (url[8] == 'h' ? "hf" : "nim"));
            c.name = std::string("HTTPS ") + url;
            if (!resp.ok()) {
                c.status = "fail";
                c.detail = resp.status.message;
            } else {
                c.status = "pass";
                c.detail = "TLS OK (HTTP " + std::to_string(resp->status) + ")";
            }
            rep.checks.push_back(std::move(c));
        }
    }

    return rep;
}

}  // namespace tn
