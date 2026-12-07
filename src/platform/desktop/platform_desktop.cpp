// Desktop platform layer: the Windows/Linux development and CI harness.
// It reports honestly that it is NOT a Switch: no deko3d, no Horizon services.
// SPDX-License-Identifier: GPL-3.0-or-later
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

#include "tn/fs.hpp"
#include "tn/log.hpp"
#include "tn/platform.hpp"
#include "tn/version.hpp"

#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace tn {
namespace {

class DesktopPlatform : public Platform {
public:
    DesktopPlatform() {
        const char* data = std::getenv("TN_DATA_DIR");
        data_dir_ = data ? data : "./data";
        const char* config = std::getenv("TN_CONFIG_DIR");
        config_dir_ = config ? config : "./config";
    }

    HardwareProfile detect() override {
        HardwareProfile hw;
        hw.platform = PlatformKind::Desktop;
        hw.platform_name = "Desktop host (development harness)";
        hw.soc = "host CPU";
        hw.hardware_revision = "not a Switch - hardware numbers are host numbers";
        hw.revision_measured = false;
        hw.cfw = "n/a";
        hw.os_version = os_version();
        hw.applet_mode = false;
        hw.applet_mode_measured = true;
        hw.app_version = kVersionString;
        hw.generated_at = Clock::iso8601_now();

        hw.cpu.logical_cores = std::thread::hardware_concurrency();
        if (hw.cpu.logical_cores == 0) hw.cpu.logical_cores = 1;
        hw.cpu.usable_cores = hw.cpu.logical_cores;
        hw.cpu.performance_cores = hw.cpu.logical_cores;
        hw.cpu.model_name = cpu_name();
        hw.cpu.frequency_hz = 0;
        hw.cpu.frequency_measured = false;
        hw.cpu.frequency_source = "not measured on desktop harness";
        hw.cpu.isa = "x86-64";
#if defined(__aarch64__) || defined(_M_ARM64)
        hw.cpu.isa = "arm64";
#endif
        hw.cpu.neon = false;
        hw.cpu.fp16_arithmetic = false;
        hw.cpu.fp16_conversion = true;
        hw.cpu.dotprod = false;

        hw.gpu.api = "none (harness)";
        hw.gpu.name = "host GPU not used by the portable build";
        hw.gpu.compute_supported = false;
        hw.gpu.notes = "TegraNova targets deko3d on Horizon; the desktop harness runs CPU backends only.";

        hw.memory = memory_info();
        hw.thermal.available = false;
        hw.thermal.note = "no thermal sensors exposed to the host harness";

        hw.storage.mount = data_dir_;
        auto sp = fs::space(data_dir_);
        hw.storage.valid = sp.valid;
        hw.storage.total_bytes = sp.total_bytes;
        hw.storage.free_bytes = sp.free_bytes;
        hw.storage.fs_type = sp.fs_type;
        hw.storage.large_file_supported = true;

        hw.display.width = 1280;
        hw.display.height = 720;
        hw.display.docked = false;
        hw.display.touch = false;
        return hw;
    }

    std::string config_dir() const override { return config_dir_; }
    std::string data_dir() const override { return data_dir_; }
    std::string temp_dir() const override { return data_dir_ + "/cache"; }
    bool should_exit() override { return exit_requested_; }
    std::string describe() const override { return "desktop-harness"; }

private:
    static std::string os_version() {
#ifdef _WIN32
        return "Windows (host harness)";
#else
        return "POSIX (host harness)";
#endif
    }

    static std::string cpu_name() {
        const char* ident = std::getenv("PROCESSOR_IDENTIFIER");
        if (ident && *ident) return ident;
        return "host CPU";
    }

    static MemoryInfo memory_info() {
        MemoryInfo m;
#ifdef _WIN32
        MEMORYSTATUSEX st{};
        st.dwLength = sizeof(st);
        if (GlobalMemoryStatusEx(&st)) {
            m.total_bytes = st.ullTotalPhys;
            m.available_bytes = st.ullAvailPhys;
            m.used_bytes = m.total_bytes - m.available_bytes;
            m.app_heap_bytes = m.available_bytes;
            m.heap_measured = true;
            m.heap_source = "GlobalMemoryStatusEx (host)";
        }
#else
        const long pages = sysconf(_SC_PHYS_PAGES);
        const long page_size = sysconf(_SC_PAGE_SIZE);
        if (pages > 0 && page_size > 0) {
            m.total_bytes = static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_size);
            m.available_bytes = m.total_bytes / 2;  // conservative; hosts are not the target
            m.used_bytes = m.total_bytes - m.available_bytes;
            m.app_heap_bytes = m.available_bytes;
            m.heap_measured = true;
            m.heap_source = "sysconf (host)";
        }
#endif
        return m;
    }

    std::string config_dir_;
    std::string data_dir_;
    bool exit_requested_ = false;
};

}  // namespace

std::unique_ptr<Platform> create_platform() { return std::make_unique<DesktopPlatform>(); }

}  // namespace tn
