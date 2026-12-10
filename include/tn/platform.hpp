// Platform abstraction layer. Two implementations exist:
//   platform/horizon  - libnx / Horizon OS (the real target)
//   platform/desktop  - Windows/Linux/macOS host harness (development + CI)
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "tn/status.hpp"

namespace tn {

enum class PlatformKind { Horizon, Desktop, Unknown };
enum class OperatingMode { Handheld, Docked, Unknown };

struct CpuInfo {
    uint32_t logical_cores = 0;
    uint64_t allowed_core_mask = 0;  // zero when the platform did not report a mask
    uint32_t usable_cores = 0;  // cores homebrew may actually schedule on
    uint32_t performance_cores = 0;
    std::string model_name;
    uint64_t frequency_hz = 0;
    bool frequency_measured = false;
    std::string frequency_source;  // e.g. "svcGetInfo/InfoType_CoreMask" or "estimate"
    bool neon = false;
    bool fp16_arithmetic = false;  // ARMv8.2-FP16 (Cortex-A57: no)
    bool fp16_conversion = true;
    bool dotprod = false;  // ARMv8.2 dot product (Cortex-A57: no)
    bool crc32 = true;
    std::string isa;
};

struct GpuInfo {
    std::string api;  // "deko3d", "opengl", "none"
    std::string name;
    uint32_t sm_count = 0;
    uint32_t cuda_cores = 0;
    uint64_t vram_bytes = 0;  // shared with system DRAM on Tegra X1
    uint32_t max_workgroup = 0;
    uint32_t max_storage_buffer = 0;
    bool compute_supported = false;
    bool fp16_storage = false;
    bool fp16_arithmetic = false;
    bool int8_dot = false;
    bool timestamp_queries = false;
    std::string notes;
};

struct MemoryInfo {
    uint64_t total_bytes = 0;
    uint64_t used_bytes = 0;
    uint64_t available_bytes = 0;
    uint64_t app_heap_bytes = 0;  // heap libnx/Atmosphère actually granted
    bool heap_measured = false;
    std::string heap_source;
};

struct ThermalInfo {
    bool available = false;  // retail Horizon: no public temperature API
    float cpu_c = 0.0f;
    float gpu_c = 0.0f;
    std::string note;
};

struct StorageInfo {
    std::string mount = "sdmc:/";
    std::string fs_type = "unknown";  // FAT32 / exFAT per devoptab
    uint64_t total_bytes = 0;
    uint64_t free_bytes = 0;
    bool valid = false;
    bool large_file_supported = false;  // >4 GiB single file
};

struct DisplayInfo {
    uint32_t width = 1280;
    uint32_t height = 720;
    float dpi_scale = 1.0f;
    bool docked = false;
    bool touch = false;
};

struct HardwareProfile {
    PlatformKind platform = PlatformKind::Unknown;
    std::string platform_name;
    std::string soc;
    std::string hardware_revision;  // "Erista (HAC-001)", "Mariko", ...
    bool revision_measured = false;
    std::string cfw;
    std::string os_version;
    std::string atmosphere_version;
    OperatingMode mode = OperatingMode::Unknown;
    bool applet_mode = true;  // applet vs. application (memory differs hugely)
    bool applet_mode_measured = false;
    CpuInfo cpu;
    GpuInfo gpu;
    MemoryInfo memory;
    ThermalInfo thermal;
    StorageInfo storage;
    DisplayInfo display;
    std::vector<std::string> services;  // horizon services we could open
    std::vector<std::string> denied_services;
    std::string generated_at;
    std::string app_version;
};

struct Clock {
    static uint64_t monotonic_ns();
    static double monotonic_s();
    static std::string iso8601_now();
    static void sleep_ms(uint32_t ms);
};

class Platform {
public:
    virtual ~Platform() = default;
    virtual HardwareProfile detect() = 0;
    virtual std::string config_dir() const = 0;   // writable settings directory
    virtual std::string data_dir() const = 0;     // models/loras/outputs root
    virtual std::string temp_dir() const = 0;
    virtual bool should_exit() = 0;               // + / home button handling
    virtual std::string describe() const = 0;
};

std::unique_ptr<Platform> create_platform();
#ifdef __SWITCH__
uint64_t horizon_allowed_core_mask();
// Asks Horizon for the boost clock (ApmCpuBoostMode_FastLoad). Returns false
// when the applet service refuses the request.
bool horizon_set_cpu_boost(bool enabled);
// Reads back the affinity mask the kernel granted to a thread.
uint64_t horizon_thread_affinity(uint32_t thread_handle);
#endif

// Estimates usable model memory: heap granted minus runtime reserve.
uint64_t usable_model_memory(const HardwareProfile& hw);

}  // namespace tn
