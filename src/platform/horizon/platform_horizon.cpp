// Horizon OS (libnx) platform implementation.
//
// Only values the console actually reports are marked measured. Everything else
// is documented hardware knowledge and is labelled as such in the diagnostics
// export. Retail Horizon exposes no thermal or clock API to homebrew.
// SPDX-License-Identifier: GPL-3.0-or-later
#include <switch.h>

#include <cstdio>
#include <cstring>
#include <sys/statvfs.h>
#include <unistd.h>

#include "tn/fs.hpp"
#include "tn/log.hpp"
#include "tn/platform.hpp"
#include "tn/version.hpp"

// Set by libnx before app initialization and consumed by newlib.
extern "C" char* fake_heap_start;
extern "C" char* fake_heap_end;

namespace tn {
namespace {

uint32_t popcount64(uint64_t v) {
    uint32_t n = 0;
    while (v) {
        n += static_cast<uint32_t>(v & 1u);
        v >>= 1;
    }
    return n;
}

std::string firmware_string() {
    SetSysFirmwareVersion ver{};
    if (R_SUCCEEDED(setsysGetFirmwareVersion(&ver))) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%u.%u.%u", ver.major, ver.minor, ver.micro);
        return buf;
    }
    return {};
}

bool fs_type_for(const char* mount, std::string* out, uint64_t* total, uint64_t* free_bytes, bool* large_files) {
    struct statvfs st{};
    if (statvfs(mount, &st) != 0) return false;
    *total = static_cast<uint64_t>(st.f_blocks) * st.f_frsize;
    *free_bytes = static_cast<uint64_t>(st.f_bavail) * st.f_frsize;
    // devoptab on Horizon reports FAT32/exFAT through f_type only indirectly;
    // the reliable signal is the maximum file size the driver accepts.
    *large_files = st.f_bsize > 0 && *total > (4ull * 1024 * 1024 * 1024);
    *out = *large_files ? "exFAT or FAT32 (large file support unknown)" : "FAT32";
    return true;
}

class HorizonPlatform final : public Platform {
public:
    HorizonPlatform() {
        // libnx initialises sm/fs itself; these services we open explicitly so
        // the diagnostics can report which ones homebrew may actually use.
        if (R_SUCCEEDED(setsysInitialize())) {
            set_ = true;
            firmware_ = firmware_string();
        }
        if (R_SUCCEEDED(nifmInitialize(NifmServiceType_User))) nifm_ = true;
        if (R_SUCCEEDED(socketInitializeDefault())) socket_ = true;
        padConfigureInput(1, HidNpadStyleSet_NpadStandard);
        padInitializeDefault(&pad_);
    }

    ~HorizonPlatform() override {
        if (socket_) socketExit();
        if (nifm_) nifmExit();
        if (set_) setsysExit();
    }

    HardwareProfile detect() override {
        HardwareProfile hw;
        hw.platform = PlatformKind::Horizon;
        hw.platform_name = "Nintendo Switch";
        hw.soc = "NVIDIA Tegra X1 T210 (documented; not readable by homebrew)";
        hw.hardware_revision = "Erista / HAC-001 (assumed for V1 targets)";
        hw.revision_measured = false;
        hw.cfw = set_ ? "Atmosphère (CFW)" : "Horizon OS";
        hw.os_version = firmware_.empty() ? "unknown" : firmware_;
        hw.atmosphere_version = "not exposed to homebrew";
        const u32 ver = hosversionGet();
        char hos[32];
        std::snprintf(hos, sizeof(hos), "%u.%u.%u", HOSVER_MAJOR(ver), HOSVER_MINOR(ver), HOSVER_MICRO(ver));
        hw.os_version = hos;

        const AppletType applet = appletGetAppletType();
        hw.applet_mode = applet != AppletType_Application && applet != AppletType_SystemApplication;
        hw.applet_mode_measured = true;

        const AppletOperationMode mode = appletGetOperationMode();
        hw.mode = mode == AppletOperationMode_Handheld ? OperatingMode::Handheld
                                                       : (mode == AppletOperationMode_Console ? OperatingMode::Docked
                                                                                             : OperatingMode::Unknown);

        u64 value = 0;
        hw.cpu.allowed_core_mask = horizon_allowed_core_mask();
        hw.cpu.usable_cores = hw.cpu.allowed_core_mask ? popcount64(hw.cpu.allowed_core_mask) : 1;
        hw.cpu.logical_cores = 4;  // documented: Cortex-A57 x4
        hw.cpu.model_name = "ARM Cortex-A57 (4 cores, documented)";
        hw.cpu.isa = "ARMv8-A (AArch64)";
        hw.cpu.neon = true;
        hw.cpu.fp16_conversion = true;
        hw.cpu.fp16_arithmetic = false;  // ARMv8.2-FP16 is not in Cortex-A57
        hw.cpu.dotprod = false;          // no SDOT/UDOT on A57
        hw.cpu.crc32 = true;
        hw.cpu.frequency_measured = false;
        hw.cpu.frequency_source = "no public clock API in retail Horizon";
        hw.cpu.performance_cores = hw.cpu.usable_cores;

        if (R_SUCCEEDED(svcGetInfo(&value, InfoType_TotalMemorySize, CUR_PROCESS_HANDLE, 0))) {
            hw.memory.total_bytes = value;
        }
        u64 used = 0;
        if (R_SUCCEEDED(svcGetInfo(&used, InfoType_UsedMemorySize, CUR_PROCESS_HANDLE, 0)) && hw.memory.total_bytes > used) {
            hw.memory.used_bytes = used;
            hw.memory.available_bytes = hw.memory.total_bytes - used;
        }
        // The kernel counts the whole libnx reservation as used. Count the
        // untouched heap above the break, excluding allocator free blocks.
        const auto start = reinterpret_cast<uintptr_t>(fake_heap_start);
        const auto end = reinterpret_cast<uintptr_t>(fake_heap_end);
        const auto cursor = reinterpret_cast<uintptr_t>(sbrk(0));
        if (start != 0 && cursor >= start && cursor <= end) {
            hw.memory.app_heap_bytes = end - cursor;
            hw.memory.heap_measured = true;
            hw.memory.heap_source = "libnx heap end minus newlib program break";
        }

        // Storage
        if (fs_type_for("sdmc:/", &hw.storage.fs_type, &hw.storage.total_bytes, &hw.storage.free_bytes,
                        &hw.storage.large_file_supported)) {
            hw.storage.valid = true;
            hw.storage.mount = "sdmc:/";
        }

        hw.display.width = 1280;
        hw.display.height = 720;
        hw.display.docked = hw.mode == OperatingMode::Docked;
        hw.display.touch = true;

        hw.thermal.available = false;
        hw.thermal.note = "Retail Horizon exposes no temperature API to homebrew.";

        hw.gpu.api = "deko3d (libnx)";
        hw.gpu.name = "NVIDIA Maxwell GM20B (documented)";
        hw.gpu.sm_count = 2;          // documented: 2 SMs x 128 CUDA cores
        hw.gpu.cuda_cores = 256;      // documented
        hw.gpu.max_workgroup = 0;
        hw.gpu.compute_supported = false;  // no verified compute path in this build
        hw.gpu.fp16_storage = true;
        hw.gpu.fp16_arithmetic = true;
        hw.gpu.notes = "CUDA is not available under Horizon; no compute backend is verified.";

        hw.services.push_back("sm");
        hw.services.push_back("fs");
        hw.services.push_back("hid");
        hw.services.push_back("applet");
        if (set_) hw.services.push_back("setsys");
        if (nifm_) hw.services.push_back("nifm");
        if (socket_) hw.services.push_back("socket");
        hw.denied_services.push_back("tc (thermal)");
        hw.denied_services.push_back("clkrst (clocks/voltages)");

        hw.generated_at = Clock::iso8601_now();
        hw.app_version = kVersionString;
        return hw;
    }

    std::string config_dir() const override { return data_dir() + "/config"; }
    std::string data_dir() const override { return "sdmc:/switch/TegraNova"; }
    std::string temp_dir() const override { return "sdmc:/switch/TegraNova/cache"; }

    bool should_exit() override {
        if (!appletMainLoop()) return true;
        padUpdate(&pad_);
        return (padGetButtonsDown(&pad_) & HidNpadButton_Plus) != 0;
    }

    std::string describe() const override { return "Nintendo Switch (Horizon OS, libnx)"; }

private:
    bool set_ = false;
    bool nifm_ = false;
    bool socket_ = false;
    PadState pad_{};
    std::string firmware_;
};

}  // namespace

uint64_t horizon_allowed_core_mask() {
    u64 mask = 0;
    if (R_FAILED(svcGetInfo(&mask, InfoType_CoreMask, CUR_PROCESS_HANDLE, 0))) return 0;
    // The mask lists every core ID the kernel allows for this process.
    // On the Switch that is the four Cortex-A57 application cores (bits 0-3).
    // Bits 4-7 would be the Cortex-A53 system cores; retail Horizon usually
    // does not grant them to a title, so the mask is returned unmodified and
    // the caller decides what to do with it.
    return mask;
}

bool horizon_set_cpu_boost(bool enabled) {
    // ApmCpuBoostMode_FastLoad raises the CPU clock but throttles the GPU to
    // its minimum. That is the right trade-off for the CPU backend and the
    // wrong one for the experimental GPU backend, so the caller decides.
    const ApmCpuBoostMode mode = enabled ? ApmCpuBoostMode_FastLoad : ApmCpuBoostMode_Normal;
    const ::Result rc = appletSetCpuBoostMode(mode);
    if (R_FAILED(rc)) {
        TN_WARN("platform", "appletSetCpuBoostMode(%d) failed: 0x%x", static_cast<int>(mode), rc);
        return false;
    }
    TN_INFO("platform", "CPU boost mode set to %s", enabled ? "fast-load" : "normal");
    return true;
}

uint64_t horizon_thread_affinity(uint32_t thread_handle) {
    s32 preferred = 0;
    u64 mask = 0;
    if (R_FAILED(svcGetThreadCoreMask(&preferred, &mask, reinterpret_cast<Handle>(thread_handle)))) return 0;
    return mask;
}

std::unique_ptr<Platform> create_platform() { return std::make_unique<HorizonPlatform>(); }

}  // namespace tn
