// TegraNova M0 diagnostic NRO.
//
// Prints the measured platform report and writes diagnostics/report.json to the
// SD card. It never claims a value it did not read: each line carries its
// source (measured / documented / assumed / unavailable).
// SPDX-License-Identifier: GPL-3.0-or-later
#include <switch.h>

#include <cstdio>
#include <memory>
#include <string>

#include "tn/config.hpp"
#include "tn/diag.hpp"
#include "tn/fs.hpp"
#include "tn/log.hpp"
#include "tn/platform.hpp"
#include "tn/version.hpp"
#include "gpu_probe.hpp"

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    consoleInit(nullptr);
    padConfigureInput(1, HidNpadStyleSet_NpadStandard);
    PadState pad;
    padInitializeDefault(&pad);

    auto platform = tn::create_platform();
    const tn::HardwareProfile hw = platform->detect();
    const tn::Paths paths = tn::Paths::from_root(platform->data_dir());
    const auto directories = paths.ensure_all();
    const auto log = tn::Log::instance().set_file(tn::fs::join(paths.logs, "diag.log"), false);
    TN_INFO("diag", "Session started");
    if (!directories.ok()) TN_WARN("diag", "Data directories unavailable");
    if (!log.ok()) TN_WARN("diag", "SD session log unavailable");

    const tn::DiagReport report = tn::collect_diagnostics(hw, "devkitA64");
    const std::string out = tn::fs::join(paths.diagnostics, "report.json");
    const tn::Status st = report.write(out);
    if (st.ok()) TN_INFO("diag", "Hardware report saved");
    else TN_ERROR("diag", "Hardware report failed (%s)", tn::code_name(st.code));

    std::printf("\x1b[2J");
    std::printf("%s %s - M0 platform diagnostics\n\n", tn::kProductName, tn::kVersionString);
    std::printf("%s\n", report.to_text().c_str());
    if (st.ok()) {
        std::printf("\nJSON written to %s\n", out.c_str());
    } else {
        std::printf("\nJSON export failed: %s\n", st.message.c_str());
    }
    std::printf("\nY: run experimental GPU probe. +: exit.\n");
    consoleUpdate(nullptr);

    while (appletMainLoop()) {
        padUpdate(&pad);
        const u64 down = padGetButtonsDown(&pad);
        if (down & HidNpadButton_Plus) break;
        if (down & HidNpadButton_Y) {
            TN_INFO("diag", "Starting CPU/GPU FP32 matvec probe");
            std::printf("Running CPU/GPU FP32 matvec probe...\n");
            consoleUpdate(nullptr);
            const tn::Json probe = run_gpu_probe();
            const auto saved = probe.write_file(tn::fs::join(paths.diagnostics, "gpu-probe.json"));
            std::printf("%s\n", probe.dump(2).c_str());
            if (!saved.ok()) std::printf("GPU report export failed: %s\n", saved.message.c_str());
        }
        consoleUpdate(nullptr);
    }
    consoleExit(nullptr);
    TN_INFO("diag", "Session ended");
    tn::Log::instance().close_file();
    return 0;
}
