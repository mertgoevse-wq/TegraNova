// Switch libnx audout WAV playback implementation.
// SPDX-License-Identifier: GPL-3.0-or-later
#include "audio_out.hpp"

#include <switch.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <malloc.h>
#include <vector>

#include "tn/fs.hpp"
#include "tn/media.hpp"

namespace tn {
namespace {

std::vector<int16_t> resample_to_48k_stereo(const WavPcm& pcm, uint32_t target_rate) {
    const uint32_t in_frames = static_cast<uint32_t>(pcm.samples.size() / std::max<uint16_t>(1, pcm.channels));
    if (in_frames == 0) return {};
    const uint32_t out_frames =
        static_cast<uint32_t>((static_cast<uint64_t>(in_frames) * target_rate) / std::max<uint32_t>(1, pcm.sample_rate));
    if (out_frames == 0) return {};

    std::vector<int16_t> out(static_cast<size_t>(out_frames) * 2u, 0);
    for (uint32_t i = 0; i < out_frames; ++i) {
        const double src_pos = (static_cast<double>(i) * pcm.sample_rate) / static_cast<double>(target_rate);
        const uint32_t i0 = std::min(in_frames - 1, static_cast<uint32_t>(src_pos));
        const uint32_t i1 = std::min(in_frames - 1, i0 + 1);
        const double frac = src_pos - static_cast<double>(i0);
        for (uint16_t ch = 0; ch < 2; ++ch) {
            const uint16_t src_ch = pcm.channels == 1 ? 0 : ch;
            const double s0 = static_cast<double>(pcm.samples[static_cast<size_t>(i0) * pcm.channels + src_ch]);
            const double s1 = static_cast<double>(pcm.samples[static_cast<size_t>(i1) * pcm.channels + src_ch]);
            const int v = static_cast<int>(s0 + (s1 - s0) * frac);
            out[static_cast<size_t>(i) * 2u + ch] = static_cast<int16_t>(std::clamp(v, -32767, 32767));
        }
    }
    return out;
}

}  // namespace

Status play_wav_on_switch(const std::string& path, const std::function<bool()>& should_cancel) {
    auto raw = fs::read_file(path);
    if (!raw.ok()) return raw.status;
    auto pcm = decode_wav_pcm16(*raw);
    if (!pcm.ok()) return pcm.status;

    ::Result rc = audoutInitialize();
    if (R_FAILED(rc)) return Status(Code::Unsupported, "audoutInitialize failed");

    struct Guard {
        bool started = false;
        ~Guard() {
            if (started) audoutStopAudioOut();
            audoutExit();
        }
    } guard;

    const u32 target_rate = audoutGetSampleRate();
    const std::vector<int16_t> stereo =
        (pcm->sample_rate == target_rate && pcm->channels == 2)
            ? pcm->samples
            : resample_to_48k_stereo(*pcm, target_rate ? target_rate : 48000u);
    if (stereo.empty()) return Status(Code::InvalidArgument, "WAV contains no audio frames.");

    const size_t data_bytes = stereo.size() * sizeof(int16_t);
    const size_t aligned_bytes = (data_bytes + 0xFFFull) & ~size_t{0xFFFull};
    void* buf_mem = memalign(0x1000, aligned_bytes);
    if (!buf_mem) return Status(Code::OutOfMemory, "Audio buffer allocation failed.");
    std::memset(buf_mem, 0, aligned_bytes);
    std::memcpy(buf_mem, stereo.data(), data_bytes);

    rc = audoutStartAudioOut();
    if (R_FAILED(rc)) {
        std::free(buf_mem);
        return Status(Code::IoError, "audoutStartAudioOut failed");
    }
    guard.started = true;

    AudioOutBuffer buf{};
    buf.next = nullptr;
    buf.buffer = buf_mem;
    buf.buffer_size = aligned_bytes;
    buf.data_size = data_bytes;
    buf.data_offset = 0;

    rc = audoutAppendAudioOutBuffer(&buf);
    if (R_FAILED(rc)) {
        std::free(buf_mem);
        return Status(Code::IoError, "audoutAppendAudioOutBuffer failed");
    }

    while (appletMainLoop()) {
        if (should_cancel && should_cancel()) break;
        AudioOutBuffer* released = nullptr;
        u32 count = 0;
        const ::Result wrc = audoutWaitPlayFinish(&released, &count, 50000000ULL);
        if (R_SUCCEEDED(wrc) && count > 0 && released != nullptr) break;
    }

    audoutStopAudioOut();
    guard.started = false;
    std::free(buf_mem);
    return Status::success();
}

}  // namespace tn
