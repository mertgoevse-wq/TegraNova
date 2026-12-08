// Offline WAV PCM16 codec and procedural audio / SFX / ambient / formant speech synthesizer.
// Pure C++17, zero external codecs, exception-free.
// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/media.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "tn/fs.hpp"
#include "tn/platform.hpp"

namespace tn {
namespace {

constexpr float kTwoPi = 6.28318530717958647692f;

std::string to_lower(std::string s) {
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s;
}

uint64_t fnv1a_64(const std::string& s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

float rand_bipolar(uint64_t& state) {
    return (static_cast<float>((splitmix64(state) >> 40) & 0xFFFFFFu) / 8388608.0f) - 1.0f;
}

void write_u32_le(std::string& dst, uint32_t v) {
    dst.push_back(static_cast<char>(v & 0xFFu));
    dst.push_back(static_cast<char>((v >> 8) & 0xFFu));
    dst.push_back(static_cast<char>((v >> 16) & 0xFFu));
    dst.push_back(static_cast<char>((v >> 24) & 0xFFu));
}

void write_u16_le(std::string& dst, uint16_t v) {
    dst.push_back(static_cast<char>(v & 0xFFu));
    dst.push_back(static_cast<char>((v >> 8) & 0xFFu));
}

uint32_t read_u32_le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

uint16_t read_u16_le(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

float osc_sample(float phase, const std::string& waveform) {
    const float p = phase - std::floor(phase);
    if (waveform == "square") return p < 0.5f ? 0.7f : -0.7f;
    if (waveform == "chiptune") return p < 0.25f ? 0.75f : -0.75f;  // 25% pulse duty
    if (waveform == "saw") return 2.0f * p - 1.0f;
    if (waveform == "triangle") return 1.0f - 4.0f * std::fabs(p - 0.5f);
    if (waveform == "lofi_pad") {
        return 0.65f * std::sin(kTwoPi * p) + 0.25f * std::sin(kTwoPi * p * 2.0f) +
               0.10f * std::sin(kTwoPi * p * 3.0f);
    }
    return std::sin(kTwoPi * p);
}

struct NoteEvent {
    float freq_hz = 0.0f;
    float beats = 1.0f;
};

bool parse_note_token(const std::string& tok, NoteEvent* out) {
    if (tok.empty()) return false;
    std::string main = tok;
    float beats = 1.0f;
    const auto colon = tok.find(':');
    if (colon != std::string::npos) {
        main = tok.substr(0, colon);
        const int denom = std::atoi(tok.substr(colon + 1).c_str());
        if (denom > 0 && denom <= 32) beats = 4.0f / static_cast<float>(denom);
    }
    if (main.empty()) return false;
    const char letter = static_cast<char>(std::toupper(static_cast<unsigned char>(main[0])));
    if (letter == 'R') {
        out->freq_hz = 0.0f;
        out->beats = beats;
        return true;
    }
    int semitone = -99;
    switch (letter) {
        case 'C': semitone = 0; break;
        case 'D': semitone = 2; break;
        case 'E': semitone = 4; break;
        case 'F': semitone = 5; break;
        case 'G': semitone = 7; break;
        case 'A': semitone = 9; break;
        case 'B': semitone = 11; break;
        case 'H': semitone = 11; break;
        default: return false;
    }
    size_t idx = 1;
    if (idx < main.size() && (main[idx] == '#' || main[idx] == 'b' || main[idx] == 'B')) {
        semitone += (main[idx] == '#') ? 1 : -1;
        ++idx;
    }
    int octave = 4;
    if (idx < main.size() && std::isdigit(static_cast<unsigned char>(main[idx]))) {
        octave = std::clamp(main[idx] - '0', 1, 7);
        ++idx;
    }
    if (idx != main.size()) return false;
    const int midi = (octave + 1) * 12 + semitone;
    out->freq_hz = 440.0f * std::pow(2.0f, static_cast<float>(midi - 69) / 12.0f);
    out->beats = beats;
    return true;
}

std::vector<NoteEvent> build_melody_events(const std::string& content, uint64_t seed) {
    std::vector<NoteEvent> events;
    size_t i = 0;
    while (i < content.size()) {
        while (i < content.size() && std::isspace(static_cast<unsigned char>(content[i]))) ++i;
        if (i >= content.size()) break;
        const size_t start = i;
        while (i < content.size() && !std::isspace(static_cast<unsigned char>(content[i]))) ++i;
        NoteEvent ev;
        if (parse_note_token(content.substr(start, i - start), &ev)) events.push_back(ev);
    }
    if (!events.empty()) return events;

    // Fallback: deterministic C-major / A-minor pentatonic melody derived from prompt hash.
    static constexpr float kPentatonic[] = {261.63f, 293.66f, 329.63f, 392.00f, 440.00f,
                                            523.25f, 587.33f, 659.25f, 783.99f};
    uint64_t rng = seed ^ fnv1a_64(content);
    for (int k = 0; k < 12; ++k) {
        const size_t pick = static_cast<size_t>(splitmix64(rng) % (sizeof(kPentatonic) / sizeof(kPentatonic[0])));
        events.push_back(NoteEvent{kPentatonic[pick], (k % 4 == 3) ? 1.0f : 0.5f});
    }
    return events;
}

void mix_stereo_delay(std::vector<float>& left, std::vector<float>& right, uint32_t sample_rate, float feedback,
                      float mix) {
    const size_t delay_l = static_cast<size_t>(sample_rate * 18 / 100);
    const size_t delay_r = static_cast<size_t>(sample_rate * 26 / 100);
    for (size_t i = 0; i < left.size(); ++i) {
        if (i >= delay_l) left[i] += right[i - delay_l] * feedback * mix;
        if (i >= delay_r) right[i] += left[i - delay_r] * feedback * mix;
    }
}

void finalize_stereo(const std::vector<float>& left, const std::vector<float>& right, std::vector<int16_t>& out) {
    out.resize(left.size() * 2);
    for (size_t i = 0; i < left.size(); ++i) {
        const float l = std::tanh(left[i]);
        const float r = std::tanh(right[i]);
        out[i * 2 + 0] = static_cast<int16_t>(std::clamp(static_cast<int>(l * 29000.0f), -32767, 32767));
        out[i * 2 + 1] = static_cast<int16_t>(std::clamp(static_cast<int>(r * 29000.0f), -32767, 32767));
    }
}

void synth_melody(const AudioGenRequest& req, uint32_t sr, uint64_t seed, std::vector<int16_t>& out) {
    const auto events = build_melody_events(req.content, seed);
    const double sec_per_beat = 60.0 / static_cast<double>(std::clamp(req.bpm, 40, 240));
    const std::string wave = to_lower(req.waveform);

    double total_sec = 0.0;
    for (const auto& ev : events) total_sec += static_cast<double>(ev.beats) * sec_per_beat;
    total_sec = std::clamp(total_sec + 0.35, 0.3, 30.0);
    const size_t n_frames = static_cast<size_t>(total_sec * static_cast<double>(sr));
    std::vector<float> left(n_frames, 0.0f);
    std::vector<float> right(n_frames, 0.0f);

    size_t cursor = 0;
    float phase = 0.0f;
    for (const auto& ev : events) {
        const size_t dur = static_cast<size_t>(static_cast<double>(ev.beats) * sec_per_beat * sr);
        if (cursor >= n_frames) break;
        const size_t end = std::min(n_frames, cursor + dur);
        const size_t actual = end - cursor;
        if (ev.freq_hz > 0.0f && actual > 0) {
            const float step = ev.freq_hz / static_cast<float>(sr);
            const size_t attack = std::max<size_t>(1, std::min<size_t>(actual / 6, sr / 40));
            const size_t release = std::max<size_t>(1, std::min<size_t>(actual / 3, sr / 15));
            for (size_t k = 0; k < actual; ++k) {
                float env = 1.0f;
                if (k < attack) env = static_cast<float>(k) / static_cast<float>(attack);
                else if (k > actual - release)
                    env = static_cast<float>(actual - k) / static_cast<float>(release);
                const float s = osc_sample(phase, wave) * env * 0.45f;
                const float sub = std::sin(kTwoPi * (phase * 0.5f)) * env * 0.14f;
                left[cursor + k] += s + sub;
                right[cursor + k] += s * 0.92f + sub;
                phase += step;
            }
        }
        cursor = end;
    }
    mix_stereo_delay(left, right, sr, 0.42f, 0.55f);
    finalize_stereo(left, right, out);
}

void synth_sfx(const AudioGenRequest& req, uint32_t sr, uint64_t seed, std::vector<int16_t>& out) {
    const std::string kind = to_lower(req.content);
    const double dur = std::clamp(req.duration_s, 0.25, 3.0);
    const size_t n = static_cast<size_t>(dur * static_cast<double>(sr));
    std::vector<float> left(n, 0.0f), right(n, 0.0f);
    uint64_t rng = seed ^ fnv1a_64(kind);

    float phase = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(sr);
        const float u = static_cast<float>(i) / static_cast<float>(std::max<size_t>(1, n));
        float sample = 0.0f;
        if (kind.find("coin") != std::string::npos) {
            const float f = (t < 0.08f) ? 987.77f : 1318.51f;
            const float env = std::exp(-t * 6.5f);
            phase += f / static_cast<float>(sr);
            sample = osc_sample(phase, "chiptune") * env * 0.65f;
        } else if (kind.find("laser") != std::string::npos) {
            const float f = 1400.0f * std::exp(-t * 5.0f) + 120.0f;
            phase += f / static_cast<float>(sr);
            sample = osc_sample(phase, "saw") * (1.0f - u) * 0.65f;
        } else if (kind.find("jump") != std::string::npos) {
            const float f = 220.0f + 560.0f * std::pow(u, 0.7f);
            phase += f / static_cast<float>(sr);
            sample = osc_sample(phase, "square") * (1.0f - u * 0.85f) * 0.60f;
        } else if (kind.find("chime") != std::string::npos) {
            const float env = std::exp(-t * 3.5f);
            sample = (0.4f * std::sin(kTwoPi * 523.25f * t) + 0.35f * std::sin(kTwoPi * 659.25f * t) +
                      0.25f * std::sin(kTwoPi * 783.99f * t)) *
                     env;
        } else {
            const float f0 = 300.0f + static_cast<float>(seed % 400u);
            const float f = f0 * (1.0f - 0.5f * u) + 30.0f * rand_bipolar(rng) * (1.0f - u);
            phase += std::max(40.0f, f) / static_cast<float>(sr);
            sample = std::sin(kTwoPi * phase) * (1.0f - u) * 0.65f;
        }
        left[i] = sample;
        right[i] = sample;
    }
    finalize_stereo(left, right, out);
}

void synth_ambient(const AudioGenRequest& req, uint32_t sr, uint64_t seed, std::vector<int16_t>& out) {
    const std::string kind = to_lower(req.content);
    const double dur = std::clamp(req.duration_s, 0.4, 20.0);
    const size_t n = static_cast<size_t>(dur * static_cast<double>(sr));
    std::vector<float> left(n, 0.0f), right(n, 0.0f);
    uint64_t rng_l = seed ^ 0x1111ULL;
    uint64_t rng_r = seed ^ 0x2222ULL;
    float lp_l = 0.0f, lp_r = 0.0f;

    const bool rain = kind.find("rain") != std::string::npos || kind.find("ocean") != std::string::npos;
    for (size_t i = 0; i < n; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(sr);
        const float fade = std::min(1.0f, std::min(t / 0.12f, static_cast<float>(dur - t) / 0.15f));
        if (rain) {
            const float swell = 0.55f + 0.45f * std::sin(kTwoPi * 0.25f * t);
            const float nl = rand_bipolar(rng_l);
            const float nr = rand_bipolar(rng_r);
            lp_l = lp_l * 0.88f + nl * 0.12f;
            lp_r = lp_r * 0.88f + nr * 0.12f;
            left[i] = (lp_l * 1.4f + nl * 0.08f) * swell * fade;
            right[i] = (lp_r * 1.4f + nr * 0.08f) * swell * fade;
        } else {
            const float lfo = 0.5f + 0.5f * std::sin(kTwoPi * 0.4f * t);
            const float base = 110.0f + static_cast<float>(seed % 3u) * 22.0f;
            const float pad_l = 0.35f * std::sin(kTwoPi * base * t) +
                                0.25f * std::sin(kTwoPi * (base * 1.5f) * t) +
                                0.20f * std::sin(kTwoPi * (base * 2.0f + 0.6f) * t) * lfo;
            const float pad_r = 0.35f * std::sin(kTwoPi * (base + 0.4f) * t) +
                                0.25f * std::sin(kTwoPi * (base * 1.5f - 0.3f) * t) +
                                0.20f * std::sin(kTwoPi * (base * 2.0f) * t) * lfo;
            left[i] = pad_l * fade;
            right[i] = pad_r * fade;
        }
    }
    finalize_stereo(left, right, out);
}

struct FormantTarget {
    float f1, f2, f3;
    float voiced;
    float noise;
    float dur_s;
};

FormantTarget phoneme_for_char(char ch) {
    const char c = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    switch (c) {
        case 'a': return {730.0f, 1090.0f, 2440.0f, 1.0f, 0.02f, 0.09f};
        case 'e': return {530.0f, 1840.0f, 2480.0f, 1.0f, 0.02f, 0.08f};
        case 'i': case 'y': return {270.0f, 2290.0f, 3010.0f, 1.0f, 0.02f, 0.08f};
        case 'o': return {570.0f, 840.0f, 2410.0f, 1.0f, 0.02f, 0.09f};
        case 'u': return {300.0f, 870.0f, 2240.0f, 1.0f, 0.02f, 0.09f};
        case 'm': case 'n': return {280.0f, 1100.0f, 2200.0f, 0.65f, 0.03f, 0.06f};
        case 'l': case 'r': case 'w': return {380.0f, 1250.0f, 2100.0f, 0.85f, 0.03f, 0.06f};
        case 's': case 'z': case 'c': return {500.0f, 1600.0f, 2800.0f, 0.15f, 0.45f, 0.06f};
        case 'f': case 'v': case 'h': return {450.0f, 1350.0f, 2500.0f, 0.25f, 0.32f, 0.05f};
        case ' ': case ',': case '.': return {400.0f, 1200.0f, 2400.0f, 0.0f, 0.0f, 0.08f};
        default: return {420.0f, 1500.0f, 2500.0f, 0.55f, 0.18f, 0.055f};
    }
}

void synth_speech(const AudioGenRequest& req, uint32_t sr, uint64_t seed, std::vector<int16_t>& out) {
    const std::string text = req.content.empty() ? std::string("tegranova ready") : req.content;
    std::vector<FormantTarget> seq;
    seq.reserve(text.size());
    for (char ch : text) seq.push_back(phoneme_for_char(ch));

    double total_s = 0.15;
    for (const auto& p : seq) total_s += p.dur_s;
    total_s = std::clamp(total_s, 0.3, 18.0);
    const size_t n = static_cast<size_t>(total_s * static_cast<double>(sr));
    std::vector<float> left(n, 0.0f), right(n, 0.0f);

    uint64_t rng = seed ^ 0x59EEC4ULL;
    float glottal_phase = 0.0f;
    float p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
    size_t cursor = 0;

    for (size_t idx = 0; idx < seq.size() && cursor < n; ++idx) {
        const auto& cur = seq[idx];
        const auto& nxt = (idx + 1 < seq.size()) ? seq[idx + 1] : cur;
        const size_t seg = std::min(n - cursor, static_cast<size_t>(cur.dur_s * static_cast<float>(sr)));
        for (size_t k = 0; k < seg; ++k) {
            const float alpha = static_cast<float>(k) / static_cast<float>(std::max<size_t>(1, seg));
            const float f1 = cur.f1 + (nxt.f1 - cur.f1) * alpha * 0.35f;
            const float f2 = cur.f2 + (nxt.f2 - cur.f2) * alpha * 0.35f;
            const float f3 = cur.f3 + (nxt.f3 - cur.f3) * alpha * 0.35f;
            const float f0 = 132.0f - 18.0f * (static_cast<float>(cursor + k) / static_cast<float>(std::max<size_t>(1, n)));
            glottal_phase += f0 / static_cast<float>(sr);
            if (glottal_phase >= 1.0f) glottal_phase -= 1.0f;
            // Rich pulse train + formant resonance synthesis
            const float glottal = (2.0f * glottal_phase - 1.0f) * cur.voiced;
            p1 += f1 / static_cast<float>(sr);
            p2 += f2 / static_cast<float>(sr);
            p3 += f3 / static_cast<float>(sr);
            const float formants =
                0.55f * std::sin(kTwoPi * p1) * (0.5f + 0.5f * glottal) +
                0.30f * std::sin(kTwoPi * p2) * (0.5f + 0.5f * glottal) +
                0.15f * std::sin(kTwoPi * p3) * (0.5f + 0.5f * glottal);
            const float env = std::sin(3.14159265f * alpha);
            const float s = (formants * cur.voiced * 0.72f + rand_bipolar(rng) * cur.noise * 0.35f) * env;
            left[cursor + k] = s;
            right[cursor + k] = s;
        }
        cursor += seg;
    }
    finalize_stereo(left, right, out);
}

}  // namespace

Result<std::string> encode_wav_pcm16(const WavPcm& pcm) {
    using Out = Result<std::string>;
    if (pcm.sample_rate < 8000 || pcm.sample_rate > 96000)
        return Out::failure(Code::InvalidArgument, "WAV sample rate must be between 8000 and 96000 Hz.");
    if (pcm.channels != 1 && pcm.channels != 2)
        return Out::failure(Code::InvalidArgument, "WAV supports 1 or 2 channels.");
    if (pcm.samples.size() > 30u * 96000u * 2u)
        return Out::failure(Code::Exhausted, "WAV buffer exceeds 30s limit.");

    const uint32_t data_bytes = static_cast<uint32_t>(pcm.samples.size() * sizeof(int16_t));
    const uint32_t byte_rate = pcm.sample_rate * pcm.channels * 2u;
    const uint16_t block_align = static_cast<uint16_t>(pcm.channels * 2u);

    std::string out;
    out.reserve(44 + data_bytes);
    out += "RIFF";
    write_u32_le(out, 36u + data_bytes);
    out += "WAVE";
    out += "fmt ";
    write_u32_le(out, 16u);
    write_u16_le(out, 1u);  // PCM
    write_u16_le(out, pcm.channels);
    write_u32_le(out, pcm.sample_rate);
    write_u32_le(out, byte_rate);
    write_u16_le(out, block_align);
    write_u16_le(out, 16u);
    out += "data";
    write_u32_le(out, data_bytes);

    for (int16_t s : pcm.samples) {
        const uint16_t u = static_cast<uint16_t>(s);
        out.push_back(static_cast<char>(u & 0xFFu));
        out.push_back(static_cast<char>((u >> 8) & 0xFFu));
    }
    return Out::success(std::move(out));
}

Result<WavPcm> decode_wav_pcm16(const std::string& bytes) {
    using Out = Result<WavPcm>;
    if (bytes.size() < 44) return Out::failure(Code::ParseError, "WAV header too short.");
    if (bytes.compare(0, 4, "RIFF") != 0 || bytes.compare(8, 4, "WAVE") != 0)
        return Out::failure(Code::ParseError, "Not a RIFF/WAVE file.");

    const auto* raw = reinterpret_cast<const uint8_t*>(bytes.data());
    size_t pos = 12;
    bool have_fmt = false;
    bool have_data = false;
    WavPcm pcm;
    uint16_t bits_per_sample = 0;
    uint16_t audio_fmt = 0;

    while (pos + 8 <= bytes.size()) {
        const uint32_t chunk_size = read_u32_le(raw + pos + 4);
        const size_t body_pos = pos + 8;
        if (body_pos + chunk_size > bytes.size()) break;
        if (bytes.compare(pos, 4, "fmt ") == 0 && chunk_size >= 16) {
            audio_fmt = read_u16_le(raw + body_pos);
            pcm.channels = read_u16_le(raw + body_pos + 2);
            pcm.sample_rate = read_u32_le(raw + body_pos + 4);
            bits_per_sample = read_u16_le(raw + body_pos + 14);
            have_fmt = true;
        } else if (bytes.compare(pos, 4, "data") == 0) {
            const size_t count = chunk_size / 2;
            pcm.samples.resize(count);
            for (size_t i = 0; i < count; ++i) {
                pcm.samples[i] = static_cast<int16_t>(read_u16_le(raw + body_pos + i * 2));
            }
            have_data = true;
            break;
        }
        pos = body_pos + chunk_size + (chunk_size & 1u);
    }

    if (!have_fmt || !have_data) return Out::failure(Code::ParseError, "Missing fmt or data chunk in WAV.");
    if (audio_fmt != 1 || bits_per_sample != 16 || (pcm.channels != 1 && pcm.channels != 2))
        return Out::failure(Code::Unsupported, "Only 16-bit mono/stereo PCM WAV is supported.");
    return Out::success(std::move(pcm));
}

Result<GeneratedAudioResult> generate_local_audio(const Paths& paths, const AudioGenRequest& req) {
    using Out = Result<GeneratedAudioResult>;
    const std::string mode = to_lower(req.mode.empty() ? std::string("melody") : req.mode);
    const uint32_t sr = std::clamp<uint32_t>(req.sample_rate == 0 ? 44100u : req.sample_rate, 16000u, 48000u);
    const uint64_t seed =
        req.seed != 0 ? req.seed : (static_cast<uint64_t>(Clock::monotonic_ns()) ^ fnv1a_64(req.content + mode));

    WavPcm pcm;
    pcm.sample_rate = sr;
    pcm.channels = 2;

    if (mode == "sfx") synth_sfx(req, sr, seed, pcm.samples);
    else if (mode == "ambient") synth_ambient(req, sr, seed, pcm.samples);
    else if (mode == "speech" || mode == "tts") synth_speech(req, sr, seed, pcm.samples);
    else synth_melody(req, sr, seed, pcm.samples);

    auto encoded = encode_wav_pcm16(pcm);
    if (!encoded.ok()) return Out::failure(encoded.status);

    const std::string dir = fs::join(paths.outputs, "audio");
    const Status mk = fs::ensure_dirs(dir);
    if (!mk.ok()) return Out::failure(mk);

    unsigned suffix = 0;
    std::string wav_path;
    std::string meta_path;
    do {
        const std::string stem = "audio-" + mode + "-" + std::to_string(seed % 1000000ULL) + "-" + std::to_string(suffix++);
        wav_path = fs::join(dir, stem + ".wav");
        meta_path = fs::join(dir, stem + ".json");
    } while (fs::exists(wav_path));

    const Status wr = fs::write_file_atomic(wav_path, *encoded);
    if (!wr.ok()) return Out::failure(wr);

    const double duration = static_cast<double>(pcm.samples.size() / 2) / static_cast<double>(sr);
    Json meta = Json::object();
    meta["schema"] = "tegranova.audio/1";
    meta["engine"] = (mode == "speech" || mode == "tts") ? "formant_synth_offline" : "procedural_dsp_offline";
    meta["mode"] = mode;
    meta["content"] = req.content;
    meta["waveform"] = req.waveform;
    meta["sample_rate"] = sr;
    meta["channels"] = 2;
    meta["duration_s"] = duration;
    meta["seed"] = seed;
    meta["created_at"] = Clock::iso8601_now();
    const Status mw = meta.write_file(meta_path, 2);
    if (!mw.ok()) return Out::failure(mw);

    GeneratedAudioResult res;
    res.path = wav_path;
    res.metadata_path = meta_path;
    res.sample_rate = sr;
    res.channels = 2;
    res.duration_s = duration;
    res.bytes = static_cast<uint64_t>(encoded->size());
    res.mode = mode;
    return Out::success(std::move(res));
}

}  // namespace tn
