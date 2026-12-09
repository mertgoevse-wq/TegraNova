// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/compat.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>

#include "tn/engine.hpp"
#include "tn/fs.hpp"
#include "tn/gguf.hpp"
#include "tn/log.hpp"

namespace tn {
namespace {

constexpr uint64_t kMiB = 1024ull * 1024ull;

std::string quant_of(const gguf::File& f) {
    std::map<std::string, int> counts;
    for (const auto& t : f.tensors()) counts[gguf::tensor_type_name(t.type)]++;
    std::string out;
    bool first = true;
    for (const auto& kv : counts) {
        if (!first) out += "/";
        out += kv.first;
        first = false;
    }
    return out;
}

bool arch_supported(const std::string& arch) { return is_supported_llm_arch(arch); }

bool arch_diffusion(const std::string& arch) {
    return arch == "sd1" || arch == "sdxl" || arch == "flux" || arch == "sd3" || arch == "vae" ||
           arch == "taesd" || arch == "stable-diffusion";
}

}  // namespace

const char* compat_state_name(CompatibilityState s) {
    switch (s) {
        case CompatibilityState::VerifiedOnSwitch: return "verified_on_switch";
        case CompatibilityState::ExpectedUntested: return "expected_untested";
        case CompatibilityState::RequiresConversion: return "requires_conversion";
        case CompatibilityState::Experimental: return "experimental";
        case CompatibilityState::InsufficientMemory: return "insufficient_memory";
        case CompatibilityState::UnsupportedArchitecture: return "unsupported_architecture";
        case CompatibilityState::UnsupportedOperator: return "unsupported_operator";
        case CompatibilityState::MissingDependency: return "missing_dependency";
        case CompatibilityState::RemoteOnly: return "remote_only";
        case CompatibilityState::Unknown: return "unknown";
    }
    return "unknown";
}

const char* compat_state_label_en(CompatibilityState s) {
    switch (s) {
        case CompatibilityState::VerifiedOnSwitch: return "Verified on Switch V1";
        case CompatibilityState::ExpectedUntested: return "Expected compatible (not yet tested)";
        case CompatibilityState::RequiresConversion: return "Requires conversion";
        case CompatibilityState::Experimental: return "Experimental";
        case CompatibilityState::InsufficientMemory: return "Insufficient memory";
        case CompatibilityState::UnsupportedArchitecture: return "Unsupported architecture";
        case CompatibilityState::UnsupportedOperator: return "Unsupported operator";
        case CompatibilityState::MissingDependency: return "Missing dependency";
        case CompatibilityState::RemoteOnly: return "Remote execution only";
        case CompatibilityState::Unknown: return "Unknown";
    }
    return "Unknown";
}

const char* compat_state_label_de(CompatibilityState s) {
    switch (s) {
        case CompatibilityState::VerifiedOnSwitch: return "Auf Switch V1 verifiziert";
        case CompatibilityState::ExpectedUntested: return "Erwartet kompatibel (noch nicht getestet)";
        case CompatibilityState::RequiresConversion: return "Konvertierung noetig";
        case CompatibilityState::Experimental: return "Experimentell";
        case CompatibilityState::InsufficientMemory: return "Zu wenig Arbeitsspeicher";
        case CompatibilityState::UnsupportedArchitecture: return "Architektur nicht unterstuetzt";
        case CompatibilityState::UnsupportedOperator: return "Operator nicht unterstuetzt";
        case CompatibilityState::MissingDependency: return "Abhaengigkeit fehlt";
        case CompatibilityState::RemoteOnly: return "Nur remote";
        case CompatibilityState::Unknown: return "Unbekannt";
    }
    return "Unbekannt";
}

Result<ModelFacts> ModelFacts::inspect(const std::string& path) {
    ModelFacts f;
    f.path = path;
    f.name = fs::stem(path);
    f.license = "unknown";
    f.file_bytes = fs::file_size(path);
    const std::string ext = fs::extension(path);
    f.format = ext == "gguf" ? "gguf" : (ext == "safetensors" ? "safetensors" : "unknown");
    if (f.file_bytes == 0) {
        return Result<ModelFacts>::failure(Code::NotFound, "model file not found or empty: " + path);
    }
    if (f.format != "gguf") {
        if (f.format == "safetensors") {
            f.notes.push_back("safetensors is a safe container but no LLM loader is implemented for it yet");
            return Result<ModelFacts>::success(std::move(f));
        }
        f.notes.push_back("unrecognised container; only GGUF and safetensors are inspected");
        return Result<ModelFacts>::success(std::move(f));
    }
    auto file = gguf::File::open(path);
    if (!file.ok()) {
        f.inspect_error = file.status.message;
        return Result<ModelFacts>::failure(file.status);
    }
    file->get_string("general.architecture", f.arch);
    file->get_string("general.name", f.name);
    file->get_string("general.license", f.license);
    uint64_t u = 0;
    if (file->get_uint(f.arch + ".block_count", u)) f.n_layer = static_cast<uint32_t>(u);
    if (file->get_uint(f.arch + ".embedding_length", u)) f.n_embd = static_cast<uint32_t>(u);
    if (file->get_uint(f.arch + ".attention.head_count", u)) f.n_head = static_cast<uint32_t>(u);
    if (file->get_uint(f.arch + ".attention.head_count_kv", u)) f.n_head_kv = static_cast<uint32_t>(u);
    if (file->get_uint(f.arch + ".context_length", u)) f.n_ctx_train = static_cast<uint32_t>(u);
    if (file->get_uint(f.arch + ".vocab_size", u)) f.n_vocab = static_cast<uint32_t>(u);
    if (file->get_uint("split.count", u) && u <= UINT32_MAX) f.split_count = static_cast<uint32_t>(u);
    f.head_dim = f.n_head ? f.n_embd / f.n_head : 0;
    if (file->get_uint(f.arch + ".attention.key_length", u)) {
        if (u == 0 || u > f.n_embd)
            return Result<ModelFacts>::failure(Code::ParseError, "gguf: invalid attention.key_length");
        f.head_dim = static_cast<uint32_t>(u);
    }
    f.family = arch_diffusion(f.arch) ? "diffusion" : (f.arch.empty() ? "unknown" : f.arch);
    f.weight_bytes = file->total_tensor_bytes();
    uint64_t elements = 0;
    for (const auto& t : file->tensors()) elements += t.elements();
    f.params_estimate = elements;
    f.bits_per_weight = elements ? static_cast<double>(f.weight_bytes) * 8.0 / static_cast<double>(elements) : 0.0;
    f.quantization = quant_of(*file);
    f.has_tokenizer = file->find("tokenizer.ggml.tokens") != nullptr;
    f.has_output_weight = file->find_tensor("output.weight") != nullptr;
    f.unsupported_tensors = file->unsupported_tensors();
    // Required tensors for the implemented architectures.
    if (!f.unsupported_tensors.empty()) {
        f.notes.push_back("unsupported tensor types present");
    }
    if (arch_supported(f.arch)) {
        if (!file->find_tensor("token_embd.weight")) f.missing_tensors.push_back("token_embd.weight");
        if (!file->find_tensor("output_norm.weight")) f.missing_tensors.push_back("output_norm.weight");
        if (!file->find_tensor("blk.0.attn_q.weight") && !file->find_tensor("blk.0.attn_qkv.weight")) {
            f.missing_tensors.push_back("blk.0.attn_q.weight");
        }
        if (!file->find_tensor("blk.0.ffn_gate.weight") && !file->find_tensor("blk.0.ffn_up.weight") &&
            !file->find_tensor("blk.0.ffn_gate_exps.weight") && !file->find_tensor("blk.0.ffn_gate.0.weight")) {
            f.missing_tensors.push_back("blk.0.ffn_gate.weight");
        }
        if (!f.has_tokenizer) f.missing_tensors.push_back("tokenizer.ggml.tokens");
    }
    return Result<ModelFacts>::success(std::move(f));
}

Json ModelFacts::to_json() const {
    Json j = Json::object();
    j["path"] = path;
    j["name"] = name;
    j["arch"] = arch;
    j["family"] = family;
    j["format"] = format;
    j["quantization"] = quantization;
    j["license"] = license;
    j["file_bytes"] = file_bytes;
    j["weight_bytes"] = weight_bytes;
    j["params_estimate"] = params_estimate;
    j["bits_per_weight"] = bits_per_weight;
    j["n_layer"] = n_layer;
    j["n_embd"] = n_embd;
    j["n_head"] = n_head;
    j["n_head_kv"] = n_head_kv;
    j["head_dim"] = head_dim;
    j["n_ctx_train"] = n_ctx_train;
    j["split_count"] = split_count;
    j["has_tokenizer"] = has_tokenizer;
    Json bad = Json::array();
    for (const auto& t : unsupported_tensors) bad.push_back(Json(t));
    j["unsupported_tensors"] = bad;
    Json missing = Json::array();
    for (const auto& t : missing_tensors) missing.push_back(Json(t));
    j["missing_tensors"] = missing;
    Json n = Json::array();
    for (const auto& t : notes) n.push_back(Json(t));
    j["notes"] = n;
    j["inspect_error"] = inspect_error;
    return j;
}

Json CompatibilityVerdict::to_json() const {
    Json j = Json::object();
    j["state"] = compat_state_name(state);
    j["label_en"] = compat_state_label_en(state);
    j["label_de"] = compat_state_label_de(state);
    j["reason_de"] = reason_de;
    j["reason_en"] = reason_en;
    j["can_activate"] = can_activate;
    j["estimated"] = estimated;
    j["estimated_tokens_per_s"] = estimated_tokens_per_s;
    Json d = Json::array();
    for (const auto& s : details) d.push_back(Json(s));
    j["details"] = d;
    Json m = Json::object();
    m["weights_bytes"] = memory.weights_bytes;
    m["kv_bytes"] = memory.kv_bytes;
    m["scratch_bytes"] = memory.scratch_bytes;
    m["total_bytes"] = memory.total_bytes;
    m["budget_bytes"] = memory.budget_bytes;
    m["fits"] = memory.fits;
    m["fits_applet"] = memory.fits_applet;
    m["explanation_de"] = memory.explanation_de;
    m["explanation_en"] = memory.explanation_en;
    j["memory"] = m;
    return j;
}

CompatibilityVerdict evaluate(const ModelFacts& facts, const HardwareProfile& hw, uint32_t ctx) {
    CompatibilityVerdict v;
    // Computed from facts alone: no need to load the model again.
    v.memory = PreflightEstimate{};
    v.memory.weights_bytes = facts.weight_bytes;
    v.memory.kv_bytes = kv_cache_bytes(facts.n_layer, facts.n_head_kv ? facts.n_head_kv : 1, facts.head_dim, ctx);
    v.memory.scratch_bytes = 16 * kMiB;
    v.memory.ui_reserve_bytes = 48 * kMiB;
    v.memory.total_bytes = v.memory.weights_bytes + v.memory.kv_bytes + v.memory.scratch_bytes + v.memory.ui_reserve_bytes;
    v.memory.budget_bytes = usable_model_memory(hw) + 96 * kMiB;
    v.memory.fits = v.memory.total_bytes <= v.memory.budget_bytes;
    v.memory.fits_applet = v.memory.total_bytes <= 380ull * kMiB;
    char buf[320];
    std::snprintf(buf, sizeof(buf), "%.0f MiB Gewichte + %.0f MiB KV = %.0f MiB; Budget %.0f MiB",
                  static_cast<double>(v.memory.weights_bytes) / kMiB,
                  static_cast<double>(v.memory.kv_bytes) / kMiB,
                  static_cast<double>(v.memory.total_bytes) / kMiB,
                  static_cast<double>(v.memory.budget_bytes) / kMiB);
    v.memory.explanation_de = buf;
    std::snprintf(buf, sizeof(buf), "%.0f MiB weights + %.0f MiB KV = %.0f MiB; budget %.0f MiB",
                  static_cast<double>(v.memory.weights_bytes) / kMiB,
                  static_cast<double>(v.memory.kv_bytes) / kMiB,
                  static_cast<double>(v.memory.total_bytes) / kMiB,
                  static_cast<double>(v.memory.budget_bytes) / kMiB);
    v.memory.explanation_en = buf;

    const double bandwidth = hw.platform == PlatformKind::Horizon ? 20.0 : 40.0;
    const uint64_t bytes_per_token = facts.weight_bytes;
    v.estimated_tokens_per_s = estimate_tokens_per_second(bytes_per_token, bandwidth);
    v.estimated = true;

    auto set = [&](CompatibilityState s, const std::string& de, const std::string& en) {
        v.state = s;
        v.reason_de = de;
        v.reason_en = en;
    };

    if (facts.format == "safetensors") {
        set(CompatibilityState::UnsupportedOperator,
            "Safetensors enthaelt keine Tokenizer-Metadaten; ein LLM-Loader fuer dieses Format fehlt noch.",
            "Safetensors carries no tokenizer metadata and no LLM loader for it exists yet.");
        v.details.push_back("convert to GGUF on a PC (llama.cpp convert_hf_to_gguf.py)");
    } else if (facts.format != "gguf") {
        set(CompatibilityState::RequiresConversion, "Format unbekannt - nur GGUF wird unterstuetzt.",
            "Unknown container - only GGUF is supported.");
    } else if (!facts.inspect_error.empty()) {
        set(CompatibilityState::MissingDependency, "Datei konnte nicht gelesen werden: " + facts.inspect_error,
            "File could not be read: " + facts.inspect_error);
    } else if (arch_diffusion(facts.arch)) {
        set(CompatibilityState::Experimental,
            "Diffusionsmodell erkannt. Die Bild-Engine ist noch nicht implementiert (M7).",
            "Diffusion model detected. The image engine is not implemented yet (M7).");
        v.details.push_back("arch: " + facts.arch);
    } else if ((facts.arch == "qwen4_moe" || facts.arch == "qwen4exp") && hw.platform == PlatformKind::Horizon) {
        set(CompatibilityState::RemoteOnly,
            "Qwen4-35B-A3B: Gewichte uebersteigen den Switch-Speicher; die Architektur braucht einen Qwen4-MoE-Host.",
            "Qwen4-35B-A3B weights exceed Switch memory and require a Qwen4 MoE host runtime.");
        v.memory.fits = false;
        v.memory.fits_applet = false;
        if (facts.split_count > 1) v.details.push_back("Memory estimate covers only this GGUF shard.");
    } else if (facts.split_count > 1) {
        set(CompatibilityState::MissingDependency,
            "Dieses Modell besteht aus mehreren GGUF-Dateien. Die lokale Engine benötigt eine Einzeldatei.",
            "This model spans multiple GGUF files. The local runtime requires a single file.");
        v.memory.fits = false;
        v.memory.fits_applet = false;
    } else if (!arch_supported(facts.arch)) {
        set(CompatibilityState::UnsupportedArchitecture,
            "Architektur '" + (facts.arch.empty() ? std::string("unbekannt") : facts.arch) +
                "' ist nicht implementiert (llama, qwen2, qwen3, mistral, gemma2, phi3, internlm2, granite, moe).",
            "Architecture '" + (facts.arch.empty() ? std::string("unknown") : facts.arch) +
                "' is not implemented (llama, qwen2, qwen3, mistral, gemma2, phi3, internlm2, granite, moe).");
    } else if (!facts.unsupported_tensors.empty()) {
        set(CompatibilityState::UnsupportedOperator,
            "Enthaelt Quantisierungstypen, die die CPU-Kernel nicht entschluesseln: " + facts.unsupported_tensors[0],
            "Contains quantisation types the CPU kernels cannot decode: " + facts.unsupported_tensors[0]);
        for (const auto& t : facts.unsupported_tensors) v.details.push_back(t);
    } else if (!facts.missing_tensors.empty()) {
        set(CompatibilityState::MissingDependency,
            "Pflicht-Tensoren fehlen (z. B. " + facts.missing_tensors[0] + ").",
            "Required tensors are missing (e.g. " + facts.missing_tensors[0] + ").");
    } else if (!v.memory.fits) {
        set(CompatibilityState::InsufficientMemory,
            "Modell braucht mehr RAM; in Einstellungen Hybrid+Stream + Q8_0 KV aktivieren.",
            "Model exceeds RAM budget; enable Hybrid+Stream + Q8_0 KV in Settings to stream layers from SD.");
        v.details.push_back("hybrid+stream supported when stored on SD/disk");
    } else if (hw.platform == PlatformKind::Horizon && hw.applet_mode_measured && hw.applet_mode &&
               !v.memory.fits_applet) {
        set(CompatibilityState::InsufficientMemory,
            "Dieses Modell passt nicht in den gemessenen Applet-Speicher. TegraNova per Titel-Override starten.",
            "This model does not fit in measured applet memory. Launch TegraNova with a title override.");
        v.details.push_back("applet mode memory limit is lower than title-override application mode");
    } else {
        // Nothing has been tested on physical hardware yet, so the best we can
        // honestly say is "expected compatible".
        set(CompatibilityState::ExpectedUntested,
            "Architektur, Quantisierung und Speicher passen. Auf echter Hardware noch nicht verifiziert.",
            "Architecture, quantisation and memory fit. Not yet verified on physical hardware.");
        v.details.push_back("reward: estimated tokens/s label only");
        if (facts.n_ctx_train < ctx) {
            v.details.push_back("context clamped to training length " + std::to_string(facts.n_ctx_train));
        }
    }
    // Experimental is not activatable: nothing in this tree can run an
    // experimental workload (diffusion has no engine at all). Only a model the
    // LLM engine is expected to handle may reach the load button.
    const bool applet_memory_block = hw.platform == PlatformKind::Horizon && hw.applet_mode_measured &&
                                     hw.applet_mode && !v.memory.fits_applet;
    v.can_activate = v.memory.fits && !applet_memory_block &&
                     (v.state == CompatibilityState::ExpectedUntested ||
                      v.state == CompatibilityState::VerifiedOnSwitch);
    if (facts.unsupported_tensors.size() > 0) v.can_activate = false;
    return v;
}

const std::vector<KnownModel>& known_models() {
    static const std::vector<KnownModel> models = {
        {"SmolLM2-135M-Instruct", "SmolLM2", "llama", 0.135, "Apache-2.0",
         "Kleinstes sinnvolles Chat-Modell; passt auch im Applet-Modus.",
         "Smallest useful chat model; fits even in applet mode."},
        {"SmolLM2-360M-Instruct", "SmolLM2", "llama", 0.36, "Apache-2.0",
         "Deutlich besser formulierte Antworten, weiterhin klein.",
         "Noticeably better wording, still small."},
        {"Qwen2.5-0.5B-Instruct", "Qwen2.5", "qwen2", 0.5, "Apache-2.0",
         "Mehrsprachig inklusive Deutsch; gutes Preis-Leistungs-Verhaeltnis.",
         "Multilingual including German; good value."},
        {"Qwen3-0.6B", "Qwen3", "qwen3", 0.6, "Apache-2.0",
         "Neuere Generation mit QK-Norm; Reasoning-Modus pruefen.",
         "Newer generation with QK-norm; check reasoning mode."},
        {"TinyLlama-1.1B-Chat", "TinyLlama", "llama", 1.1, "Apache-2.0",
         "Groesserer Kontext, braucht Q4 und Titel-Override.",
         "Larger context, needs Q4 and title override."},
        {"Llama-3.2-1B-Instruct", "Llama", "llama", 1.0, "Llama-3.2-Community",
         "Gute Qualitaet, Llama-3-RoPE-Skalierung ist implementiert.",
         "Good quality; Llama-3 RoPE scaling is implemented."},
        {"Qwen2.5-1.5B-Instruct", "Qwen2.5", "qwen2", 1.5, "Apache-2.0",
         "Beste Qualitaet, die im Titel-Modus realistisch bleibt.",
         "Best quality that stays realistic in title-override mode."},
        {"Gemma-2-2B-it", "Gemma", "gemma2", 2.0, "Gemma Terms",
         "Gemma-2 RMSNorm+1/Softcap-Kernel aktiv (Q4/Stream).",
         "Gemma-2 RMSNorm+1/softcap kernels enabled (Q4/Stream)."},
        {"Qwen2.5-3B-Instruct", "Qwen2.5", "qwen2", 3.0, "Apache-2.0",
         "3B Qwen fuer Hybrid+Stream (Q3_K_M / Q4_K_M).",
         "3B Qwen for Hybrid+Stream (Q3_K_M / Q4_K_M)."},
        {"Qwen3-4B", "Qwen3", "qwen3", 4.0, "Apache-2.0",
         "4B Qwen3 fuer Hybrid+Stream + Q8_0 KV.",
         "4B Qwen3 with Hybrid+Stream + Q8_0 KV."},
        {"Qwen2.5-7B-Instruct", "Qwen2.5", "qwen2", 7.0, "Apache-2.0",
         "7B Qwen im Hybrid+Stream Layer-Streaming.",
         "7B Qwen via Hybrid+Stream layer streaming."},
    };
    return models;
}

std::vector<const KnownModel*> recommend_models(const HardwareProfile& hw, size_t max_count) {
    std::vector<const KnownModel*> out;
    const uint64_t budget = usable_model_memory(hw);
    for (const auto& m : known_models()) {
        const double bits = 4.5;  // Q4_K_M average
        const uint64_t weights = static_cast<uint64_t>(m.params_billions * 1e9 * bits / 8.0);
        const uint64_t total = weights + 64ull * kMiB;
        if (total > budget) continue;
        if (m.params_billions > 2.5) continue;
        out.push_back(&m);
    }
    std::sort(out.begin(), out.end(), [](const KnownModel* a, const KnownModel* b) {
        return a->params_billions > b->params_billions;
    });
    if (out.size() > max_count) out.resize(max_count);
    return out;
}

}  // namespace tn
