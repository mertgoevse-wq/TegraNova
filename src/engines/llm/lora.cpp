// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/lora.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>

#include "tn/gguf.hpp"
#include "tn/log.hpp"
#include "tn/quant.hpp"

namespace tn::lora {
namespace {

bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

Result<std::vector<float>> read_floats(gguf::File& file, const gguf::TensorInfo& t) {
    if (t.type != gguf::TensorType::F32 && t.type != gguf::TensorType::F16 &&
        t.type != gguf::TensorType::BF16) {
        return Result<std::vector<float>>::failure(
            Code::Unsupported, "lora tensor " + t.name + " must be F32/F16/BF16, got " +
                                   gguf::tensor_type_name(t.type));
    }
    std::vector<uint8_t> raw(static_cast<size_t>(t.bytes()));
    Status st = file.read_tensor(t, raw.data());
    if (!st.ok()) return Result<std::vector<float>>::failure(st);
    std::vector<float> out(static_cast<size_t>(t.elements()));
    if (t.type == gguf::TensorType::F32) {
        std::memcpy(out.data(), raw.data(), raw.size());
    } else {
        const bool is_f16 = t.type == gguf::TensorType::F16;
        for (size_t i = 0; i < out.size(); ++i) {
            uint16_t bits = 0;
            std::memcpy(&bits, raw.data() + i * 2, 2);  // unaligned-safe on ARM
            out[i] = is_f16 ? fp16_to_fp32(bits) : bf16_to_fp32(bits);
        }
    }
    return Result<std::vector<float>>::success(std::move(out));
}

}  // namespace

float Adapter::scale_for(const Pair& pair) const {
    if (alpha <= 0.0f) return 1.0f;
    return alpha / static_cast<float>(pair.rank ? pair.rank : 1);
}

Json Adapter::to_json() const {
    Json j = Json::object();
    j["path"] = path;
    j["arch"] = arch;
    j["alpha"] = alpha;
    j["tensors"] = static_cast<int64_t>(pairs.size());
    j["override_bytes"] = override_bytes;
    Json pj = Json::array();
    for (const auto& pair : pairs) {
        Json entry = Json::object();
        entry["base"] = pair.base;
        entry["rank"] = static_cast<int64_t>(pair.rank);
        entry["scale"] = scale_for(pair);
        pj.push_back(entry);
    }
    j["pairs"] = pj;
    Json w = Json::array();
    for (const auto& s : warnings) w.push_back(Json(s));
    j["warnings"] = w;
    return j;
}

Result<Adapter> load(const std::string& path) {
    auto file_result = gguf::File::open(path);
    if (!file_result.ok()) return Result<Adapter>::failure(file_result.status);
    gguf::File& file = *file_result;

    std::string type;
    if (!file.get_string("adapter.type", type) || type != "lora") {
        return Result<Adapter>::failure(Code::ParseError,
                                        "not a LoRA adapter (adapter.type must be 'lora')");
    }

    Adapter adapter;
    adapter.path = path;
    file.get_string("general.architecture", adapter.arch);
    file.get_string("general.name", adapter.name);
    double alpha = 0.0;
    if (!file.get_float("adapter.lora.alpha", alpha)) {
        adapter.warnings.push_back("adapter.lora.alpha missing; using scale 1.0");
    } else {
        adapter.alpha = static_cast<float>(alpha);
    }

    std::map<std::string, Pair> by_base;
    for (const auto& t : file.tensors()) {
        std::string base;
        bool is_a = false;
        if (ends_with(t.name, ".lora_a")) {
            base = t.name.substr(0, t.name.size() - std::string(".lora_a").size());
            is_a = true;
        } else if (ends_with(t.name, ".lora_b")) {
            base = t.name.substr(0, t.name.size() - std::string(".lora_b").size());
        } else {
            continue;
        }
        auto floats = read_floats(file, t);
        if (!floats.ok()) return Result<Adapter>::failure(floats.status);
        Pair& pair = by_base[base];
        pair.base = base;
        if (is_a) {
            pair.a_shape = t.shape;
            pair.a = std::move(*floats);
        } else {
            pair.b_shape = t.shape;
            pair.b = std::move(*floats);
        }
    }

    for (auto& entry : by_base) {
        Pair& pair = entry.second;
        if (pair.a_shape.size() != 2 || pair.b_shape.size() != 2 || pair.a.empty() || pair.b.empty()) {
            adapter.warnings.push_back("skipping incomplete LoRA pair for " + pair.base);
            continue;
        }
        adapter.pairs.push_back(std::move(pair));
    }
    if (adapter.pairs.empty()) {
        return Result<Adapter>::failure(Code::ParseError, "adapter contains no complete lora_a/lora_b pairs");
    }
    TN_INFO("lora", "adapter %s: %zu pairs, alpha %.3f", path.c_str(), adapter.pairs.size(),
            static_cast<double>(adapter.alpha));
    return Result<Adapter>::success(std::move(adapter));
}

Result<Adapter> load_for_arch(const std::string& path, const std::string& base_arch) {
    auto result = load(path);
    if (!result.ok()) return result;
    if (!result->arch.empty() && result->arch != base_arch) {
        return Result<Adapter>::failure(Code::Unsupported,
                                        "adapter architecture '" + result->arch + "' does not match base '" +
                                            base_arch + "'");
    }
    return result;
}

Status bind_shape(Pair& pair, uint64_t rows, uint64_t cols) {
    if (rows == 0 || cols == 0) return Status(Code::InvalidArgument, "lora: zero base dimension");
    const uint64_t a0 = pair.a_shape[0], a1 = pair.a_shape[1];
    const uint64_t b0 = pair.b_shape[0], b1 = pair.b_shape[1];

    uint64_t rank = 0;
    bool a_transposed = false;
    if (a0 == cols && (b1 == rows || b0 == rows)) {
        rank = a1;
        a_transposed = false;
    } else if (a1 == cols && (b1 == rows || b0 == rows)) {
        rank = a0;
        a_transposed = true;
    } else {
        return Status(Code::InvalidArgument, "lora: A shape does not match base columns for " + pair.base);
    }
    if (rank == 0 || pair.a.size() != cols * rank) {
        return Status(Code::InvalidArgument, "lora: A element count/rank mismatch for " + pair.base);
    }

    bool b_transposed = false;  // B stored [rank, rows]
    if (b0 == rank && b1 == rows) {
        b_transposed = false;
    } else if (b1 == rank && b0 == rows) {
        b_transposed = true;  // B stored [rows, rank]
    } else {
        return Status(Code::InvalidArgument, "lora: B shape does not match base rows for " + pair.base);
    }
    if (pair.b.size() != rows * rank) {
        return Status(Code::InvalidArgument, "lora: B element count mismatch for " + pair.base);
    }

    pair.rank = static_cast<uint32_t>(rank);
    pair.canonical_a.assign(static_cast<size_t>(cols * rank), 0.0f);
    pair.canonical_b.assign(static_cast<size_t>(rows * rank), 0.0f);
    for (uint64_t i = 0; i < cols; ++i) {
        for (uint64_t r = 0; r < rank; ++r) {
            const uint64_t idx = a_transposed ? (r + i * rank) : (i + r * cols);
            pair.canonical_a[static_cast<size_t>(i * rank + r)] = pair.a[static_cast<size_t>(idx)];
        }
    }
    for (uint64_t o = 0; o < rows; ++o) {
        for (uint64_t r = 0; r < rank; ++r) {
            const uint64_t idx = b_transposed ? (o + r * rows) : (r + o * rank);
            pair.canonical_b[static_cast<size_t>(o * rank + r)] = pair.b[static_cast<size_t>(idx)];
        }
    }
    return Status::success();
}

void apply_inplace(const Pair& pair, float* weights, uint64_t rows, uint64_t cols, float scale) {
    if (!weights || pair.rank == 0 || pair.canonical_a.size() != cols * pair.rank ||
        pair.canonical_b.size() != rows * pair.rank) {
        return;
    }
    const uint32_t rank = pair.rank;
    for (uint64_t o = 0; o < rows; ++o) {
        for (uint64_t i = 0; i < cols; ++i) {
            double delta = 0.0;
            for (uint32_t r = 0; r < rank; ++r) {
                delta += static_cast<double>(pair.canonical_b[static_cast<size_t>(o * rank + r)]) *
                         static_cast<double>(pair.canonical_a[static_cast<size_t>(i * rank + r)]);
            }
            weights[static_cast<size_t>(o * cols + i)] += scale * static_cast<float>(delta);
        }
    }
}

std::vector<float> apply(const Pair& pair, const float* base, uint64_t rows, uint64_t cols, float scale) {
    std::vector<float> out(static_cast<size_t>(rows * cols));
    if (base) std::memcpy(out.data(), base, static_cast<size_t>(rows * cols) * sizeof(float));
    apply_inplace(pair, out.data(), rows, cols, scale);
    return out;
}

}  // namespace tn::lora
