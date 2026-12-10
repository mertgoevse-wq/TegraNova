// TNX container: manifest round trip, conversion, splitting and verification.
//
// SPDX-License-Identifier: GPL-3.0-or-later
#include "test_framework.hpp"

#include <cstdio>
#include <set>

#include "tiny_model.hpp"
#include "tn/fs.hpp"
#include "tn/gguf.hpp"
#include "tn/sha256.hpp"
#include "tn/tnx.hpp"
#include "tn/tnx_convert.hpp"

using namespace tn;

namespace {

std::string scratch(const char* name) { return std::string("tnx_test_") + name; }

}  // namespace

TEST_CASE(tnx_manifest_round_trips_through_json) {
    tnx::Manifest m;
    m.kind = tnx::ModelKind::Llm;
    m.name = "demo";
    m.architecture = "llama";
    m.source_format = "gguf";
    m.quantization = "Q4_K";
    m.total_payload_bytes = 1234;
    m.max_group = 7;

    tnx::TensorEntry t;
    t.name = "blk.3.attn_q.weight";
    t.dims = {64, 32};
    t.type = gguf::TensorType::Q4_K;
    t.offset = 512;
    t.size = 4096;
    t.shard = 1;
    t.group = "3";
    t.sha256 = "deadbeef";
    m.tensors.push_back(t);

    tnx::ShardEntry s;
    s.file = "demo.00000.bin";
    s.bytes = 4096;
    m.shards.push_back(s);

    gguf::Value meta;
    meta.type = gguf::ValueType::String;
    meta.str = "llama";
    m.general["general.architecture"] = meta;

    const std::string json = tnx::manifest_to_json(m);
    auto parsed = tnx::manifest_from_json(json);
    REQUIRE_OK(parsed);
    const tnx::Manifest& back = *parsed;
    CHECK(back.kind == tnx::ModelKind::Llm);
    CHECK_EQ(back.architecture, std::string("llama"));
    CHECK_EQ(back.quantization, std::string("Q4_K"));
    CHECK_EQ(back.total_payload_bytes, static_cast<uint64_t>(1234));
    CHECK_EQ(back.max_group, static_cast<uint32_t>(7));
    CHECK_EQ(back.tensors.size(), static_cast<size_t>(1));
    CHECK_EQ(back.tensors[0].name, std::string("blk.3.attn_q.weight"));
    CHECK_EQ(back.tensors[0].dims.size(), static_cast<size_t>(2));
    CHECK_EQ(back.tensors[0].dims[0], static_cast<uint64_t>(64));
    CHECK(back.tensors[0].type == gguf::TensorType::Q4_K);
    CHECK_EQ(back.tensors[0].group, std::string("3"));
    CHECK_EQ(back.shards.size(), static_cast<size_t>(1));
    CHECK_EQ(back.shards[0].file, std::string("demo.00000.bin"));
    CHECK_EQ(back.general.size(), static_cast<size_t>(1));
    CHECK_EQ(back.general.at("general.architecture").as_str(), std::string("llama"));
    CHECK(back.find_tensor("blk.3.attn_q.weight") != nullptr);
    CHECK(back.find_tensor("missing") == nullptr);
}

TEST_CASE(tnx_manifest_file_has_a_magic_and_a_version) {
    tnx::Manifest m;
    m.kind = tnx::ModelKind::Diffusion;
    const std::string path = scratch("manifest.tnx");
    CHECK(tnx::ManifestWriter{}.write(path, m).ok());

    tnx::Manifest read;
    const Status st = tnx::ManifestReader{}.read(path, read);
    CHECK(st.ok());
    CHECK(read.kind == tnx::ModelKind::Diffusion);

    // The file starts with the magic bytes.
    fs::Reader reader;
    CHECK(reader.open(path).ok());
    char magic[4] = {0, 0, 0, 0};
    CHECK(reader.read(magic, 4).ok());
    CHECK_EQ(std::string(magic, 4), std::string("TNX1"));

    fs::remove_file(path);
}

TEST_CASE(tnx_converter_packs_a_gguf_into_a_container) {
    const std::string model = scratch("model.gguf");
    CHECK(tn_test::write_tiny_llama_model(model, "llama", false));
    const std::string out = scratch("packed.tnx");

    tnx::ConvertOptions options;
    options.source_path = model;
    options.output_path = out;
    options.shard_bytes = 1024 * 1024;  // tiny shards force a split
    auto report = tnx::convert_gguf(options);
    if (!report.ok()) {
        tn_test::report_failure(__FILE__, __LINE__, "convert failed: " + report.status.message);
        fs::remove_file(model);
        return;
    }
    CHECK(report->tensors > 0);
    CHECK(report->shards >= 1);
    CHECK(report->quantization == std::string("F32") || report->quantization == std::string("Q8_0"));

    const tnx::InspectResult inspected = tnx::inspect(out);
    CHECK(inspected.ok);
    CHECK(inspected.manifest.kind == tnx::ModelKind::Llm);
    CHECK_EQ(inspected.manifest.architecture, std::string("llama"));
    CHECK_EQ(inspected.manifest.tensors.size(), static_cast<size_t>(report->tensors));
    CHECK_EQ(inspected.manifest.total_payload_bytes, report->payload_bytes);

    // The payload bytes must match the source tensor bytes.
    auto source = gguf::File::open(model);
    if (!source.ok()) {
        tn_test::report_failure(__FILE__, __LINE__, "gguf open failed: " + source.status.message);
        return;
    }
    for (const auto& t : inspected.manifest.tensors) {
        const gguf::TensorInfo* info = source->find_tensor(t.name);
        CHECK(info != nullptr);
        if (!info) continue;
        CHECK_EQ(t.size, info->bytes());
        const uint64_t elements = info->elements();
        std::vector<float> expected(elements);
        CHECK(source->read_tensor(*info, expected.data()).ok());
        std::vector<float> actual(elements);
        fs::Reader reader;
        CHECK(reader.open(fs::join(fs::dirname(out), inspected.manifest.shards[t.shard].file)).ok());
        CHECK(reader.seek(t.offset).ok());
        CHECK(reader.read(actual.data(), static_cast<size_t>(t.size)).ok());
        bool same = true;
        for (uint64_t i = 0; i < elements; ++i) same &= (expected[i] == actual[i]);
        CHECK(same);
    }

    // The digests verify.
    const tnx::VerifyReport verified = tnx::verify(out);
    CHECK(verified.ok);
    CHECK_EQ(verified.mismatched_tensors, static_cast<uint64_t>(0));
    CHECK_EQ(verified.missing_tensors, static_cast<uint64_t>(0));
    CHECK(verified.checked_tensors > 0);

    std::set<std::string> groups;
    for (const auto& t : inspected.manifest.tensors) groups.insert(t.group);
    CHECK(groups.size() >= 1);

    fs::remove_file(model);
    fs::remove_file(out);
    for (const auto& s : inspected.manifest.shards) fs::remove_file(fs::join(fs::dirname(out), s.file));
}

TEST_CASE(tnx_converter_splits_into_multiple_shards) {
    const std::string model = scratch("split_model.gguf");
    CHECK(tn_test::write_tiny_llama_model(model, "llama", false));
    const std::string out = scratch("split.tnx");

    tnx::ConvertOptions options;
    options.source_path = model;
    options.output_path = out;
    options.shard_bytes = 4096;  // every tensor lands in its own shard
    auto report = tnx::convert_gguf(options);
    if (!report.ok()) {
        tn_test::report_failure(__FILE__, __LINE__, "convert failed: " + report.status.message);
        return;
    }
    CHECK(report->shards >= 2);

    const tnx::InspectResult inspected = tnx::inspect(out);
    CHECK(inspected.ok);
    // Every shard file exists and no shard exceeds the limit.
    for (const auto& s : inspected.manifest.shards) {
        CHECK(fs::exists(fs::join(fs::dirname(out), s.file)));
        // A single tensor that is larger than the limit keeps its own shard
        // and is flagged as oversized.
        CHECK(s.bytes <= 4096 || s.oversized);
    }
    bool any_oversized = false;
    for (const auto& s : inspected.manifest.shards) any_oversized |= s.oversized;
    CHECK(any_oversized);
    const tnx::VerifyReport verified = tnx::verify(out);
    CHECK(verified.ok);

    fs::remove_file(model);
    fs::remove_file(out);
    for (const auto& s : inspected.manifest.shards) fs::remove_file(fs::join(fs::dirname(out), s.file));
}

TEST_CASE(tnx_verify_reports_a_missing_shard) {
    const std::string model = scratch("missing.gguf");
    CHECK(tn_test::write_tiny_llama_model(model, "llama", false));
    const std::string out = scratch("missing.tnx");
    tnx::ConvertOptions options;
    options.source_path = model;
    options.output_path = out;
    options.shard_bytes = 1024 * 1024;
    auto report = tnx::convert_gguf(options);
    if (!report.ok()) {
        tn_test::report_failure(__FILE__, __LINE__, "convert failed: " + report.status.message);
        return;
    }
    const tnx::InspectResult inspected = tnx::inspect(out);
    CHECK(inspected.ok);
    CHECK(!inspected.manifest.shards.empty());

    fs::remove_file(fs::join(fs::dirname(out), inspected.manifest.shards[0].file));
    const tnx::VerifyReport verified = tnx::verify(out);
    CHECK(!verified.ok);
    CHECK(verified.missing_tensors > 0);

    fs::remove_file(model);
    fs::remove_file(out);
    for (size_t i = 1; i < inspected.manifest.shards.size(); ++i) {
        fs::remove_file(fs::join(fs::dirname(out), inspected.manifest.shards[i].file));
    }
}

TEST_CASE(tnx_verify_detects_a_corrupted_payload) {
    const std::string model = scratch("corrupt.gguf");
    CHECK(tn_test::write_tiny_llama_model(model, "llama", false));
    const std::string out = scratch("corrupt.tnx");
    tnx::ConvertOptions options;
    options.source_path = model;
    options.output_path = out;
    options.shard_bytes = 1024 * 1024;
    auto report = tnx::convert_gguf(options);
    if (!report.ok()) {
        tn_test::report_failure(__FILE__, __LINE__, "convert failed: " + report.status.message);
        return;
    }
    const tnx::InspectResult inspected = tnx::inspect(out);
    CHECK(inspected.ok);
    CHECK(!inspected.manifest.shards.empty());

    // Flip one byte in the middle of the shard payload.
    const std::string shard_path = fs::join(fs::dirname(out), inspected.manifest.shards[0].file);
    std::string payload;
    CHECK(fs::read_file(shard_path).ok());
    // The shard is binary; read it as binary instead.
    auto bytes = fs::read_binary(shard_path);
    REQUIRE_OK(bytes);
    if (!bytes->empty()) {
        (*bytes)[bytes->size() / 2] ^= 0xFF;
        CHECK(fs::write_binary(shard_path, bytes->data(), bytes->size()).ok());
        const tnx::VerifyReport verified = tnx::verify(out);
        CHECK(!verified.ok);
        CHECK(verified.mismatched_tensors > 0);
    }

    fs::remove_file(model);
    fs::remove_file(out);
    for (const auto& s : inspected.manifest.shards) fs::remove_file(fs::join(fs::dirname(out), s.file));
}

TEST_CASE(tnx_model_kind_names_round_trip) {
    CHECK(tnx::model_kind_from_name("llm") == tnx::ModelKind::Llm);
    CHECK(tnx::model_kind_from_name("diffusion") == tnx::ModelKind::Diffusion);
    CHECK(tnx::model_kind_from_name("vision") == tnx::ModelKind::Vision);
    CHECK(tnx::model_kind_from_name("embedding") == tnx::ModelKind::Embedding);
    CHECK(tnx::model_kind_from_name("adapter") == tnx::ModelKind::Adapter);
    CHECK(tnx::model_kind_from_name("nonsense") == tnx::ModelKind::Unknown);
    CHECK_EQ(std::string(tnx::model_kind_name(tnx::ModelKind::Diffusion)), std::string("diffusion"));
}
