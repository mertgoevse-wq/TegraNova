// Core primitives: JSON, SHA-256, filesystem helpers.
// SPDX-License-Identifier: GPL-3.0-or-later
#include <cstdio>
#include <string>

#include "test_framework.hpp"
#include "tn/fs.hpp"
#include "tn/gguf.hpp"
#include "tn/json.hpp"
#include "tn/sha256.hpp"

using namespace tn;

TEST_CASE(gguf_rejects_malformed_container) {
    const std::string path = "tn_malformed_test.gguf";
    REQUIRE_OK(fs::write_file(path, std::string("NOPE\0\0\0\0", 8)));
    auto file = gguf::File::open(path);
    CHECK(!file.ok());
    fs::remove_file(path);

    // A valid magic with a truncated header must fail too, not read past EOF.
    std::string truncated("GGUF", 4);
    truncated.append(3, '\0');
    truncated.append(2, '\0');  // version 2, then nothing
    REQUIRE_OK(fs::write_file(path, truncated));
    auto short_file = gguf::File::open(path);
    CHECK(!short_file.ok());
    fs::remove_file(path);
}

TEST_CASE(json_parse_scalars) {
    auto r = Json::parse(R"({"a": 1, "b": 2.5, "c": "x\ny", "d": true, "e": null, "f": [1,2,3]})");
    REQUIRE_OK(r);
    CHECK_EQ((*r)["a"].as_int(), 1);
    CHECK_NEAR((*r)["b"].as_double(), 2.5, 1e-12);
    CHECK_EQ((*r)["c"].as_string(), std::string("x\ny"));
    CHECK((*r)["d"].as_bool());
    CHECK((*r)["e"].is_null());
    CHECK_EQ((*r)["f"].size(), static_cast<size_t>(3));
    CHECK_EQ((*r)["missing"].as_int(7), 7);
}

TEST_CASE(json_roundtrip) {
    auto r = Json::parse(R"({"name":"TegraNova","layers":[{"id":1,"q":"Q4_K_M"}],"n":42})");
    REQUIRE_OK(r);
    const std::string text = r->dump();
    auto again = Json::parse(text);
    REQUIRE_OK(again);
    CHECK_EQ((*again)["layers"][0]["q"].as_string(), std::string("Q4_K_M"));
    CHECK_EQ((*again)["n"].as_int(), 42);
}

TEST_CASE(json_unicode_and_rejects) {
    auto r = Json::parse("\"gr\\u00fc\\u00df\"");  // grüß
    REQUIRE_OK(r);
    CHECK_EQ(r->as_string(), std::string("gr\xC3\xBC\xC3\x9F"));
    CHECK(!Json::parse("{").ok());
    CHECK(!Json::parse("[1,]").ok());
    CHECK(!Json::parse("{} garbage").ok());
    CHECK(!Json::parse("{\"a\":1,}").ok());
}

TEST_CASE(json_rejects_deep_nesting) {
    std::string deep(200, '[');
    deep += std::string(200, ']');
    CHECK(!Json::parse(deep).ok());
}

TEST_CASE(sha256_known_vectors) {
    CHECK_EQ(Sha256::hex("", 0), std::string("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"));
    CHECK_EQ(Sha256::hex("abc", 3), std::string("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));
    const char* msg = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    CHECK_EQ(Sha256::hex(msg, std::strlen(msg)),
             std::string("248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"));
}

TEST_CASE(sha256_streaming_matches_oneshot) {
    std::string data;
    for (int i = 0; i < 10000; ++i) data.push_back(static_cast<char>(i * 31 + 7));
    Sha256 stream;
    for (size_t i = 0; i < data.size(); i += 97) {
        size_t n = data.size() - i < 97 ? data.size() - i : 97;
        stream.update(data.data() + i, n);
    }
    CHECK_EQ(stream.hex_final(), Sha256::hex(data.data(), data.size()));
}

TEST_CASE(fs_atomic_roundtrip_and_space) {
    const std::string dir = "build/testdata";
    REQUIRE_OK(fs::ensure_dirs(dir));
    const std::string file = fs::join(dir, "atomic.txt");
    REQUIRE_OK(fs::write_file_atomic(file, "hello tegranova"));
    auto content = fs::read_file(file);
    REQUIRE_OK(content);
    CHECK_EQ(*content, std::string("hello tegranova"));
    auto size = fs::file_size_checked(file);
    REQUIRE_OK(size);
    CHECK_EQ(*size, static_cast<uint64_t>(15));
    CHECK(fs::exists(file));
    CHECK(!fs::is_dir(file));
    auto space = fs::space(dir);
    CHECK(space.valid);
    CHECK(space.free_bytes > 0);
    REQUIRE_OK(fs::remove_file(file));
    CHECK(!fs::exists(file));
}

TEST_CASE(fs_paths) {
    CHECK_EQ(fs::join("a", "b"), std::string("a/b"));
    CHECK_EQ(fs::join("a/", "b"), std::string("a/b"));
    CHECK_EQ(fs::basename("sdmc:/switch/TegraNova/TegraNova.nro"), std::string("TegraNova.nro"));
    CHECK_EQ(fs::dirname("models/llm/a.gguf"), std::string("models/llm"));
    CHECK_EQ(fs::extension("A.Q4_K_M.GGUF"), std::string("gguf"));
    CHECK_EQ(fs::stem("qwen2.5-0.5b-instruct-q4_k_m.gguf"), std::string("qwen2.5-0.5b-instruct-q4_k_m"));
} 

TEST_CASE(fs_list_dir_sorted) {
    const std::string dir = "build/testdir";
    REQUIRE_OK(fs::ensure_dirs(dir));
    REQUIRE_OK(fs::write_file(fs::join(dir, "b.txt"), "b"));
    REQUIRE_OK(fs::write_file(fs::join(dir, "a.txt"), "a"));
    auto files = fs::list_dir(dir);
    REQUIRE_OK(files);
    CHECK(files->size() >= 2);
    CHECK_EQ((*files)[0], std::string("a.txt"));
    CHECK_EQ((*files)[1], std::string("b.txt"));
}
