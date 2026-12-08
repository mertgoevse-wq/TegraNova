// Credentials persistence: the local API token lives next to the Hub tokens.
//
// A corrupt credentials.json must surface as an error, not as an empty set of
// credentials, because the API start path would otherwise overwrite the user's
// Hugging Face and Civitai tokens with a freshly generated file.
// SPDX-License-Identifier: GPL-3.0-or-later
#include <string>

#ifdef _WIN32
#include <direct.h>
#else
#include <unistd.h>
#endif

#include "test_framework.hpp"
#include "tn/config.hpp"
#include "tn/fs.hpp"

using namespace tn;

namespace {

bool remove_empty_dir(const std::string& path) {
#ifdef _WIN32
    return _rmdir(path.c_str()) == 0;
#else
    return rmdir(path.c_str()) == 0;
#endif
}

struct CredentialsSandbox {
    std::string dir = "tn_config_credentials";
    CredentialsSandbox() {
        fs::remove_file(fs::join(dir, "credentials.json"));
        fs::ensure_dirs(dir);
    }
    ~CredentialsSandbox() {
        fs::remove_file(fs::join(dir, "credentials.json"));
        remove_empty_dir(dir);
    }
    std::string path() const { return fs::join(dir, "credentials.json"); }
};

}  // namespace

TEST_CASE(credentials_keep_api_token_across_save_and_load) {
    CredentialsSandbox sandbox;
    Credentials out;
    out.hf_token = "hf_test_value";
    out.api_token = "0123456789abcdef";
    out.gemini_api_key = "gemini-test";
    out.cloud_keys["nim"] = "nim-test";
    CHECK(out.save(sandbox.path()).ok());

    Credentials in;
    CHECK(in.load(sandbox.path()).ok());
    CHECK_EQ(in.hf_token, std::string("hf_test_value"));
    CHECK_EQ(in.api_token, std::string("0123456789abcdef"));
    CHECK_EQ(in.gemini_api_key, std::string("gemini-test"));
    CHECK_EQ(in.cloud_keys["nim"].as_string(), std::string("nim-test"));
    CHECK(in.civitai_token.empty());
}

TEST_CASE(corrupt_credentials_are_an_error_not_an_empty_set) {
    CredentialsSandbox sandbox;
    CHECK(fs::write_file_atomic(sandbox.path(), "{ not json").ok());
    Credentials in;
    CHECK(!in.load(sandbox.path()).ok());
}
