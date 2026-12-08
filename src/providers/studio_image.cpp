// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/studio_image.hpp"

#include <algorithm>
#include <cstring>

#include "tn/json.hpp"

namespace tn {
namespace {

constexpr char kBase64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

Result<std::string> decode_base64(const std::string& data) {
    using Decoded = Result<std::string>;
    if (data.empty() || data.size() % 4 != 0)
        return Decoded::failure(Code::ParseError, "Invalid image encoding.");
    const size_t padding = data.back() == '=' ? (data[data.size() - 2] == '=' ? 2 : 1) : 0;
    std::string bytes;
    bytes.reserve(data.size() / 4 * 3 - padding);
    uint32_t bits = 0;
    int available = 0;
    for (size_t i = 0; i < data.size() - padding; ++i) {
        const char* digit = data[i] == '\0' ? nullptr : std::strchr(kBase64, data[i]);
        if (!digit) return Decoded::failure(Code::ParseError, "Invalid image encoding.");
        bits = (bits << 6) | static_cast<uint32_t>(digit - kBase64);
        available += 6;
        if (available >= 8) {
            available -= 8;
            bytes.push_back(static_cast<char>((bits >> available) & 255));
        }
    }
    if ((bits & ((1u << available) - 1)) != 0)
        return Decoded::failure(Code::ParseError, "Invalid image encoding.");
    return Decoded::success(std::move(bytes));
}

}  // namespace

Result<StudioImage> generate_studio_image(HttpTransport& transport, const std::string& key, const std::string& prompt) {
    using Image = Result<StudioImage>;
    if (prompt.empty() || prompt.size() > 4096)
        return Image::failure(Code::InvalidArgument, "Enter a prompt of up to 4096 bytes.");
    if (key.empty()) return Image::failure(Code::Auth, "Set gemini_api_key in credentials.json.");
    if (std::any_of(key.begin(), key.end(), [](unsigned char ch) { return ch <= 32 || ch >= 127; }))
        return Image::failure(Code::InvalidArgument, "The Google API key contains invalid characters.");
    if (!transport.supports_tls()) return Image::failure(Code::Unsupported, "Google image generation requires TLS.");

    Json payload = Json::object();
    payload["model"] = "gemini-nano-banana-2.1";
    Json input = Json::object();
    input["type"] = "text";
    input["text"] = prompt;
    payload["input"] = Json::array({input});
    payload["store"] = false;
    HttpRequest request;
    request.method = "POST";
    request.url = "https://generativelanguage.googleapis.com/v1beta/interactions";
    request.content_type = "application/json";
    request.headers = {{"x-goog-api-key", key}, {"Api-Revision", "2026-05-20"}};
    request.body = payload.dump();
    HttpOptions options;
    options.follow_redirects = false;
    options.timeout_ms = 90000;
    options.max_body_bytes = 12 * 1024 * 1024;
    const auto response = transport.request(request, options);
    if (!response.ok()) return Image::failure(response.status.code, "Could not reach Google over HTTPS.");
    if (!response->ok()) {
        const int status = response->status;
        const Code code = status == 401 || status == 403 ? Code::Auth :
                          status == 429 || status == 402 ? Code::Exhausted : Code::Network;
        return Image::failure(code, "Google returned HTTP " + std::to_string(status) + ".");
    }
    if (response->truncated) return Image::failure(Code::Exhausted, "Google image response exceeded 12 MiB.");
    const auto parsed = Json::parse(response->body);
    if (!parsed.ok()) return Image::failure(Code::ParseError, "Google returned invalid JSON.");
    const auto& steps = (*parsed)["steps"];
    for (size_t i = 0; steps.is_array() && i < steps.size(); ++i) {
        if (steps[i]["type"].as_string() != "model_output") continue;
        const auto& content = steps[i]["content"];
        for (size_t j = 0; content.is_array() && j < content.size(); ++j) {
            const auto& part = content[j];
            if (part["type"].as_string() != "image") continue;
            const auto& mime = part["mime_type"].as_string();
            if (mime != "image/png" && mime != "image/jpeg") continue;
            auto bytes = decode_base64(part["data"].as_string());
            if (!bytes.ok()) return Image::failure(bytes.status);
            const bool png = bytes->compare(0, 8, "\x89PNG\r\n\x1a\n", 8) == 0;
            const bool jpeg = bytes->compare(0, 3, "\xff\xd8\xff", 3) == 0;
            if ((mime == "image/png" && !png) || (mime == "image/jpeg" && !jpeg))
                return Image::failure(Code::ParseError, "Google returned mismatched image data.");
            return Image::success({std::move(*bytes), png ? "png" : "jpg"});
        }
    }
    return Image::failure(Code::ParseError, "Google returned no PNG or JPEG.");
}

}  // namespace tn
