// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/json.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "tn/fs.hpp"

namespace tn {
namespace {

const Json& null_node() {
    static const Json n;
    return n;
}

struct Parser {
    const char* p;
    const char* end;
    int depth = 0;
    std::string error;

    explicit Parser(const std::string& s) : p(s.data()), end(s.data() + s.size()) {}

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }

    bool fail(const char* msg) {
        if (error.empty()) {
            char buf[128];
            std::snprintf(buf, sizeof(buf), "json: %s", msg);
            error = buf;
        }
        return false;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    bool parse_hex4(uint32_t& out) {
        if (end - p < 4) return fail("truncated \\u escape");
        out = 0;
        for (int i = 0; i < 4; ++i) {
            char c = *p++;
            out <<= 4;
            if (c >= '0' && c <= '9') out |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') out |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') out |= static_cast<uint32_t>(c - 'A' + 10);
            else return fail("bad hex digit");
        }
        return true;
    }

    bool parse_string(std::string& out) {
        if (p >= end || *p != '"') return fail("expected string");
        ++p;
        out.clear();
        while (p < end) {
            unsigned char c = static_cast<unsigned char>(*p++);
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= end) return fail("truncated escape");
                char e = *p++;
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800 && cp <= 0xDBFF && end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                            const char* save = p;
                            p += 2;
                            uint32_t lo = 0;
                            if (!parse_hex4(lo)) return false;
                            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                            } else {
                                p = save;
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: return fail("bad escape");
                }
            } else if (c < 0x20) {
                return fail("control character in string");
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
        return fail("unterminated string");
    }

    bool parse_value(Json& out) {
        if (++depth > 64) return fail("nesting too deep");
        skip_ws();
        if (p >= end) return fail("unexpected end");
        bool okv = false;
        switch (*p) {
            case '{': okv = parse_object(out); break;
            case '[': okv = parse_array(out); break;
            case '"': {
                std::string s;
                okv = parse_string(s);
                if (okv) out = Json(std::move(s));
                break;
            }
            case 't':
                if (end - p >= 4 && std::memcmp(p, "true", 4) == 0) { p += 4; out = Json(true); okv = true; }
                else return fail("bad literal");
                break;
            case 'f':
                if (end - p >= 5 && std::memcmp(p, "false", 5) == 0) { p += 5; out = Json(false); okv = true; }
                else return fail("bad literal");
                break;
            case 'n':
                if (end - p >= 4 && std::memcmp(p, "null", 4) == 0) { p += 4; out = Json(); okv = true; }
                else return fail("bad literal");
                break;
            default: okv = parse_number(out); break;
        }
        --depth;
        return okv;
    }

    bool parse_number(Json& out) {
        const char* start = p;
        if (p < end && (*p == '-' || *p == '+')) ++p;
        bool is_float = false;
        while (p < end) {
            char c = *p;
            if (c >= '0' && c <= '9') { ++p; continue; }
            if (c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-') { is_float = true; ++p; continue; }
            break;
        }
        if (p == start) return fail("bad number");
        std::string tmp(start, p);
        char* endp = nullptr;
        if (is_float) {
            double d = std::strtod(tmp.c_str(), &endp);
            out = Json(d);
        } else {
            long long v = std::strtoll(tmp.c_str(), &endp, 10);
            out = Json(static_cast<int64_t>(v));
        }
        if (endp && *endp != '\0') return fail("trailing number garbage");
        return true;
    }

    bool parse_array(Json& out) {
        ++p;  // [
        out = Json::array();
        skip_ws();
        if (p < end && *p == ']') { ++p; return true; }
        while (true) {
            Json v;
            if (!parse_value(v)) return false;
            out.push_back(std::move(v));
            skip_ws();
            if (p >= end) return fail("unterminated array");
            if (*p == ',') { ++p; continue; }
            if (*p == ']') { ++p; return true; }
            return fail("expected , or ]");
        }
    }

    bool parse_object(Json& out) {
        ++p;  // {
        out = Json::object();
        skip_ws();
        if (p < end && *p == '}') { ++p; return true; }
        while (true) {
            skip_ws();
            std::string key;
            if (!parse_string(key)) return false;
            skip_ws();
            if (p >= end || *p != ':') return fail("expected :");
            ++p;
            Json v;
            if (!parse_value(v)) return false;
            out[key] = std::move(v);
            skip_ws();
            if (p >= end) return fail("unterminated object");
            if (*p == ',') { ++p; continue; }
            if (*p == '}') { ++p; return true; }
            return fail("expected , or }");
        }
    }
};

void escape_string(const std::string& s, std::string& out) {
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
}

void append_number(double v, bool is_int, std::string& out) {
    char buf[64];
    if (is_int && std::fabs(v) < 9.0e15) {
        std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(v));
    } else if (!std::isfinite(v)) {
        std::snprintf(buf, sizeof(buf), "null");
    } else if (v == static_cast<double>(static_cast<int64_t>(v)) && std::fabs(v) < 1e15) {
        std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(v));
    } else {
        std::snprintf(buf, sizeof(buf), "%.17g", v);
    }
    out += buf;
}

}  // namespace

const Json& Json::null() {
    return null_node();
}

Json Json::array() {
    Json j;
    j.type_ = Type::Array;
    return j;
}

Json Json::object() {
    Json j;
    j.type_ = Type::Object;
    return j;
}

Json Json::array(std::initializer_list<Json> items) {
    Json j = array();
    for (auto& i : items) j.arr_.push_back(i);
    return j;
}

int64_t Json::as_int(int64_t fallback) const {
    if (type_ != Type::Number) return fallback;
    return static_cast<int64_t>(num_);
}

uint64_t Json::as_uint(uint64_t fallback) const {
    if (type_ != Type::Number || num_ < 0) return fallback;
    return static_cast<uint64_t>(num_);
}

const Json& Json::operator[](size_t i) const {
    if (type_ != Type::Array || i >= arr_.size()) return null_node();
    return arr_[i];
}

Json& Json::operator[](size_t i) {
    if (type_ != Type::Array) type_ = Type::Array;
    if (i >= arr_.size()) arr_.resize(i + 1);
    return arr_[i];
}

void Json::push_back(Json v) {
    if (type_ != Type::Array) type_ = Type::Array;
    arr_.push_back(std::move(v));
}

const Json& Json::operator[](const std::string& key) const {
    if (type_ != Type::Object) return null_node();
    for (auto& kv : obj_)
        if (kv.first == key) return kv.second;
    return null_node();
}

Json& Json::operator[](const std::string& key) {
    if (type_ != Type::Object) type_ = Type::Object;
    for (auto& kv : obj_)
        if (kv.first == key) return kv.second;
    obj_.emplace_back(key, Json());
    return obj_.back().second;
}

bool Json::contains(const std::string& key) const {
    if (type_ != Type::Object) return false;
    for (auto& kv : obj_)
        if (kv.first == key) return true;
    return false;
}

std::string Json::dump(int indent) const {
    std::string out;
    dump_to(out, indent, 0);
    return out;
}

void Json::dump_to(std::string& out, int indent, int depth) const {
    auto newline = [&](int d) {
        if (indent >= 0) {
            out.push_back('\n');
            out.append(static_cast<size_t>(indent) * static_cast<size_t>(d), ' ');
        }
    };
    switch (type_) {
        case Type::Null: out += "null"; break;
        case Type::Bool: out += bool_ ? "true" : "false"; break;
        case Type::Number: append_number(num_, is_int_, out); break;
        case Type::String: escape_string(str_, out); break;
        case Type::Array: {
            if (arr_.empty()) { out += "[]"; break; }
            out.push_back('[');
            for (size_t i = 0; i < arr_.size(); ++i) {
                if (i) out.push_back(',');
                newline(depth + 1);
                arr_[i].dump_to(out, indent, depth + 1);
            }
            newline(depth);
            out.push_back(']');
            break;
        }
        case Type::Object: {
            if (obj_.empty()) { out += "{}"; break; }
            out.push_back('{');
            for (size_t i = 0; i < obj_.size(); ++i) {
                if (i) out.push_back(',');
                newline(depth + 1);
                escape_string(obj_[i].first, out);
                out.push_back(':');
                if (indent >= 0) out.push_back(' ');
                obj_[i].second.dump_to(out, indent, depth + 1);
            }
            newline(depth);
            out.push_back('}');
            break;
        }
    }
}

Result<Json> Json::parse(const std::string& text) {
    Parser ps(text);
    Json root;
    if (!ps.parse_value(root)) return Result<Json>::failure(Code::ParseError, ps.error);
    ps.skip_ws();
    if (ps.p != ps.end) return Result<Json>::failure(Code::ParseError, "json: trailing data");
    return Result<Json>::success(std::move(root));
}

Result<Json> Json::parse_file(const std::string& path) {
    auto text = fs::read_file(path);
    if (!text.ok()) return Result<Json>::failure(text.status);
    return parse(*text);
}

Status Json::write_file(const std::string& path, int indent) const {
    return fs::write_file_atomic(path, dump(indent) + "\n");
}

}  // namespace tn
