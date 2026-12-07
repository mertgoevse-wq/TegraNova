// Minimal dependency-free JSON DOM + parser + serialiser.
// Used for settings, diagnostics, provider API responses and the task ledger.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "tn/status.hpp"

namespace tn {

class Json {
public:
    enum class Type { Null, Bool, Number, String, Array, Object };

    Json() = default;
    Json(std::nullptr_t) {}
    Json(bool v) : type_(Type::Bool), bool_(v) {}
    Json(int v) : type_(Type::Number), is_int_(true), num_(static_cast<double>(v)) {}
    Json(int64_t v) : type_(Type::Number), is_int_(true), num_(static_cast<double>(v)) {}
    Json(uint32_t v) : type_(Type::Number), is_int_(true), num_(static_cast<double>(v)) {}
    Json(uint64_t v) : type_(Type::Number), is_int_(true), num_(static_cast<double>(v)) {}
    Json(double v) : type_(Type::Number), num_(v) {}
    Json(const char* v) : type_(Type::String), str_(v) {}
    Json(std::string v) : type_(Type::String), str_(std::move(v)) {}

    static Json array();
    static Json object();
    static Json array(std::initializer_list<Json> items);

    Type type() const { return type_; }
    bool is_null() const { return type_ == Type::Null; }
    bool is_bool() const { return type_ == Type::Bool; }
    bool is_number() const { return type_ == Type::Number; }
    bool is_string() const { return type_ == Type::String; }
    bool is_array() const { return type_ == Type::Array; }
    bool is_object() const { return type_ == Type::Object; }
    bool is_integer() const { return type_ == Type::Number && is_int_; }

    bool as_bool(bool fallback = false) const { return type_ == Type::Bool ? bool_ : fallback; }
    double as_double(double fallback = 0.0) const { return type_ == Type::Number ? num_ : fallback; }
    int64_t as_int(int64_t fallback = 0) const;
    uint64_t as_uint(uint64_t fallback = 0) const;
    const std::string& as_string() const { return str_; }
    std::string as_string(const std::string& fallback) const {
        return type_ == Type::String ? str_ : fallback;
    }

    // Array access
    size_t size() const { return type_ == Type::Array ? arr_.size() : obj_.size(); }
    const Json& operator[](size_t i) const;
    Json& operator[](size_t i);
    void push_back(Json v);

    // Object access. Missing keys return a shared null node.
    const Json& operator[](const std::string& key) const;
    Json& operator[](const std::string& key);  // inserts null if missing
    bool contains(const std::string& key) const;
    const std::vector<std::pair<std::string, Json>>& members() const { return obj_; }

    std::string dump(int indent = -1) const;
    void dump_to(std::string& out, int indent, int depth) const;

    static Result<Json> parse(const std::string& text);
    static Result<Json> parse_file(const std::string& path);
    Status write_file(const std::string& path, int indent = 2) const;

    static const Json& null();

private:
    Type type_ = Type::Null;
    bool bool_ = false;
    bool is_int_ = false;
    double num_ = 0.0;
    std::string str_;
    std::vector<Json> arr_;
    std::vector<std::pair<std::string, Json>> obj_;
};

}  // namespace tn
