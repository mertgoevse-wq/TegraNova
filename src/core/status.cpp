// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/status.hpp"

namespace tn {

const char* code_name(Code c) {
    switch (c) {
        case Code::Ok: return "ok";
        case Code::InvalidArgument: return "invalid_argument";
        case Code::NotFound: return "not_found";
        case Code::IoError: return "io_error";
        case Code::ParseError: return "parse_error";
        case Code::Unsupported: return "unsupported";
        case Code::OutOfMemory: return "out_of_memory";
        case Code::Cancelled: return "cancelled";
        case Code::Busy: return "busy";
        case Code::Internal: return "internal";
        case Code::Network: return "network";
        case Code::Auth: return "auth";
        case Code::Timeout: return "timeout";
        case Code::Permission: return "permission";
        case Code::Exhausted: return "exhausted";
    }
    return "unknown";
}

}  // namespace tn
