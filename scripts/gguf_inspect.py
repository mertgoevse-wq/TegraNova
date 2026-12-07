#!/usr/bin/env python3
"""Independent GGUF inspector used to cross-check TegraNova's C++ reader.

Usage: py -3 scripts/gguf_inspect.py FILE [--tensors] [--metadata]
"""
import struct
import sys

TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
    9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
    15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
    20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16",
    26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16",
}
BLOCK = {"F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "Q4_0": (32, 18), "Q4_1": (32, 20),
         "Q5_0": (32, 22), "Q5_1": (32, 24), "Q8_0": (32, 34), "Q8_1": (32, 36),
         "Q2_K": (256, 84), "Q3_K": (256, 110), "Q4_K": (256, 144), "Q5_K": (256, 176),
         "Q6_K": (256, 210), "Q8_K": (256, 292)}


class Reader:
    def __init__(self, path):
        self.f = open(path, "rb")  # noqa: SIM115 - closed in main()
        self.f.seek(0, 2)
        self.size = self.f.tell()
        self.f.seek(0)

    def read(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError("truncated")
        return b

    def u32(self):
        return struct.unpack("<I", self.read(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.read(8))[0]

    def string(self):
        n = self.u64()
        return self.read(n).decode("utf-8", "replace")


def read_value(r, vtype):
    if vtype == 0: return r.read(1)[0]
    if vtype == 1: return struct.unpack("<b", r.read(1))[0]
    if vtype == 2: return struct.unpack("<H", r.read(2))[0]
    if vtype == 3: return struct.unpack("<h", r.read(2))[0]
    if vtype == 4: return r.u32()
    if vtype == 5: return struct.unpack("<i", r.read(4))[0]
    if vtype == 6: return struct.unpack("<f", r.read(4))[0]
    if vtype == 7: return r.read(1)[0] != 0
    if vtype == 8: return r.string()
    if vtype == 9:
        etype = r.u32(); count = r.u64()
        return [read_value(r, etype) for _ in range(count)]
    if vtype == 10: return r.u64()
    if vtype == 11: return struct.unpack("<q", r.read(8))[0]
    if vtype == 12: return struct.unpack("<d", r.read(8))[0]
    raise ValueError(f"bad value type {vtype}")


def main():
    path = sys.argv[1]
    show_tensors = "--tensors" in sys.argv
    show_meta = "--metadata" in sys.argv
    r = Reader(path)
    try:
        dump(r, path, show_tensors, show_meta)
    finally:
        r.f.close()


def dump(r, path, show_tensors, show_meta):
    magic = r.read(4)
    assert magic == b"GGUF", magic
    version = r.u32(); n_tensors = r.u64(); n_kv = r.u64()
    kv = {}
    for _ in range(n_kv):
        key = r.string(); vtype = r.u32(); kv[key] = (vtype, read_value(r, vtype))
    align = kv.get("general.alignment", (4, 32))[1]
    tensors = []
    for _ in range(n_tensors):
        name = r.string(); nd = r.u32(); dims = [r.u64() for _ in range(nd)]
        ttype = TYPES.get(r.u32(), "?"); off = r.u64()
        tensors.append((name, dims, ttype, off))
    pos = r.f.tell()
    data_off = (pos + align - 1) // align * align
    print(f"file={path} version={version} tensors={n_tensors} kv={n_kv} align={align} data_off={data_off} size={r.size}")
    for key in ("general.architecture", "general.name", "llama.context_length", "llama.embedding_length",
                "llama.block_count", "llama.attention.head_count", "llama.attention.head_count_kv",
                "llama.rope.freq_base", "tokenizer.ggml.model", "tokenizer.ggml.bos_token_id",
                "tokenizer.ggml.eos_token_id", "tokenizer.ggml.add_bos_token"):
        if key in kv:
            v = kv[key][1]
            if isinstance(v, list) and len(v) > 8:
                v = f"[{len(v)} items]"
            print(f"  {key} = {v}")
    hist = {}
    for name, dims, ttype, off in tensors:
        hist[ttype] = hist.get(ttype, 0) + 1
    print("  type histogram:", dict(sorted(hist.items())))
    if show_tensors:
        for name, dims, ttype, off in tensors:
            bs, _ = BLOCK.get(ttype, (1, 0))
            n = 1
            for d in dims:
                n *= d
            ok = "aligned" if dims and dims[0] % bs == 0 else "ROW_NOT_BLOCK_ALIGNED"
            print(f"  {name:48s} {dims!s:20} {ttype:6s} off={off:<10d} ne0%blk={dims[0] % bs if dims else '-'} {ok if bs > 1 else ''}")
    if show_meta:
        for key, (vtype, v) in sorted(kv.items()):
            if isinstance(v, list) and len(v) > 8:
                v = f"[{len(v)} items]"
            if isinstance(v, str) and len(v) > 120:
                v = v[:120] + "..."
            print(f"  {key} = {v}")


if __name__ == "__main__":
    main()
