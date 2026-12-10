"""Generate a small GGUF checkpoint for manual testing of the TNX pipeline.

The file is a valid GGUF v3 with a Llama-style architecture and two
transformer blocks. It is not a trained model: the weights are a sine sweep.
It exists so that `tegranova tnx pack`, `tegranova inspect` and the Switch
emulator can be exercised without downloading a real checkpoint.

Usage:
    python scripts/make_demo_gguf.py [output.gguf]

The file is written to stdout as JSON so a caller can pick it up.
"""

from __future__ import annotations

import json
import math
import pathlib
import struct
import sys


def tm_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def tm_u32(value: int) -> bytes:
    return struct.pack("<I", value)


def tm_u64(value: int) -> bytes:
    return struct.pack("<Q", value)


def tm_arr_str(items: list[str]) -> bytes:
    out = struct.pack("<Q", len(items))
    for item in items:
        out += tm_str(item)
    return out


def byte_level_tokens() -> list[str]:
    """The GPT-2 byte-level BPE spelling of every byte value.

    The reader expects exactly one token per byte, in the byte order the
    GPT-2 encoder maps to unicode code points 0x21..0x7E, 0xA1..0xAC,
    0xAE..0xFF and the remaining bytes as 0x100+.
    """
    listed = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    code_points = list(listed)
    extra = 0
    for byte in range(256):
        if byte not in listed:
            listed.append(byte)
            code_points.append(256 + extra)
            extra += 1
    spelled = [""] * 256
    for index, byte in enumerate(listed):
        spelled[byte] = chr(code_points[index])
    return spelled


def build(path: pathlib.Path) -> int:
    meta = bytearray()
    kv_count = 0

    def key(name: str) -> None:
        nonlocal kv_count
        kv_count += 1
        meta.extend(tm_str(name))

    def value(kind: int, payload: bytes) -> None:
        meta.extend(tm_u32(kind))
        meta.extend(payload)

    arch = "llama"

    def akey(suffix: str, kind: int, payload: bytes) -> None:
        nonlocal kv_count
        kv_count += 1
        meta.extend(tm_str(f"{arch}.{suffix}"))
        meta.extend(tm_u32(kind))
        meta.extend(payload)

    key("general.architecture")
    value(8, tm_str(arch))
    akey("block_count", 4, tm_u32(2))
    akey("embedding_length", 4, tm_u32(64))
    akey("attention.head_count", 4, tm_u32(4))
    akey("attention.head_count_kv", 4, tm_u32(4))
    akey("feed_forward_length", 4, tm_u32(128))
    akey("context_length", 4, tm_u32(512))
    akey("vocab_size", 4, tm_u32(256))
    akey("attention.key_length", 4, tm_u32(16))
    akey("rope.dimension_count", 4, tm_u32(16))
    key("tokenizer.ggml.model")
    value(8, tm_str("gpt2"))
    tokens = byte_level_tokens()
    key("tokenizer.ggml.tokens")
    value(9, tm_u32(8) + tm_arr_str(tokens))
    key("tokenizer.ggml.token_type")
    value(9, tm_u32(4) + struct.pack("<Q", len(tokens)) + b"".join(struct.pack("<i", 1) for _ in tokens))
    key("tokenizer.ggml.bos_token_id")
    value(4, tm_u32(1))
    key("tokenizer.ggml.eos_token_id")
    value(4, tm_u32(2))
    key("tokenizer.ggml.add_bos_token")
    value(1, b"\x01")

    tensors: list[tuple[str, list[int], int, bytes]] = []

    def add(name: str, dims: list[int], scale: float = 0.1) -> None:
        count = 1
        for d in dims:
            count *= d
        data = bytearray()
        for i in range(count):
            data.extend(struct.pack("<f", scale * math.sin(0.31 * i)))
        tensors.append((name, dims, 0, bytes(data)))

    add("token_embd.weight", [64, 256])
    add("output_norm.weight", [64])
    for layer in range(2):
        add(f"blk.{layer}.attn_norm.weight", [64])
        add(f"blk.{layer}.attn_q.weight", [64, 64])
        add(f"blk.{layer}.attn_k.weight", [64, 64])
        add(f"blk.{layer}.attn_v.weight", [64, 64])
        add(f"blk.{layer}.attn_output.weight", [64, 64])
        add(f"blk.{layer}.ffn_norm.weight", [64])
        add(f"blk.{layer}.ffn_gate.weight", [64, 128])
        add(f"blk.{layer}.ffn_up.weight", [64, 128])
        add(f"blk.{layer}.ffn_down.weight", [128, 64])

    # Tensor offsets are relative to the start of the data section, which is
    # aligned to 32 bytes after the tensor info section.
    offset = 0
    packed = []
    for name, dims, kind, data in tensors:
        packed.append((name, dims, kind, offset, data))
        offset += len(data)
        offset = (offset + 31) // 32 * 32

    out = bytearray()
    out.extend(struct.pack("<I", 0x46554747))
    out.extend(tm_u32(3))
    out.extend(tm_u64(len(packed)))
    out.extend(tm_u64(kv_count))
    out.extend(meta)
    for name, dims, kind, tensor_offset, _data in packed:
        out.extend(tm_str(name))
        out.extend(struct.pack("<I", len(dims)))
        for d in dims:
            out.extend(tm_u64(d))
        out.extend(tm_u32(kind))
        out.extend(tm_u64(tensor_offset))
    # Pad to the 32 byte data alignment, then write the payload.
    while len(out) % 32:
        out.append(0)
    for _name, _dims, _kind, _tensor_offset, data in packed:
        out.extend(data)
        while len(out) % 32:
            out.append(0)
    path.write_bytes(bytes(out))
    return len(out)


def main() -> int:
    target = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "demo.gguf")
    size = build(target)
    print(json.dumps({"file": str(target), "bytes": size}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
