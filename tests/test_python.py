#!/usr/bin/env python3
"""Unit tests for VSpark Python I/O (GGUF & Safetensors), bindings, and offline analyzer."""

from __future__ import annotations

import json
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

from vspark_analyze import _discover_models, analyze_model  # noqa: E402
from vspark_io import load_lm_head                          # noqa: E402
from vspark_lib import VSparkLib                            # noqa: E402


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _write_gguf(
    path: Path,
    tensors: list[tuple[str, np.ndarray, int]],
    meta_str: dict[str, str] | None = None,
    meta_u32: dict[str, int] | None = None,
    version: int = 3,
) -> None:
    """Write a valid GGUF v2/v3 file with arbitrary F32/F16 tensors."""
    meta_str = meta_str or {}
    meta_u32 = meta_u32 or {}
    n_kv = len(meta_str) + len(meta_u32)

    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", version, len(tensors), n_kv)
    for k, v in meta_str.items():
        buf += _pack_gguf_str(k) + struct.pack("<I", 8) + _pack_gguf_str(v)
    for k, v in meta_u32.items():
        buf += _pack_gguf_str(k) + struct.pack("<II", 4, v)

    blobs = []
    rel_off = 0
    for name, arr, ggml_type in tensors:
        raw = np.ascontiguousarray(arr).tobytes()
        # GGUF stores dims reversed (ne[0] = inner dim)
        dims = list(reversed(arr.shape))
        buf += _pack_gguf_str(name)
        buf += struct.pack("<I", len(dims))
        buf += struct.pack(f"<{len(dims)}Q", *dims)
        buf += struct.pack("<IQ", ggml_type, rel_off)
        pad = (-len(raw)) % 32
        blobs.append(raw + b"\x00" * pad)
        rel_off += len(raw) + pad

    rem = len(buf) % 32
    if rem:
        buf += b"\x00" * (32 - rem)
    for b in blobs:
        buf += b
    path.write_bytes(bytes(buf))


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    header = {}
    blobs = []
    off = 0
    for name, (dt_str, arr) in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        header[name] = {
            "dtype": dt_str,
            "shape": list(arr.shape),
            "data_offsets": [off, off + len(raw)],
        }
        blobs.append(raw)
        off += len(raw)
    hb = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + b"".join(blobs))


def test_gguf_safetensors_and_sharding() -> None:
    rng = np.random.default_rng(123)
    V, K = 1024, 256
    W = rng.standard_normal((V, K)).astype(np.float32) * 0.25
    lib = VSparkLib()

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)

        # 1. Single GGUF v2 + MoE active-bytes check
        gguf_v2 = tdp / "moe_v2.gguf"
        exps = np.zeros((8, 64, 64), dtype=np.float32)
        embd = np.zeros((V, K), dtype=np.float32)
        _write_gguf(
            gguf_v2,
            [
                ("output.weight", W, 0),
                ("token_embd.weight", embd, 0),
                ("blk.0.ffn_down_exps.weight", exps, 0),
            ],
            meta_str={"general.architecture": "qwen4exp", "general.name": "synth-moe"},
            meta_u32={"qwen4exp.expert_count": 8, "qwen4exp.expert_used_count": 2},
            version=2,
        )
        with load_lm_head(gguf_v2) as h:
            assert h.V == V and h.K == K and h.dtype_name == "F32"
            # token_embd excluded, experts scaled by 2/8
            exp_active = W.nbytes + int(exps.nbytes * (2 / 8))
            assert h.active_model_bytes_est == exp_active
            rows = lib.dequant_rows(h, np.array([0, 17, V - 1], dtype=np.int32))
            assert np.allclose(rows, W[[0, 17, V - 1]], atol=1e-6)

            # Check gather_rerank rejects mismatched cand_ids row count cleanly
            X_2 = rng.standard_normal((2, K)).astype(np.float32)
            bad_cands = np.zeros((1, 8), dtype=np.int32)
            try:
                lib.gather_rerank(h, X_2, bad_cands, k_max=2)
                raise AssertionError("Expected RuntimeError on mismatched cand_ids rows")
            except RuntimeError as e:
                assert "SHAPE" in str(e)

        # 2. Multi-shard GGUF + >= 10 shard discovery check
        shard_dir = tdp / "shards"
        shard_dir.mkdir()
        s1 = shard_dir / "big-00001-of-00002.gguf"
        s2 = shard_dir / "big-00002-of-00002.gguf"
        _write_gguf(s1, [("output.weight", W, 0)], meta_str={"general.architecture": "llama"})
        _write_gguf(s2, [("blk.0.attn_q.weight", np.zeros((64, 64), dtype=np.float32), 0)])
        with load_lm_head(s1) as h:
            assert h.total_model_bytes == W.nbytes + 64 * 64 * 4

        # Create dummy >=10 shard names and a non-split "-0000" filename to verify _discover_models
        disc_dir = tdp / "discover"
        disc_dir.mkdir()
        for i in range(1, 12):
            (disc_dir / f"model-{i:05d}-of-00011.gguf").write_bytes(b"")
        (disc_dir / "ckpt-0000.gguf").write_bytes(b"")
        (disc_dir / "foo-mmproj-F16.gguf").write_bytes(b"")
        (disc_dir / "standalone.safetensors").write_bytes(b"")
        discovered = [p.name for p in _discover_models([str(disc_dir)])]
        assert "model-00001-of-00011.gguf" in discovered
        assert "model-00010-of-00011.gguf" not in discovered
        assert "model-00011-of-00011.gguf" not in discovered
        assert "ckpt-0000.gguf" in discovered
        assert "foo-mmproj-F16.gguf" not in discovered
        assert "standalone.safetensors" in discovered

        # 3. Sharded Safetensors (.index.json) + standalone Safetensors + truncated file rejection
        st_dir = tdp / "st_sharded"
        st_dir.mkdir()
        _write_safetensors(st_dir / "model-00001-of-00002.safetensors", {"lm_head.weight": ("F16", W.astype(np.float16))})
        _write_safetensors(st_dir / "model-00002-of-00002.safetensors", {"layer.weight": ("F16", np.zeros((64, 64), dtype=np.float16))})
        idx_path = st_dir / "model.safetensors.index.json"
        idx_path.write_text(json.dumps({
            "weight_map": {
                "lm_head.weight": "model-00001-of-00002.safetensors",
                "layer.weight": "model-00002-of-00002.safetensors",
            }
        }), encoding="utf-8")
        # _discover_models should return ONLY the index.json, not its covered shards
        st_disc = [p.name for p in _discover_models([str(st_dir)])]
        assert st_disc == ["model.safetensors.index.json"], f"Unexpected st_disc: {st_disc}"

        with load_lm_head(idx_path) as h:
            assert h.V == V and h.K == K and h.dtype_name == "F16"
            rows = lib.dequant_rows(h, np.array([0, 42, V - 1], dtype=np.int32))
            assert np.allclose(rows, W.astype(np.float16)[[0, 42, V - 1]].astype(np.float32), atol=1e-3)

        # Truncated Safetensors must raise ValueError cleanly (no OOB read)
        trunc = tdp / "truncated.safetensors"
        raw_ok = (st_dir / "model-00001-of-00002.safetensors").read_bytes()
        trunc.write_bytes(raw_ok[:-64])
        try:
            with load_lm_head(trunc):
                raise AssertionError("Expected ValueError on truncated safetensors")
        except ValueError:
            pass

        # 4. End-to-end analyzer on GGUF v2 and sharded Safetensors
        res_g = analyze_model(lib, gguf_v2, None, None, "peaked", 8, [1, 10], 7, quick=True)
        assert res_g["V"] == V and res_g["K"] == K and res_g["sweep"][0]["recalls"][1] == 1.0

        res_s = analyze_model(lib, idx_path, None, None, "peaked", 8, [1, 10], 7, quick=True)
        assert res_s["V"] == V and res_s["K"] == K and res_s["sweep"][0]["recalls"][1] == 1.0

    print("PASS: test_gguf_safetensors_and_sharding")


if __name__ == "__main__":
    test_gguf_safetensors_and_sharding()
