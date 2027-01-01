#!/usr/bin/env python3
"""Unit tests for PopSieve Python I/O (GGUF & Safetensors), bindings, and offline analyzer."""

from __future__ import annotations

import json
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

from popsieve_analyze import _discover_models, analyze_model  # noqa: E402
from popsieve_baselines import (                              # noqa: E402
    OrthogonalHadamard,
    _fwht_blocks_inplace,
    eval_cluster_routing,
    eval_low_rank_svd,
    eval_static_vocab_pruning,
)
from popsieve_io import load_lm_head                        # noqa: E402
from popsieve_lib import PopSieveLib                        # noqa: E402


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
    lib = PopSieveLib()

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

        # 4. End-to-end analyzer on GGUF v2 (unrotated and native C Hadamard) and sharded Safetensors
        res_g = analyze_model(lib, gguf_v2, None, None, "peaked", 8, [1, 10], 7, quick=True, use_hadamard=False)
        assert res_g["V"] == V and res_g["K"] == K and res_g["use_hadamard"] is False and res_g["sweep"][0]["recalls"][1] == 1.0

        res_h = analyze_model(lib, gguf_v2, None, None, "peaked", 8, [1, 10], 7, quick=True, use_hadamard=True)
        assert res_h["V"] == V and res_h["K"] == K and res_h["use_hadamard"] is True
        assert res_h["sweep"][0]["recalls"][1] == 1.0

        # Native C library Hadamard index directly via PopSieveLib (peaked logits + 25x outlier spike)
        with load_lm_head(gguf_v2) as h, lib.build_index(h, weight_bits=1, use_hadamard=True, hadamard_seed=0x12345678) as idx_h:
            assert idx_h.use_hadamard is True
            targets = np.array([13, 277, 519, 987], dtype=np.int32)
            X_spike = 4.0 * W[targets] + rng.standard_normal((4, K)).astype(np.float32) * 0.5
            X_spike[:, 0] = 25.0
            cands = lib.shortlist(idx_h, X_spike, act_bits=3, clip_sigma=3.0, r_per_wave=2)
            assert cands.shape == (4, 2 * idx_h.n_waves)
            _, top_ids = lib.gather_rerank(h, X_spike, cands, k_max=10)
            exact_top1 = np.argmax(X_spike @ W.T, axis=1)
            assert np.all(top_ids[:, 0] == exact_top1), "Native Hadamard C99 top-1 mismatch"

        res_s = analyze_model(lib, idx_path, None, None, "peaked", 8, [1, 10], 7, quick=True)
        assert res_s["V"] == V and res_s["K"] == K and res_s["sweep"][0]["recalls"][1] == 1.0

    print("PASS: test_gguf_safetensors_and_sharding")


def test_hadamard_and_baselines() -> None:
    rng = np.random.default_rng(77)
    # Test power-of-2 (K=128), non-power-of-2 block-Hadamard (K=192=3*64), and butterfly path (K=4096 > 2048)
    for K in (128, 192, 4096):
        n_rows = 32 if K == 4096 else 256
        W = rng.standard_normal((n_rows, K)).astype(np.float32)
        X = rng.standard_normal((4, K)).astype(np.float32)
        # Inject a 20x RMS spike into X[:, 0] to verify genuine outlier flattening (not just permutation)
        X[:, 0] = 20.0
        rot = OrthogonalHadamard(K, seed=99)
        W_r = rot.apply(W)
        X_r = rot.apply(X)
        assert np.allclose(X @ W.T, X_r @ W_r.T, atol=2e-3), f"Orthogonality failed for K={K}"
        max_rms_before = float(np.max(np.abs(X[0])) / np.sqrt(np.mean(X[0] ** 2)))
        max_rms_after = float(np.max(np.abs(X_r[0])) / np.sqrt(np.mean(X_r[0] ** 2)))
        assert max_rms_after < 0.5 * max_rms_before, f"Expected outlier flattening for K={K}: {max_rms_before} -> {max_rms_after}"

    # Verify _fwht_blocks_inplace mutates non-contiguous (Fortran-order) arrays in place
    mat_f = np.asfortranarray(rng.standard_normal((4, 128)).astype(np.float32))
    mat_copy = mat_f.copy()
    _fwht_blocks_inplace(mat_f, 64)
    assert not np.allclose(mat_f, mat_copy), "_fwht_blocks_inplace failed to write back non-contiguous array"

    # Smoke + boundary tests for SVD, cluster routing, and static pruning baselines
    V, K, N = 128, 64, 6
    W = rng.standard_normal((V, K)).astype(np.float32) * 0.2
    X = rng.standard_normal((N, K)).astype(np.float32)
    ref_ids = np.argsort(X @ W.T, axis=1)[:, ::-1][:, :10]
    head_bytes = V * K * 2
    svd = eval_low_rank_svd(W, X, ref_ids, [1, 10], [8, 16], M_cands=32, head_bytes=head_bytes)
    assert len(svd) == 2 and 0.0 <= svd[0]["recalls"][1] <= 1.0
    # Boundary: M_cands > V clamps to V (recall == 1.0), M_cands == 0 returns recall == 0.0
    svd_all = eval_low_rank_svd(W, X, ref_ids, [1, 10], [8], M_cands=V + 20, head_bytes=head_bytes)
    assert svd_all[0]["candidates_m"] == V and svd_all[0]["recalls"][10] == 1.0
    svd_zero = eval_low_rank_svd(W, X, ref_ids, [1, 10], [8], M_cands=0, head_bytes=head_bytes)
    assert svd_zero[0]["candidates_m"] == 0 and svd_zero[0]["recalls"][1] == 0.0

    clu = eval_cluster_routing(W, X, ref_ids, [1, 10], n_clusters=16, target_cand_budgets=[("32", 32)], head_bytes=head_bytes)
    assert len(clu) == 1 and 0.0 <= clu[0]["recalls"][1] <= 1.0
    try:
        eval_cluster_routing(W, X, ref_ids, [1], n_clusters=V + 1, target_cand_budgets=[("32", 32)], head_bytes=head_bytes)
        raise AssertionError("Expected ValueError for n_clusters > V")
    except ValueError:
        pass

    stp = eval_static_vocab_pruning(V, ref_ids, [1, 10], head_bytes=head_bytes, vocab_sizes=(32, 64))
    assert len(stp) == 2 and 0.0 <= stp[0]["recalls"][1] <= 1.0
    print("PASS: test_hadamard_and_baselines")


if __name__ == "__main__":
    test_gguf_safetensors_and_sharding()
    test_hadamard_and_baselines()
