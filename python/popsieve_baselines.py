#!/usr/bin/env python3
"""PopSieve Literature Baselines & Fast Walsh-Hadamard Rotation Evaluator.

Compares PopSieve (unrotated & Hadamard-rotated 1b/2b) on real pre-LM-head activations against:
  1. Fast Walsh-Hadamard Rotation (RaBitQ / QJL style): 1b & 2b rotated vs unrotated
  2. Byte-matched Low-Rank Stage-1 (SpecVocab / SVD-Softmax / HiRE-LR style, FP16 factors)
  3. Cluster-Centroid Routing (vLLM Hierarchical LM Head style, k-means over LM-head rows)
  4. Static Vocab Pruning (VocabTrim / FR-Spec style, BPE-rank frequency cutoffs 16k/32k/64k)
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

from popsieve_analyze import _compute_recalls  # noqa: E402
from popsieve_io import LoadedHead, load_lm_head  # noqa: E402
from popsieve_lib import PopSieveLib, _PopSieveConfig, _PopSieveIndex, _PopSieveTensor, POPSIEVE_DTYPE_F32  # noqa: E402


def _load_fast_ops():
    p = os.environ.get("POPSIEVE_FAST_OPS")
    if not p or not Path(p).exists():
        return None
    lib = ctypes.CDLL(p)
    lib.sgemm_nt.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.sgemm_nt.restype = None
    lib.fwht_blocks.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int]
    lib.fwht_blocks.restype = None
    return lib


_FAST_OPS = _load_fast_ops()


def _matmul_nt(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Compute A[M, K] @ B[N, K].T -> C[M, N] in float32."""
    A_c = np.ascontiguousarray(A, dtype=np.float32)
    B_c = np.ascontiguousarray(B, dtype=np.float32)
    if _FAST_OPS is not None:
        M, K = A_c.shape
        N, K2 = B_c.shape
        assert K == K2
        C = np.empty((M, N), dtype=np.float32)
        _FAST_OPS.sgemm_nt(A_c.ctypes.data, B_c.ctypes.data, C.ctypes.data, M, N, K)
        return C
    return A_c @ B_c.T


# ---- Fast Walsh-Hadamard Transform (exact orthogonal, any K divisible by power-of-2 block B) ----

def _hadamard_matrix(n: int) -> np.ndarray:
    """Build exact orthonormal Sylvester Hadamard matrix H_n (n power of 2, H_n @ H_n.T = I)."""
    H = np.array([[1.0]], dtype=np.float32)
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return (H / np.sqrt(float(n))).astype(np.float32)


def _fwht_blocks_inplace(mat: np.ndarray, block: int) -> None:
    """Apply orthonormal FWHT of size `block` (power of 2) along last dim."""
    if _FAST_OPS is not None:
        flat = np.ascontiguousarray(mat, dtype=np.float32).reshape(-1, block)
        _FAST_OPS.fwht_blocks(flat.ctypes.data, flat.shape[0], block)
        if flat.ctypes.data != mat.ctypes.data:
            mat[...] = flat.reshape(mat.shape)
        return
    orig_shape = mat.shape
    if block <= 2048:
        H = _hadamard_matrix(block)
        flat = mat.reshape(-1, block)
        for r0 in range(0, flat.shape[0], 16384):
            r1 = min(r0 + 16384, flat.shape[0])
            flat[r0:r1] = flat[r0:r1] @ H
        if not np.shares_memory(flat, mat):
            mat[...] = flat.reshape(orig_shape)
        return
    x = mat.reshape(-1, block)
    h = 1
    while h < block:
        x = x.reshape(-1, block // (2 * h), 2, h)
        a = x[:, :, 0, :].copy()
        b = x[:, :, 1, :]
        x[:, :, 0, :] = a + b
        x[:, :, 1, :] = a - b
        h *= 2
    mat[...] = x.reshape(orig_shape) * np.float32(1.0 / np.sqrt(float(block)))


class OrthogonalHadamard:
    """Exact orthogonal randomized Walsh-Hadamard rotation Q (Q^T Q = I).

    - When K is a power of 2 (e.g. 2048): single full-dimension FWHT(D1 * v).
    - Otherwise (e.g. 2304 = 9 * 256): 2-round randomized block-Hadamard
      FWHT_B(D2 * FWHT_B(D1 * v)[perm]) which is strictly orthogonal and mixes
      coordinates across blocks with zero dimension padding (meaningful mixing
      requires a nontrivial power-of-2 factor dividing K).
    """

    def __init__(self, K: int, seed: int = 1337):
        if K <= 0:
            raise ValueError(f"K must be > 0, got {K}")
        self.K = K
        # Largest power of 2 dividing K, capped at 8192 to match C99/HIP 32 KiB GPU LDS limit
        block = K & -K
        while block > 8192:
            block >>= 1
        self.block = block
        self.two_round = (block < K)
        rng = np.random.default_rng(seed)
        self.d1 = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=K)
        if self.two_round:
            self.perm = rng.permutation(K).astype(np.int64)
            self.d2 = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=K)
        else:
            self.perm = None
            self.d2 = None

    def apply(self, mat: np.ndarray) -> np.ndarray:
        """Apply Q to each row of mat [..., K], returning a new contiguous float32 array."""
        if mat.shape[-1] != self.K:
            raise ValueError(f"Expected last dim K={self.K}, got shape {mat.shape}")
        out = np.ascontiguousarray(mat, dtype=np.float32) * self.d1
        _fwht_blocks_inplace(out, self.block)
        if self.two_round:
            out = np.ascontiguousarray(out[..., self.perm]) * self.d2
            _fwht_blocks_inplace(out, self.block)
        return out


def _dequant_full_head_f32(lib: PopSieveLib, head: LoadedHead, chunk: int = 16384) -> np.ndarray:
    W = np.empty((head.V, head.K), dtype=np.float32)
    for r0 in range(0, head.V, chunk):
        r1 = min(r0 + chunk, head.V)
        ids = np.arange(r0, r1, dtype=np.int32)
        W[r0:r1] = lib.dequant_rows(head, ids)
    return W


def _build_index_from_f32(lib: PopSieveLib, W_f32: np.ndarray, weight_bits: int):
    from popsieve_lib import IndexHandle
    W_c = np.ascontiguousarray(W_f32, dtype=np.float32)
    V, K = W_c.shape
    t_w = _PopSieveTensor(ctypes.c_void_p(int(W_c.ctypes.data)), POPSIEVE_DTYPE_F32, V, K, 0)
    cfg = _PopSieveConfig(
        weight_bits=weight_bits, tile_rows=256, v_limit=0,
        two_bit_tau_ratio=1.2302, use_hadamard=0, hadamard_seed=0,
    )
    c_idx = _PopSieveIndex()
    rc = lib._cdll.popsieve_build_index(ctypes.byref(t_w), ctypes.byref(cfg), ctypes.byref(c_idx))
    lib._check(rc, "build_index(f32)")
    return IndexHandle(lib, c_idx)


# ---- Baseline 1: Low-Rank Stage-1 (SpecVocab / SVD-Softmax / HiRE-LR) ----

def eval_low_rank_svd(
    W: np.ndarray,
    X: np.ndarray,
    ref_ids: np.ndarray,
    k_values: Sequence[int],
    ranks: Sequence[int],
    M_cands: int,
    head_bytes: int,
    seed: int = 42,
) -> List[Dict]:
    """Randomized SVD (Halko-Martinsson-Tropp, 2 power iterations) + FP16 factor storage."""
    V, K = W.shape
    if not ranks or any(r < 1 or r > K for r in ranks):
        raise ValueError(f"All SVD ranks must be in [1, K={K}], got {ranks}")
    if M_cands < 0:
        raise ValueError(f"M_cands must be >= 0, got {M_cands}")
    m_eff = min(M_cands, V)
    max_r = max(ranks)
    oversample = 16
    q_dim = min(max_r + oversample, K)

    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    # Sketch on right: Y = W @ Omega  [V, q_dim]
    Omega_T = rng.standard_normal((q_dim, K)).astype(np.float32)
    Y = _matmul_nt(W, Omega_T)
    # 2 power iterations for accurate top singular subspace
    for _ in range(2):
        # Z = W.T @ Y = (Y.T @ W).T  -> compute via chunked _matmul_nt or BLAS
        # Compute Z[K, q_dim] by transposing W chunks? Even faster: Z = W.T @ Y via small chunks
        Z = np.zeros((K, q_dim), dtype=np.float32)
        for r0 in range(0, V, 16384):
            r1 = min(r0 + 16384, V)
            # (W_chunk.T)[K, bs] @ (Y_chunk.T)[q_dim, bs].T
            Z += _matmul_nt(W[r0:r1].T, Y[r0:r1].T)
        Q_k, _ = np.linalg.qr(Z, mode="reduced")  # [K, q_dim]
        Y = _matmul_nt(W, Q_k.T)  # [V, q_dim]
    G = _matmul_nt(Y.T, Y.T)  # [q_dim, q_dim]
    eigvals, eigvecs = np.linalg.eigh(G)
    order = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, order]
    Vr = (Q_k @ eigvecs).astype(np.float32)  # [K, q_dim]
    A_full = _matmul_nt(Y, eigvecs.T)  # [V, q_dim]
    dt_svd = time.perf_counter() - t0

    row_bytes = head_bytes / float(V)
    mib = 1024.0 * 1024.0
    results = []
    for r in ranks:
        A_r = A_full[:, :r].astype(np.float16).astype(np.float32)
        B_r = Vr[:, :r].astype(np.float16).astype(np.float32)
        X_proj = _matmul_nt(X, B_r.T)  # [N, r]
        scores = _matmul_nt(X_proj, A_r)  # [N, V]
        # Global top-m_eff selection (stronger than PopSieve's lock-free per-wave top-2)
        if m_eff == 0:
            top_m = np.empty((X.shape[0], 0), dtype=np.int32)
        elif m_eff >= V:
            top_m = np.broadcast_to(np.arange(V, dtype=np.int32), (X.shape[0], V))
        else:
            top_m = np.argpartition(scores, -m_eff, axis=1)[:, -m_eff:]
        rec = _compute_recalls(top_m, ref_ids, k_values)

        s1_bytes = (V * r + r * K) * 2  # FP16 factors
        s2_bytes = m_eff * row_bytes
        results.append({
            "method": f"SVD-FP16 (rank={r})",
            "rank": r,
            "candidates_m": m_eff,
            "stage1_mib": round(s1_bytes / mib, 2),
            "stage2_mib": round(s2_bytes / mib, 2),
            "total_step_mib": round((s1_bytes + s2_bytes) / mib, 2),
            "head_bw_speedup": round(head_bytes / max(s1_bytes + s2_bytes, 1.0), 2),
            "recalls": {k: round(v, 4) for k, v in rec.items()},
            "build_sec": round(dt_svd, 2),
        })
    return results


# ---- Baseline 2: Cluster-Centroid Routing (vLLM Hierarchical LM Head) ----

def _sum_by_label(W_chunk: np.ndarray, labels: np.ndarray, n_clusters: int) -> Tuple[np.ndarray, np.ndarray]:
    """Fast vectorized cluster summation using argsort + add.reduceat (100x faster than np.add.at)."""
    counts = np.bincount(labels, minlength=n_clusters)
    sums = np.zeros((n_clusters, W_chunk.shape[1]), dtype=np.float32)
    order = np.argsort(labels, kind="mergesort")
    sorted_labels = labels[order]
    uniq, first_idx = np.unique(sorted_labels, return_index=True)
    if uniq.size > 0:
        sums[uniq] = np.add.reduceat(W_chunk[order], first_idx, axis=0)
    return sums, counts


def eval_cluster_routing(
    W: np.ndarray,
    X: np.ndarray,
    ref_ids: np.ndarray,
    k_values: Sequence[int],
    n_clusters: int,
    target_cand_budgets: Sequence[Tuple[str, int]],
    head_bytes: int,
    seed: int = 42,
) -> List[Dict]:
    """Subsampled spherical k-means clustering over LM-head rows -> top-C_sel cluster routing."""
    V, K = W.shape
    if n_clusters <= 0 or n_clusters > V:
        raise ValueError(f"n_clusters must be in [1, V={V}], got {n_clusters}")
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    # L2-normalize copy for cosine/spherical k-means (standard for MIPS / LM-head clustering)
    norms = np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-8)
    W_unit = W / norms

    init_idx = rng.choice(V, size=n_clusters, replace=False)
    centroids = W_unit[init_idx].copy()  # [C, K]

    # 12 mini-batch EM steps (batch 32,768 rows) for fast, high-quality centroids
    batch_sz = min(32768, V)
    for _ in range(12):
        idx = rng.choice(V, size=batch_sz, replace=False)
        wb = W_unit[idx]
        assign = np.argmax(_matmul_nt(wb, centroids), axis=1)
        new_c, counts = _sum_by_label(wb, assign, n_clusters)
        non_empty = counts > 0
        centroids[non_empty] = new_c[non_empty]
        c_norms = np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-8)
        centroids /= c_norms

    # Final assignment of all V rows (in chunks) and unnormalized mean centroids for inner-product routing
    labels = np.empty(V, dtype=np.int32)
    ip_centroids = np.zeros((n_clusters, K), dtype=np.float32)
    counts = np.zeros(n_clusters, dtype=np.int64)
    for r0 in range(0, V, 32768):
        r1 = min(r0 + 32768, V)
        lbl = np.argmax(_matmul_nt(W_unit[r0:r1], centroids), axis=1)
        labels[r0:r1] = lbl
        csum, ccnt = _sum_by_label(W[r0:r1], lbl, n_clusters)
        ip_centroids += csum
        counts += ccnt
    non_empty = counts > 0
    ip_centroids[non_empty] /= counts[non_empty, None].astype(np.float32)

    # Group member token IDs per cluster
    order = np.argsort(labels, kind="stable")
    offsets = np.zeros(n_clusters + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    dt_km = time.perf_counter() - t0

    # Score centroids for all queries: [N, C]
    c_scores = X @ ip_centroids.T
    c_rank = np.argsort(c_scores, axis=1)[:, ::-1]  # descending clusters per query

    row_bytes = head_bytes / float(V)
    s1_bytes = n_clusters * K * 2  # FP16 centroids
    mib = 1024.0 * 1024.0
    N = X.shape[0]
    results = []

    for label_str, m_budget in target_cand_budgets:
        # Select top clusters until reaching ~m_budget candidates per query
        actual_m_list = []
        cand_sets = []
        for i in range(N):
            picked = []
            tot = 0
            for cid in c_rank[i]:
                s, e = offsets[cid], offsets[cid + 1]
                if e > s:
                    picked.append(order[s:e])
                    tot += int(e - s)
                    if tot >= m_budget:
                        break
            arr = np.concatenate(picked) if picked else np.empty(0, dtype=np.int32)
            actual_m_list.append(len(arr))
            cand_sets.append(set(int(x) for x in arr))

        rec = {}
        for k in k_values:
            if k <= 0 or k > ref_ids.shape[1]:
                continue
            hits = 0
            for i in range(N):
                cs = cand_sets[i]
                for j in range(k):
                    tid = int(ref_ids[i, j])
                    if tid >= 0 and tid in cs:
                        hits += 1
            rec[k] = round(hits / float(N * k), 4)

        mean_m = float(np.mean(actual_m_list))
        s2_bytes = mean_m * row_bytes
        results.append({
            "method": f"Cluster-kMeans (C={n_clusters}, {label_str})",
            "n_clusters": n_clusters,
            "mean_candidates_m": round(mean_m, 1),
            "shortlist_pct": round(100.0 * mean_m / float(V), 2),
            "stage1_mib": round(s1_bytes / mib, 2),
            "stage2_mib": round(s2_bytes / mib, 2),
            "total_step_mib": round((s1_bytes + s2_bytes) / mib, 2),
            "head_bw_speedup": round(head_bytes / max(s1_bytes + s2_bytes, 1.0), 2),
            "recalls": rec,
            "build_sec": round(dt_km, 2),
        })
    return results


# ---- Baseline 3: Static Vocab Pruning (VocabTrim / FR-Spec / d2t style) ----

def eval_static_vocab_pruning(
    V: int,
    ref_ids: np.ndarray,
    k_values: Sequence[int],
    head_bytes: int,
    vocab_sizes: Sequence[int] = (16384, 32768, 65536),
) -> List[Dict]:
    """Evaluate static BPE-merge-order prefix vocab subsets (id < V_sub).

    Note: Standard BPE tokenizers (Qwen4 / Inkling-2) assign lower token IDs to
    earlier merges / higher corpus frequency. This measures exact recall ceiling
    (OOV misses on rare/code/JSON tokens outside the pruned subset).
    """
    N = ref_ids.shape[0]
    row_bytes = head_bytes / float(V)
    mib = 1024.0 * 1024.0
    results = []
    for vs in vocab_sizes:
        if vs >= V:
            continue
        rec = {}
        for k in k_values:
            if k <= 0 or k > ref_ids.shape[1]:
                continue
            sl = ref_ids[:, :k]
            hits = int(np.sum((sl >= 0) & (sl < vs)))
            rec[k] = round(hits / float(N * k), 4)
        step_bytes = vs * row_bytes
        results.append({
            "method": f"Static-BPE-Prefix (V_sub={vs//1024}k)",
            "v_sub": vs,
            "vocab_pct": round(100.0 * vs / float(V), 1),
            "total_step_mib": round(step_bytes / mib, 2),
            "head_bw_speedup": round(head_bytes / max(step_bytes, 1.0), 2),
            "recalls": rec,
        })
    return results


def run_study(model_path: Path, act_path: Path, out_json: Optional[Path], k_values: Sequence[int]) -> Dict:
    lib = PopSieveLib()
    X = np.load(act_path).astype(np.float32)
    N = X.shape[0]
    k_max = max(k_values)

    with load_lm_head(model_path) as head:
        V, K = head.V, head.K
        print(f"\n======================================================================")
        print(f"Model: {head.model_name} | {head.tensor_name} [{V:,} x {K:,}] {head.dtype_name} ({head.head_bytes/1048576:.1f} MiB)")
        print(f"Activations: {act_path.name} (N={N})")
        print(f"======================================================================")

        # Exact ground truth
        _, ref_ids = lib.full_gemv_topk(head, X, k_max=k_max)

        # Dequantize full head once for Hadamard rotation, SVD, and k-means
        t_dq = time.perf_counter()
        W_f32 = _dequant_full_head_f32(lib, head)
        print(f"Dequantized W to F32 in {time.perf_counter() - t_dq:.2f}s")

        # 1. Fast Walsh-Hadamard Rotation stats & PopSieve unrotated vs rotated
        rot = OrthogonalHadamard(K, seed=1337)
        t_rot = time.perf_counter()
        W_rot = rot.apply(W_f32)
        X_rot = rot.apply(X)
        dt_rot = time.perf_counter() - t_rot

        # Verify orthogonality sanity across 5 rows
        for r_chk in range(min(5, V)):
            dot_orig = float(np.dot(W_f32[r_chk], X[0]))
            dot_rot = float(np.dot(W_rot[r_chk], X_rot[0]))
            assert abs(dot_orig - dot_rot) < 1e-3 * (1.0 + abs(dot_orig)), f"Hadamard dot mismatch: {dot_orig} vs {dot_rot}"

        rms_orig = np.sqrt(np.mean(X * X, axis=1))
        rms_rot = np.sqrt(np.mean(X_rot * X_rot, axis=1))
        out_orig = np.median(np.max(np.abs(X), axis=1) / np.maximum(rms_orig, 1e-8))
        out_rot = np.median(np.max(np.abs(X_rot), axis=1) / np.maximum(rms_rot, 1e-8))
        print(f"Hadamard rotation (block={rot.block}, 2-round={rot.two_round}) in {dt_rot:.2f}s | X median max/rms: {out_orig:.2f}x -> {out_rot:.2f}x")

        popsieve_rows = []
        row_bytes = head.head_bytes / float(V)
        mib = 1024.0 * 1024.0

        with (
            lib.build_index(head, weight_bits=1) as i1_orig,
            lib.build_index(head, weight_bits=2) as i2_orig,
            _build_index_from_f32(lib, W_rot, weight_bits=1) as i1_rot,
            _build_index_from_f32(lib, W_rot, weight_bits=2) as i2_rot,
        ):
            n_words = i1_orig.n_words
            half_w = n_words // 2
            M_std = min(2 * i1_orig.n_waves, V)

            ps_cfgs = [
                ("PopSieve 1b/3b@3s full (unrot)",          i1_orig, X,     3, 3.0, "full",      0),
                ("PopSieve 1b/4b@6s full (unrot)",          i1_orig, X,     4, 6.0, "full",      0),
                ("PopSieve-Hadamard 1b/3b@3s full (rot)",   i1_rot,  X_rot, 3, 3.0, "full",      0),
                ("PopSieve-Hadamard 1b/4b@4s full (rot)",   i1_rot,  X_rot, 4, 4.0, "full",      0),
                ("PopSieve 1b/3b@3s 50% dyn_x (unrot)",     i1_orig, X,     3, 3.0, "dynamic_x", half_w),
                ("PopSieve-Hadamard 1b/3b@3s 50% dyn_x",    i1_rot,  X_rot, 3, 3.0, "dynamic_x", half_w),
                ("PopSieve 2b/4b@6s 50% dyn_x (unrot)",     i2_orig, X,     4, 6.0, "dynamic_x", half_w),
                ("PopSieve 2b/4b@6s full (unrot)",          i2_orig, X,     4, 6.0, "full",      0),
                ("PopSieve-Hadamard 2b/3b@3s full (rot)",   i2_rot,  X_rot, 3, 3.0, "full",      0),
                ("PopSieve-Hadamard 2b/4b@4s full (rot)",   i2_rot,  X_rot, 4, 4.0, "full",      0),
            ]
            for name, idx, Xin, ab, sig, emode, mw in ps_cfgs:
                cids = lib.shortlist(idx, Xin, act_bits=ab, r_per_wave=2, max_words=mw, energy_mode=emode, clip_sigma=sig)
                rec = _compute_recalls(cids, ref_ids, k_values)
                aw = n_words if (emode == "full" or mw == 0) else mw
                s1_b = (aw + 1) * idx.V_pad * 4 * (2 if idx.weight_bits == 2 else 1)
                s2_b = M_std * row_bytes
                popsieve_rows.append({
                    "method": name,
                    "candidates_m": M_std,
                    "stage1_mib": round(s1_b / mib, 2),
                    "stage2_mib": round(s2_b / mib, 2),
                    "total_step_mib": round((s1_b + s2_b) / mib, 2),
                    "head_bw_speedup": round(head.head_bytes / max(s1_b + s2_b, 1.0), 2),
                    "recalls": {k: round(v, 4) for k, v in rec.items()},
                })

            w_kurt_orig = round(i1_orig.weight_kurtosis, 2) + 0.0
            w_kurt_rot = round(i1_rot.weight_kurtosis, 2) + 0.0
            s1_1b_bytes = (n_words + 1) * i1_orig.V_pad * 4

        del W_rot  # free ~1.8 GiB immediately

        # 2. Byte-matched Low-Rank SVD (SpecVocab / SVD-Softmax / HiRE-LR)
        r_half = K // 32
        r_1b = K // 16
        r_2b = K // 8
        svd_rows = eval_low_rank_svd(W_f32, X, ref_ids, k_values, [r_half, r_1b, r_2b], M_std, head.head_bytes)

        # 3. Cluster-Centroid Routing (vLLM Hierarchical LM Head): candidate-matched (~M) AND byte-matched (~1b PopSieve bytes)
        m_byte_matched = int(s1_1b_bytes / row_bytes)
        cluster_rows = eval_cluster_routing(
            W_f32, X, ref_ids, k_values, n_clusters=512,
            target_cand_budgets=[
                (f"cand-matched ~{M_std}", M_std),
                (f"byte-matched ~{m_byte_matched//1000}k", m_byte_matched),
            ],
            head_bytes=head.head_bytes,
        )

        # 4. Static Vocab Pruning (VocabTrim / FR-Spec)
        static_rows = eval_static_vocab_pruning(V, ref_ids, k_values, head.head_bytes, (16384, 32768, 65536))

        # Print unified comparison table
        print(f"Weight excess kurtosis: unrotated={w_kurt_orig} -> rotated={w_kurt_rot}\n")
        k_hdr = " | ".join(f"R@{k:<2d}" for k in k_values)
        print(f"| Method                                 | Step MiB | Head BW | {k_hdr} |")
        print(f"| -------------------------------------- | -------: | ------: | " + " | ".join("-----:" for _ in k_values) + " |")
        for group in (popsieve_rows, svd_rows, cluster_rows, static_rows):
            for r in group:
                kc = " | ".join(f"{100.0 * r['recalls'][k]:5.1f}%" for k in k_values)
                print(f"| {r['method']:<38s} | {r['total_step_mib']:8.1f} | {r['head_bw_speedup']:6.2f}x | {kc} |")

        report = {
            "model_name": head.model_name,
            "file": model_path.name,
            "V": V,
            "K": K,
            "dtype": head.dtype_name,
            "head_mib": round(head.head_bytes / mib, 2),
            "n_queries": N,
            "hadamard_stats": {
                "block": rot.block,
                "two_round": rot.two_round,
                "x_median_max_rms_orig": round(float(out_orig), 2),
                "x_median_max_rms_rot": round(float(out_rot), 2),
                "w_kurtosis_orig": w_kurt_orig,
                "w_kurtosis_rot": w_kurt_rot,
            },
            "popsieve": popsieve_rows,
            "low_rank_svd": svd_rows,
            "cluster_routing": cluster_rows,
            "static_pruning": static_rows,
        }
        if out_json:
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"\nSaved baseline comparison JSON to {out_json}")
        return report


def main() -> int:
    ap = argparse.ArgumentParser(description="PopSieve Hadamard & literature baselines study")
    ap.add_argument("model", type=Path)
    ap.add_argument("--activations", type=Path, required=True)
    ap.add_argument("--k", type=int, nargs="+", default=[1, 10, 16, 40])
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()
    run_study(args.model, args.activations, args.json, args.k)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
