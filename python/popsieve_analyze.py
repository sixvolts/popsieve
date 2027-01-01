#!/usr/bin/env python3
"""PopSieve Offline Model Analyzer.

Loads any GGUF (single or split) or Safetensors (single or sharded) LM head without
retraining or full-model RAM allocation, builds 1-bit and 2-bit PopSieve indices via
libpopsieve, and sweeps recall@k, index memory, and theoretical bandwidth speedups.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set

import numpy as np

from popsieve_io import LoadedHead, load_lm_head
from popsieve_lib import IndexHandle, PopSieveLib

_GGUF_SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$")


@dataclass
class SweepRow:
    weight_bits: int
    act_bits: int
    clip_sigma: float
    energy_mode: str
    k_eff: int
    r_per_wave: int
    candidates_m: int
    shortlist_pct: float
    recalls: Dict[int, float]
    stage1_mib: float
    stage2_mib: float
    total_step_mib: float
    head_bw_speedup: float
    full_step_bw_speedup: float


def _generate_probes(
    lib: PopSieveLib,
    head: LoadedHead,
    n_queries: int,
    mode: str,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    K = head.K

    if mode == "isotropic":
        X = rng.standard_normal((n_queries, K)).astype(np.float32)
        X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
        return X

    # Realistic or peaked token-aligned probes using real LM-head rows + competing tokens
    # + transformer-style activation outlier channels.
    n_comp = 5
    sampled_ids = rng.integers(0, head.V, size=n_queries * (1 + n_comp), dtype=np.int32)
    rows = lib.dequant_rows(head, sampled_ids).reshape(n_queries, 1 + n_comp, K)
    norms = np.maximum(np.linalg.norm(rows, axis=2, keepdims=True), 1e-8)
    unit_rows = rows / norms

    X = np.empty((n_queries, K), dtype=np.float32)
    if mode == "peaked":
        # High-confidence decode step (typical greedy/code/JSON)
        w_main, w_comp, w_noise = 0.55, 0.14, 0.78
    else:
        # Realistic moderate-entropy step (competing top-1..top-10 + background noise)
        w_main, w_comp, w_noise = 0.36, 0.16, 0.88

    for i in range(n_queries):
        x = w_main * unit_rows[i, 0]
        for c in range(n_comp):
            x += (w_comp * (0.85 ** c)) * unit_rows[i, 1 + c]
        noise = rng.standard_normal(K).astype(np.float32)
        noise /= max(float(np.linalg.norm(noise)), 1e-8)
        x += w_noise * noise

        # Inject 2-4 transformer-style outlier channels (6-10x RMS)
        rms = float(np.sqrt(np.mean(x * x)))
        n_outliers = int(rng.integers(2, 5))
        out_idx = rng.choice(K, size=min(n_outliers, K), replace=False)
        signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=out_idx.size)
        x[out_idx] += signs * rms * rng.uniform(6.0, 10.0, size=out_idx.size).astype(np.float32)
        X[i] = x

    return X


def _compute_recalls(
    cand_ids: np.ndarray,
    ref_ids: np.ndarray,
    k_values: Sequence[int],
) -> Dict[int, float]:
    N = cand_ids.shape[0]
    out: Dict[int, float] = {}
    cand_sets = [set(int(x) for x in cand_ids[i] if x >= 0) for i in range(N)]
    for k in k_values:
        if k > ref_ids.shape[1]:
            continue
        hits = 0
        for i in range(N):
            cs = cand_sets[i]
            for j in range(k):
                if int(ref_ids[i, j]) in cs:
                    hits += 1
        out[k] = hits / float(N * k)
    return out


def _estimate_bytes(
    head: LoadedHead,
    idx: IndexHandle,
    k_eff: int,
    r_per_wave: int,
) -> tuple[float, float, float, float]:
    active_words = (k_eff + 31) // 32
    # Stage 1 streams active_words sign planes (+ scale plane) * (2 if 2-bit)
    bytes_per_plane = idx.V_pad * 4
    stage1_bytes = (active_words + 1) * bytes_per_plane * (2 if idx.weight_bits == 2 else 1)

    M = min(r_per_wave * idx.n_waves, head.V)
    row_bytes = head.head_bytes / float(head.V)
    stage2_bytes = M * row_bytes

    total_step = stage1_bytes + stage2_bytes
    head_speedup = head.head_bytes / max(total_step, 1.0)

    non_head_active = max(head.active_model_bytes_est - head.head_bytes, 0)
    full_step_speedup = head.active_model_bytes_est / max(non_head_active + total_step, 1.0)

    mib = 1024.0 * 1024.0
    return stage1_bytes / mib, stage2_bytes / mib, head_speedup, full_step_speedup


def analyze_model(
    lib: PopSieveLib,
    model_path: Path,
    tensor_name: Optional[str],
    activations_path: Optional[Path],
    probe_mode: str,
    n_queries: Optional[int],
    k_values: Sequence[int],
    seed: int,
    quick: bool,
    use_hadamard: bool = True,
) -> Dict:
    if not k_values or any(k <= 0 for k in k_values):
        raise ValueError(f"All k values must be >= 1, got {k_values}")

    t0 = time.perf_counter()
    with load_lm_head(model_path, tensor_name=tensor_name) as head:
        # Build 1-bit and 2-bit indices with deterministic cleanup
        t_b1 = time.perf_counter()
        with lib.build_index(head, weight_bits=1, use_hadamard=use_hadamard) as idx_1b:
            dt_1b = time.perf_counter() - t_b1
            t_b2 = time.perf_counter()
            with lib.build_index(head, weight_bits=2, use_hadamard=use_hadamard) as idx_2b:
                dt_2b = time.perf_counter() - t_b2

                # Prepare activations
                if activations_path is not None:
                    X = np.load(activations_path).astype(np.float32)
                    if X.ndim == 1:
                        X = X[None, :]
                    if X.ndim != 2 or X.shape[0] <= 0 or X.shape[1] != head.K:
                        raise ValueError(f"Activations shape {X.shape} incompatible with head K={head.K}")
                    if n_queries is not None and n_queries > 0 and X.shape[0] > n_queries:
                        X = X[:n_queries]
                    act_source = f"real ({activations_path.name}, N={X.shape[0]})"
                else:
                    nq = n_queries if (n_queries is not None and n_queries > 0) else 24
                    X = _generate_probes(lib, head, n_queries=nq, mode=probe_mode, seed=seed)
                    act_source = f"synthetic-{probe_mode} (N={X.shape[0]})"

                k_max = max(k_values)
                t_ref = time.perf_counter()
                _, ref_ids = lib.full_gemv_topk(head, X, k_max=k_max)
                dt_ref = time.perf_counter() - t_ref

                # Configure sweep grid: (weight_bits, act_bits, clip_sigma, energy_mode, max_words, r_per_wave)
                n_words = idx_1b.n_words
                w_cap = 0 if use_hadamard else (80 if n_words > 80 else (n_words // 2 if n_words >= 32 else 0))
                ab3_sig = 2.4 if use_hadamard else 3.0
                ab4_sig = 4.0 if use_hadamard else 6.0

                configs = []
                if quick:
                    configs.append((1, 3, ab3_sig, "full", 0, 2))
                    configs.append((1, 4, ab4_sig, "full", 0, 2))
                    if w_cap > 0:
                        configs.append((1, 3, ab3_sig, "dynamic_x", w_cap, 2))
                        configs.append((1, 3, ab3_sig, "static_w", w_cap, 2))
                    configs.append((2, 3, ab3_sig, "full", 0, 2))
                    configs.append((2, 4, ab4_sig, "full", 0, 2))
                    if w_cap > 0:
                        configs.append((2, 3, ab3_sig, "dynamic_x", w_cap, 2))
                else:
                    for wb in (1, 2):
                        configs.append((wb, 2, 3.0, "full", 0, 2))
                        configs.append((wb, 3, ab3_sig, "full", 0, 2))
                        configs.append((wb, 4, ab4_sig, "full", 0, 2))
                        configs.append((wb, 3, ab3_sig, "full", 0, 1))
                        if w_cap > 0:
                            configs.append((wb, 3, ab3_sig, "dynamic_x", w_cap, 2))
                            configs.append((wb, 4, ab4_sig, "dynamic_x", w_cap, 2))
                            configs.append((wb, 3, ab3_sig, "static_w", w_cap, 2))
                            configs.append((wb, 3, ab3_sig, "hybrid", w_cap, 2))

                sweep_rows: List[SweepRow] = []
                for wb, ab, csig, emode, mw, rpw in configs:
                    idx = idx_1b if wb == 1 else idx_2b
                    cids = lib.shortlist(
                        idx, X, act_bits=ab, r_per_wave=rpw,
                        max_words=mw, energy_mode=emode, clip_sigma=csig,
                    )
                    recalls = _compute_recalls(cids, ref_ids, k_values)
                    k_eff = head.K if (emode == "full" or mw == 0 or mw >= n_words) else min(mw * 32, head.K)
                    s1_mib, s2_mib, h_spd, full_spd = _estimate_bytes(head, idx, k_eff, rpw)
                    M = min(rpw * idx.n_waves, head.V)
                    sweep_rows.append(SweepRow(
                        weight_bits=wb,
                        act_bits=ab,
                        clip_sigma=csig,
                        energy_mode=emode,
                        k_eff=k_eff,
                        r_per_wave=rpw,
                        candidates_m=M,
                        shortlist_pct=100.0 * M / float(head.V),
                        recalls=recalls,
                        stage1_mib=s1_mib,
                        stage2_mib=s2_mib,
                        total_step_mib=s1_mib + s2_mib,
                        head_bw_speedup=h_spd,
                        full_step_bw_speedup=full_spd,
                    ))

                mib = 1024.0 * 1024.0
                head_pct_total = 100.0 * head.head_bytes / max(head.total_model_bytes, 1)
                head_pct_active = 100.0 * head.head_bytes / max(head.active_model_bytes_est, 1)

                best_1b = next((r for r in sweep_rows if r.weight_bits == 1 and r.act_bits == 3 and r.energy_mode == "full" and r.r_per_wave == 2), sweep_rows[0])
                best_2b = next((r for r in sweep_rows if r.weight_bits == 2 and r.act_bits == 3 and r.energy_mode == "full" and r.r_per_wave == 2), sweep_rows[-1])
                min_k = min(k_values)
                r_primary_1b = best_1b.recalls.get(1, best_1b.recalls.get(min_k, 0.0))
                r_primary_2b = best_2b.recalls.get(1, best_2b.recalls.get(min_k, 0.0))
                r16_1b = best_1b.recalls.get(16, r_primary_1b)
                rec_bits = "1-bit" if (r_primary_1b >= 0.96 and r16_1b >= 0.85) else "2-bit (higher kurtosis / tighter top-k)"
                if head_pct_active >= 12.0:
                    rec_use = "Direct decode (greedy/top-k) + speculative drafters"
                elif head_pct_active >= 5.0:
                    rec_use = "Speculative drafters strongly; modest direct-decode gain"
                else:
                    rec_use = "Speculative draft heads (MTP/DFlash/DSpark); target body dominates"

                return {
                    "model_name": head.model_name,
                    "file": model_path.name,
                    "architecture": head.architecture,
                    "tensor_name": head.tensor_name,
                    "is_tied_embedding": head.is_tied_embedding,
                    "V": head.V,
                    "K": head.K,
                    "dtype": head.dtype_name,
                    "expert_count": head.expert_count,
                    "expert_used_count": head.expert_used_count,
                    "head_mib": round(head.head_bytes / mib, 2),
                    "total_model_mib": round(head.total_model_bytes / mib, 1),
                    "active_model_mib_est": round(head.active_model_bytes_est / mib, 1),
                    "head_pct_total": round(head_pct_total, 2),
                    "head_pct_active_est": round(head_pct_active, 2),
                    "index_1b_mib": round(idx_1b.index_bytes / mib, 2),
                    "index_2b_mib": round(idx_2b.index_bytes / mib, 2),
                    "row_norm_cv": round(idx_1b.row_norm_cv, 4),
                    "weight_kurtosis": round(idx_1b.weight_kurtosis, 2),
                    "use_hadamard": use_hadamard,
                    "activation_source": act_source,
                    "timing_sec": {
                        "build_1b": round(dt_1b, 2),
                        "build_2b": round(dt_2b, 2),
                        "full_gemv_ref": round(dt_ref, 2),
                        "total": round(time.perf_counter() - t0, 2),
                    },
                    "recommendation": {
                        "weight_sketch": rec_bits,
                        "best_target": rec_use,
                        "1b_vs_2b_primary_recall": [round(r_primary_1b, 4), round(r_primary_2b, 4)],
                    },
                    "sweep": [asdict(r) for r in sweep_rows],
                }


def _print_report(res: Dict, k_values: Sequence[int]) -> None:
    moe_str = ""
    if res["expert_count"] > 1:
        moe_str = f" | MoE {res['expert_used_count']}/{res['expert_count']} experts"
    tied = " (tied embd)" if res["is_tied_embedding"] else ""

    print(f"\n=== {res['model_name']} [{res['architecture']}{moe_str}] ===")
    print(f"Tensor: {res['tensor_name']}{tied} | Shape: [{res['V']:,} x {res['K']:,}] | Quant: {res['dtype']}")
    print(
        f"Footprint: Head {res['head_mib']:.1f} MiB "
        f"({res['head_pct_total']:.1f}% of {res['total_model_mib']:.0f} MiB total, "
        f"~{res['head_pct_active_est']:.1f}% of {res['active_model_mib_est']:.0f} MiB active)"
    )
    print(
        f"PopSieve Index: 1-bit = {res['index_1b_mib']:.1f} MiB ({res['head_mib']/max(res['index_1b_mib'],0.01):.1f}x smaller) | "
        f"2-bit = {res['index_2b_mib']:.1f} MiB ({res['head_mib']/max(res['index_2b_mib'],0.01):.1f}x smaller)"
    )
    had_str = " | Hadamard: on" if res.get("use_hadamard") else ""
    print(
        f"Weight Stats: row-norm CV = {res['row_norm_cv']:.3f} | "
        f"excess kurtosis = {res['weight_kurtosis']:.2f} | Probes: {res['activation_source']}{had_str}"
    )
    print(
        f"Recommendation: {res['recommendation']['weight_sketch']} | {res['recommendation']['best_target']}"
    )

    k_hdr = " | ".join(f"R@{k:<2d}" for k in k_values)
    print()
    print(f"| Config (W/A@sig/Mode)    | K_eff | r | M (%)         | {k_hdr} | Step MiB | Head BW | Step Est |")
    print(f"| ------------------------ | ----: | -: | ------------: | " + " | ".join("-----:" for _ in k_values) + " | -------: | ------: | -------: |")
    for row in res["sweep"]:
        sig_s = f"{row['clip_sigma']:.1f}".rstrip("0").rstrip(".")
        cfg = f"{row['weight_bits']}b/{row['act_bits']}b@{sig_s}s/{row['energy_mode']}"
        k_cols = " | ".join(f"{100.0 * row['recalls'].get(k, 0.0):5.1f}%" for k in k_values)
        m_str = f"{row['candidates_m']} ({row['shortlist_pct']:.2f}%)"
        print(
            f"| {cfg:<24s} | {row['k_eff']:5d} | {row['r_per_wave']:1d} | {m_str:>13s} | "
            f"{k_cols} | {row['total_step_mib']:8.1f} | {row['head_bw_speedup']:6.2f}x | {row['full_step_bw_speedup']:7.2f}x |"
        )


def _discover_models(paths: Sequence[str]) -> List[Path]:
    found: List[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_file():
            found.append(p)
        elif p.is_dir():
            # GGUFs: skip mmproj files and split shards beyond shard 00001
            for g in sorted(p.rglob("*.gguf")):
                if "mmproj" in g.name.lower():
                    continue
                m = _GGUF_SHARD_RE.match(g.name)
                if m and int(m.group(2)) != 1:
                    continue
                found.append(g)

            # Safetensors: prefer .index.json for sharded models and include standalone .safetensors
            covered_st: Set[Path] = set()
            for st_idx in sorted(p.rglob("*.safetensors.index.json")):
                found.append(st_idx)
                try:
                    idx_json = json.loads(st_idx.read_text(encoding="utf-8"))
                    for fn in idx_json.get("weight_map", {}).values():
                        covered_st.add((st_idx.parent / fn).resolve())
                except Exception:
                    pass
            for st in sorted(p.rglob("*.safetensors")):
                if st.resolve() not in covered_st:
                    found.append(st)
    return found


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="PopSieve offline LM-head recall & bandwidth analyzer")
    ap.add_argument("models", nargs="+", help="Path(s) to .gguf, .safetensors, or directories to scan")
    ap.add_argument("--tensor", default=None, help="Explicit LM-head tensor name (default: auto-detect)")
    ap.add_argument("--activations", type=Path, default=None, help="Optional real activations .npy [N, K]")
    ap.add_argument("--probe", choices=("realistic", "peaked", "isotropic"), default="realistic",
                    help="Synthetic probe distribution when --activations is omitted (default: realistic)")
    ap.add_argument("--queries", type=int, default=None,
                    help="Number of queries (default: 24 for synthetic probes, all rows for --activations)")
    ap.add_argument("--k", type=int, nargs="+", default=[1, 10, 16, 40], help="Top-k values for recall@k")
    ap.add_argument("--seed", type=int, default=42, help="PRNG seed for synthetic probes")
    ap.add_argument("--hadamard", dest="hadamard", action="store_true", default=True,
                    help="Enable orthogonal Walsh-Hadamard rotation on W and X before bitpacking (default: on)")
    ap.add_argument("--no-hadamard", dest="hadamard", action="store_false",
                    help="Disable Walsh-Hadamard rotation (use unrotated coordinates + dynamic word truncation)")
    ap.add_argument("--quick", action="store_true", help="Run compact sweep (5-6 key configs per model)")
    ap.add_argument("--json", type=Path, default=None, help="Write full structured JSON report to path")
    ap.add_argument("--lib", type=Path, default=None, help="Path to libpopsieve shared library")
    args = ap.parse_args(argv)

    lib = PopSieveLib(args.lib)
    targets = _discover_models(args.models)
    if not targets:
        print("No GGUF or Safetensors models found.", file=sys.stderr)
        return 1

    results = []
    for mp in targets:
        try:
            res = analyze_model(
                lib=lib,
                model_path=mp,
                tensor_name=args.tensor,
                activations_path=args.activations,
                probe_mode=args.probe,
                n_queries=args.queries,
                k_values=args.k,
                seed=args.seed,
                quick=args.quick,
                use_hadamard=args.hadamard,
            )
            results.append(res)
            _print_report(res, args.k)
        except Exception as e:
            print(f"\nSKIP {mp.name}: {e}", file=sys.stderr)

    if args.json:
        args.json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {args.json}")

    return 0 if results else 1


if __name__ == "__main__":
    raise SystemExit(main())
