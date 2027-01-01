"""ctypes bindings to the PopSieve C99 reference shared library (libpopsieve.so)."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from popsieve_io import LoadedHead, POPSIEVE_DTYPE_F32

POPSIEVE_DTYPE_I32 = 9

ENERGY_MODES = {
    "full": 0,
    "dynamic_x": 1,
    "static_w": 2,
    "hybrid": 3,
}


class _PopSieveTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("dtype", ctypes.c_int32),
        ("rows", ctypes.c_int32),
        ("cols", ctypes.c_int32),
        ("row_stride_bytes", ctypes.c_size_t),
    ]


class _PopSieveConfig(ctypes.Structure):
    _fields_ = [
        ("weight_bits", ctypes.c_int32),
        ("tile_rows", ctypes.c_int32),
        ("v_limit", ctypes.c_int32),
        ("two_bit_tau_ratio", ctypes.c_float),
        ("use_hadamard", ctypes.c_int32),
        ("hadamard_seed", ctypes.c_uint64),
    ]


class _PopSieveShortlistParams(ctypes.Structure):
    _fields_ = [
        ("act_bits", ctypes.c_int32),
        ("r_per_wave", ctypes.c_int32),
        ("max_words", ctypes.c_int32),
        ("energy_mode", ctypes.c_int32),
        ("clip_sigma", ctypes.c_float),
        ("micro_batch", ctypes.c_int32),
    ]


class _PopSieveEpilog(ctypes.Structure):
    _fields_ = [
        ("bias", ctypes.POINTER(ctypes.c_float)),
        ("logit_scale", ctypes.c_float),
        ("softcap", ctypes.c_float),
    ]


class _PopSieveIndex(ctypes.Structure):
    _fields_ = [
        ("V", ctypes.c_int32),
        ("V_limit", ctypes.c_int32),
        ("V_pad", ctypes.c_int32),
        ("K", ctypes.c_int32),
        ("n_words", ctypes.c_int32),
        ("n_waves", ctypes.c_int32),
        ("tile_rows", ctypes.c_int32),
        ("weight_bits", ctypes.c_int32),
        ("index_bytes", ctypes.c_size_t),
        ("sign_table", ctypes.POINTER(ctypes.c_uint32)),
        ("mag_table", ctypes.POINTER(ctypes.c_uint32)),
        ("word_w_energy", ctypes.POINTER(ctypes.c_float)),
        ("static_word_order", ctypes.POINTER(ctypes.c_int32)),
        ("use_hadamard", ctypes.c_int32),
        ("hadamard_block", ctypes.c_int32),
        ("hadamard_two_round", ctypes.c_int32),
        ("hadamard_seed", ctypes.c_uint64),
        ("hadamard_d1", ctypes.POINTER(ctypes.c_float)),
        ("hadamard_perm", ctypes.POINTER(ctypes.c_int32)),
        ("hadamard_d2", ctypes.POINTER(ctypes.c_float)),
        ("row_norm_mean", ctypes.c_float),
        ("row_norm_cv", ctypes.c_float),
        ("weight_kurtosis", ctypes.c_float),
        ("score_gain", ctypes.c_float),
    ]


def _find_lib() -> Path:
    env = os.environ.get("POPSIEVE_LIB")
    if env:
        p = Path(env)
        if p.exists():
            return p
    repo_root = Path(__file__).resolve().parent.parent
    for name in ("libpopsieve.so", "libpopsieve.dylib", "popsieve.dll"):
        for sub in ("build", "build/Release", "."):
            cand = repo_root / sub / name
            if cand.exists():
                return cand
    raise FileNotFoundError(
        "Could not locate libpopsieve shared library. Build it first:\n"
        f"  cmake -S {repo_root} -B {repo_root / 'build'} -DCMAKE_BUILD_TYPE=Release && "
        f"cmake --build {repo_root / 'build'} -j"
    )


def _head_to_tensor(head: LoadedHead) -> Tuple[_PopSieveTensor, np.ndarray]:
    # Zero-copy read-only numpy view into the mmap buffer (bounds-checked to head_bytes)
    view = np.frombuffer(head._mmap, dtype=np.uint8, count=head.head_bytes, offset=head.data_offset)
    t = _PopSieveTensor(
        data=ctypes.c_void_p(int(view.ctypes.data)),
        dtype=head.popsieve_dtype,
        rows=head.V,
        cols=head.K,
        row_stride_bytes=0,
    )
    return t, view


class IndexHandle:
    def __init__(self, lib: "PopSieveLib", c_idx: _PopSieveIndex):
        self._lib = lib
        self._c = c_idx
        self._freed = False

    @property
    def V(self) -> int: return int(self._c.V)
    @property
    def V_pad(self) -> int: return int(self._c.V_pad)
    @property
    def K(self) -> int: return int(self._c.K)
    @property
    def n_words(self) -> int: return int(self._c.n_words)
    @property
    def n_waves(self) -> int: return int(self._c.n_waves)
    @property
    def tile_rows(self) -> int: return int(self._c.tile_rows)
    @property
    def weight_bits(self) -> int: return int(self._c.weight_bits)
    @property
    def index_bytes(self) -> int: return int(self._c.index_bytes)
    @property
    def use_hadamard(self) -> bool: return bool(self._c.use_hadamard)
    @property
    def hadamard_block(self) -> int: return int(self._c.hadamard_block)
    @property
    def row_norm_mean(self) -> float: return float(self._c.row_norm_mean)
    @property
    def row_norm_cv(self) -> float: return float(self._c.row_norm_cv)
    @property
    def weight_kurtosis(self) -> float: return float(self._c.weight_kurtosis)
    @property
    def score_gain(self) -> float: return float(self._c.score_gain)

    def free(self) -> None:
        if not self._freed:
            self._lib._cdll.popsieve_free_index(ctypes.byref(self._c))
            self._freed = True

    def __del__(self) -> None:
        self.free()

    def __enter__(self) -> "IndexHandle":
        return self

    def __exit__(self, *args) -> None:
        self.free()


class PopSieveLib:
    def __init__(self, lib_path: Optional[str | Path] = None):
        path = Path(lib_path) if lib_path else _find_lib()
        self._cdll = ctypes.CDLL(str(path))
        self._setup_signatures()

    def _setup_signatures(self) -> None:
        c = self._cdll
        c.popsieve_status_str.argtypes = [ctypes.c_int32]
        c.popsieve_status_str.restype = ctypes.c_char_p

        c.popsieve_build_index.argtypes = [
            ctypes.POINTER(_PopSieveTensor),
            ctypes.POINTER(_PopSieveConfig),
            ctypes.POINTER(_PopSieveIndex),
        ]
        c.popsieve_build_index.restype = ctypes.c_int32

        c.popsieve_free_index.argtypes = [ctypes.POINTER(_PopSieveIndex)]
        c.popsieve_free_index.restype = None

        c.popsieve_shortlist.argtypes = [
            ctypes.POINTER(_PopSieveIndex),
            ctypes.POINTER(_PopSieveTensor),
            ctypes.POINTER(_PopSieveShortlistParams),
            ctypes.POINTER(_PopSieveTensor),
            ctypes.c_void_p,
        ]
        c.popsieve_shortlist.restype = ctypes.c_int32

        c.popsieve_gather_rerank.argtypes = [
            ctypes.POINTER(_PopSieveTensor),
            ctypes.POINTER(_PopSieveTensor),
            ctypes.POINTER(_PopSieveTensor),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
            ctypes.POINTER(_PopSieveEpilog),
            ctypes.POINTER(_PopSieveTensor),
            ctypes.POINTER(_PopSieveTensor),
            ctypes.c_void_p,
        ]
        c.popsieve_gather_rerank.restype = ctypes.c_int32

        c.popsieve_full_gemv_topk.argtypes = [
            ctypes.POINTER(_PopSieveTensor),
            ctypes.POINTER(_PopSieveTensor),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
            ctypes.POINTER(_PopSieveEpilog),
            ctypes.POINTER(_PopSieveTensor),
            ctypes.POINTER(_PopSieveTensor),
        ]
        c.popsieve_full_gemv_topk.restype = ctypes.c_int32

        c.popsieve_dequant_rows.argtypes = [
            ctypes.POINTER(_PopSieveTensor),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
        ]
        c.popsieve_dequant_rows.restype = ctypes.c_int32

    def _check(self, rc: int, op: str) -> None:
        if rc != 0:
            msg = self._cdll.popsieve_status_str(rc).decode("utf-8", errors="replace")
            raise RuntimeError(f"popsieve {op} failed with {msg} ({rc})")

    def build_index(
        self,
        head: LoadedHead,
        weight_bits: int = 1,
        tile_rows: int = 256,
        v_limit: int = 0,
        tau_ratio: float = 1.2302,
        use_hadamard: bool = False,
        hadamard_seed: int = 0,
    ) -> IndexHandle:
        t_w, _keep = _head_to_tensor(head)
        cfg = _PopSieveConfig(
            weight_bits=weight_bits,
            tile_rows=tile_rows,
            v_limit=v_limit,
            two_bit_tau_ratio=tau_ratio,
            use_hadamard=1 if use_hadamard else 0,
            hadamard_seed=hadamard_seed,
        )
        c_idx = _PopSieveIndex()
        rc = self._cdll.popsieve_build_index(ctypes.byref(t_w), ctypes.byref(cfg), ctypes.byref(c_idx))
        self._check(rc, "build_index")
        return IndexHandle(self, c_idx)

    def dequant_rows(self, head: LoadedHead, row_ids: np.ndarray) -> np.ndarray:
        ids = np.ascontiguousarray(row_ids, dtype=np.int32)
        out = np.empty((ids.size, head.K), dtype=np.float32)
        t_w, _keep = _head_to_tensor(head)
        rc = self._cdll.popsieve_dequant_rows(
            ctypes.byref(t_w),
            ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(ids.size),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        self._check(rc, "dequant_rows")
        return out

    def shortlist(
        self,
        idx: IndexHandle,
        X: np.ndarray,
        act_bits: int = 3,
        r_per_wave: int = 2,
        max_words: int = 0,
        energy_mode: str = "dynamic_x",
        clip_sigma: float = 0.0,
        micro_batch: int = 8,
    ) -> np.ndarray:
        if r_per_wave <= 0:
            raise ValueError(f"r_per_wave must be > 0, got {r_per_wave}")
        if energy_mode not in ENERGY_MODES:
            raise ValueError(f"Unknown energy_mode {energy_mode!r}; expected one of {list(ENERGY_MODES)}")
        X_c = np.ascontiguousarray(X, dtype=np.float32)
        if X_c.ndim != 2:
            raise ValueError(f"X must be 2D [N, K], got shape {X_c.shape}")
        N, K = X_c.shape
        M = r_per_wave * idx.n_waves
        out_ids = np.empty((N, M), dtype=np.int32)

        t_x = _PopSieveTensor(X_c.ctypes.data, POPSIEVE_DTYPE_F32, N, K, 0)
        t_o = _PopSieveTensor(out_ids.ctypes.data, POPSIEVE_DTYPE_I32, N, M, 0)
        params = _PopSieveShortlistParams(
            act_bits=act_bits,
            r_per_wave=r_per_wave,
            max_words=max_words,
            energy_mode=ENERGY_MODES[energy_mode],
            clip_sigma=clip_sigma,
            micro_batch=micro_batch,
        )
        rc = self._cdll.popsieve_shortlist(
            ctypes.byref(idx._c),
            ctypes.byref(t_x),
            ctypes.byref(params),
            ctypes.byref(t_o),
            None,
        )
        self._check(rc, "shortlist")
        return out_ids

    def gather_rerank(
        self,
        head: LoadedHead,
        X: np.ndarray,
        cand_ids: np.ndarray,
        k_max: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if k_max <= 0:
            raise ValueError(f"k_max must be > 0, got {k_max}")
        X_c = np.ascontiguousarray(X, dtype=np.float32)
        c_c = np.ascontiguousarray(cand_ids, dtype=np.int32)
        if X_c.ndim != 2:
            raise ValueError(f"X must be 2D [N, K], got shape {X_c.shape}")
        if c_c.ndim != 2:
            raise ValueError(f"cand_ids must be 2D [N, M], got shape {c_c.shape}")
        N, K = X_c.shape
        c_rows, M = c_c.shape
        out_logits = np.empty((N, k_max), dtype=np.float32)
        out_ids = np.empty((N, k_max), dtype=np.int32)

        t_w, _keep = _head_to_tensor(head)
        t_x = _PopSieveTensor(X_c.ctypes.data, POPSIEVE_DTYPE_F32, N, K, 0)
        t_c = _PopSieveTensor(c_c.ctypes.data, POPSIEVE_DTYPE_I32, c_rows, M, 0)
        t_ol = _PopSieveTensor(out_logits.ctypes.data, POPSIEVE_DTYPE_F32, N, k_max, 0)
        t_oi = _PopSieveTensor(out_ids.ctypes.data, POPSIEVE_DTYPE_I32, N, k_max, 0)

        rc = self._cdll.popsieve_gather_rerank(
            ctypes.byref(t_w), ctypes.byref(t_x), ctypes.byref(t_c),
            None, k_max, None, ctypes.byref(t_ol), ctypes.byref(t_oi), None
        )
        self._check(rc, "gather_rerank")
        return out_logits, out_ids

    def full_gemv_topk(
        self,
        head: LoadedHead,
        X: np.ndarray,
        k_max: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if k_max <= 0:
            raise ValueError(f"k_max must be > 0, got {k_max}")
        X_c = np.ascontiguousarray(X, dtype=np.float32)
        if X_c.ndim != 2:
            raise ValueError(f"X must be 2D [N, K], got shape {X_c.shape}")
        N, K = X_c.shape
        out_logits = np.empty((N, k_max), dtype=np.float32)
        out_ids = np.empty((N, k_max), dtype=np.int32)

        t_w, _keep = _head_to_tensor(head)
        t_x = _PopSieveTensor(X_c.ctypes.data, POPSIEVE_DTYPE_F32, N, K, 0)
        t_ol = _PopSieveTensor(out_logits.ctypes.data, POPSIEVE_DTYPE_F32, N, k_max, 0)
        t_oi = _PopSieveTensor(out_ids.ctypes.data, POPSIEVE_DTYPE_I32, N, k_max, 0)

        rc = self._cdll.popsieve_full_gemv_topk(
            ctypes.byref(t_w), ctypes.byref(t_x),
            None, k_max, None, ctypes.byref(t_ol), ctypes.byref(t_oi)
        )
        self._check(rc, "full_gemv_topk")
        return out_logits, out_ids
