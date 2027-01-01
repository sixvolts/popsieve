"""Zero-dependency GGUF (single & split) and Safetensors (single & sharded) LM-head loader."""

from __future__ import annotations

import json
import mmap
import os
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Matches POPSIEVE_DTYPE_* enum in include/popsieve.h
POPSIEVE_DTYPE_F32 = 0
POPSIEVE_DTYPE_F16 = 1
POPSIEVE_DTYPE_BF16 = 2
POPSIEVE_DTYPE_Q4_0 = 3
POPSIEVE_DTYPE_Q8_0 = 4
POPSIEVE_DTYPE_Q4_K = 5
POPSIEVE_DTYPE_Q5_K = 6
POPSIEVE_DTYPE_Q6_K = 7
POPSIEVE_DTYPE_Q8_K = 8

# GGML tensor type IDs -> (name, popsieve_dtype or None, block_elems, block_bytes)
GGML_TYPES: Dict[int, Tuple[str, Optional[int], int, int]] = {
    0:  ("F32",     POPSIEVE_DTYPE_F32,  1,   4),
    1:  ("F16",     POPSIEVE_DTYPE_F16,  1,   2),
    2:  ("Q4_0",    POPSIEVE_DTYPE_Q4_0, 32,  18),
    3:  ("Q4_1",    None,              32,  20),
    6:  ("Q5_0",    None,              32,  22),
    7:  ("Q5_1",    None,              32,  24),
    8:  ("Q8_0",    POPSIEVE_DTYPE_Q8_0, 32,  34),
    9:  ("Q8_1",    None,              32,  36),
    10: ("Q2_K",    None,              256, 84),
    11: ("Q3_K",    None,              256, 110),
    12: ("Q4_K",    POPSIEVE_DTYPE_Q4_K, 256, 144),
    13: ("Q5_K",    POPSIEVE_DTYPE_Q5_K, 256, 176),
    14: ("Q6_K",    POPSIEVE_DTYPE_Q6_K, 256, 210),
    15: ("Q8_K",    POPSIEVE_DTYPE_Q8_K, 256, 292),
    16: ("IQ2_XXS", None,              256, 66),
    17: ("IQ2_XS",  None,              256, 74),
    18: ("IQ3_XXS", None,              256, 98),
    19: ("IQ1_S",   None,              256, 50),
    20: ("IQ4_NL",  None,              32,  18),
    21: ("IQ3_S",   None,              256, 110),
    22: ("IQ2_S",   None,              256, 82),
    23: ("IQ4_XS",  None,              256, 136),
    24: ("I8",      None,              1,   1),
    25: ("I16",     None,              1,   2),
    26: ("I32",     None,              1,   4),
    27: ("I64",     None,              1,   8),
    28: ("F64",     None,              1,   8),
    29: ("IQ1_M",   None,              256, 56),
    30: ("BF16",    POPSIEVE_DTYPE_BF16, 1,   2),
    34: ("TQ1_0",   None,              256, 54),
    35: ("TQ2_0",   None,              256, 66),
    39: ("MXFP4",   None,              32,  17),
    40: ("NVFP4",   None,              64,  36),
    43: ("F8_E4M3", None,              1,   1),
}

SAFETENSORS_DTYPES: Dict[str, Tuple[int, int]] = {
    "F32":  (POPSIEVE_DTYPE_F32, 4),
    "F16":  (POPSIEVE_DTYPE_F16, 2),
    "BF16": (POPSIEVE_DTYPE_BF16, 2),
}

DEFAULT_HEAD_CANDIDATES = (
    "output.weight",
    "lm_head.weight",
    "token_embd.weight",
    "model.embed_tokens.weight",
    "mtp.output.weight",
    "dspark.m2.weight",
    "m2.weight",
)


@dataclass
class TensorInfo:
    name: str
    file_path: Path
    shape: Tuple[int, ...]  # [rows, cols] in row-major (GGUF reversed from ne[])
    ggml_type_name: str
    popsieve_dtype: Optional[int]
    data_offset: int        # Absolute byte offset in file_path
    nbytes: int


@dataclass
class LoadedHead:
    model_name: str
    file_path: Path
    tensor_name: str
    V: int
    K: int
    dtype_name: str
    popsieve_dtype: int
    head_bytes: int
    total_model_bytes: int
    active_model_bytes_est: int
    architecture: str = "unknown"
    expert_count: int = 0
    expert_used_count: int = 0
    is_tied_embedding: bool = False
    available_heads: List[str] = field(default_factory=list)
    _file: Any = field(default=None, repr=False)
    _mmap: Any = field(default=None, repr=False)
    data_offset: int = 0

    def close(self) -> None:
        if self._mmap is not None:
            self._mmap.close()
            self._mmap = None
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> "LoadedHead":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


# ---- GGUF binary parser ----

_GGUF_SCALAR_FMT = {
    0: "<B",   # UINT8
    1: "<b",   # INT8
    2: "<H",   # UINT16
    3: "<h",   # INT16
    4: "<I",   # UINT32
    5: "<i",   # INT32
    6: "<f",   # FLOAT32
    7: "<?",   # BOOL
    10: "<Q",  # UINT64
    11: "<q",  # INT64
    12: "<d",  # FLOAT64
}


def _read_exact(f, n: int) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise EOFError(f"Unexpected EOF reading {n} bytes")
    return buf


def _read_gguf_str(f) -> str:
    (n,) = struct.unpack("<Q", _read_exact(f, 8))
    return _read_exact(f, n).decode("utf-8", errors="replace")


def _skip_or_read_gguf_val(f, vtype: int, keep: bool) -> Any:
    if vtype == 8:  # STRING
        (n,) = struct.unpack("<Q", _read_exact(f, 8))
        if keep:
            return _read_exact(f, n).decode("utf-8", errors="replace")
        f.seek(n, os.SEEK_CUR)
        return None
    if vtype == 9:  # ARRAY
        elem_type, count = struct.unpack("<IQ", _read_exact(f, 12))
        if elem_type in _GGUF_SCALAR_FMT:
            sz = struct.calcsize(_GGUF_SCALAR_FMT[elem_type])
            if keep and count <= 64:
                raw = _read_exact(f, sz * count)
                return [struct.unpack_from(_GGUF_SCALAR_FMT[elem_type], raw, i * sz)[0] for i in range(count)]
            f.seek(sz * count, os.SEEK_CUR)
            return None
        vals = [] if (keep and count <= 64) else None
        for _ in range(count):
            v = _skip_or_read_gguf_val(f, elem_type, vals is not None)
            if vals is not None:
                vals.append(v)
        return vals
    fmt = _GGUF_SCALAR_FMT.get(vtype)
    if fmt is None:
        raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")
    raw = _read_exact(f, struct.calcsize(fmt))
    return struct.unpack(fmt, raw)[0] if keep else None


def _parse_single_gguf(path: Path) -> Tuple[Dict[str, Any], List[TensorInfo]]:
    metadata: Dict[str, Any] = {}
    tensors: List[TensorInfo] = []

    with open(path, "rb") as f:
        magic = _read_exact(f, 4)
        if magic != b"GGUF":
            raise ValueError(f"{path}: invalid GGUF magic {magic!r}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", _read_exact(f, 20))
        if version not in (2, 3):
            raise ValueError(f"{path}: unsupported GGUF version {version}")

        keep_suffixes = (
            "general.architecture",
            "general.name",
            "general.alignment",
            ".embedding_length",
            ".vocab_size",
            ".expert_count",
            ".expert_used_count",
            ".block_count",
        )
        for _ in range(n_kv):
            key = _read_gguf_str(f)
            (vtype,) = struct.unpack("<I", _read_exact(f, 4))
            keep = any(key == s or key.endswith(s) for s in keep_suffixes)
            val = _skip_or_read_gguf_val(f, vtype, keep)
            if keep:
                metadata[key] = val

        alignment = int(metadata.get("general.alignment", 32))
        if alignment <= 0:
            alignment = 32

        raw_tensors = []
        for _ in range(n_tensors):
            name = _read_gguf_str(f)
            (ndims,) = struct.unpack("<I", _read_exact(f, 4))
            dims = struct.unpack(f"<{ndims}Q", _read_exact(f, 8 * ndims))
            ttype, rel_offset = struct.unpack("<IQ", _read_exact(f, 12))
            raw_tensors.append((name, dims, ttype, rel_offset))

        pos = f.tell()
        data_start = ((pos + alignment - 1) // alignment) * alignment

        file_size = path.stat().st_size
        # Compute offset-delta fallback sizes for any unknown/future GGML type
        sorted_offsets = sorted(set(data_start + int(r[3]) for r in raw_tensors))
        next_off_map: Dict[int, int] = {}
        for i, off in enumerate(sorted_offsets):
            next_off_map[off] = sorted_offsets[i + 1] if (i + 1 < len(sorted_offsets)) else file_size

        for name, dims, ttype, rel_offset in raw_tensors:
            info = GGML_TYPES.get(ttype)
            if info is not None:
                tname, vdtype, blk_e, blk_b = info
            else:
                tname, vdtype, blk_e, blk_b = (f"GGML_{ttype}", None, 1, 0)

            # GGUF dims are column-major [ne0=K, ne1=V, ...]; reverse to row-major [V, K]
            row_major_shape = tuple(int(d) for d in reversed(dims))
            while len(row_major_shape) > 2 and row_major_shape[0] == 1:
                row_major_shape = row_major_shape[1:]
            ne0 = int(dims[0]) if dims else 0
            n_rows = 1
            for d in dims[1:]:
                n_rows *= int(d)
            abs_off = data_start + int(rel_offset)
            if blk_b > 0 and ne0 % blk_e == 0:
                nbytes = n_rows * (ne0 // blk_e) * blk_b
            else:
                nbytes = max(next_off_map.get(abs_off, abs_off) - abs_off, 0)

            tensors.append(TensorInfo(
                name=name,
                file_path=path,
                shape=row_major_shape,
                ggml_type_name=tname,
                popsieve_dtype=vdtype,
                data_offset=abs_off,
                nbytes=nbytes,
            ))

    return metadata, tensors


_GGUF_SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$")


def _discover_gguf_shards(path: Path) -> List[Path]:
    m = _GGUF_SHARD_RE.match(path.name)
    if not m:
        return [path]
    prefix, _, total_s = m.groups()
    total = int(total_s)
    if total <= 0:
        return [path]
    shards = []
    missing = []
    for i in range(1, total + 1):
        cand = path.parent / f"{prefix}-{i:05d}-of-{total:05d}.gguf"
        if cand.exists():
            shards.append(cand)
        else:
            missing.append(cand.name)
    if missing:
        raise FileNotFoundError(
            f"Incomplete split GGUF {path.name}: missing {len(missing)} shard(s): {', '.join(missing[:3])}"
        )
    return shards


def _estimate_active_bytes(
    tensors: List[TensorInfo],
    expert_count: int,
    expert_used: int,
    chosen_head_name: str,
) -> Tuple[int, int]:
    """Estimate total stored tensor bytes and active per-decode-step weight bytes.

    Excludes lookup-only token embedding tables (1 row read per token, not streamed),
    per-layer token embeddings (PLE), and draft-only MTP layers when evaluating a target head.
    """
    total = 0
    active = 0
    analyzing_mtp = chosen_head_name.startswith("mtp.")
    for t in tensors:
        total += t.nbytes
        n = t.name
        # Always include the chosen head itself once
        if n == chosen_head_name:
            active += t.nbytes
            continue
        # Exclude lookup-only embedding tables
        if (
            "per_layer_token_embd" in n
            or n in ("token_embd.weight", "model.embed_tokens.weight", "transformer.wte.weight")
        ):
            continue
        # Exclude speculative MTP sidecar layers when profiling the main target decode step
        if not analyzing_mtp and n.startswith("mtp."):
            continue
        if expert_count > 1 and expert_used > 0 and ("_exps." in n or ".experts." in n):
            active += int(t.nbytes * min(expert_used / expert_count, 1.0))
        else:
            active += t.nbytes
    return total, active


def _load_gguf_head(path: Path, tensor_name: Optional[str] = None) -> LoadedHead:
    shards = _discover_gguf_shards(path)
    merged_meta: Dict[str, Any] = {}
    all_tensors: List[TensorInfo] = []
    for shard in shards:
        meta, tens = _parse_single_gguf(shard)
        merged_meta.update(meta)
        all_tensors.extend(tens)

    by_name = {t.name: t for t in all_tensors}
    arch = str(merged_meta.get("general.architecture", "unknown"))
    expert_count = int(merged_meta.get(f"{arch}.expert_count", 0) or 0)
    expert_used = int(merged_meta.get(f"{arch}.expert_used_count", 0) or 0)

    # Identify candidate 2D projection heads (large vocab rows >= 1000)
    avail = [
        t.name for t in all_tensors
        if len(t.shape) == 2 and t.shape[0] >= 1000 and (
            "output" in t.name or "embd" in t.name or "lm_head" in t.name or "m2" in t.name
        )
    ]

    chosen: Optional[TensorInfo] = None
    is_tied = False
    if tensor_name:
        if tensor_name not in by_name:
            raise KeyError(f"Tensor {tensor_name!r} not found in {path.name}. Available heads: {avail}")
        chosen = by_name[tensor_name]
    else:
        for cand in DEFAULT_HEAD_CANDIDATES:
            if cand in by_name:
                chosen = by_name[cand]
                is_tied = (cand == "token_embd.weight")
                break
        if chosen is None and avail:
            chosen = by_name[avail[0]]

    if chosen is None:
        raise ValueError(f"No LM-head tensor found in {path.name}")
    total_bytes, active_bytes = _estimate_active_bytes(all_tensors, expert_count, expert_used, chosen.name)
    if len(chosen.shape) != 2:
        raise ValueError(f"Tensor {chosen.name!r} has non-2D shape {chosen.shape}")
    if chosen.popsieve_dtype is None:
        raise ValueError(
            f"Tensor {chosen.name!r} has unsupported dtype {chosen.ggml_type_name} "
            f"(supported: F32, F16, BF16, Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, Q8_K)"
        )

    V, K = chosen.shape
    blk_info = next((v for v in GGML_TYPES.values() if v[1] == chosen.popsieve_dtype), None)
    if blk_info is None or V <= 0 or K <= 0 or K % blk_info[2] != 0:
        raise ValueError(f"Tensor {chosen.name!r} has incompatible shape {chosen.shape} for dtype {chosen.ggml_type_name}")
    expected_bytes = V * (K // blk_info[2]) * blk_info[3]
    file_size = chosen.file_path.stat().st_size
    if expected_bytes <= 0 or chosen.nbytes != expected_bytes:
        raise ValueError(
            f"Tensor {chosen.name!r} byte size mismatch: got {chosen.nbytes}, expected {expected_bytes}"
        )
    if chosen.data_offset < 0 or chosen.data_offset + expected_bytes > file_size:
        raise ValueError(
            f"Tensor {chosen.name!r} extends past EOF of {chosen.file_path.name} "
            f"(offset={chosen.data_offset}, bytes={expected_bytes}, file_size={file_size})"
        )

    f = open(chosen.file_path, "rb")
    try:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        if chosen.data_offset + expected_bytes > mm.size():
            mm.close()
            raise ValueError(f"Tensor {chosen.name!r} exceeds mmap size")
    except Exception:
        f.close()
        raise

    model_name = str(merged_meta.get("general.name") or path.stem)
    return LoadedHead(
        model_name=model_name,
        file_path=chosen.file_path,
        tensor_name=chosen.name,
        V=chosen.shape[0],
        K=chosen.shape[1],
        dtype_name=chosen.ggml_type_name,
        popsieve_dtype=chosen.popsieve_dtype,
        head_bytes=chosen.nbytes,
        total_model_bytes=total_bytes,
        active_model_bytes_est=active_bytes,
        architecture=arch,
        expert_count=expert_count,
        expert_used_count=expert_used,
        is_tied_embedding=is_tied,
        available_heads=avail,
        _file=f,
        _mmap=mm,
        data_offset=chosen.data_offset,
    )


# ---- Safetensors loader ----

def _parse_single_safetensors(path: Path) -> List[TensorInfo]:
    tensors: List[TensorInfo] = []
    with open(path, "rb") as f:
        (hdr_len,) = struct.unpack("<Q", _read_exact(f, 8))
        header = json.loads(_read_exact(f, hdr_len).decode("utf-8"))
        data_start = 8 + hdr_len
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            dt_str = meta["dtype"]
            shape = tuple(int(x) for x in meta["shape"])
            start, end = meta["data_offsets"]
            vdt = SAFETENSORS_DTYPES[dt_str][0] if dt_str in SAFETENSORS_DTYPES else None
            tensors.append(TensorInfo(
                name=name,
                file_path=path,
                shape=shape,
                ggml_type_name=dt_str,
                popsieve_dtype=vdt,
                data_offset=data_start + int(start),
                nbytes=int(end) - int(start),
            ))
    return tensors


def _load_safetensors_head(path: Path, tensor_name: Optional[str] = None) -> LoadedHead:
    shard_paths: List[Path] = []
    if path.name.endswith(".index.json"):
        idx_json = json.loads(path.read_text(encoding="utf-8"))
        weight_map = idx_json.get("weight_map", {})
        seen = []
        for fn in weight_map.values():
            p = path.parent / fn
            if p not in seen:
                seen.append(p)
        shard_paths = seen
    else:
        shard_paths = [path]

    all_tensors: List[TensorInfo] = []
    for sp in shard_paths:
        all_tensors.extend(_parse_single_safetensors(sp))

    by_name = {t.name: t for t in all_tensors}
    total_bytes = sum(t.nbytes for t in all_tensors)

    # Read config.json if present for architecture & MoE info
    arch = "safetensors"
    expert_count = 0
    expert_used = 0
    cfg_path = path.parent / "config.json"
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            tcfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
            arch = str(tcfg.get("model_type", cfg.get("model_type", arch)))
            expert_count = int(
                tcfg.get("num_local_experts")
                or tcfg.get("num_experts")
                or tcfg.get("n_routed_experts")
                or 0
            )
            expert_used = int(
                tcfg.get("num_experts_per_tok")
                or tcfg.get("num_selected_experts")
                or 0
            )
        except Exception:
            pass

    avail = [
        t.name for t in all_tensors
        if len(t.shape) == 2 and t.shape[0] >= 1000 and (
            "lm_head" in t.name or "embed_tokens" in t.name or "output" in t.name
        )
    ]

    chosen: Optional[TensorInfo] = None
    is_tied = False
    if tensor_name:
        if tensor_name not in by_name:
            raise KeyError(f"Tensor {tensor_name!r} not found. Available heads: {avail}")
        chosen = by_name[tensor_name]
    else:
        for cand in DEFAULT_HEAD_CANDIDATES:
            if cand in by_name:
                chosen = by_name[cand]
                is_tied = ("embed" in cand)
                break
        if chosen is None and avail:
            chosen = by_name[avail[0]]

    if chosen is None:
        raise ValueError(f"No LM-head tensor found in {path}")
    _, active_bytes = _estimate_active_bytes(all_tensors, expert_count, expert_used, chosen.name)
    if len(chosen.shape) != 2:
        raise ValueError(f"Tensor {chosen.name!r} has non-2D shape {chosen.shape}")
    if chosen.popsieve_dtype is None:
        raise ValueError(f"Tensor {chosen.name!r} has unsupported dtype {chosen.ggml_type_name}")

    V, K = chosen.shape
    elem_bytes = SAFETENSORS_DTYPES[chosen.ggml_type_name][1]
    expected_bytes = V * K * elem_bytes
    file_size = chosen.file_path.stat().st_size
    if V <= 0 or K <= 0 or expected_bytes <= 0 or chosen.nbytes != expected_bytes:
        raise ValueError(
            f"Tensor {chosen.name!r} byte size mismatch: got {chosen.nbytes}, expected {expected_bytes}"
        )
    if chosen.data_offset < 0 or chosen.data_offset + expected_bytes > file_size:
        raise ValueError(
            f"Tensor {chosen.name!r} extends past EOF of {chosen.file_path.name} "
            f"(offset={chosen.data_offset}, bytes={expected_bytes}, file_size={file_size})"
        )

    f = open(chosen.file_path, "rb")
    try:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        if chosen.data_offset + expected_bytes > mm.size():
            mm.close()
            raise ValueError(f"Tensor {chosen.name!r} exceeds mmap size")
    except Exception:
        f.close()
        raise

    return LoadedHead(
        model_name=path.parent.name if path.name.endswith(".index.json") else path.stem,
        file_path=chosen.file_path,
        tensor_name=chosen.name,
        V=chosen.shape[0],
        K=chosen.shape[1],
        dtype_name=chosen.ggml_type_name,
        popsieve_dtype=chosen.popsieve_dtype,
        head_bytes=chosen.nbytes,
        total_model_bytes=total_bytes,
        active_model_bytes_est=active_bytes,
        architecture=arch,
        expert_count=expert_count,
        expert_used_count=expert_used,
        is_tied_embedding=is_tied,
        available_heads=avail,
        _file=f,
        _mmap=mm,
        data_offset=chosen.data_offset,
    )


def load_lm_head(path: str | Path, tensor_name: Optional[str] = None) -> LoadedHead:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Model path does not exist: {p}")
    if p.is_dir():
        idx = p / "model.safetensors.index.json"
        if idx.exists():
            return _load_safetensors_head(idx, tensor_name)
        st = sorted(p.glob("*.safetensors"))
        if st:
            return _load_safetensors_head(st[0], tensor_name)
        ggufs = sorted(g for g in p.glob("*.gguf") if "mmproj" not in g.name.lower())
        if ggufs:
            return _load_gguf_head(ggufs[0], tensor_name)
        raise FileNotFoundError(f"No .gguf or .safetensors files found in {p}")
    if p.suffix == ".gguf":
        return _load_gguf_head(p, tensor_name)
    if p.suffix == ".safetensors" or p.name.endswith(".safetensors.index.json"):
        return _load_safetensors_head(p, tensor_name)
    raise ValueError(f"Unsupported model file format: {p.name}")
