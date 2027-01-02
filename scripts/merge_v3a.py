#!/opt/homebrew/bin/python3.11
"""Build v3a = v2 + harness-hub/Qwen4-35B-A3B-hermes-adapted (merged), with audit.

Pipeline (no model loads, no oMLX server calls, no eval gates):
  1. APFS-clone the v2 build to ./Agent-Venus-35BA3B-Heretic-v1-ple2bit-gs64-hermes
     (`cp -c -R`; v2 is only ever opened read-only).
  2. For the 40 self_attn.{q,k,v,o}_proj modules (full-attention layers 3..39):
       W_fp32 = W_bf16[inclusionAI/Agent-Venus-35BA3B@b462b7c0]      (HF Range fetch)
              + 1.0 * delta_combined-r50-nt-think (only 10 self_attn.o_proj overlap)
              + 2.0 * delta_hermes-adapted (alpha/r = 64/32)
       W_bf16 = bf16_rne(W_fp32)                                   (bit-exact RNE)
       W_q8   = affine_quantize(W_bf16, bits=8, group_size=64)     (MLX, v2's grid)
     Splice .weight/.scales/.biases at their existing offsets in the cloned shards.
  3. Verify byte-identity of everything else (PLE 2-bit, routed experts, lm_head,
     vision, MTP, all non-target keys and non-shard files); v2 untouched.
  4. Write audit JSON: per-tensor rel errors + delta survival (>= 90% gate), finite
     checks, sizes/disk, config diff, key-class byte comparison.

No dequant->add->requant path exists here: every target is rebuilt from BF16 base
weights fetched via HTTP Range, as required by docs/published-adapters.md §3.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.dont_write_bytecode = True
_OMLX_PATH = "/Users/henryschober/web/omlx"
if _OMLX_PATH not in sys.path:
    sys.path.insert(0, _OMLX_PATH)
from omlx import oq  # oMLX oQ quantizer (_weighted_affine_quantize); no server import

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DEFAULT = Path(
    "/Users/henryschober/venus-heretic/work/Agent-Venus-35BA3B-Heretic-v1-ple2bit-gs64"
)
DST_DEFAULT = Path("Agent-Venus-35BA3B-Heretic-v1-ple2bit-gs64-hermes")
AUDIT_DEFAULT = REPO_ROOT / "audit" / "v3a-merge-audit.json"
COMBINED_DIR = Path("/Users/henryschober/venus-heretic/adapters/combined-r50-nt-think")

BASE_REPO = "inclusionAI/Agent-Venus-35BA3B"
BASE_REV = "b462b7c093d38d35e2fb877cf90a160667fc4a34"
BASE_INDEX_FILE = "model.safetensors.index.json"
HERMES_REPO = "harness-hub/Qwen4-35B-A3B-hermes-adapted"
HERMES_REV = "0f0d06794234584b0427724456b676bf9094c340"
HERMES_CACHE = REPO_ROOT / ".cache" / "hermes-adapted"
HERMES_ADAPTER_SIZE = 27537056
HERMES_ADAPTER_SHA256 = None  # filled at download time

DELTA_SURVIVAL_MIN = 0.90
REL_W_LIMIT = 0.015
UA = "venus-training-prep/merge_v3a"

PEFT_RE = re.compile(
    r"^base_model\.model\.model\.language_model\.layers\.(\d+)\.(.+)\.lora_(A|B)\.weight$"
)
SUBMODS = ("q_proj", "k_proj", "v_proj", "o_proj")


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def read_safetensors_header(path: Path) -> tuple[dict, int]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    return hdr, 8 + n


def file_snapshot(root: Path) -> dict:
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            st = p.stat()
            out[str(p.relative_to(root))] = {
                "size": st.st_size,
                "mtime_ns": st.st_mtime_ns,
                "ino": st.st_ino,
            }
    return out


def dir_bytes(root: Path) -> int:
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def disk_free_bytes(path: Path) -> int:
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize


def json_diff(a, b, path: str = "") -> list[str]:
    if type(a) is not type(b):
        return [f"{path}: type {type(a).__name__} != {type(b).__name__}"]
    if isinstance(a, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            if k not in a:
                out.append(f"{path}/{k}: added")
            elif k not in b:
                out.append(f"{path}/{k}: removed")
            else:
                out.extend(json_diff(a[k], b[k], f"{path}/{k}"))
        return out
    if isinstance(a, list):
        if len(a) != len(b):
            return [f"{path}: len {len(a)} != {len(b)}"]
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out.extend(json_diff(x, y, f"{path}/{i}"))
        return out
    if a != b:
        return [f"{path}: {a!r} != {b!r}"]
    return []


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (np.ascontiguousarray(u16, dtype=np.uint16).astype(np.uint32) << 16).view(
        np.float32
    )


def fp32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    """Bit-exact IEEE-754 round-to-nearest-even float32 -> bfloat16."""
    a = np.ascontiguousarray(x, dtype=np.float32)
    assert np.isfinite(a).all(), "non-finite value before bf16 rounding"
    u = a.view(np.uint32)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    rounded = u + np.uint32(0x7FFF) + lsb
    return (rounded >> np.uint32(16)).astype(np.uint16)


def mx_bf16_to_bytes(a: mx.array) -> bytes:
    a = mx.contiguous(a.astype(mx.bfloat16))
    u = a.view(mx.uint16)
    mx.eval(u)
    return np.array(u, dtype=np.uint16).tobytes()


def bf16_from_bytes(buf: bytes, shape) -> mx.array:
    u = np.frombuffer(buf, dtype=np.uint16)
    return mx.array(bf16_u16_to_f32(u).reshape(shape))


# ---------------------------------------------------------------------------
# HTTP / adapters
# ---------------------------------------------------------------------------
def http_range(url: str, start: int, end: int, retries: int = 4) -> bytes:
    """Read an inclusive byte range. Refuses non-206 responses (never full shard)."""
    need = end - start + 1
    last = None
    for attempt in range(retries):
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": UA,
                "Range": f"bytes={start}-{end}",
                "Accept-Encoding": "identity",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                status = getattr(r, "status", r.getcode())
                if status != 206:
                    raise RuntimeError(
                        f"expected 206, got {status} for {url} range {start}-{end}"
                    )
                data = r.read(need)
                if len(data) != need:
                    raise RuntimeError(
                        f"short range read {len(data)} != {need} for {url}"
                    )
                return data
        except Exception as e:  # noqa: BLE001
            last = e
            if attempt + 1 < retries:
                time.sleep(1.0 * (2**attempt))
    raise RuntimeError(f"range fetch failed after {retries} tries: {last}")


def download(url: str, dest: Path, expected_size: int | None = None, retries: int = 4):
    if dest.exists() and (expected_size is None or dest.stat().st_size == expected_size):
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": UA, "Accept-Encoding": "identity"}
            )
            with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, length=1 << 20)
            size = tmp.stat().st_size
            if expected_size is not None and size != expected_size:
                raise RuntimeError(f"size {size} != expected {expected_size}")
            tmp.replace(dest)
            return
        except Exception as e:  # noqa: BLE001
            last = e
            if tmp.exists():
                tmp.unlink()
            if attempt + 1 < retries:
                time.sleep(1.0 * (2**attempt))
    raise RuntimeError(f"download failed: {last}")


def ensure_hermes_adapter() -> tuple[Path, Path]:
    HERMES_CACHE.mkdir(parents=True, exist_ok=True)
    ap = HERMES_CACHE / "adapter_model.safetensors"
    cp = HERMES_CACHE / "adapter_config.json"
    download(
        f"https://huggingface.co/{HERMES_REPO}/resolve/{HERMES_REV}/adapter_model.safetensors",
        ap,
        expected_size=HERMES_ADAPTER_SIZE,
    )
    download(
        f"https://huggingface.co/{HERMES_REPO}/resolve/{HERMES_REV}/adapter_config.json",
        cp,
    )
    return ap, cp


class Adapter:
    """Read-only PEFT LoRA adapter (safetensors + config), F32 only."""

    def __init__(self, weights: Path, config: Path):
        self.weights = weights
        self.cfg = json.loads(config.read_text())
        assert self.cfg.get("peft_type") == "LORA", self.cfg.get("peft_type")
        assert self.cfg.get("bias", "none") == "none"
        assert not self.cfg.get("use_dora") and not self.cfg.get("modules_to_save")
        self.r = int(self.cfg["r"])
        self.alpha = float(self.cfg["lora_alpha"])
        self.scale = self.alpha / self.r
        self.hdr, self.baseoff = read_safetensors_header(weights)
        self._f = open(weights, "rb")
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        self.mods: dict[str, dict] = {}
        for k, meta in self.hdr.items():
            if k == "__metadata__":
                continue
            m = PEFT_RE.match(k)
            assert m, f"unexpected adapter key: {k}"
            layer = int(m.group(1))
            rest = m.group(2)
            ab = m.group(3)
            v2_key = f"language_model.model.layers.{layer}.{rest}"
            self.mods.setdefault(v2_key, {})[ab] = meta
        self.tensors = sum(len(v) for v in self.mods.values())

    def array(self, v2_key: str, ab: str) -> np.ndarray:
        meta = self.mods[v2_key][ab]
        assert meta["dtype"] == "F32"
        s, e = meta["data_offsets"]
        raw = self._mm[self.baseoff + s : self.baseoff + e]
        return np.frombuffer(raw, dtype=np.float32).reshape(meta["shape"]).copy()

    def delta(self, v2_key: str) -> np.ndarray:
        """(alpha/r) * B @ A in float32, shape [out, in]."""
        A = self.array(v2_key, "A")
        B = self.array(v2_key, "B")
        # PEFT merge_and_unload math: W + (alpha/r) * (B @ A), float32, same as build_pi.py
        out = (np.float32(self.scale) * (B.astype(np.float32) @ A.astype(np.float32))).astype(np.float32)
        return out

    def close(self):
        try:
            self._mm.close()
        finally:
            self._f.close()


class BaseBF16:
    """HTTP-Range reader for inclusionAI/Agent-Venus-35BA3B BF16 tensors."""

    def __init__(self, repo: str, rev: str):
        self.repo = repo
        self.rev = rev
        self.baseurl = f"https://huggingface.co/{repo}/resolve/{rev}/"
        self.index = self._fetch_index()
        self._hdrs: dict[str, tuple[dict, int]] = {}
        self.fetched_bytes = 0
        self.fetched_tensors = 0
        self.fetched_shards = set()

    def _fetch_index(self) -> dict:
        url = self.baseurl + BASE_INDEX_FILE
        raw = urllib.request.urlopen(
            urllib.request.Request(url, headers={"User-Agent": UA}), timeout=120
        ).read()
        return json.loads(raw)["weight_map"]

    def header(self, shard: str) -> tuple[dict, int]:
        if shard not in self._hdrs:
            url = self.baseurl + shard
            n = struct.unpack("<Q", http_range(url, 0, 7))[0]
            hdr = json.loads(http_range(url, 8, 8 + n - 1))
            self._hdrs[shard] = (hdr, 8 + n)
        return self._hdrs[shard]

    def tensor_bytes(self, base_key: str) -> tuple[bytes, dict]:
        assert base_key in self.index, f"missing base key {base_key}"
        shard = self.index[base_key]
        hdr, baseoff = self.header(shard)
        meta = hdr[base_key]
        s, e = meta["data_offsets"]
        data = http_range(self.baseurl + shard, baseoff + s, baseoff + e - 1)
        assert len(data) == e - s
        self.fetched_bytes += len(data)
        self.fetched_tensors += 1
        self.fetched_shards.add(shard)
        return data, meta


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(SRC_DEFAULT))
    ap.add_argument("--dst", default=str(DST_DEFAULT))
    ap.add_argument("--audit", default=str(AUDIT_DEFAULT))
    ap.add_argument("--always-clean", action="store_true", help="remove existing dst first")
    args = ap.parse_args()

    t_start = time.time()
    timings: dict[str, float] = {}
    src = Path(args.src).resolve()
    dst = Path(args.dst).resolve()
    audit_path = Path(args.audit).resolve()
    assert src.is_dir(), f"missing v2 source: {src}"
    assert src != dst, "src and dst must differ"
    assert not dst.exists() or args.always_clean, f"dst exists: {dst} (use --always-clean)"
    if dst.exists():
        shutil.rmtree(dst)

    audit_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[merge_v3a] src={src}\n[merge_v3a] dst={dst}\n[merge_v3a] audit={audit_path}", flush=True)

    # --- 0. preflight: config + adapter metadata --------------------------------
    src_cfg = json.loads((src / "config.json").read_text())
    qcfg = src_cfg["quantization"]
    layer_types = src_cfg["text_config"]["layer_types"]
    full_layers = [i for i, t in enumerate(layer_types) if t == "full_attention"]
    expected_modules = [
        f"language_model.model.layers.{L}.self_attn.{m}"
        for L in full_layers
        for m in SUBMODS
    ]
    print(f"[merge_v3a] full-attention layers: {full_layers} -> {len(expected_modules)} targets", flush=True)

    hermes_weights, hermes_cfg = ensure_hermes_adapter()
    hermes = Adapter(hermes_weights, hermes_cfg)
    hermes_sha = sha256_file(hermes_weights)
    assert (
        hermes.r == 32 and int(hermes.alpha) == 64 and hermes.tensors == 80
        and len(hermes.mods) == 40 and hermes.scale == 2.0
    ), f"hermes adapter mismatch: r={hermes.r} alpha={hermes.alpha} tensors={hermes.tensors} mods={len(hermes.mods)}"
    assert set(hermes.mods) == set(expected_modules), (
        f"hermes targets != expected: extra={sorted(set(hermes.mods)-set(expected_modules))[:4]} "
        f"missing={sorted(set(expected_modules)-set(hermes.mods))[:4]}"
    )

    combined = Adapter(
        COMBINED_DIR / "adapter_model.safetensors", COMBINED_DIR / "adapter_config.json"
    )
    assert combined.r == 52 and combined.alpha == 52 and combined.scale == 1.0
    overlap = sorted(set(combined.mods) & set(expected_modules))
    expected_overlap = sorted(
        f"language_model.model.layers.{L}.self_attn.o_proj" for L in full_layers
    )
    assert overlap == expected_overlap, (
        f"combined overlap mismatch: {len(overlap)} vs {len(expected_overlap)}"
    )
    print(
        f"[merge_v3a] adapters ok: hermes r={hermes.r} alpha={hermes.alpha} scale={hermes.scale} "
        f"({hermes.tensors} tensors, {hermes_weights.stat().st_size} B); "
        f"combined r={combined.r} alpha={combined.alpha} scale={combined.scale} "
        f"overlap={len(overlap)} (all self_attn.o_proj)",
        flush=True,
    )

    v2_index = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    target_keys = []
    for mod in expected_modules:
        for suf in (".weight", ".scales", ".biases"):
            assert mod + suf in v2_index, f"missing v2 key {mod}{suf}"
            target_keys.append(mod + suf)
    target_keys = sorted(target_keys)
    target_key_set = set(target_keys)
    target_shards = sorted({v2_index[mod + ".weight"] for mod in expected_modules})
    print(f"[merge_v3a] v2 targets: {len(expected_modules)} modules / {len(target_keys)} keys -> shards {target_shards}", flush=True)

    # --- 1. clone + disk snapshots ------------------------------------------------
    src_snapshot_before = file_snapshot(src)
    free_before = disk_free_bytes(src.parent)
    t = time.time()
    subprocess.run(["cp", "-c", "-R", str(src), str(dst)], check=True)
    timings["clone_s"] = round(time.time() - t, 2)
    free_after_clone = disk_free_bytes(src.parent)
    assert dst.is_dir()
    print(
        f"[merge_v3a] cloned in {timings['clone_s']}s; free before={free_before} after_clone={free_after_clone} "
        f"(delta={free_before-free_after_clone})",
        flush=True,
    )

    # header byte identity for all shards (headers are never edited)
    for sh in sorted({p.name for p in src.glob("*.safetensors")}):
        hs, hs_off = read_safetensors_header(src / sh)
        hd, hd_off = read_safetensors_header(dst / sh)
        assert hs_off == hd_off, f"header size differs in {sh}: {hs_off} vs {hd_off}"
        assert hs == hd, f"header content differs in {sh}"

    # --- 2. compute all 40 merged targets (staged in memory) ---------------------
    base = BaseBF16(BASE_REPO, BASE_REV)
    staged = {}          # mod -> dict with bytes + offsets
    per_tensor = []
    base_fetch_t = 0.0
    compute_t = 0.0
    failures: list[str] = []
    delta_failures: list[str] = []

    for idx, mod in enumerate(expected_modules):
        tmod = time.time()
        shard = v2_index[mod + ".weight"]
        assert v2_index[mod + ".scales"] == shard and v2_index[mod + ".biases"] == shard
        sh_hdr, sh_baseoff = read_safetensors_header(dst / shard)
        qc = qcfg.get(mod)
        assert qc and qc.get("mode", "affine") == "affine", f"{mod}: bad qcfg {qc}"
        bits, gs = int(qc["bits"]), int(qc["group_size"])
        assert (bits, gs) == (8, 64), f"{mod}: expected 8-bit gs64, got {bits}/{gs}"

        w_meta = sh_hdr[mod + ".weight"]
        s_meta = sh_hdr[mod + ".scales"]
        b_meta = sh_hdr[mod + ".biases"]
        assert w_meta["dtype"] == "U32" and s_meta["dtype"] == "BF16" and b_meta["dtype"] == "BF16"
        rows, pack_cols = w_meta["shape"]
        s_rows, groups = s_meta["shape"]
        cols = groups * gs
        assert s_rows == rows and w_meta["shape"] == [rows, cols // 4], (
            f"{mod}: shape mismatch {w_meta['shape']} scales {s_meta['shape']}"
        )

        # old v2 bytes (src) + clone sanity (dst)
        with open(src / shard, "rb") as f:
            f.seek(sh_baseoff + w_meta["data_offsets"][0]); old_w = f.read(w_meta["data_offsets"][1] - w_meta["data_offsets"][0])
            f.seek(sh_baseoff + s_meta["data_offsets"][0]); old_s = f.read(s_meta["data_offsets"][1] - s_meta["data_offsets"][0])
            f.seek(sh_baseoff + b_meta["data_offsets"][0]); old_b = f.read(b_meta["data_offsets"][1] - b_meta["data_offsets"][0])
        with open(dst / shard, "rb") as f:
            f.seek(sh_baseoff + w_meta["data_offsets"][0]); clone_w = f.read(len(old_w))
            f.seek(sh_baseoff + s_meta["data_offsets"][0]); clone_s = f.read(len(old_s))
            f.seek(sh_baseoff + b_meta["data_offsets"][0]); clone_b = f.read(len(old_b))
        assert clone_w == old_w and clone_s == old_s and clone_b == old_b, f"{mod}: clone != src before write"

        # base BF16 via HF Range
        tb = time.time()
        layer = int(re.search(r"layers\.(\d+)\.", mod).group(1))
        rest = mod.split(f"layers.{layer}.", 1)[1]
        base_key = f"model.language_model.layers.{layer}.{rest}.weight"
        raw, bmeta = base.tensor_bytes(base_key)
        assert bmeta["dtype"] == "BF16" and bmeta["shape"] == [rows, cols], (
            f"{base_key}: {bmeta['dtype']} {bmeta['shape']} vs v2 [{rows},{cols}]"
        )
        t_bf = time.time() - tb
        base_fetch_t += t_bf
        W_base = bf16_u16_to_f32(np.frombuffer(raw, dtype=np.uint16).reshape(rows, cols)).copy()
        assert np.isfinite(W_base).all()

        # deltas
        tc = time.time()
        d_hermes = hermes.delta(mod)  # scale 2.0 already applied
        assert d_hermes.shape == (rows, cols) and np.isfinite(d_hermes).all()
        if mod in combined.mods:
            assert mod in overlap and mod.endswith(".self_attn.o_proj")
            d_comb = combined.delta(mod)  # scale 1.0
            assert d_comb.shape == (rows, cols) and np.isfinite(d_comb).all()
        else:
            d_comb = None

        intended = (d_hermes if d_comb is None else (d_hermes + d_comb)).astype(np.float32)
        w_fp32 = (W_base + intended).astype(np.float32)
        assert np.isfinite(w_fp32).all()
        t_bf16_u16 = fp32_to_bf16_u16(w_fp32)
        t_bf16_f32 = bf16_u16_to_f32(t_bf16_u16)

        # quantize on v2's grid: oMLX oQ weighted-affine 8-bit, group_size 64, uniform importance
        w_mx = mx.array(t_bf16_f32).astype(mx.bfloat16)
        q_mx, s_mx, b_mx = oq._weighted_affine_quantize(
            w_mx, gs, bits, mx.ones((w_mx.shape[-1],), mx.float32)
        )
        s_mx = s_mx.astype(mx.bfloat16)
        b_mx = b_mx.astype(mx.bfloat16)
        mx.eval(q_mx, s_mx, b_mx)
        assert q_mx.dtype == mx.uint32 and list(q_mx.shape) == w_meta["shape"]
        assert s_mx.dtype == mx.bfloat16 and list(s_mx.shape) == s_meta["shape"]
        assert b_mx.dtype == mx.bfloat16 and list(b_mx.shape) == b_meta["shape"]
        q_bytes = np.array(q_mx, dtype=np.uint32).tobytes()
        s_bytes = mx_bf16_to_bytes(s_mx)
        b_bytes = mx_bf16_to_bytes(b_mx)
        assert len(q_bytes) == w_meta["data_offsets"][1] - w_meta["data_offsets"][0]
        assert len(s_bytes) == s_meta["data_offsets"][1] - s_meta["data_offsets"][0]
        assert len(b_bytes) == b_meta["data_offsets"][1] - b_meta["data_offsets"][0]

        # dequantized result + old v2 dequant
        deq = mx.dequantize(q_mx, s_mx, b_mx, group_size=gs, bits=bits, mode="affine")
        mx.eval(deq)
        N = np.array(deq.astype(mx.float32), dtype=np.float32)
        assert N.shape == (rows, cols) and np.isfinite(N).all()
        old_q_mx = mx.array(np.frombuffer(old_w, dtype=np.uint32).reshape(w_meta["shape"]))
        old_s_mx = bf16_from_bytes(old_s, s_meta["shape"])
        old_b_mx = bf16_from_bytes(old_b, b_meta["shape"])
        old_deq = mx.dequantize(old_q_mx, old_s_mx, old_b_mx, group_size=gs, bits=bits, mode="affine")
        mx.eval(old_deq)
        old_N = np.array(old_deq.astype(mx.float32), dtype=np.float32)
        assert np.isfinite(old_N).all()

        # metrics in float64
        W64 = W_base.astype(np.float64)
        I64 = (d_comb.astype(np.float64) if d_comb is not None else 0.0) + d_hermes.astype(np.float64)
        N64 = N.astype(np.float64)
        T64 = t_bf16_f32.astype(np.float64)
        realized = N64 - W64
        delta_l2 = float(np.linalg.norm(I64))
        w_l2 = float(np.linalg.norm(W64))
        quant_res_l2 = float(np.linalg.norm(N64 - T64))
        rel_q8_err = quant_res_l2 / float(np.linalg.norm(T64))
        rel_to_delta = quant_res_l2 / delta_l2 if delta_l2 > 0 else float("inf")
        rel_to_W = quant_res_l2 / w_l2 if w_l2 > 0 else float("inf")
        # BF16 merge stage: what fraction of intended delta survives bf16_rne(W_fp32)
        bf16_delta = T64 - W64
        bf16_delta_l2 = float(np.linalg.norm(bf16_delta))
        delta_survival_bf16_norm = bf16_delta_l2 / delta_l2 if delta_l2 > 0 else 1.0
        delta_survival_bf16_energy = (bf16_delta_l2 * bf16_delta_l2) / (delta_l2 * delta_l2) if delta_l2 > 0 else 1.0
        delta_survival_bf16_proj = float(np.dot(bf16_delta.ravel(), I64.ravel()) / (delta_l2 * delta_l2)) if delta_l2 > 0 else 1.0
        entries_changed_bf16 = float(np.mean(t_bf16_u16 != np.frombuffer(raw, dtype=np.uint16).reshape(rows, cols)))
        # final quantized stage (includes 8-bit requantization noise)
        realized_l2 = float(np.linalg.norm(realized))
        delta_survival_final_norm = realized_l2 / delta_l2 if delta_l2 > 0 else 1.0
        delta_survival_final_energy = (realized_l2 * realized_l2) / (delta_l2 * delta_l2) if delta_l2 > 0 else 1.0
        delta_survival_final_proj = float(np.dot(realized.ravel(), I64.ravel()) / (delta_l2 * delta_l2)) if delta_l2 > 0 else 1.0
        delta_cosine = float(np.dot(realized.ravel(), I64.ravel()) / (realized_l2 * delta_l2)) if delta_l2 > 0 and realized_l2 > 0 else 1.0
        # primary: energy of the adapter delta retained through the bf16_rne merge
        delta_survival = delta_survival_bf16_energy
        # old v2 residual vs old target (base + combined only, no hermes) for baseline comparison
        O64 = old_N.astype(np.float64)
        old_intended = (d_comb.astype(np.float64) if d_comb is not None else 0.0)
        old_target = W64 + old_intended
        old_res_l2 = float(np.linalg.norm(O64 - old_target))
        residual_vs_old_baseline = quant_res_l2 / old_res_l2 if old_res_l2 > 0 else float("inf")
        changed_frac = float(np.mean(N != old_N))
        finite = bool(
            np.isfinite(W_base).all() and np.isfinite(d_hermes).all()
            and (d_comb is None or np.isfinite(d_comb).all())
            and np.isfinite(intended).all() and np.isfinite(w_fp32).all()
            and np.isfinite(t_bf16_f32).all() and np.isfinite(N).all()
            and np.isfinite(s_mx.astype(mx.float32)).all()
            and np.isfinite(b_mx.astype(mx.float32)).all()
            and np.isfinite(old_N).all()
        )
        if not finite:
            failures.append(f"{mod}: finite check")
        if rel_to_W >= REL_W_LIMIT:
            failures.append(f"{mod}: rel_to_W {rel_to_W:.6f} >= {REL_W_LIMIT}")
        if delta_survival < DELTA_SURVIVAL_MIN:
            delta_failures.append(f"{mod}: delta_survival(bf16_energy) {delta_survival:.6f} < {DELTA_SURVIVAL_MIN}")

        per_tensor.append({
            "key": mod,
            "base_key": base_key,
            "shard": shard,
            "bits": bits,
            "group_size": gs,
            "shape": [rows, cols],
            "W_base_l2": w_l2,
            "delta_hermes_l2": float(np.linalg.norm(d_hermes.astype(np.float64))),
            "delta_combined_l2": float(np.linalg.norm(d_comb.astype(np.float64))) if d_comb is not None else 0.0,
            "delta_intended_l2": delta_l2,
            "rel_delta_to_W": delta_l2 / w_l2 if w_l2 else float("inf"),
            "target_bf16_l2": float(np.linalg.norm(T64)),
            "q8_residual_l2": quant_res_l2,
            "rel_q8_err": rel_q8_err,
            "rel_to_delta": rel_to_delta,
            "rel_to_W": rel_to_W,
            "old_v2_residual_l2": old_res_l2,
            "residual_vs_old_baseline": residual_vs_old_baseline,
            "delta_survival": delta_survival,
            "delta_survival_bf16_norm": delta_survival_bf16_norm,
            "delta_survival_bf16_energy": delta_survival_bf16_energy,
            "delta_survival_bf16_proj": delta_survival_bf16_proj,
            "entries_changed_bf16": entries_changed_bf16,
            "delta_survival_final_norm": delta_survival_final_norm,
            "delta_survival_final_energy": delta_survival_final_energy,
            "delta_survival_final_proj": delta_survival_final_proj,
            "delta_cosine": delta_cosine,
            "changed_frac_vs_v2_deq": changed_frac,
            "finite": finite,
            "base_fetch_s": round(t_bf, 2),
            "compute_s": round(time.time() - tc, 2),
        })
        staged[mod] = {
            "shard": shard,
            "base_keys": (mod + ".weight", mod + ".scales", mod + ".biases"),
            "meta": (w_meta, s_meta, b_meta),
            "bytes": (q_bytes, s_bytes, b_bytes),
        }
        compute_t += time.time() - tc
        if (idx + 1) % 8 == 0 or idx + 1 == len(expected_modules):
            print(
                f"[merge_v3a] {idx+1}/{len(expected_modules)} {mod} survival={delta_survival:.4f} "
                f"rel_q8={rel_q8_err:.5f} fetch={t_bf:.1f}s",
                flush=True,
            )
        del W_base, d_hermes, d_comb, intended, w_fp32, t_bf16_f32, w_mx, q_mx, s_mx, b_mx
        del N, old_N, old_q_mx, old_s_mx, old_b_mx, old_deq, deq
        mx.clear_cache()

    timings["base_fetch_s"] = round(base_fetch_t, 2)
    timings["compute_s"] = round(compute_t, 2)
    survival_values = [r["delta_survival"] for r in per_tensor]
    worst_survival = min(
        per_tensor, key=lambda r: r["delta_survival"]
    )
    worst_rel_w = max(per_tensor, key=lambda r: r["rel_to_W"])
    worst_rel_delta = max(per_tensor, key=lambda r: r["rel_to_delta"])
    finite_ok = all(r["finite"] for r in per_tensor)
    survival_ok = all(r["delta_survival"] >= DELTA_SURVIVAL_MIN for r in per_tensor)
    rel_w_ok = all(r["rel_to_W"] < REL_W_LIMIT for r in per_tensor)
    worst_final_proj = min(per_tensor, key=lambda r: r["delta_survival_final_proj"])
    worst_final_norm = min(per_tensor, key=lambda r: r["delta_survival_final_norm"])
    print(
        f"[merge_v3a] gates: finite={finite_ok} delta_survival_ok={survival_ok} "
        f"min_bf16_energy_survival={worst_survival['delta_survival']:.6f} ({worst_survival['key']}) "
        f"min_bf16_norm_survival={min(r['delta_survival_bf16_norm'] for r in per_tensor):.6f} "
        f"min_final_proj={worst_final_proj['delta_survival_final_proj']:.6f} ({worst_final_proj['key']}) "
        f"worst_rel_W={worst_rel_w['rel_to_W']:.6f} ({worst_rel_w['key']}) "
        f"worst_rel_to_delta={worst_rel_delta['rel_to_delta']:.6f}",
        flush=True,
    )

    # --- 3. write staged tensors (structural gates only; delta_survival is audited) ---
    structural_ok = finite_ok and rel_w_ok and not failures
    gates_ok = structural_ok and survival_ok
    write_ok = False
    if structural_ok:
        t = time.time()
        by_shard: dict[str, list[str]] = {}
        for mod, out in staged.items():
            by_shard.setdefault(out["shard"], []).append(mod)
        for sh, mods in sorted(by_shard.items()):
            _, sh_baseoff = read_safetensors_header(dst / sh)
            with open(dst / sh, "r+b") as f:
                for mod in mods:
                    out = staged[mod]
                    for meta, b in zip(out["meta"], out["bytes"]):
                        s, e = meta["data_offsets"]
                        assert e - s == len(b)
                        f.seek(sh_baseoff + s)
                        f.write(b)
                f.flush()
                os.fsync(f.fileno())
        write_ok = True
        timings["write_s"] = round(time.time() - t, 2)
        print(f"[merge_v3a] staged 120 tensors written in {timings['write_s']}s", flush=True)
    else:
        print(f"[merge_v3a] STRUCTURAL GATES FAILED; not writing. failures={failures[:5]}", flush=True)

    # --- 4. post-write verification ---------------------------------------------
    t = time.time()
    readback_ok = False
    full_key_compare = None
    class_counts: dict[str, dict] = {}
    non_shard_check = None
    config_diff = None
    src_untouched = None
    free_after = disk_free_bytes(src.parent)

    if write_ok:
        # read-back staged bytes
        readback_bad = []
        for mod, out in staged.items():
            sh = out["shard"]
            _, bo = read_safetensors_header(dst / sh)
            with open(dst / sh, "rb") as f:
                for meta, b in zip(out["meta"], out["bytes"]):
                    s, e = meta["data_offsets"]
                    f.seek(bo + s)
                    if f.read(e - s) != b:
                        readback_bad.append(mod)
                        break
        assert not readback_bad, f"readback mismatch: {readback_bad[:5]}"
        readback_ok = True

        # classify keys + full byte compare across all shards
        def classify(k: str) -> str:
            if k in target_key_set:
                return "target"
            if "ngram_embedding" in k:
                return "ple_2bit"
            if ".switch_mlp." in k or ".experts." in k:
                return "routed_experts"
            if k.startswith("language_model.lm_head.") or k.startswith("lm_head."):
                return "lm_head"
            if k.startswith("vision_tower."):
                return "vision"
            if k.startswith("mtp."):
                return "mtp"
            if k.startswith("language_model."):
                return "language_model_other"
            return "other"

        keys_diff = []
        unexpected = []
        classes: dict[str, dict] = {}
        total_keys = 0
        for sh in sorted({p.name for p in src.glob("*.safetensors")}):
            hs, hoff = read_safetensors_header(src / sh)
            hd, doff = read_safetensors_header(dst / sh)
            assert hoff == doff and hs == hd
            with open(src / sh, "rb") as fs, open(dst / sh, "rb") as fd:
                ms = mmap.mmap(fs.fileno(), 0, access=mmap.ACCESS_READ)
                md = mmap.mmap(fd.fileno(), 0, access=mmap.ACCESS_READ)
                vs = memoryview(ms)
                vd = memoryview(md)
                try:
                    for k, meta in hs.items():
                        if k == "__metadata__":
                            continue
                        total_keys += 1
                        s, e = meta["data_offsets"]
                        same = vs[hoff + s : hoff + e] == vd[doff + s : doff + e]
                        cls = classify(k)
                        cc = classes.setdefault(cls, {"keys": 0, "identical": 0, "changed": 0})
                        cc["keys"] += 1
                        if same:
                            cc["identical"] += 1
                        else:
                            cc["changed"] += 1
                            keys_diff.append(k)
                            if k not in target_key_set:
                                unexpected.append(k)
                finally:
                    del vs, vd
                    ms.close()
                    md.close()

        changed_set = set(keys_diff)
        expected_changed = target_key_set
        missing_changed = sorted(expected_changed - changed_set)
        full_key_compare = {
            "keys_total": total_keys,
            "keys_changed": len(keys_diff),
            "expected_changed_keys": len(expected_changed),
            "computed_changed_keys": sorted(changed_set),
            "unexpected": len(unexpected),
            "unexpected_keys": unexpected[:20],
            "missing_expected_changes": missing_changed[:20],
            "classes": classes,
        }
        assert not unexpected, f"unexpected keys changed: {unexpected[:5]}"
        for cls in ("ple_2bit", "routed_experts", "lm_head", "vision", "mtp"):
            assert cls in classes and classes[cls]["changed"] == 0, f"{cls} changed"
        class_counts = classes

        # non-shard files + config diff
        src_non = {p.name: sha256_file(p) for p in sorted(src.glob("*")) if p.is_file() and not p.name.endswith(".safetensors")}
        dst_non = {p.name: sha256_file(p) for p in sorted(dst.glob("*")) if p.is_file() and not p.name.endswith(".safetensors")}
        assert src_non == dst_non, "non-shard files differ"
        non_shard_check = {"files": len(src_non), "identical": True, "sha256": src_non}
        cfg_src = json.loads((src / "config.json").read_text())
        cfg_dst = json.loads((dst / "config.json").read_text())
        cdiff = json_diff(cfg_src, cfg_dst, "config")
        config_diff = {
            "identical": not cdiff,
            "diff": cdiff,
            "sha256_src": sha256_file(src / "config.json"),
            "sha256_dst": sha256_file(dst / "config.json"),
        }

        # v2 untouched (stat snapshot)
        src_snapshot_after = file_snapshot(src)
        src_untouched = {
            "identical": src_snapshot_before == src_snapshot_after,
            "files": len(src_snapshot_before),
            "snapshot_before": src_snapshot_before,
            "snapshot_after": src_snapshot_after,
        }
        assert src_untouched["identical"], "v2 source changed!"
    timings["verify_s"] = round(time.time() - t, 2)

    # --- 5. sizes + audit -------------------------------------------------------
    src_bytes = dir_bytes(src)
    dst_bytes = dir_bytes(dst)
    size_info = {
        "src_dir_bytes": src_bytes,
        "dst_dir_bytes": dst_bytes,
        "dir_bytes_delta": dst_bytes - src_bytes,
        "src_files": sum(1 for p in src.rglob("*") if p.is_file()),
        "dst_files": sum(1 for p in dst.rglob("*") if p.is_file()),
        "src_shards": sorted(p.name for p in src.glob("*.safetensors")),
        "v2_index_total_size": json.loads((src / "model.safetensors.index.json").read_text()).get("metadata", {}).get("total_size"),
        "written_target_bytes": sum(len(b) for out in staged.values() for b in out["bytes"]) if write_ok else 0,
        "written_target_tensors": sum(len(out["bytes"]) for out in staged.values()) if write_ok else 0,
        "disk_free_bytes_before_clone": free_before,
        "disk_free_bytes_after_clone": free_after_clone,
        "disk_free_bytes_after_merge": free_after,
        "physical_disk_added_clone_bytes": free_before - free_after_clone,
        "physical_disk_added_total_bytes": free_before - free_after,
    }
    audit = {
        "schema": "venus-training-prep/merge_v3a/1",
        "generated_utc": now(),
        "command": " ".join(sys.argv),
        "host": {"platform": sys.platform, "python": sys.version.split()[0]},
        "paths": {"src": str(src), "dst": str(dst), "audit": str(audit_path)},
        "pipeline": {
            "formula": "W_fp32 = bf16_AgentVenus + 1.0*delta_combined(only self_attn.o_proj) + 2.0*delta_hermes; W_bf16 = bf16_rne(W_fp32); W_q8 = affine_quantize(W_bf16, bits=8, group_size=64, mode='affine')",
            "base_fetch": "HTTP Range from inclusionAI/Agent-Venus-35BA3B@b462b7c0",
            "no_dequant_add_requant_path": True,
            "bf16_rounding": "IEEE-754 round-to-nearest-even, implemented in uint32 bit arithmetic",
        },
        "inputs": {
            "base_repo": BASE_REPO,
            "base_rev": BASE_REV,
            "base_bf16_fetched_bytes": base.fetched_bytes,
            "base_bf16_fetched_tensors": base.fetched_tensors,
            "base_bf16_fetched_shards": sorted(base.fetched_shards),
            "hermes_adapter": {
                "repo": HERMES_REPO,
                "rev": HERMES_REV,
                "file": str(hermes_weights),
                "bytes": hermes_weights.stat().st_size,
                "sha256": hermes_sha,
                "r": hermes.r,
                "alpha": hermes.alpha,
                "scale": hermes.scale,
                "modules": len(hermes.mods),
                "tensors": hermes.tensors,
            },
            "combined_adapter": {
                "dir": str(COMBINED_DIR),
                "r": combined.r,
                "alpha": combined.alpha,
                "scale": combined.scale,
                "modules": len(combined.mods),
                "overlap_modules": overlap,
            },
        },
        "targets": {
            "full_attention_layers": full_layers,
            "submodules": list(SUBMODS),
            "expected_modules": len(expected_modules),
            "expected_tensors": len(target_keys),
            "target_shards": target_shards,
        },
        "criteria": {
            "delta_survival_min": DELTA_SURVIVAL_MIN,
            "rel_to_W_max": REL_W_LIMIT,
            "delta_survival_primary": "delta_survival_bf16_energy: ||bf16_rne(W_fp32) - W_base||_2^2 / ||intended||_2^2 (fraction of adapter delta energy retained through the bf16_rne merge step; intended = delta_combined(if overlap) + delta_hermes)",
            "delta_survival_bf16_norm_definition": "||bf16_rne(W_fp32) - W_base||_2 / ||intended||_2",
            "delta_survival_bf16_proj_definition": "<bf16_rne(W_fp32) - W_base, intended> / ||intended||_2^2",
            "delta_survival_final_proj_definition": "<dequant(W_q8) - W_base, intended> / ||intended||_2^2 (includes 8-bit requantization noise)",
            "delta_survival_final_norm_definition": "||dequant(W_q8) - W_base||_2 / ||intended||_2 (includes 8-bit requantization noise)",
            "rel_q8_err_definition": "||dequant(W_q8) - bf16_rne(W_fp32)||_2 / ||bf16_rne(W_fp32)||_2",
            "delta_cosine_definition": "cos(dequant(W_q8) - W_base, intended)",
        },
        "gates": {
            "finite": finite_ok,
            "delta_survival_pass": survival_ok,
            "rel_to_W_pass": rel_w_ok,
            "structural_ok": structural_ok,
            "min_delta_survival": worst_survival["delta_survival"],
            "min_delta_survival_key": worst_survival["key"],
            "max_delta_survival": max(survival_values),
            "mean_delta_survival": float(np.mean(survival_values)),
            "min_bf16_norm_survival": min(r["delta_survival_bf16_norm"] for r in per_tensor),
            "min_bf16_proj_survival": min(r["delta_survival_bf16_proj"] for r in per_tensor),
            "min_final_proj_survival": worst_final_proj["delta_survival_final_proj"],
            "min_final_proj_key": worst_final_proj["key"],
            "min_final_norm_survival": worst_final_norm["delta_survival_final_norm"],
            "worst_rel_to_W": worst_rel_w["rel_to_W"],
            "worst_rel_to_W_key": worst_rel_w["key"],
            "worst_rel_q8_err": max(r["rel_q8_err"] for r in per_tensor),
            "worst_rel_to_delta": worst_rel_delta["rel_to_delta"],
            "worst_rel_to_delta_key": worst_rel_delta["key"],
            "structural_failures": failures,
            "delta_survival_failures": delta_failures,
            "delta_survival_failure_count": len(delta_failures),
            "write_ok": write_ok,
            "readback_ok": readback_ok,
        },
        "per_tensor": per_tensor,
        "untouched": {
            "full_key_compare": full_key_compare,
            "class_counts": class_counts,
            "non_shard_files": non_shard_check,
        },
        "config_diff": config_diff,
        "src_untouched": {
            "identical": src_untouched["identical"] if src_untouched else None,
            "files": src_untouched["files"] if src_untouched else None,
        },
        "sizes": size_info,
        "timings": {**timings, "total_s": round(time.time() - t_start, 2)},
        "verdict": {
            "ok": bool(gates_ok and write_ok and readback_ok),
            "built": bool(write_ok and readback_ok),
            "delta_survival_pass": survival_ok,
            "structural_ok": structural_ok,
        },
    }
    audit_path.write_text(json.dumps(audit, indent=1, sort_keys=False) + "\n")
    print(f"[merge_v3a] audit -> {audit_path}", flush=True)
    print(
        f"[merge_v3a] timings: {json.dumps(audit['timings'])} sizes: written={size_info['written_target_bytes']} "
        f"dst_dir={dst_bytes} disk_added_total={size_info['physical_disk_added_total_bytes']}",
        flush=True,
    )
    print(
        f"[merge_v3a] verdict: ok={audit['verdict']['ok']} built={audit['verdict']['built']} "
        f"min_bf16_energy_survival={audit['gates']['min_delta_survival']:.6f} "
        f"min_final_proj={audit['gates']['min_final_proj_survival']:.6f} "
        f"worst_rel_q8_err={max(r['rel_q8_err'] for r in per_tensor):.6f} "
        f"worst_rel_to_delta={worst_rel_delta['rel_to_delta']:.6f}",
        flush=True,
    )
    hermes.close()
    combined.close()
    return 0 if audit["verdict"]["ok"] else 3


if __name__ == "__main__":
    sys.exit(main())
