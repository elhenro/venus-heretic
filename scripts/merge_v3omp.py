#!/opt/homebrew/bin/python3.11
"""Build v3-omp = v2 + harness-hub/Qwen4-35B-A3B-omp-adapted, grid-aware.

Fixes both v3a failures:
  - no bf16_rne before quantization: w_fp32 = fp32(bf16 base inclusionAI@b462b7c0)
    + fp32(combined Heretic delta, alpha/r=1.0, only the 10 self_attn.o_proj)
    + fp32(omp delta, alpha/r=64/32=2.0)
  - do NOT recompute scales/biases: read v2's stored per-group affine scales/biases
    for the 40 full-attention q/k/v/o targets; q_new = clip(rint((w_fp32 - bias)/scale)),
    pack into the v2 uint32 weight layout, write ONLY the packed `.weight` bytes.
    Scales/biases/headers/all non-target keys stay byte-identical.

Gate: mean(proj_vs_zero) >= 0.90 over the 40 targets, where
  dQ = dequant(new q on v2 grid) - dequant(v2 q on v2 grid)
  d  = adapter-only omp delta (alpha/r=2.0 * B @ A)
  proj_vs_zero = <dQ, d> / ||d||^2
If the gate fails: no clone/write/upload; audit is still written and the process exits 4.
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
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

# Reuse the read-only Range/PEFT/safetensors helpers from merge_v3a.
import merge_v3a as v3a

REPO_ROOT = SCRIPT_DIR.parent
SRC_DEFAULT = Path(
    "/Users/henryschober/venus-heretic/work/Agent-Venus-35BA3B-Heretic-v1-ple2bit-gs64"
)
DST_DEFAULT = Path(
    Path.home() / "llm-lab/venus-training-prep/Agent-Venus-35BA3B-Heretic-v1-ple2bit-gs64-omp"
)
AUDIT_DEFAULT = REPO_ROOT / "audit" / "v3omp-merge-audit.json"
COMBINED_DIR = Path("/Users/henryschober/venus-heretic/adapters/combined-r50-nt-think")

BASE_REPO = v3a.BASE_REPO
BASE_REV = v3a.BASE_REV
OMP_REPO = "harness-hub/Qwen4-35B-A3B-omp-adapted"
OMP_REV = "7a7e860f26329639cdaa63131d91e25b7a6a4c4e"
OMP_LICENSE = "apache-2.0"
OMP_CACHE = REPO_ROOT / ".cache" / "omp-adapted"
OMP_ADAPTER_SIZE = 27537056
SUBMODS = ("q_proj", "k_proj", "v_proj", "o_proj")
BITS, GROUP_SIZE = 8, 64
PROJ_GATE_MEAN = 0.90
UA = "venus-training-prep/merge_v3omp"


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def read_tensor_bytes(shard_path: Path, meta: dict) -> bytes:
    _, baseoff = v3a.read_safetensors_header(shard_path)
    s, e = meta["data_offsets"]
    with open(shard_path, "rb") as f:
        f.seek(baseoff + s)
        b = f.read(e - s)
    assert len(b) == e - s, f"short read in {shard_path} {meta}"
    return b


def ensure_omp_adapter() -> tuple[Path, Path]:
    OMP_CACHE.mkdir(parents=True, exist_ok=True)
    ap = OMP_CACHE / "adapter_model.safetensors"
    cp = OMP_CACHE / "adapter_config.json"
    v3a.download(
        f"https://huggingface.co/{OMP_REPO}/resolve/{OMP_REV}/adapter_model.safetensors",
        ap,
        expected_size=OMP_ADAPTER_SIZE,
    )
    v3a.download(
        f"https://huggingface.co/{OMP_REPO}/resolve/{OMP_REV}/adapter_config.json",
        cp,
    )
    return ap, cp


def packed_weight_bytes(q_new: np.ndarray, rows: int, pack_cols: int) -> bytes:
    """Pack [rows, cols] uint8 codes into MLX uint32 affine layout (4 bytes/u32)."""
    assert q_new.dtype == np.uint8 and q_new.shape == (rows, pack_cols * 4)
    return np.ascontiguousarray(q_new).reshape(rows, pack_cols, 4).tobytes()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(SRC_DEFAULT))
    ap.add_argument("--dst", default=str(DST_DEFAULT))
    ap.add_argument("--audit", default=str(AUDIT_DEFAULT))
    ap.add_argument("--always-clean", action="store_true", help="remove existing dst first")
    ap.add_argument(
        "--targets-fp16",
        action="store_true",
        help="store the 40 target projections as fp16 on top of dequant_v2 + omp; remove their scales/biases and rebuild shards/index/config",
    )
    args = ap.parse_args()
    if args.targets_fp16:
        return run_targets_fp16(args)

    t_start = time.time()
    timings: dict[str, float] = {}
    src = Path(args.src).resolve()
    dst = Path(args.dst).resolve()
    audit_path = Path(args.audit).resolve()
    assert src.is_dir(), f"missing v2 source: {src}"
    assert src != dst, "src and dst must differ"
    assert not dst.exists() or args.always_clean, f"dst exists: {dst} (use --always-clean)"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[v3omp] src={src}\n[v3omp] dst={dst}\n[v3omp] audit={audit_path}", flush=True)

    # --- 0. preflight ---------------------------------------------------------
    src_cfg = json.loads((src / "config.json").read_text())
    qcfg = src_cfg["quantization"]
    layer_types = src_cfg["text_config"]["layer_types"]
    full_layers = [i for i, t in enumerate(layer_types) if t == "full_attention"]
    expected_modules = [
        f"language_model.model.layers.{L}.self_attn.{m}"
        for L in full_layers
        for m in SUBMODS
    ]
    assert len(expected_modules) == 40, len(expected_modules)
    print(f"[v3omp] full-attention layers: {full_layers} -> {len(expected_modules)} targets", flush=True)

    omp_weights, omp_cfg = ensure_omp_adapter()
    omp = v3a.Adapter(omp_weights, omp_cfg)
    omp_sha = sha256_file(omp_weights)
    assert omp_weights.stat().st_size == OMP_ADAPTER_SIZE
    assert omp.r == 32 and int(omp.alpha) == 64 and omp.scale == 2.0, (omp.r, omp.alpha, omp.scale)
    assert omp.tensors == 80 and len(omp.mods) == 40
    assert set(omp.mods) == set(expected_modules), (
        f"omp targets != expected: extra={sorted(set(omp.mods)-set(expected_modules))[:4]} "
        f"missing={sorted(set(expected_modules)-set(omp.mods))[:4]}"
    )
    combined = v3a.Adapter(
        COMBINED_DIR / "adapter_model.safetensors", COMBINED_DIR / "adapter_config.json"
    )
    assert combined.r == 52 and combined.alpha == 52 and combined.scale == 1.0
    overlap = sorted(set(combined.mods) & set(expected_modules))
    expected_overlap = sorted(
        f"language_model.model.layers.{L}.self_attn.o_proj" for L in full_layers
    )
    assert overlap == expected_overlap, (len(overlap), len(expected_overlap))
    print(
        f"[v3omp] adapters ok: omp r={omp.r} alpha={omp.alpha} scale={omp.scale} "
        f"({omp.tensors} tensors, {omp_weights.stat().st_size} B, sha256={omp_sha[:16]}...); "
        f"combined r={combined.r} alpha={combined.alpha} scale={combined.scale} overlap={len(overlap)}",
        flush=True,
    )

    v2_index = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    target_weight_keys = [mod + ".weight" for mod in expected_modules]
    target_keys = sorted(
        k for mod in expected_modules for k in (mod + ".weight", mod + ".scales", mod + ".biases")
    )
    target_weight_set = set(target_weight_keys)
    target_key_set = set(target_keys)
    target_shards = sorted({v2_index[k] for k in target_weight_keys})
    print(
        f"[v3omp] v2 targets: 40 modules / 120 tensors (40 weight + 80 scales/biases) -> shards {target_shards}",
        flush=True,
    )

    src_snapshot_before = v3a.file_snapshot(src)

    # --- 1. compute all 40 grid-aware targets (no writes yet) -----------------
    base = v3a.BaseBF16(BASE_REPO, BASE_REV)
    staged: dict[str, dict] = {}
    per_tensor: list[dict] = []
    base_fetch_t = 0.0
    compute_t = 0.0
    structural_failures: list[str] = []
    finite_ok = True

    for idx, mod in enumerate(expected_modules):
        tmod = time.time()
        layer = int(re.search(r"layers\.(\d+)\.", mod).group(1))
        sub = mod.split(".")[-1]
        shard = v2_index[mod + ".weight"]
        assert v2_index[mod + ".scales"] == shard and v2_index[mod + ".biases"] == shard
        sh_hdr, sh_baseoff = v3a.read_safetensors_header(src / shard)
        qc = qcfg.get(mod)
        assert qc and qc.get("mode", "affine") == "affine", f"{mod}: bad qcfg {qc}"
        bits, gs = int(qc["bits"]), int(qc["group_size"])
        assert (bits, gs) == (BITS, GROUP_SIZE), f"{mod}: expected 8-bit gs64, got {bits}/{gs}"

        w_meta = sh_hdr[mod + ".weight"]
        s_meta = sh_hdr[mod + ".scales"]
        b_meta = sh_hdr[mod + ".biases"]
        assert w_meta["dtype"] == "U32" and s_meta["dtype"] == "BF16" and b_meta["dtype"] == "BF16"
        rows, pack_cols = w_meta["shape"]
        s_rows, groups = s_meta["shape"]
        cols = groups * gs
        assert s_rows == rows and pack_cols == cols // 4, (
            f"{mod}: shape mismatch weight={w_meta['shape']} scales={s_meta['shape']}"
        )

        old_w = read_tensor_bytes(src / shard, w_meta)
        old_s = read_tensor_bytes(src / shard, s_meta)
        old_b = read_tensor_bytes(src / shard, b_meta)
        old_q = np.frombuffer(old_w, dtype=np.uint8).reshape(rows, cols)
        s_u16 = np.frombuffer(old_s, dtype=np.uint16).reshape(rows, groups)
        b_u16 = np.frombuffer(old_b, dtype=np.uint16).reshape(rows, groups)
        scale_f = v3a.bf16_u16_to_f32(s_u16)
        bias_f = v3a.bf16_u16_to_f32(b_u16)
        if not (np.isfinite(scale_f).all() and np.isfinite(bias_f).all()):
            structural_failures.append(f"{mod}: non-finite scale/bias")
        if np.any(scale_f == 0):
            structural_failures.append(f"{mod}: zero affine scale")
        s_rep = np.repeat(scale_f, gs, axis=1)
        b_rep = np.repeat(bias_f, gs, axis=1)

        # base BF16 via HF Range
        tb = time.time()
        rest = mod.split(f"layers.{layer}.", 1)[1]
        base_key = f"model.language_model.layers.{layer}.{rest}.weight"
        raw_base, bmeta = base.tensor_bytes(base_key)
        assert bmeta["dtype"] == "BF16" and bmeta["shape"] == [rows, cols], (
            f"{base_key}: {bmeta['dtype']} {bmeta['shape']} vs [{rows},{cols}]"
        )
        t_bf = time.time() - tb
        base_fetch_t += t_bf
        W_base = v3a.bf16_u16_to_f32(
            np.frombuffer(raw_base, dtype=np.uint16).reshape(rows, cols)
        ).copy()

        tc = time.time()
        d_omp = omp.delta(mod)
        assert d_omp.shape == (rows, cols) and np.isfinite(d_omp).all()
        if mod in combined.mods:
            assert mod.endswith(".self_attn.o_proj")
            d_comb = combined.delta(mod)
            assert d_comb.shape == (rows, cols) and np.isfinite(d_comb).all()
        else:
            d_comb = None

        # fp32 merge; NO bf16_rne before quantization
        w_fp32 = W_base.astype(np.float32)
        if d_comb is not None:
            w_fp32 = (w_fp32 + d_comb.astype(np.float32)).astype(np.float32)
        w_fp32 = (w_fp32 + d_omp.astype(np.float32)).astype(np.float32)
        if not np.isfinite(w_fp32).all():
            structural_failures.append(f"{mod}: non-finite w_fp32")

        # quantize onto v2's stored grid (scales/biases untouched)
        raw_q = (w_fp32 - b_rep) / s_rep
        q_unclipped = np.rint(raw_q)
        clip_mask = (q_unclipped < 0) | (q_unclipped > 255)
        q_new = np.clip(q_unclipped, 0, 255).astype(np.uint8)
        clipped_lo_frac = float(np.mean(q_unclipped < 0))
        clipped_hi_frac = float(np.mean(q_unclipped > 255))
        clipped_frac = float(np.mean(clip_mask))
        flip_frac = float(np.mean(q_new != old_q))
        flip_count = int(np.count_nonzero(q_new != old_q))
        packed = packed_weight_bytes(q_new, rows, pack_cols)
        assert len(packed) == w_meta["data_offsets"][1] - w_meta["data_offsets"][0]
        assert np.array_equal(
            np.frombuffer(packed, dtype=np.uint8).reshape(rows, cols), q_new
        )
        q_new_u32 = np.frombuffer(packed, dtype=np.uint32).reshape(rows, pack_cols)
        assert q_new_u32.shape == (rows, pack_cols)

        # audit math: exact float64 dequant on the stored BF16 grid
        s64 = s_rep.astype(np.float64)
        b64 = b_rep.astype(np.float64)
        w64 = w_fp32.astype(np.float64)
        new_deq = q_new.astype(np.float64) * s64 + b64
        dQ = (q_new.astype(np.float64) - old_q.astype(np.float64)) * s64
        d = d_omp.astype(np.float64)
        d_comb64 = d_comb.astype(np.float64) if d_comb is not None else None
        d_full = d if d_comb64 is None else (d + d_comb64)
        d_l2 = float(np.linalg.norm(d))
        dQ_l2 = float(np.linalg.norm(dQ))
        assert d_l2 > 0
        dot = float(np.dot(dQ.ravel(), d.ravel()))
        proj_vs_zero = dot / (d_l2 * d_l2)
        lora_cos = dot / (dQ_l2 * d_l2) if dQ_l2 > 0 else 0.0
        requant_rel_l2 = float(np.linalg.norm(new_deq - w64) / np.linalg.norm(w64))
        # Exact target baseline (base + combined only, no omp): isolates adapter-only
        base_pre_omp = w64 - d
        proj_exact = float(np.dot((new_deq - base_pre_omp).ravel(), d.ravel()) / (d_l2 * d_l2))
        # Full delta reference (combined + omp) vs v2 baseline
        d_full_l2 = float(np.linalg.norm(d_full))
        dot_full = float(np.dot(dQ.ravel(), d_full.ravel()))
        proj_vs_zero_full = dot_full / (d_full_l2 * d_full_l2) if d_full_l2 > 0 else 0.0
        finite = bool(
            np.isfinite(W_base).all() and np.isfinite(d_omp).all()
            and (d_comb is None or np.isfinite(d_comb).all())
            and np.isfinite(w_fp32).all() and np.isfinite(new_deq).all()
            and np.isfinite(dQ).all() and np.isfinite(scale_f).all()
            and np.isfinite(bias_f).all()
        )
        if not finite:
            structural_failures.append(f"{mod}: finite check")

        rec = {
            "key": mod,
            "layer": layer,
            "submodule": sub,
            "shard": shard,
            "shape": [rows, cols],
            "grid": {"bits": bits, "group_size": gs, "mode": "affine"},
            "overlaps_combined": d_comb is not None,
            "W_base_l2": float(np.linalg.norm(W_base.astype(np.float64))),
            "delta_omp_l2": d_l2,
            "delta_combined_l2": float(np.linalg.norm(d_comb64)) if d_comb64 is not None else 0.0,
            "delta_full_l2": d_full_l2,
            "delta_omp_to_W": d_l2 / float(np.linalg.norm(W_base.astype(np.float64))),
            "dQ_l2": dQ_l2,
            "dQ_rel_l2": dQ_l2 / float(np.linalg.norm(W_base.astype(np.float64))),
            "proj_vs_zero": proj_vs_zero,
            "proj_vs_zero_full": proj_vs_zero_full,
            "proj_vs_zero_exact_target": proj_exact,
            "lora_subspace_cos": lora_cos,
            "lora_subspace_cos_sq": lora_cos * lora_cos,
            "requant_rel_l2": requant_rel_l2,
            "flip_frac_vs_v2": flip_frac,
            "flip_count_vs_v2": flip_count,
            "clipped_frac": clipped_frac,
            "clipped_lo_frac": clipped_lo_frac,
            "clipped_hi_frac": clipped_hi_frac,
            "finite": finite,
            "base_fetch_s": round(t_bf, 2),
            "compute_s": round(time.time() - tc, 2),
        }
        per_tensor.append(rec)
        staged[mod] = {
            "shard": shard,
            "weight_key": mod + ".weight",
            "weight_meta": w_meta,
            "weight_bytes": packed,
            "scales_key": mod + ".scales",
            "biases_key": mod + ".biases",
            "scales_meta": s_meta,
            "biases_meta": b_meta,
            "old_scales_sha256": hashlib.sha256(old_s).hexdigest(),
            "old_biases_sha256": hashlib.sha256(old_b).hexdigest(),
        }
        compute_t += time.time() - tc
        if (idx + 1) % 4 == 0 or idx + 1 == len(expected_modules):
            print(
                f"[v3omp] {idx+1}/{len(expected_modules)} L{layer}.{sub} proj={proj_vs_zero:.4f} "
                f"cos={lora_cos:.4f} flip={flip_frac:.4f} clip={clipped_frac:.6f} "
                f"requant={requant_rel_l2:.5f} fetch={t_bf:.1f}s",
                flush=True,
            )
        del W_base, d_omp, d_comb, w_fp32, s_rep, b_rep, s64, b64, w64, new_deq, dQ
        del d, d_comb64, d_full, raw_q, q_unclipped, clip_mask, q_new, old_q
        if idx % 4 == 3:
            gc_collect()

    timings["base_fetch_s"] = round(base_fetch_t, 2)
    timings["compute_s"] = round(compute_t, 2)

    proj_vals = [r["proj_vs_zero"] for r in per_tensor]
    mean_proj = float(np.mean(proj_vals))
    min_proj = float(min(proj_vals))
    max_proj = float(max(proj_vals))
    min_key = per_tensor[proj_vals.index(min_proj)]["key"]
    count_below = int(sum(v < PROJ_GATE_MEAN for v in proj_vals))
    gate_pass = bool(mean_proj >= PROJ_GATE_MEAN and finite_ok and not structural_failures)
    print(
        f"[v3omp] gate: mean_proj_vs_zero={mean_proj:.6f} (need >= {PROJ_GATE_MEAN}); "
        f"min={min_proj:.6f} ({min_key}); count_below_{PROJ_GATE_MEAN}={count_below}/40; "
        f"gate_pass={gate_pass}",
        flush=True,
    )

    per_layer = []
    for L in full_layers:
        rows_l = [r for r in per_tensor if r["layer"] == L]
        by_sub = {r["submodule"]: r for r in rows_l}
        per_layer.append({
            "layer": L,
            "mean_proj_vs_zero": float(np.mean([r["proj_vs_zero"] for r in rows_l])),
            "min_proj_vs_zero": float(min(r["proj_vs_zero"] for r in rows_l)),
            "mean_lora_subspace_cos": float(np.mean([r["lora_subspace_cos"] for r in rows_l])),
            "mean_requant_rel_l2": float(np.mean([r["requant_rel_l2"] for r in rows_l])),
            "mean_flip_frac_vs_v2": float(np.mean([r["flip_frac_vs_v2"] for r in rows_l])),
            "mean_clipped_frac": float(np.mean([r["clipped_frac"] for r in rows_l])),
            "by_submodule": {
                s: {
                    "proj_vs_zero": by_sub[s]["proj_vs_zero"],
                    "proj_vs_zero_exact_target": by_sub[s]["proj_vs_zero_exact_target"],
                    "lora_subspace_cos": by_sub[s]["lora_subspace_cos"],
                    "requant_rel_l2": by_sub[s]["requant_rel_l2"],
                    "flip_frac_vs_v2": by_sub[s]["flip_frac_vs_v2"],
                    "clipped_frac": by_sub[s]["clipped_frac"],
                    "delta_omp_l2": by_sub[s]["delta_omp_l2"],
                }
                for s in SUBMODS
            },
        })

    overlap_adapter_only = [
        {
            "key": r["key"],
            "layer": r["layer"],
            "proj_vs_zero": r["proj_vs_zero"],
            "proj_vs_zero_exact_target": r["proj_vs_zero_exact_target"],
            "lora_subspace_cos": r["lora_subspace_cos"],
            "delta_omp_l2": r["delta_omp_l2"],
            "delta_combined_l2": r["delta_combined_l2"],
            "dQ_l2": r["dQ_l2"],
            "flip_frac_vs_v2": r["flip_frac_vs_v2"],
            "clipped_frac": r["clipped_frac"],
            "requant_rel_l2": r["requant_rel_l2"],
            "note": "adapter-only d = omp delta (combined already in v2 baseline); dQ = new grid dequant - v2 grid dequant",
        }
        for r in per_tensor
        if r["overlaps_combined"]
    ]
    assert len(overlap_adapter_only) == 10

    def build_audit(*, built: bool, write_ok: bool, readback_ok: bool,
                    full_key_compare, class_counts, non_shard_check, config_diff,
                    src_untouched, size_info, free_before, free_after_clone, free_after) -> dict:
        return {
            "schema": "venus-training-prep/merge_v3omp/1",
            "generated_utc": now(),
            "command": " ".join(sys.argv),
            "host": {"platform": sys.platform, "python": sys.version.split()[0]},
            "paths": {"src": str(src), "dst": str(dst), "audit": str(audit_path)},
            "pipeline": {
                "formula": "w_fp32 = fp32(bf16 inclusionAI@b462b7c0) + fp32(combined_delta, scale=1.0, only 10 self_attn.o_proj) + fp32(omp_delta, scale=2.0); q_new = clip(rint((w_fp32 - bias_v2)/scale_v2), 0, 255); only packed .weight uint32 bytes rewritten; scales/biases untouched",
                "grid": "v2 stored affine 8-bit group_size=64 per target; dequant = q * scale_bf16 + bias_bf16",
                "rounding": "np.rint (IEEE round-to-nearest-even) on float32 quotient; matches mx.round tie behavior",
                "no_dequant_add_requant_path": True,
                "no_bf16_rne_before_quantization": True,
                "scales_biases_recomputed": False,
                "only_packed_weight_ints_change": True,
                "clone_after_gate": True,
            },
            "inputs": {
                "base_repo": BASE_REPO,
                "base_rev": BASE_REV,
                "base_bf16_fetched_bytes": base.fetched_bytes,
                "base_bf16_fetched_tensors": base.fetched_tensors,
                "base_bf16_fetched_shards": sorted(base.fetched_shards),
                "omp_adapter": {
                    "repo": OMP_REPO,
                    "rev": OMP_REV,
                    "license": OMP_LICENSE,
                    "file": str(omp_weights),
                    "bytes": omp_weights.stat().st_size,
                    "sha256": omp_sha,
                    "r": omp.r,
                    "alpha": omp.alpha,
                    "scale": omp.scale,
                    "modules": len(omp.mods),
                    "tensors": omp.tensors,
                    "base_rev_trained": "849378c8",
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
                "expected_tensors_total": len(target_keys),
                "expected_weight_tensors": len(target_weight_keys),
                "target_weight_shards": target_shards,
            },
            "criteria": {
                "gate": "mean(proj_vs_zero) >= 0.90 over 40 targets",
                "proj_vs_zero_definition": "<dQ, d> / ||d||_2^2, where dQ = dequant(q_new on v2 grid) - dequant(q_v2 on v2 grid) and d = adapter-only omp delta (scale 2.0 * B@A). For the 10 overlapping o_proj, d excludes the combined Heretic delta (already in the v2 baseline); dQ is the change relative to v2.",
                "proj_vs_zero_exact_target_definition": "<dequant(q_new) - (W_base + combined_delta), d_omp> / ||d_omp||_2^2 (baseline without omp; isolates adapter-only in exact target space)",
                "proj_vs_zero_full_definition": "<dQ, d_omp + d_combined> / ||d_omp + d_combined||_2^2 reference only (not gate)",
                "lora_subspace_cos_definition": "cos(dQ, d_omp) = <dQ,d_omp> / (||dQ||_2 * ||d_omp||_2)",
                "requant_rel_l2_definition": "||dequant(q_new) - w_fp32||_2 / ||w_fp32||_2",
                "flip_frac_vs_v2_definition": "fraction of 8-bit codes where q_new != q_v2",
                "clipped_frac_definition": "fraction of elements where rint((w_fp32 - bias)/scale) is outside [0,255] before clip; lo/hi split reported",
                "overlap_isolation": "adapter-only delta for the 10 overlapping o_proj uses d = d_omp only; combined delta is in the v2 baseline and is not part of d",
            },
            "gates": {
                "gate_pass": gate_pass,
                "proj_gate_mean": PROJ_GATE_MEAN,
                "mean_proj_vs_zero": mean_proj,
                "min_proj_vs_zero": min_proj,
                "min_proj_vs_zero_key": min_key,
                "max_proj_vs_zero": max_proj,
                "count_below_0_90": count_below,
                "count_total": len(proj_vals),
                "finite": finite_ok,
                "structural_failures": structural_failures,
                "write_ok": write_ok,
                "readback_ok": readback_ok,
            },
            "per_tensor": per_tensor,
            "per_layer": per_layer,
            "overlap_adapter_only": overlap_adapter_only,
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
                "ok": bool(gate_pass and built and write_ok and readback_ok),
                "built": bool(built),
                "gate_pass": gate_pass,
                "uploaded": False,
                "upload_note": "not uploaded (gate failed, stop as required)" if not gate_pass else "upload handled separately after gate pass",
            },
        }

    # --- 2. gate check: stop before clone/write if it fails -------------------
    free_before = v3a.disk_free_bytes(src.parent)
    if not gate_pass:
        size_info = {
            "written_target_bytes": 0,
            "written_target_tensors": 0,
            "physical_disk_added_clone_bytes": 0,
            "physical_disk_added_total_bytes": 0,
        }
        audit = build_audit(
            built=False, write_ok=False, readback_ok=False,
            full_key_compare=None, class_counts=None, non_shard_check=None,
            config_diff=None, src_untouched=None, size_info=size_info,
            free_before=free_before, free_after_clone=None, free_after=free_before,
        )
        audit_path.write_text(json.dumps(audit, indent=1, sort_keys=False) + "\n")
        print(f"[v3omp] GATE FAILED -> no clone, no upload. audit -> {audit_path}", flush=True)
        omp.close(); combined.close()
        return 4

    # --- 3. clone + write (gate passed) --------------------------------------
    if dst.exists():
        shutil.rmtree(dst)
    t = time.time()
    subprocess.run(["cp", "-c", "-R", str(src), str(dst)], check=True)
    timings["clone_s"] = round(time.time() - t, 2)
    free_after_clone = v3a.disk_free_bytes(src.parent)
    assert dst.is_dir()
    print(
        f"[v3omp] cloned in {timings['clone_s']}s; free before={free_before} "
        f"after_clone={free_after_clone} (delta={free_before-free_after_clone})",
        flush=True,
    )

    for sh in sorted({p.name for p in src.glob("*.safetensors")}):
        hs, hs_off = v3a.read_safetensors_header(src / sh)
        hd, hd_off = v3a.read_safetensors_header(dst / sh)
        assert hs_off == hd_off and hs == hd, f"header differs in {sh}"

    write_ok = False
    if finite_ok and not structural_failures:
        t = time.time()
        by_shard: dict[str, list[str]] = {}
        for mod, out in staged.items():
            by_shard.setdefault(out["shard"], []).append(mod)
        for sh, mods in sorted(by_shard.items()):
            _, sh_baseoff = v3a.read_safetensors_header(dst / sh)
            with open(dst / sh, "r+b") as f:
                for mod in mods:
                    out = staged[mod]
                    meta = out["weight_meta"]
                    b = out["weight_bytes"]
                    s, e = meta["data_offsets"]
                    assert e - s == len(b)
                    f.seek(sh_baseoff + s)
                    f.write(b)
                f.flush()
                os.fsync(f.fileno())
        write_ok = True
        timings["write_s"] = round(time.time() - t, 2)
        print(f"[v3omp] wrote 40 packed weight tensors in {timings['write_s']}s", flush=True)

    # --- 4. readback + structural verification -------------------------------
    t = time.time()
    readback_ok = False
    full_key_compare = None
    class_counts: dict[str, dict] = {}
    non_shard_check = None
    config_diff = None
    src_untouched = None
    if write_ok:
        bad = []
        for mod, out in staged.items():
            sh = out["shard"]
            _, bo = v3a.read_safetensors_header(dst / sh)
            with open(dst / sh, "rb") as f:
                s, e = out["weight_meta"]["data_offsets"]
                f.seek(bo + s)
                if f.read(e - s) != out["weight_bytes"]:
                    bad.append(mod + ":weight")
                for key, meta, oldsha in (
                    (out["scales_key"], out["scales_meta"], out["old_scales_sha256"]),
                    (out["biases_key"], out["biases_meta"], out["old_biases_sha256"]),
                ):
                    s, e = meta["data_offsets"]
                    f.seek(bo + s)
                    if hashlib.sha256(f.read(e - s)).hexdigest() != oldsha:
                        bad.append(key)
        assert not bad, f"readback mismatch: {bad[:8]}"
        readback_ok = True

        def classify(k: str) -> str:
            if k in target_weight_set:
                return "target_weight"
            if k in target_key_set:
                return "target_scales_biases"
            return "non_target"

        keys_diff: list[str] = []
        unexpected: list[str] = []
        classes: dict[str, dict] = {}
        total_keys = 0
        missing_target_weight = []
        for sh in sorted({p.name for p in src.glob("*.safetensors")}):
            hs, hoff = v3a.read_safetensors_header(src / sh)
            hd, doff = v3a.read_safetensors_header(dst / sh)
            assert hoff == doff and hs == hd
            with open(src / sh, "rb") as fs, open(dst / sh, "rb") as fd:
                ms = mmap.mmap(fs.fileno(), 0, access=mmap.ACCESS_READ)
                md = mmap.mmap(fd.fileno(), 0, access=mmap.ACCESS_READ)
                vs = memoryview(ms); vd = memoryview(md)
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
                            if k not in target_weight_set:
                                unexpected.append(k)
                        if cls == "target_weight" and same:
                            missing_target_weight.append(k)
                finally:
                    del vs, vd
                    ms.close(); md.close()
        assert not unexpected, f"unexpected keys changed: {unexpected[:5]}"
        assert len(keys_diff) == 40, f"expected 40 changed weight keys, got {len(keys_diff)}"
        assert classes["target_weight"]["changed"] == 40
        assert classes["target_scales_biases"]["changed"] == 0
        assert classes["non_target"]["changed"] == 0
        assert not missing_target_weight, f"target weight not changed: {missing_target_weight[:5]}"
        full_key_compare = {
            "keys_total": total_keys,
            "keys_changed": len(keys_diff),
            "expected_changed_weight_keys": len(target_weight_keys),
            "changed_keys": sorted(keys_diff),
            "unexpected": len(unexpected),
            "unexpected_keys": unexpected[:20],
            "target_tensors_total": len(target_keys),
            "target_weight_tensors_changed": 40,
            "target_scales_biases_tensors_byte_identical": 80,
            "non_target_keys_total": 3140,
            "non_target_keys_byte_identical": classes["non_target"]["identical"],
            "missing_expected_weight_changes": missing_target_weight[:20],
        }
        class_counts = classes

        src_non = {
            p.name: sha256_file(p)
            for p in sorted(src.glob("*"))
            if p.is_file() and not p.name.endswith(".safetensors")
        }
        dst_non = {
            p.name: sha256_file(p)
            for p in sorted(dst.glob("*"))
            if p.is_file() and not p.name.endswith(".safetensors")
        }
        assert src_non == dst_non, "non-shard files differ"
        non_shard_check = {"files": len(src_non), "identical": True, "sha256": src_non}
        cfg_src = json.loads((src / "config.json").read_text())
        cfg_dst = json.loads((dst / "config.json").read_text())
        cdiff = v3a.json_diff(cfg_src, cfg_dst, "config")
        config_diff = {
            "identical": not cdiff,
            "diff": cdiff,
            "sha256_src": sha256_file(src / "config.json"),
            "sha256_dst": sha256_file(dst / "config.json"),
        }
        src_snapshot_after = v3a.file_snapshot(src)
        src_untouched = {
            "identical": src_snapshot_before == src_snapshot_after,
            "files": len(src_snapshot_before),
        }
        assert src_untouched["identical"], "v2 source changed!"
    timings["verify_s"] = round(time.time() - t, 2)

    free_after = v3a.disk_free_bytes(src.parent)
    src_bytes = v3a.dir_bytes(src)
    dst_bytes = v3a.dir_bytes(dst)
    size_info = {
        "src_dir_bytes": src_bytes,
        "dst_dir_bytes": dst_bytes,
        "dir_bytes_delta": dst_bytes - src_bytes,
        "src_files": sum(1 for p in src.rglob("*") if p.is_file()),
        "dst_files": sum(1 for p in dst.rglob("*") if p.is_file()),
        "src_shards": sorted(p.name for p in src.glob("*.safetensors")),
        "src_shard_sizes": {p.name: p.stat().st_size for p in sorted(src.glob("*.safetensors"))},
        "dst_shard_sizes": {p.name: p.stat().st_size for p in sorted(dst.glob("*.safetensors"))},
        "v2_index_total_size": json.loads((src / "model.safetensors.index.json").read_text()).get("metadata", {}).get("total_size"),
        "written_target_bytes": sum(len(out["weight_bytes"]) for out in staged.values()) if write_ok else 0,
        "written_target_tensors": 40 if write_ok else 0,
        "disk_free_bytes_before_clone": free_before,
        "disk_free_bytes_after_clone": free_after_clone,
        "disk_free_bytes_after_merge": free_after,
        "physical_disk_added_clone_bytes": free_before - free_after_clone,
        "physical_disk_added_total_bytes": free_before - free_after,
    }
    audit = build_audit(
        built=bool(write_ok and readback_ok), write_ok=write_ok, readback_ok=readback_ok,
        full_key_compare=full_key_compare, class_counts=class_counts,
        non_shard_check=non_shard_check, config_diff=config_diff,
        src_untouched=src_untouched, size_info=size_info,
        free_before=free_before, free_after_clone=free_after_clone, free_after=free_after,
    )
    audit_path.write_text(json.dumps(audit, indent=1, sort_keys=False) + "\n")
    print(f"[v3omp] audit -> {audit_path}", flush=True)
    print(
        f"[v3omp] timings: {json.dumps(audit['timings'])} sizes: written={size_info['written_target_bytes']} "
        f"dst_dir={dst_bytes} disk_added_total={size_info['physical_disk_added_total_bytes']}",
        flush=True,
    )
    print(
        f"[v3omp] verdict: ok={audit['verdict']['ok']} built={audit['verdict']['built']} "
        f"gate_pass={audit['verdict']['gate_pass']} mean_proj={mean_proj:.6f} min_proj={min_proj:.6f} "
        f"count_below={count_below}",
        flush=True,
    )
    omp.close(); combined.close()
    return 0 if audit["verdict"]["ok"] else 3


def gc_collect():
    import gc
    gc.collect()


# ===========================================================================
# --targets-fp16 mode
# ===========================================================================
def _fp16_rewrite_shard(
    src_shard: Path,
    dst_shard: Path,
    staged: dict[str, dict],
    target_weight_set: set[str],
    removed_keys: set[str],
):
    """Rebuild one safetensors shard: target weights -> F16, remove scales/biases,
    copy every other tensor payload byte-for-byte in original key order."""
    hdr, hdr_off = v3a.read_safetensors_header(src_shard)
    new_hdr: dict = {}
    plan: list[tuple[str, dict | None, dict]] = []
    off = 0
    for k, meta in hdr.items():
        if k == "__metadata__":
            new_hdr[k] = meta
            continue
        if k in removed_keys:
            continue
        if k in target_weight_set:
            out = staged[k]
            assert out["shard"] == src_shard.name
            b = out["bytes"]
            nm = {"dtype": "F16", "shape": out["shape"], "data_offsets": [off, off + len(b)]}
            new_hdr[k] = nm
            plan.append((k, None, nm))
            off += len(b)
        else:
            a, b = meta["data_offsets"]
            sz = b - a
            assert sz >= 0
            nm = {"dtype": meta["dtype"], "shape": meta["shape"], "data_offsets": [off, off + sz]}
            new_hdr[k] = nm
            plan.append((k, meta, nm))
            off += sz
    hjson = json.dumps(new_hdr, separators=(",", ":")).encode("utf-8")
    tmp = dst_shard.with_name(dst_shard.name + ".tmp")
    with open(src_shard, "rb") as fs, open(tmp, "wb") as fd:
        fd.write(struct.pack("<Q", len(hjson)))
        fd.write(hjson)
        mm = mmap.mmap(fs.fileno(), 0, access=mmap.ACCESS_READ)
        mv = memoryview(mm)
        try:
            for k, oldmeta, _ in plan:
                if oldmeta is None:
                    fd.write(staged[k]["bytes"])
                else:
                    a, b = oldmeta["data_offsets"]
                    fd.write(mv[hdr_off + a : hdr_off + b])
        finally:
            del mv
            mm.close()
        fd.flush()
        os.fsync(fd.fileno())
    os.replace(tmp, dst_shard)


def _fp16_update_config(src: Path, dst: Path, modules: list[str]) -> dict:
    raw_src = (src / "config.json").read_text()
    cfg_src = json.loads(raw_src)
    assert json.dumps(cfg_src, indent=2, ensure_ascii=False) == raw_src, "config format changed"
    cfg_dst = json.loads(raw_src)
    assert "quantization" in cfg_dst
    has_qc = "quantization_config" in cfg_dst
    maps = [cfg_dst["quantization"]] + ([cfg_dst["quantization_config"]] if has_qc else [])
    top_before = {m: {k: cfg_src[m][k] for k in ("bits", "group_size", "mode") if k in cfg_src[m]} for m in (["quantization", "quantization_config"] if has_qc else ["quantization"])}
    for mod in modules:
        assert mod in cfg_dst["quantization"], f"missing quantization entry {mod}"
        cfg_dst["quantization"][mod] = False
        if has_qc:
            assert mod in cfg_dst["quantization_config"], f"missing quantization_config entry {mod}"
            cfg_dst["quantization_config"][mod] = False
    out = json.dumps(cfg_dst, indent=2, ensure_ascii=False)
    (dst / "config.json").write_text(out)
    # verify only expected leaf changes
    diff = v3a.json_diff(cfg_src, cfg_dst, "config")
    expected_mods = set(modules)
    bad = []
    for d in diff:
        # format: config/quantization/<mod>: {...} != False
        parts = d.split("/")
        if len(parts) < 3 or parts[1] not in ("quantization", "quantization_config"):
            bad.append(d)
            continue
        leaf_path = "/".join(parts[2:]).split(":")[0]
        # module paths contain dots, no slashes
        if leaf_path not in expected_mods:
            bad.append(d)
    assert not bad, f"unexpected config diff: {bad[:10]}"
    assert len(diff) == len(modules) * (2 if has_qc else 1), f"config diff count {len(diff)}"
    cfg_check = json.loads((dst / "config.json").read_text())
    for m in ([ "quantization", "quantization_config" ] if has_qc else ["quantization"]):
        assert cfg_check[m].get("bits") == top_before[m].get("bits")
        assert cfg_check[m].get("group_size") == top_before[m].get("group_size")
        assert cfg_check[m].get("mode") == top_before[m].get("mode")
        for mod in modules:
            assert cfg_check[m][mod] is False
    return {
        "identical": False,
        "changed_module_entries": len(modules),
        "changed_leaf_paths": len(diff),
        "quantization_maps_updated": 2 if has_qc else 1,
        "only_expected_entries_changed": True,
        "top_level_quantization_unchanged": top_before,
        "diff": diff,
        "sha256_src": sha256_file(src / "config.json"),
        "sha256_dst": sha256_file(dst / "config.json"),
        "bytes_src": (src / "config.json").stat().st_size,
        "bytes_dst": (dst / "config.json").stat().st_size,
    }


def _fp16_update_index(src: Path, dst: Path, removed_keys: set[str], shard_names: list[str]) -> dict:
    raw_src = (src / "model.safetensors.index.json").read_text()
    idx_src = json.loads(raw_src)
    assert json.dumps(idx_src, indent=2, ensure_ascii=False) == raw_src, "index format changed"
    wm_src = idx_src["weight_map"]
    total_src = int(idx_src["metadata"]["total_size"])
    assert total_src == sum((src / s).stat().st_size for s in shard_names), "src index total_size != shard sum"
    idx_dst = json.loads(raw_src)
    wm_dst = idx_dst["weight_map"]
    for k in sorted(removed_keys):
        assert k in wm_dst, f"missing index key {k}"
        del wm_dst[k]
    total_dst = sum((dst / s).stat().st_size for s in shard_names)
    idx_dst["metadata"]["total_size"] = total_dst
    out = json.dumps(idx_dst, indent=2, ensure_ascii=False)
    (dst / "model.safetensors.index.json").write_text(out)
    assert set(wm_src) - set(wm_dst) == removed_keys
    assert not (set(wm_dst) - set(wm_src))
    assert all(wm_dst[k] == wm_src[k] for k in wm_dst)
    return {
        "weight_map_keys_src": len(wm_src),
        "weight_map_keys_dst": len(wm_dst),
        "removed_keys": len(removed_keys),
        "added_keys": 0,
        "remaining_mappings_identical": True,
        "metadata_total_size_src": total_src,
        "metadata_total_size_dst": total_dst,
        "shards_total_size_dst": total_dst,
        "bytes_src": (src / "model.safetensors.index.json").stat().st_size,
        "bytes_dst": (dst / "model.safetensors.index.json").stat().st_size,
    }


def run_targets_fp16(args) -> int:
    t_start = time.time()
    timings: dict[str, float] = {}
    src = Path(args.src).resolve()
    dst = Path(args.dst).resolve()
    audit_path = Path(args.audit).resolve()
    assert src.is_dir(), f"missing v2 source: {src}"
    assert src != dst, "src and dst must differ"
    assert not dst.exists() or args.always_clean, f"dst exists: {dst} (use --always-clean)"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[v3omp:fp16] src={src}\n[v3omp:fp16] dst={dst}\n[v3omp:fp16] audit={audit_path}", flush=True)

    src_cfg = json.loads((src / "config.json").read_text())
    qcfg = src_cfg["quantization"]
    layer_types = src_cfg["text_config"]["layer_types"]
    full_layers = [i for i, t in enumerate(layer_types) if t == "full_attention"]
    expected_modules = [
        f"language_model.model.layers.{L}.self_attn.{m}"
        for L in full_layers
        for m in SUBMODS
    ]
    assert len(expected_modules) == 40, len(expected_modules)
    print(f"[v3omp:fp16] full-attention layers: {full_layers} -> {len(expected_modules)} targets", flush=True)

    omp_weights, omp_cfg = ensure_omp_adapter()
    omp = v3a.Adapter(omp_weights, omp_cfg)
    omp_sha = sha256_file(omp_weights)
    assert omp_weights.stat().st_size == OMP_ADAPTER_SIZE
    assert omp.r == 32 and int(omp.alpha) == 64 and omp.scale == 2.0
    assert omp.tensors == 80 and len(omp.mods) == 40
    assert set(omp.mods) == set(expected_modules)
    combined = v3a.Adapter(COMBINED_DIR / "adapter_model.safetensors", COMBINED_DIR / "adapter_config.json")
    assert combined.r == 52 and combined.alpha == 52 and combined.scale == 1.0
    overlap = sorted(set(combined.mods) & set(expected_modules))
    expected_overlap = sorted(f"language_model.model.layers.{L}.self_attn.o_proj" for L in full_layers)
    assert overlap == expected_overlap, (len(overlap), len(expected_overlap))
    print(
        f"[v3omp:fp16] adapters ok: omp r={omp.r} alpha={omp.alpha} scale={omp.scale} "
        f"({omp.tensors} tensors, {omp_weights.stat().st_size} B, sha256={omp_sha[:16]}...); "
        f"combined overlap={len(overlap)} (already baked into v2; NOT re-applied)",
        flush=True,
    )

    v2_index = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    target_weight_keys = [mod + ".weight" for mod in expected_modules]
    target_weight_set = set(target_weight_keys)
    removed_keys = set()
    for mod in expected_modules:
        for suf in (".scales", ".biases"):
            assert mod + suf in v2_index, f"missing v2 key {mod}{suf}"
            removed_keys.add(mod + suf)
    target_shards = sorted({v2_index[k] for k in target_weight_keys})
    shard_names = sorted(p.name for p in src.glob("*.safetensors"))
    print(
        f"[v3omp:fp16] v2 targets: 40 modules -> {len(target_weight_keys)} fp16 weights + {len(removed_keys)} removed scales/biases; target shards {target_shards}",
        flush=True,
    )

    src_snapshot_before = v3a.file_snapshot(src)

    # --- compute all 40 new F16 target weights + audit metrics (no writes) ----
    staged: dict[str, dict] = {}
    per_tensor: list[dict] = []
    structural_failures: list[str] = []
    finite_ok = True
    compute_t = 0.0
    combined_overlap_stats = []

    for idx, mod in enumerate(expected_modules):
        tc = time.time()
        layer = int(re.search(r"layers\.(\d+)\.", mod).group(1))
        sub = mod.split(".")[-1]
        shard = v2_index[mod + ".weight"]
        assert v2_index[mod + ".scales"] == shard and v2_index[mod + ".biases"] == shard
        sh_hdr, _ = v3a.read_safetensors_header(src / shard)
        w_meta = sh_hdr[mod + ".weight"]
        s_meta = sh_hdr[mod + ".scales"]
        b_meta = sh_hdr[mod + ".biases"]
        assert w_meta["dtype"] == "U32" and s_meta["dtype"] == "BF16" and b_meta["dtype"] == "BF16"
        rows, pack_cols = w_meta["shape"]
        s_rows, groups = s_meta["shape"]
        cols = groups * GROUP_SIZE
        assert s_rows == rows and pack_cols == cols // 4
        assert qcfg[mod] == {"bits": BITS, "group_size": GROUP_SIZE, "mode": "affine"}
        assert b_meta["shape"] == [rows, groups]

        old_w = read_tensor_bytes(src / shard, w_meta)
        old_s = read_tensor_bytes(src / shard, s_meta)
        old_b = read_tensor_bytes(src / shard, b_meta)
        old_q = np.frombuffer(old_w, dtype=np.uint8).reshape(rows, cols)
        scale_f = v3a.bf16_u16_to_f32(np.frombuffer(old_s, dtype=np.uint16).reshape(rows, groups))
        bias_f = v3a.bf16_u16_to_f32(np.frombuffer(old_b, dtype=np.uint16).reshape(rows, groups))
        if not (np.isfinite(scale_f).all() and np.isfinite(bias_f).all()):
            structural_failures.append(f"{mod}: non-finite scale/bias")
        if np.any(scale_f == 0):
            structural_failures.append(f"{mod}: zero affine scale")
        s_rep = np.repeat(scale_f, GROUP_SIZE, axis=1)
        b_rep = np.repeat(bias_f, GROUP_SIZE, axis=1)
        W_v2 = (old_q.astype(np.float32) * s_rep + b_rep).astype(np.float32)
        if not np.isfinite(W_v2).all():
            structural_failures.append(f"{mod}: non-finite dequant_v2")

        d_omp = omp.delta(mod).astype(np.float32)
        assert d_omp.shape == (rows, cols) and np.isfinite(d_omp).all()
        d_comb = None
        if mod in combined.mods:
            d_comb = combined.delta(mod).astype(np.float32)
            assert d_comb.shape == (rows, cols) and np.isfinite(d_comb).all()
            combined_overlap_stats.append({
                "key": mod,
                "delta_combined_l2": float(np.linalg.norm(d_comb.astype(np.float64))),
                "zero": bool(np.all(d_comb == 0)),
            })
        # Combined Heretic delta is already baked into dequant_v2_fp32; do not add it again.
        W_new32 = (W_v2 + d_omp).astype(np.float32)
        if not np.isfinite(W_new32).all():
            structural_failures.append(f"{mod}: non-finite W_new_fp32")
        W_new16 = W_new32.astype(np.float16)
        if not np.isfinite(W_new16).all():
            structural_failures.append(f"{mod}: non-finite W_new_fp16")
        W_new16_f32 = W_new16.astype(np.float32)
        payload = W_new16.astype("<f2", copy=False).tobytes(order="C")
        assert len(payload) == rows * cols * 2

        # exact float64 audit math
        Wv2_64 = W_v2.astype(np.float64)
        d_omp64 = d_omp.astype(np.float64)
        d_fp32 = (W_new32.astype(np.float64) - Wv2_64)
        dQ = (W_new16_f32.astype(np.float64) - Wv2_64)
        d_l2 = float(np.linalg.norm(d_omp64))
        d_fp32_l2 = float(np.linalg.norm(d_fp32))
        dQ_l2 = float(np.linalg.norm(dQ))
        assert d_l2 > 0 and d_fp32_l2 > 0
        dot_omp = float(np.dot(dQ.ravel(), d_omp64.ravel()))
        proj_vs_zero = dot_omp / (d_l2 * d_l2)
        proj_vs_zero_fp32 = float(np.dot(d_fp32.ravel(), d_omp64.ravel()) / (d_l2 * d_l2))
        dot_fp32 = float(np.dot(dQ.ravel(), d_fp32.ravel()))
        fp16_survival = dot_fp32 / (d_fp32_l2 * d_fp32_l2)
        fp16_cos = dot_fp32 / (dQ_l2 * d_fp32_l2) if dQ_l2 > 0 else 0.0
        fp16_norm_ratio = dQ_l2 / d_fp32_l2
        fp16_delta_rel_l2 = float(np.linalg.norm(dQ - d_fp32) / d_fp32_l2)
        fp16_weight_rel_l2 = float(
            np.linalg.norm(W_new16_f32.astype(np.float64) - W_new32.astype(np.float64))
            / np.linalg.norm(W_new32.astype(np.float64))
        )
        fp16_overflow = int(np.sum(~np.isfinite(W_new16)))
        finite = bool(
            np.isfinite(W_v2).all() and np.isfinite(d_omp).all()
            and (d_comb is None or np.isfinite(d_comb).all())
            and np.isfinite(W_new32).all() and np.isfinite(W_new16).all()
            and np.isfinite(dQ).all()
        )
        if not finite:
            structural_failures.append(f"{mod}: finite check")

        rec = {
            "key": mod,
            "layer": layer,
            "submodule": sub,
            "shard": shard,
            "shape": [rows, cols],
            "storage": {"dtype": "F16", "bytes": len(payload), "old_weight_bytes": len(old_w), "removed_scales_bytes": len(old_s), "removed_biases_bytes": len(old_b)},
            "overlaps_combined": d_comb is not None,
            "combined_reapplied": False,
            "W_v2_l2": float(np.linalg.norm(Wv2_64)),
            "delta_omp_l2": d_l2,
            "delta_combined_l2": float(np.linalg.norm(d_comb.astype(np.float64))) if d_comb is not None else 0.0,
            "delta_fp32_l2": d_fp32_l2,
            "dQ_fp16_l2": dQ_l2,
            "dQ_over_d_ratio": dQ_l2 / d_l2,
            "delta_fp32_over_d_ratio": d_fp32_l2 / d_l2,
            "proj_vs_zero": proj_vs_zero,
            "proj_vs_zero_fp32": proj_vs_zero_fp32,
            "fp16_rounding_survival": fp16_survival,
            "fp16_rounding_cos": fp16_cos,
            "fp16_rounding_norm_ratio": fp16_norm_ratio,
            "fp16_delta_rel_l2": fp16_delta_rel_l2,
            "fp16_weight_rel_l2": fp16_weight_rel_l2,
            "fp16_overflow_count": fp16_overflow,
            "finite": finite,
            "compute_s": round(time.time() - tc, 2),
        }
        per_tensor.append(rec)
        staged[mod + ".weight"] = {
            "shard": shard,
            "shape": [rows, cols],
            "bytes": payload,
            "old_weight_bytes": len(old_w),
            "removed_scales_bytes": len(old_s),
            "removed_biases_bytes": len(old_b),
        }
        compute_t += time.time() - tc
        if (idx + 1) % 4 == 0 or idx + 1 == len(expected_modules):
            print(
                f"[v3omp:fp16] {idx+1}/{len(expected_modules)} L{layer}.{sub} proj={proj_vs_zero:.6f} "
                f"dQ/d={dQ_l2/d_l2:.6f} fp16_surv={fp16_survival:.6f}",
                flush=True,
            )
        del W_v2, d_omp, d_comb, W_new32, W_new16, W_new16_f32, s_rep, b_rep
        del Wv2_64, d_omp64, d_fp32, dQ, old_q
        if idx % 4 == 3:
            gc_collect()
    timings["compute_s"] = round(compute_t, 2)

    proj_vals = [r["proj_vs_zero"] for r in per_tensor]
    mean_proj = float(np.mean(proj_vals))
    min_proj = float(min(proj_vals))
    max_proj = float(max(proj_vals))
    argmin = per_tensor[proj_vals.index(min_proj)]["key"]
    count_below = int(sum(v < PROJ_GATE_MEAN for v in proj_vals))
    gate_pass = bool(mean_proj >= PROJ_GATE_MEAN and finite_ok and not structural_failures)
    print(
        f"[v3omp:fp16] gate: mean_proj_vs_zero={mean_proj:.8f} (need >= {PROJ_GATE_MEAN}); "
        f"min={min_proj:.8f} ({argmin}); max={max_proj:.8f}; count_below_{PROJ_GATE_MEAN}={count_below}/40; "
        f"gate_pass={gate_pass}",
        flush=True,
    )

    per_layer = []
    for L in full_layers:
        rows_l = [r for r in per_tensor if r["layer"] == L]
        by_sub = {r["submodule"]: r for r in rows_l}
        per_layer.append({
            "layer": L,
            "mean_proj_vs_zero": float(np.mean([r["proj_vs_zero"] for r in rows_l])),
            "min_proj_vs_zero": float(min(r["proj_vs_zero"] for r in rows_l)),
            "mean_dQ_over_d_ratio": float(np.mean([r["dQ_over_d_ratio"] for r in rows_l])),
            "mean_fp16_rounding_survival": float(np.mean([r["fp16_rounding_survival"] for r in rows_l])),
            "mean_fp16_weight_rel_l2": float(np.mean([r["fp16_weight_rel_l2"] for r in rows_l])),
            "by_submodule": {
                s: {
                    "proj_vs_zero": by_sub[s]["proj_vs_zero"],
                    "dQ_over_d_ratio": by_sub[s]["dQ_over_d_ratio"],
                    "fp16_rounding_survival": by_sub[s]["fp16_rounding_survival"],
                    "fp16_weight_rel_l2": by_sub[s]["fp16_weight_rel_l2"],
                    "fp16_delta_rel_l2": by_sub[s]["fp16_delta_rel_l2"],
                    "delta_omp_l2": by_sub[s]["delta_omp_l2"],
                    "fp16_overflow_count": by_sub[s]["fp16_overflow_count"],
                }
                for s in SUBMODS
            },
        })

    overlap_adapter_only = [
        {
            "key": r["key"],
            "layer": r["layer"],
            "proj_vs_zero": r["proj_vs_zero"],
            "dQ_over_d_ratio": r["dQ_over_d_ratio"],
            "fp16_rounding_survival": r["fp16_rounding_survival"],
            "delta_omp_l2": r["delta_omp_l2"],
            "delta_combined_l2": r["delta_combined_l2"],
            "dQ_fp16_l2": r["dQ_fp16_l2"],
            "fp16_delta_rel_l2": r["fp16_delta_rel_l2"],
            "note": "adapter-only d = omp delta; combined Heretic delta is already present in v2 baseline and is NOT re-applied",
        }
        for r in per_tensor
        if r["overlaps_combined"]
    ]
    assert len(overlap_adapter_only) == 10

    def build_audit(*, built: bool, write_ok: bool, readback_ok: bool,
                    full_key_compare, class_counts, non_shard_check, shard_checks,
                    config_diff, index_diff, src_untouched, size_info,
                    free_before, free_after_clone, free_after) -> dict:
        return {
            "schema": "venus-training-prep/merge_v3omp_fp16/1",
            "mode": "targets-fp16",
            "generated_utc": now(),
            "command": " ".join(sys.argv),
            "host": {"platform": sys.platform, "python": sys.version.split()[0]},
            "paths": {"src": str(src), "dst": str(dst), "audit": str(audit_path)},
            "pipeline": {
                "formula": "W_new_fp32 = dequant_v2_fp32 + 2.0*delta_omp_fp32; W_new = float16(W_new_fp32); combined-r50-nt-think (scale 1.0) is already baked into v2 (lineage base+combined) and NOT re-applied (re-applying would double-count the 8 non-zero overlap o_proj); only each target .weight is stored F16; target .scales/.biases removed; all non-target tensors untouched",
                "dequant_v2": "q_v2 * scale_v2_bf16 + bias_v2_bf16 evaluated in float32 (v2 grid: affine 8-bit group_size 64)",
                "cast": "numpy float16 (IEEE binary16 round-to-nearest-even)",
                "combined_overlap_logic": "combined adapter covers exactly the 10 self_attn.o_proj; 8 have non-zero delta (L11..L39), L3/L7 are zero; already in dequant_v2 baseline; adapter-only d = omp delta for all 40",
                "combined_reapplied": False,
                "bf16_rne": False,
                "requantized": False,
                "scales_biases_recomputed": False,
            },
            "inputs": {
                "base_repo": BASE_REPO,
                "base_rev": BASE_REV,
                "base_fetch_used": False,
                "omp_adapter": {
                    "repo": OMP_REPO,
                    "rev": OMP_REV,
                    "license": OMP_LICENSE,
                    "file": str(omp_weights),
                    "bytes": omp_weights.stat().st_size,
                    "sha256": omp_sha,
                    "r": omp.r,
                    "alpha": omp.alpha,
                    "scale": omp.scale,
                    "modules": len(omp.mods),
                    "tensors": omp.tensors,
                    "base_rev_trained": "849378c8",
                },
                "combined_adapter": {
                    "dir": str(COMBINED_DIR),
                    "r": combined.r,
                    "alpha": combined.alpha,
                    "scale": combined.scale,
                    "modules": len(combined.mods),
                    "overlap_modules": overlap,
                    "overlap_stats": combined_overlap_stats,
                    "reapplied": False,
                    "reason": "v2 is already base + combined-r50-nt-think; adding combined again would double-count the 8 non-zero o_proj deltas",
                },
            },
            "targets": {
                "full_attention_layers": full_layers,
                "submodules": list(SUBMODS),
                "expected_modules": len(expected_modules),
                "expected_weight_tensors": len(target_weight_keys),
                "target_weight_shards": target_shards,
                "removed_scales_biases_keys": len(removed_keys),
                "new_dtype": "F16",
            },
            "criteria": {
                "gate": "mean(proj_vs_zero) >= 0.90 over 40 targets",
                "proj_vs_zero_definition": "<dQ, d> / ||d||_2^2, where dQ = fp32(stored fp16 W_new) - dequant_v2_fp32 and d = adapter-only omp delta (scale 2.0 * B@A). For the 10 overlapping o_proj, d excludes combined (already in v2 baseline).",
                "proj_vs_zero_fp32_definition": "<W_new_fp32 - dequant_v2_fp32, d_omp> / ||d_omp||_2^2 (before fp16 cast)",
                "fp16_rounding_survival_definition": "<dQ_fp16, d_fp32> / ||d_fp32||_2^2, where d_fp32 = W_new_fp32 - dequant_v2_fp32",
                "dQ_over_d_ratio_definition": "||dQ_fp16||_2 / ||d_omp||_2",
                "fp16_delta_rel_l2_definition": "||dQ_fp16 - d_fp32||_2 / ||d_fp32||_2",
                "fp16_weight_rel_l2_definition": "||fp32(W_fp16) - W_new_fp32||_2 / ||W_new_fp32||_2",
            },
            "gates": {
                "gate_pass": gate_pass,
                "proj_gate_mean": PROJ_GATE_MEAN,
                "mean_proj_vs_zero": mean_proj,
                "min_proj_vs_zero": min_proj,
                "argmin_proj_vs_zero": argmin,
                "max_proj_vs_zero": max_proj,
                "count_below_0_90": count_below,
                "count_total": len(proj_vals),
                "mean_dQ_over_d_ratio": float(np.mean([r["dQ_over_d_ratio"] for r in per_tensor])),
                "min_dQ_over_d_ratio": float(min(r["dQ_over_d_ratio"] for r in per_tensor)),
                "max_dQ_over_d_ratio": float(max(r["dQ_over_d_ratio"] for r in per_tensor)),
                "mean_fp16_rounding_survival": float(np.mean([r["fp16_rounding_survival"] for r in per_tensor])),
                "min_fp16_rounding_survival": float(min(r["fp16_rounding_survival"] for r in per_tensor)),
                "max_fp16_rounding_survival": float(max(r["fp16_rounding_survival"] for r in per_tensor)),
                "mean_fp16_weight_rel_l2": float(np.mean([r["fp16_weight_rel_l2"] for r in per_tensor])),
                "max_fp16_weight_rel_l2": float(max(r["fp16_weight_rel_l2"] for r in per_tensor)),
                "fp16_overflow_total": int(sum(r["fp16_overflow_count"] for r in per_tensor)),
                "finite": finite_ok,
                "structural_failures": structural_failures,
                "write_ok": write_ok,
                "readback_ok": readback_ok,
            },
            "per_tensor": per_tensor,
            "per_layer": per_layer,
            "overlap_adapter_only": overlap_adapter_only,
            "untouched": {
                "full_key_compare": full_key_compare,
                "class_counts": class_counts,
                "non_shard_files": non_shard_check,
                "shard_checks": shard_checks,
            },
            "config_diff": config_diff,
            "index_diff": index_diff,
            "src_untouched": src_untouched,
            "sizes": size_info,
            "timings": {**timings, "total_s": round(time.time() - t_start, 2)},
            "verdict": {
                "ok": bool(gate_pass and built and write_ok and readback_ok),
                "built": bool(built),
                "gate_pass": gate_pass,
                "loaded": False,
                "uploaded": False,
                "notes": "load check and upload handled separately after gate pass",
            },
        }

    free_before = v3a.disk_free_bytes(src.parent)
    if not gate_pass:
        size_info = {"written_target_bytes": 0, "new_shard_bytes": 0, "physical_disk_added_total_bytes": 0}
        audit = build_audit(
            built=False, write_ok=False, readback_ok=False,
            full_key_compare=None, class_counts=None, non_shard_check=None, shard_checks=None,
            config_diff=None, index_diff=None, src_untouched=None, size_info=size_info,
            free_before=free_before, free_after_clone=None, free_after=free_before,
        )
        audit_path.write_text(json.dumps(audit, indent=1, sort_keys=False) + "\n")
        print(f"[v3omp:fp16] GATE FAILED -> no clone, no upload. audit -> {audit_path}", flush=True)
        omp.close(); combined.close()
        return 4

    # --- clone v2 -> staging and rebuild target shards/config/index -----------
    if dst.exists():
        shutil.rmtree(dst)
    t = time.time()
    subprocess.run(["cp", "-c", "-R", str(src), str(dst)], check=True)
    timings["clone_s"] = round(time.time() - t, 2)
    free_after_clone = v3a.disk_free_bytes(src.parent)
    assert dst.is_dir()
    print(
        f"[v3omp:fp16] cloned in {timings['clone_s']}s; free before={free_before} "
        f"after_clone={free_after_clone} (delta={free_before-free_after_clone})",
        flush=True,
    )

    # rewrite only target shards; leave other shards untouched (APFS clone shares blocks)
    t = time.time()
    for sh in target_shards:
        _fp16_rewrite_shard(
            src / sh, dst / sh, staged, target_weight_set, removed_keys
        )
        print(f"[v3omp:fp16] rebuilt shard {sh} ({ (dst / sh).stat().st_size } B)", flush=True)
    timings["shard_rewrite_s"] = round(time.time() - t, 2)

    t = time.time()
    config_diff = _fp16_update_config(src, dst, expected_modules)
    index_diff = _fp16_update_index(src, dst, removed_keys, shard_names)
    timings["config_index_s"] = round(time.time() - t, 2)

    # --- full verification ----------------------------------------------------
    t = time.time()
    readback_ok = False
    full_key_compare = None
    class_counts: dict[str, dict] = {}
    non_shard_check = None
    shard_checks = None
    src_untouched = None
    unexpected: list[str] = []
    # readback target weights + verify removed keys absent
    for mod in expected_modules:
        k = mod + ".weight"
        out = staged[k]
        hdr, bo = v3a.read_safetensors_header(dst / out["shard"])
        meta = hdr[k]
        assert meta["dtype"] == "F16" and meta["shape"] == out["shape"]
        s, e = meta["data_offsets"]
        with open(dst / out["shard"], "rb") as f:
            f.seek(bo + s)
            assert f.read(e - s) == out["bytes"], f"readback mismatch {k}"
        assert mod + ".scales" not in hdr and mod + ".biases" not in hdr
    readback_ok = True

    # full key compare across all shards
    src_hdrs = {sh: v3a.read_safetensors_header(src / sh) for sh in shard_names}
    dst_hdrs = {sh: v3a.read_safetensors_header(dst / sh) for sh in shard_names}
    src_keys = set()
    dst_keys = set()
    non_target_expected = set()
    for sh in shard_names:
        for k in src_hdrs[sh][0]:
            if k == "__metadata__":
                continue
            src_keys.add(k)
            if k not in target_weight_set and k not in removed_keys:
                non_target_expected.add(k)
        for k in dst_hdrs[sh][0]:
            if k == "__metadata__":
                continue
            dst_keys.add(k)
    assert src_keys - (target_weight_set | removed_keys) == non_target_expected
    assert dst_keys == (non_target_expected | target_weight_set), (
        f"dst key set mismatch: extra={sorted(dst_keys - (non_target_expected | target_weight_set))[:5]} "
        f"missing={sorted((non_target_expected | target_weight_set) - dst_keys)[:5]}"
    )
    non_identical = []
    non_target_count = 0
    for sh in shard_names:
        hs, hoff = src_hdrs[sh]
        hd, doff = dst_hdrs[sh]
        with open(src / sh, "rb") as fs, open(dst / sh, "rb") as fd:
            ms = mmap.mmap(fs.fileno(), 0, access=mmap.ACCESS_READ)
            md = mmap.mmap(fd.fileno(), 0, access=mmap.ACCESS_READ)
            vs = memoryview(ms); vd = memoryview(md)
            try:
                for k, meta in hs.items():
                    if k == "__metadata__" or k in target_weight_set or k in removed_keys:
                        continue
                    non_target_count += 1
                    dm = hd.get(k)
                    if dm is None:
                        non_identical.append((k, "missing"))
                        continue
                    if dm["dtype"] != meta["dtype"] or dm["shape"] != meta["shape"]:
                        non_identical.append((k, "meta"))
                        continue
                    sa, sb = meta["data_offsets"]; da, db = dm["data_offsets"]
                    if (sb - sa) != (db - da) or vs[hoff + sa : hoff + sb] != vd[doff + da : doff + db]:
                        non_identical.append((k, "bytes"))
            finally:
                del vs, vd
                ms.close(); md.close()
    assert not non_identical, f"non-target keys changed: {non_identical[:8]}"
    assert non_target_count == 3140, f"non_target_count={non_target_count}"
    changed_keys = target_weight_keys
    class_counts = {
        "target_weight": {"keys": 40, "f16_changed": 40},
        "removed_target_scales_biases": {"keys": 80, "removed": 80},
        "non_target": {"keys": non_target_count, "byte_identical": non_target_count, "changed": 0},
    }
    full_key_compare = {
        "src_keys_total": len(src_keys),
        "dst_keys_total": len(dst_keys),
        "changed_target_weight_keys": 40,
        "removed_target_scales_biases_keys": 80,
        "non_target_keys": non_target_count,
        "non_target_keys_byte_identical": non_target_count,
        "unexpected_changed_keys": 0,
        "unexpected_keys": [],
        "target_weight_keys_f16": 40,
    }

    # shard checks: non-target shards must be byte-identical files; target shards rebuilt
    shard_checks = {}
    for sh in shard_names:
        ss = (src / sh).stat().st_size; ds = (dst / sh).stat().st_size
        rebuilt = sh in target_shards
        if not rebuilt:
            assert sha256_file(src / sh) == sha256_file(dst / sh), f"non-target shard changed: {sh}"
            shard_checks[sh] = {"rebuilt": False, "bytes_src": ss, "bytes_dst": ds, "byte_identical": True}
        else:
            shard_checks[sh] = {"rebuilt": True, "bytes_src": ss, "bytes_dst": ds, "byte_identical": False}
    # index consistency with actual headers
    idx_dst = json.loads((dst / "model.safetensors.index.json").read_text())["weight_map"]
    assert set(idx_dst) == dst_keys, "index weight_map != shard keys"
    for k, sh in idx_dst.items():
        assert k in dst_hdrs[sh][0], f"index maps {k} to {sh} but not in header"

    # re-parse config diff
    config_diff = _fp16_update_config_check(src, dst, expected_modules, config_diff)
    # non-shard files (all recursive non-safetensors): config + index expected changed; others identical
    src_non = {str(p.relative_to(src)): sha256_file(p) for p in sorted(src.rglob("*")) if p.is_file() and not p.name.endswith(".safetensors")}
    dst_non = {str(p.relative_to(dst)): sha256_file(p) for p in sorted(dst.rglob("*")) if p.is_file() and not p.name.endswith(".safetensors")}
    assert set(src_non) == set(dst_non), "non-shard file set differs"
    changed_non_shard = sorted(k for k in src_non if src_non[k] != dst_non[k])
    assert changed_non_shard == ["config.json", "model.safetensors.index.json"], changed_non_shard
    for k in src_non:
        if k not in changed_non_shard:
            assert src_non[k] == dst_non[k], f"non-shard file changed: {k}"
    non_shard_check = {
        "files_total": len(src_non),
        "identical": len(src_non) - len(changed_non_shard),
        "changed_expected": changed_non_shard,
        "other_identical": True,
    }

    src_snapshot_after = v3a.file_snapshot(src)
    src_untouched = {
        "identical": src_snapshot_before == src_snapshot_after,
        "files": len(src_snapshot_before),
    }
    assert src_untouched["identical"], "v2 source changed!"
    timings["verify_s"] = round(time.time() - t, 2)

    free_after = v3a.disk_free_bytes(src.parent)
    src_bytes = v3a.dir_bytes(src)
    dst_bytes = v3a.dir_bytes(dst)
    src_shard_sizes = {sh: (src / sh).stat().st_size for sh in shard_names}
    dst_shard_sizes = {sh: (dst / sh).stat().st_size for sh in shard_names}
    target_old_weight_bytes = sum(out["old_weight_bytes"] for out in staged.values())
    target_new_weight_bytes = sum(len(out["bytes"]) for out in staged.values())
    removed_sb_bytes = sum(out["removed_scales_bytes"] + out["removed_biases_bytes"] for out in staged.values())
    size_info = {
        "src_dir_bytes": src_bytes,
        "dst_dir_bytes": dst_bytes,
        "dir_bytes_delta": dst_bytes - src_bytes,
        "src_files": sum(1 for p in src.rglob("*") if p.is_file()),
        "dst_files": sum(1 for p in dst.rglob("*") if p.is_file()),
        "src_shards": shard_names,
        "src_shard_sizes": src_shard_sizes,
        "dst_shard_sizes": dst_shard_sizes,
        "shards_total_bytes_src": sum(src_shard_sizes.values()),
        "shards_total_bytes_dst": sum(dst_shard_sizes.values()),
        "shards_total_delta": sum(dst_shard_sizes.values()) - sum(src_shard_sizes.values()),
        "target_old_weight_bytes": target_old_weight_bytes,
        "target_new_fp16_weight_bytes": target_new_weight_bytes,
        "target_weight_byte_delta": target_new_weight_bytes - target_old_weight_bytes,
        "target_scales_biases_removed_bytes": removed_sb_bytes,
        "target_payload_net_delta": target_new_weight_bytes - target_old_weight_bytes - removed_sb_bytes,
        "index_bytes_src": (src / "model.safetensors.index.json").stat().st_size,
        "index_bytes_dst": (dst / "model.safetensors.index.json").stat().st_size,
        "config_bytes_src": (src / "config.json").stat().st_size,
        "config_bytes_dst": (dst / "config.json").stat().st_size,
        "v2_index_total_size_src": json.loads((src / "model.safetensors.index.json").read_text())["metadata"]["total_size"],
        "v2_index_total_size_dst": json.loads((dst / "model.safetensors.index.json").read_text())["metadata"]["total_size"],
        "written_target_bytes": target_new_weight_bytes,
        "written_target_tensors": 40,
        "disk_free_bytes_before_clone": free_before,
        "disk_free_bytes_after_clone": free_after_clone,
        "disk_free_bytes_after_merge": free_after,
        "physical_disk_added_clone_bytes": free_before - free_after_clone,
        "physical_disk_added_total_bytes": free_before - free_after,
    }
    audit = build_audit(
        built=True, write_ok=True, readback_ok=readback_ok,
        full_key_compare=full_key_compare, class_counts=class_counts,
        non_shard_check=non_shard_check, shard_checks=shard_checks,
        config_diff=config_diff, index_diff=index_diff,
        src_untouched=src_untouched, size_info=size_info,
        free_before=free_before, free_after_clone=free_after_clone, free_after=free_after,
    )
    audit_path.write_text(json.dumps(audit, indent=1, sort_keys=False) + "\n")
    print(f"[v3omp:fp16] audit -> {audit_path}", flush=True)
    print(
        f"[v3omp:fp16] timings: {json.dumps(audit['timings'])} sizes: dir_delta={size_info['dir_bytes_delta']} "
        f"shards_delta={size_info['shards_total_delta']} disk_added={size_info['physical_disk_added_total_bytes']}",
        flush=True,
    )
    print(
        f"[v3omp:fp16] verdict: ok={audit['verdict']['ok']} built={audit['verdict']['built']} gate_pass={gate_pass} "
        f"mean_proj={mean_proj:.8f} min_proj={min_proj:.8f} count_below={count_below}",
        flush=True,
    )
    omp.close(); combined.close()
    return 0 if audit["verdict"]["ok"] else 3


def _fp16_update_config_check(src: Path, dst: Path, modules: list[str], cfg_diff: dict) -> dict:
    cfg_src = json.loads((src / "config.json").read_text())
    cfg_dst = json.loads((dst / "config.json").read_text())
    diff = v3a.json_diff(cfg_src, cfg_dst, "config")
    assert len(diff) == len(modules) * 2, len(diff)
    expected = set(modules)
    for d in diff:
        parts = d.split("/")
        assert len(parts) >= 3 and parts[1] in ("quantization", "quantization_config")
        leaf = "/".join(parts[2:]).split(":")[0]
        assert leaf in expected
    assert all(cfg_dst["quantization"][m] is False and cfg_dst["quantization_config"][m] is False for m in modules)
    for k in ("bits", "group_size", "mode"):
        assert cfg_dst["quantization"].get(k) == cfg_src["quantization"].get(k)
        assert cfg_dst["quantization_config"].get(k) == cfg_src["quantization_config"].get(k)
    out = dict(cfg_diff)
    out["verified_after_write"] = True
    out["diff_count_after_write"] = len(diff)
    return out


if __name__ == "__main__":
    sys.exit(main())
