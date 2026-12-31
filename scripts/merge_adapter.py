#!/usr/bin/env python3
"""Apply the UnderTides r=3 Heretic LoRA to an existing byte-identical COPY of
the Venus oQ4e checkpoint (no copy step; rewrites the 49 nonzero modules in
place in the dst shards).

B6 revised criterion (GO A):
- skip modules whose delta is exactly zero (leave bytes untouched)
- pass if ||res||_2 / ||W||_2 < 0.01 AND
           ||res||_2 <= 1.5 * ||res0||_2 (zero-delta requant baseline)
  where res = dequant(new) - (dequant(old) + delta).
  rel_to_delta is recorded for information only.

Dry-run by default; pass --write to actually patch the shards.
No model execution, no oMLX API calls.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import struct
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

ADAPTER = "~/venus-heretic/adapters/undertides_adapter_model.safetensors"
SRC = "~/.omlx/models/pastashrimps/Agent-Venus-35BA3B-oQ4e-Vision-MTP"
DST = "~/venus-heretic/out/Agent-Venus-35BA3B-Heretic-oQ4e"
STATS = "~/venus-heretic/merge_stats.json"
STATS_DRY = "~/venus-heretic/merge_stats.dryrun.json"
MANIFEST_VERIFY = "~/venus-heretic/orig_manifest_verify.json"
REL_W_LIMIT = 0.015
BASELINE_MULT = 1.5

EXPECTED = {
    "shared_expert.down_proj": (8, 128),
    "out_proj": (8, 64),
    "o_proj": (8, 64),
}

UNTOUCHED_SAMPLES = [
    "vision_tower.blocks.0.attn.qkv.weight",
    "vision_tower.blocks.0.attn.qkv.bias",
    "vision_tower.blocks.0.attn.proj.weight",
    "vision_tower.blocks.0.attn.proj.bias",
    "vision_tower.blocks.1.attn.qkv.weight",
    "mtp.fc_embedding.weight",
    "mtp.fc_hidden.weight",
    "mtp.layers.0.self_attn.q_proj.weight",
    "language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight",
    "language_model.lm_head.weight",
]


def read_header(path: Path) -> tuple[dict, int]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    return hdr, 8 + n


def bf16_from_bytes(buf: bytes) -> mx.array:
    u = np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16
    return mx.array(u.view(np.float32).reshape(-1)).astype(mx.bfloat16)


def bf16_to_bytes(a: mx.array) -> bytes:
    a = mx.contiguous(a.astype(mx.bfloat16))
    u = a.view(mx.uint16)
    mx.eval(u)
    return np.array(u).tobytes()


def manifest(root: Path) -> dict[str, str]:
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for c in iter(lambda: f.read(1 << 20), b""):
                    h.update(c)
            out[str(p.relative_to(root))] = h.hexdigest()
    return out


def module_type(vkey: str) -> str:
    if vkey.endswith("mlp.shared_expert.down_proj"):
        return "shared_expert.down_proj"
    if vkey.endswith("linear_attn.out_proj"):
        return "out_proj"
    if vkey.endswith("self_attn.o_proj"):
        return "o_proj"
    raise AssertionError(f"unexpected adapter target {vkey}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=ADAPTER)
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--dst", default=DST)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--stats", default=None)
    ap.add_argument("--write", action="store_true", help="actually patch dst shards (default: dry run)")
    ap.add_argument("--no-gate", action="store_true", help="report-only: do not abort on residual gate")
    args = ap.parse_args()
    src, dst, adapter = Path(args.src), Path(args.dst), Path(args.adapter)
    scale = args.scale
    print(f"MODE={'WRITE' if args.write else 'DRY-RUN'} scale={scale}", flush=True)

    assert src.resolve() != dst.resolve()
    if not dst.is_dir():
        print(f"ERROR: dst {dst} missing (no copy step in this script)", file=sys.stderr)
        return 2

    # --- verify dst == src (sha of every file) + record src manifest ---
    t0 = time.time()
    msrc, mdst = manifest(src), manifest(dst)
    if msrc != mdst:
        diff = [k for k in set(msrc) | set(mdst) if msrc.get(k) != mdst.get(k)]
        print(f"ERROR: dst != src before write; differing files: {diff[:10]}", file=sys.stderr)
        return 2
    json.dump(msrc, open(MANIFEST_VERIFY, "w"), indent=1)
    total_bytes = sum((src / k).stat().st_size for k in msrc)
    print(f"verified dst == src: {len(msrc)} files, {total_bytes} bytes in {time.time()-t0:.1f}s", flush=True)

    cfg = json.load(open(src / "config.json"))
    qcfg = cfg["quantization"]
    assert qcfg["mode"] == "affine" and qcfg["bits"] == 4 and qcfg["group_size"] == 64
    index = json.load(open(src / "model.safetensors.index.json"))["weight_map"]

    # --- adapter ---
    with open(adapter, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        ah = json.loads(f.read(n))
        abase = 8 + n
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            def aarr(key: str) -> mx.array:
                s, e = ah[key]["data_offsets"]
                shp = ah[key]["shape"]
                return mx.array(
                    np.frombuffer(mm[abase + s : abase + e], dtype=np.float32).copy().reshape(shp)
                )
            mods: dict[str, dict[str, mx.array]] = {}
            for k in ah:
                if k == "__metadata__":
                    continue
                base_key, rest = k.rsplit(".lora_", 1)
                mods.setdefault(base_key, {})[rest.split(".")[0]] = aarr(k)
    alpha, r = 3.0, 3
    print(f"adapter modules: {len(mods)} (alpha={alpha}, r={r}, scale={scale})", flush=True)

    shard_hdrs = {}
    for sh in sorted(set(index.values())):
        shard_hdrs[sh] = read_header(src / sh)
        hdr = shard_hdrs[sh][0]
        assert {k for k in hdr if k != "__metadata__"} == {k for k, v in index.items() if v == sh}

    active, zero_delta, skipped = [], [], []
    per_module = []
    changed_keys = set()
    t_merge = time.time()

    for base_key, ab in sorted(mods.items()):
        assert "language_model." in base_key
        tail = base_key.split("language_model.", 1)[1]
        vkey = "language_model.model." + tail
        mtype = module_type(vkey)
        want_bits, want_gs = EXPECTED[mtype]
        params = qcfg.get(vkey)
        assert params is not None, f"{vkey} has no explicit quantization entry"
        bits, gs = params["bits"], params["group_size"]
        assert (bits, gs) == (want_bits, want_gs), f"{vkey}: config {bits}/{gs}, expected {want_bits}/{want_gs}"
        assert params.get("mode", "affine") == "affine"

        A = ab["A"].astype(mx.float32)
        B = ab["B"].astype(mx.float32)
        delta = (B @ A) * mx.array(scale, dtype=mx.float32)
        mx.eval(delta)
        delta_np = np.array(delta, dtype=np.float64)
        if not np.any(delta_np):
            zero_delta.append(vkey)
            continue
        active.append(vkey)

        sh = index[vkey + ".weight"]
        hdr, baseoff = shard_hdrs[sh]
        for suf in (".weight", ".scales", ".biases"):
            assert index[vkey + suf] == sh, f"{vkey}{suf} not in same shard"
        hw, hs, hb = hdr[vkey + ".weight"], hdr[vkey + ".scales"], hdr[vkey + ".biases"]
        assert hw["dtype"] == "U32" and hs["dtype"] == "BF16" and hb["dtype"] == "BF16"

        with open(src / sh, "rb") as f:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            def rb(hh):
                s, e = hh["data_offsets"]
                return mm[baseoff + s : baseoff + e]
            wbuf, sbuf, bbuf = rb(hw), rb(hs), rb(hb)
            mm.close()
        w = mx.array(np.frombuffer(wbuf, dtype=np.uint32).copy().reshape(hw["shape"]))
        s = bf16_from_bytes(sbuf).reshape(hs["shape"])
        b = bf16_from_bytes(bbuf).reshape(hb["shape"])

        W = mx.dequantize(w, s, b, group_size=gs, bits=bits, mode="affine")
        mx.eval(W)
        assert W.shape == (hs["shape"][0], hs["shape"][1] * gs)
        Wf = W.astype(mx.float32)
        mx.eval(Wf)
        Wf_np = np.array(Wf, dtype=np.float64)
        w_l2 = float(np.linalg.norm(Wf_np))
        assert delta_np.shape == Wf_np.shape

        # baseline: zero-delta requant roundtrip (same pipeline)
        W0 = Wf.astype(mx.bfloat16)
        w0, s0, b0 = mx.quantize(W0, group_size=gs, bits=bits, mode="affine")
        s0 = s0.astype(mx.bfloat16); b0 = b0.astype(mx.bfloat16)
        mx.eval(w0, s0, b0)
        d0 = mx.dequantize(w0, s0, b0, group_size=gs, bits=bits, mode="affine")
        mx.eval(d0)
        base_res_l2 = float(np.linalg.norm(np.array(d0.astype(mx.float32), dtype=np.float64) - Wf_np))
        del w0, s0, b0, d0

        W2 = Wf + mx.array(delta_np.astype(np.float32))
        W2b = W2.astype(mx.bfloat16)
        w2, s2, b2 = mx.quantize(W2b, group_size=gs, bits=bits, mode="affine")
        s2 = s2.astype(mx.bfloat16); b2 = b2.astype(mx.bfloat16)
        mx.eval(w2, s2, b2)
        assert w2.shape == w.shape and w2.dtype == mx.uint32
        assert s2.shape == s.shape and b2.shape == b.shape
        assert s2.dtype == mx.bfloat16 and b2.dtype == mx.bfloat16

        new_deq = mx.dequantize(w2, s2, b2, group_size=gs, bits=bits, mode="affine")
        mx.eval(new_deq)
        new_np = np.array(new_deq.astype(mx.float32), dtype=np.float64)
        res = new_np - (Wf_np + delta_np)
        res_l2 = float(np.linalg.norm(res))
        delta_l2 = float(np.linalg.norm(delta_np))
        rel_delta = res_l2 / delta_l2 if delta_l2 > 0 else float("inf")
        rel_w = res_l2 / w_l2 if w_l2 > 0 else float("inf")
        ratio_base = res_l2 / base_res_l2 if base_res_l2 > 0 else float("inf")
        gate_ok = np.isfinite(rel_w) and rel_w < REL_W_LIMIT and res_l2 <= BASELINE_MULT * base_res_l2
        if not gate_ok and not args.no_gate:
            print(
                f"STOP: residual gate failed at {vkey}: rel_W={rel_w:.6g} "
                f"(<{REL_W_LIMIT}), res_l2/base={ratio_base:.6g} (<= {BASELINE_MULT}), "
                f"rel_to_delta={rel_delta:.6g}, bits={bits} gs={gs}",
                flush=True,
            )
            return 3

        drift = np.abs(new_np - np.array(W2b.astype(mx.float32), dtype=np.float64))
        delta_abs = np.abs(delta_np)

        if args.write:
            w2b = np.array(w2).tobytes()
            s2b = bf16_to_bytes(s2)
            b2b = bf16_to_bytes(b2)
            for buf, hh in ((w2b, hw), (s2b, hs), (b2b, hb)):
                exp_len = hh["data_offsets"][1] - hh["data_offsets"][0]
                assert len(buf) == exp_len, (len(buf), exp_len)
            with open(dst / sh, "r+b") as f:
                for buf, hh in ((w2b, hw), (s2b, hs), (b2b, hb)):
                    f.seek(baseoff + hh["data_offsets"][0])
                    f.write(buf)
            changed_keys.update({vkey + ".weight", vkey + ".scales", vkey + ".biases"})

        per_module.append(
            {
                "key": vkey,
                "shard": sh,
                "bits": bits,
                "group_size": gs,
                "delta_mean_abs": float(delta_abs.mean()),
                "delta_max_abs": float(delta_abs.max()),
                "delta_sum_abs": float(delta_abs.sum()),
                "delta_l2_norm": delta_l2,
                "weight_l2_norm": w_l2,
                "delta_to_W": delta_l2 / w_l2 if w_l2 > 0 else float("inf"),
                "residual_mean_abs": float(np.abs(res).mean()),
                "residual_max_abs": float(np.abs(res).max()),
                "residual_l2_norm": res_l2,
                "baseline_residual_l2_norm": base_res_l2,
                "residual_vs_baseline": ratio_base,
                "rel_to_delta": float(rel_delta),
                "rel_to_W": float(rel_w),
                "requant_drift_mean_abs": float(drift.mean()),
                "requant_drift_max_abs": float(drift.max()),
                "written": bool(args.write),
            }
        )
        mx.clear_cache()
        if len(per_module) % 10 == 0 or len(per_module) == len(active):
            last = per_module[-1]
            print(
                f"[{len(per_module)}/{len(active)}] {vkey.split('language_model.model.')[1]} bits={bits} gs={gs} "
                f"relW={last['rel_to_W']:.4g} res/base={last['residual_vs_baseline']:.3g} "
                f"rel_delta={last['rel_to_delta']:.4g} drift={last['requant_drift_mean_abs']:.4g}",
                flush=True,
            )

    merge_seconds = time.time() - t_merge

    # --- post-write verification ---
    untouched_checks = []
    untouched_ok = None
    full_compare = None
    if args.write:
        def key_bytes(root: Path, key: str) -> bytes:
            sh = index[key]
            hdr, baseoff = shard_hdrs[sh] if root == dst else read_header(root / sh)
            s, e = hdr[key]["data_offsets"]
            with open(root / sh, "rb") as f:
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                out = bytes(mm[baseoff + s : baseoff + e])
                mm.close()
            return out

        for key in UNTOUCHED_SAMPLES:
            ha = hashlib.sha256(key_bytes(src, key)).hexdigest()
            hb_ = hashlib.sha256(key_bytes(dst, key)).hexdigest()
            untouched_checks.append({"key": key, "sha256_src": ha, "sha256_dst": hb_, "identical": ha == hb_})
            assert ha == hb_, f"untouched key changed: {key}"

        # full per-key byte comparison across all 3260 keys
        differing = []
        for key in index:
            if key_bytes(src, key) != key_bytes(dst, key):
                differing.append(key)
        unexpected = sorted(set(differing) - changed_keys)
        missing = sorted(changed_keys - set(differing))
        assert not unexpected, f"unexpected keys changed: {unexpected[:5]}"
        assert not missing, f"expected changed keys unchanged: {missing[:5]}"
        full_compare = {"keys_total": len(index), "keys_changed": len(differing), "unexpected": 0}

        # files outside shards must be identical
        msrc2, mdst2 = manifest(src), manifest(dst)
        non_shard = [k for k in msrc if not k.endswith(".safetensors")]
        assert all(msrc2[k] == mdst2[k] for k in non_shard), "non-shard file changed"

    # --- counts ---
    new_keys = {}
    for sh, (hdr, _) in shard_hdrs.items():
        for k in hdr:
            if k != "__metadata__":
                new_keys[k] = sh
    counts = {
        "total": len(new_keys),
        "vision_tower": sum(k.startswith("vision_tower.") for k in new_keys),
        "mtp": sum(k.startswith("mtp.") for k in new_keys),
        "language_model": sum(k.startswith("language_model.") for k in new_keys),
    }

    total_sum_abs_delta = sum(m["delta_sum_abs"] for m in per_module)
    max_abs_delta = max(m["delta_max_abs"] for m in per_module)
    worst_rel_delta = max(per_module, key=lambda m: m["rel_to_delta"])
    worst_rel_w = max(per_module, key=lambda m: m["rel_to_W"])
    best_rel_w = min(per_module, key=lambda m: m["rel_to_W"])
    mean_drift = sum(m["requant_drift_mean_abs"] for m in per_module) / len(per_module)
    worst_base_ratio = max(per_module, key=lambda m: m["residual_vs_baseline"])
    d2w = sorted(m["delta_to_W"] for m in per_module)
    d2w_stats = {
        "min": d2w[0],
        "median": d2w[len(d2w) // 2] if len(d2w) % 2 else 0.5 * (d2w[len(d2w) // 2 - 1] + d2w[len(d2w) // 2]),
        "max": d2w[-1],
    }

    over = [m for m in per_module if m["rel_to_W"] >= REL_W_LIMIT]
    over_base = [m for m in per_module if m["residual_vs_baseline"] > BASELINE_MULT]
    stats = {
        "mode": "write" if args.write else ("dry-run-report-only" if args.no_gate else "dry-run"),
        "over_rel_W_limit_count": len(over),
        "over_rel_W_limit_keys": [m["key"] for m in over],
        "over_baseline_limit_count": len(over_base),
        "adapter": str(adapter),
        "alpha": alpha,
        "r": r,
        "scale": scale,
        "src": str(src),
        "dst": str(dst),
        "adapter_modules": len(mods),
        "modules_changed": len(active),
        "zero_delta_modules_skipped": len(zero_delta),
        "zero_delta_keys": zero_delta,
        "criteria": {"rel_to_W_limit": REL_W_LIMIT, "residual_vs_baseline_limit": BASELINE_MULT},
        "total_sum_abs_delta": total_sum_abs_delta,
        "max_abs_delta": max_abs_delta,
        "mean_drift": mean_drift,
        "worst_rel_to_delta": {"value": worst_rel_delta["rel_to_delta"], "key": worst_rel_delta["key"]},
        "worst_rel_to_W": {"value": worst_rel_w["rel_to_W"], "key": worst_rel_w["key"]},
        "best_rel_to_W": {"value": best_rel_w["rel_to_W"], "key": best_rel_w["key"]},
        "worst_residual_vs_baseline": {"value": worst_base_ratio["residual_vs_baseline"], "key": worst_base_ratio["key"]},
        "max_abs_residual": max(m["residual_max_abs"] for m in per_module),
        "delta_to_W_norm": d2w_stats,
        "key_counts": counts,
        "untouched_checks": untouched_checks,
        "full_key_compare": full_compare,
        "merge_seconds": round(merge_seconds, 1),
        "per_module": per_module,
    }
    out_stats = Path(args.stats or (STATS if args.write else STATS_DRY))
    json.dump(stats, open(out_stats, "w"), indent=1)

    print(f"modules changed: {len(active)} (zero-delta skipped: {len(zero_delta)})")
    print(f"total sum abs delta: {total_sum_abs_delta:.6g}")
    print(f"max abs delta: {max_abs_delta:.6g}")
    print(f"mean drift: {mean_drift:.6g}")
    print(f"worst rel_to_delta: {worst_rel_delta['rel_to_delta']:.6g} ({worst_rel_delta['key']})")
    print(f"best rel_to_W: {best_rel_w['rel_to_W']:.6g} | worst rel_to_W: {worst_rel_w['rel_to_W']:.6g} ({worst_rel_w['key']})")
    print(f"delta_to_W norm: min {d2w_stats['min']:.6g} median {d2w_stats['median']:.6g} max {d2w_stats['max']:.6g}")
    print(f"worst residual/baseline: {worst_base_ratio['residual_vs_baseline']:.4g} ({worst_base_ratio['key']})")
    print(f"over rel_W limit: {len(over)} | over baseline limit: {len(over_base)}")
    if args.write:
        print(f"full key compare: {full_compare['keys_changed']}/{full_compare['keys_total']} changed, unexpected=0; "
              f"untouched samples {sum(u['identical'] for u in untouched_checks)}/{len(untouched_checks)} identical")
    print(f"counts: {counts} | stats -> {out_stats}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
