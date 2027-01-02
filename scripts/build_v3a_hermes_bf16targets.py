#!/usr/bin/env python3
"""Build v3a-hermes bf16 targets: v2 + hermes delta on the 40 targets stored BF16.

No base fetch: v2's dequantized grid already contains base + combined Heretic; formula is
    W_new = bf16(dequant_v2_fp32 + 2.0 * hermes_delta_fp32)
with only the 40 target .weight tensors replaced (BF16, shape [rows, cols]) and their
.scales/.biases removed; config quantization[module] = false in both quantization maps.
Everything else is copied byte-identically from v2.
"""
from __future__ import annotations

import json
import mmap
import os
import shutil
import struct
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import merge_v3a as v3a

SRC = Path("/Users/henryschober/venus-heretic/work/Agent-Venus-35BA3B-Heretic-v1-ple2bit-gs64")
DST = REPO / "Agent-Venus-35BA3B-Heretic-v1-ple2bit-gs64-hermes-bf16targets"
AUDIT = REPO / "audit" / "v3a-hermes-bf16targets-audit.json"
HERMES_REPO = "harness-hub/Qwen4-35B-A3B-hermes-adapted"
HERMES_REV = "0f0d06794234584b0427724456b676bf9094c340"
HERMES_ADAPTER = REPO / ".cache" / "hermes-adapted" / "adapter_model.safetensors"
HERMES_CONFIG = REPO / ".cache" / "hermes-adapted" / "adapter_config.json"
HERMES_SHA256 = "d84015372ade6942268be528ddaaeaece42958905de8b94c9bd34e41fdad3588"
SUBMODS = ("q_proj", "k_proj", "v_proj", "o_proj")
GROUP_SIZE = 64


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_u16(f: np.ndarray) -> np.ndarray:
    u = f.astype(np.float32, copy=False).view(np.uint32)
    # round to nearest even, matching MLX/numpy bf16 conversion
    r = (u + np.uint32(0x7FFF) + ((u >> 16) & np.uint32(1))) >> 16
    return r.astype("<u2")


def read_header(path: Path) -> tuple[dict, int]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        return hdr, 8 + n


def tensor_bytes(path: Path, meta: dict) -> bytes:
    _, base = read_header(path)
    a, b = meta["data_offsets"]
    with open(path, "rb") as f:
        f.seek(base + a)
        return f.read(b - a)


def rewrite_shard(src_shard: Path, dst_shard: Path, staged: dict, target_set: set, removed: set):
    hdr, hdr_off = read_header(src_shard)
    new_hdr = {}
    plan = []
    off = 0
    for k, meta in hdr.items():
        if k == "__metadata__":
            new_hdr[k] = meta
            continue
        if k in removed:
            continue
        if k in target_set:
            out = staged[k]
            b = out["bytes"]
            nm = {"dtype": "BF16", "shape": out["shape"], "data_offsets": [off, off + len(b)]}
            new_hdr[k] = nm
            plan.append((k, None, nm))
            off += len(b)
        else:
            a, b = meta["data_offsets"]
            nm = {"dtype": meta["dtype"], "shape": meta["shape"], "data_offsets": [off, off + (b - a)]}
            new_hdr[k] = nm
            plan.append((k, meta, nm))
            off += b - a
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


def main() -> int:
    t0 = time.time()
    assert SRC.is_dir() and HERMES_ADAPTER.is_file() and HERMES_CONFIG.is_file()
    assert not DST.exists(), f"dst exists: {DST}"
    hermes_sha = v3a.sha256_file(HERMES_ADAPTER)
    assert hermes_sha == HERMES_SHA256, f"hermes adapter sha mismatch: {hermes_sha}"
    cfg = json.loads((SRC / "config.json").read_text())
    full = [i for i, t in enumerate(cfg["text_config"]["layer_types"]) if t == "full_attention"]
    mods = [f"language_model.model.layers.{L}.self_attn.{m}" for L in full for m in SUBMODS]
    assert len(mods) == 40
    hermes = v3a.Adapter(HERMES_ADAPTER, HERMES_CONFIG)
    assert hermes.r == 32 and int(hermes.alpha) == 64 and hermes.scale == 2.0 and set(hermes.mods) == set(mods)
    v2_index = json.loads((SRC / "model.safetensors.index.json").read_text())["weight_map"]
    weight_keys = {m + ".weight" for m in mods}
    removed = set()
    for m in mods:
        for suf in (".scales", ".biases"):
            assert m + suf in v2_index
            removed.add(m + suf)
    target_shards = sorted({v2_index[k] for k in weight_keys})
    shards = sorted(p.name for p in SRC.glob("*.safetensors"))
    print(f"[bf16] dst={DST} target_shards={target_shards}", flush=True)

    # clone v2 (same APFS volume) first
    subprocess.run(["cp", "-c", "-R", str(SRC), str(DST)], check=True)
    snap_src = v3a.file_snapshot(SRC)

    staged = {}
    per_tensor = []
    structural_failures = []
    for idx, mod in enumerate(mods):
        layer = int(mod.split("layers.")[1].split(".")[0])
        shard = v2_index[mod + ".weight"]
        hdr, _ = read_header(SRC / shard)
        wm, sm, bm = hdr[mod + ".weight"], hdr[mod + ".scales"], hdr[mod + ".biases"]
        assert wm["dtype"] == "U32" and sm["dtype"] == "BF16" and bm["dtype"] == "BF16"
        rows, pack = wm["shape"]
        srows, groups = sm["shape"]
        cols = groups * GROUP_SIZE
        assert srows == rows and pack == cols // 4 and bm["shape"] == [rows, groups]
        q = np.frombuffer(tensor_bytes(SRC / shard, wm), dtype=np.uint8).reshape(rows, cols)
        sf = bf16_to_f32(np.frombuffer(tensor_bytes(SRC / shard, sm), dtype="<u2").reshape(rows, groups))
        bf = bf16_to_f32(np.frombuffer(tensor_bytes(SRC / shard, bm), dtype="<u2").reshape(rows, groups))
        assert np.isfinite(sf).all() and np.isfinite(bf).all() and not np.any(sf == 0)
        srep = np.repeat(sf, GROUP_SIZE, axis=1)
        brep = np.repeat(bf, GROUP_SIZE, axis=1)
        Wv2 = (q.astype(np.float32) * srep + brep).astype(np.float32)
        d = hermes.delta(mod).astype(np.float32)
        assert d.shape == (rows, cols) and np.isfinite(d).all()
        W32 = (Wv2 + d).astype(np.float32)
        assert np.isfinite(W32).all()
        wbf = f32_to_bf16_u16(W32)
        Wbf_f32 = bf16_to_f32(wbf.reshape(rows, cols))
        # audit in float64
        W64 = Wv2.astype(np.float64)
        d64 = d.astype(np.float64)
        dQ = Wbf_f32.astype(np.float64) - W64
        dl2 = float(np.linalg.norm(d64))
        dQ2 = float(np.linalg.norm(dQ))
        proj = float(np.dot(dQ.ravel(), d64.ravel()) / (dl2 * dl2))
        cos = float(np.dot(dQ.ravel(), d64.ravel()) / (dQ2 * dl2)) if dQ2 > 0 else 0.0
        if not (np.isfinite(Wbf_f32).all() and np.isfinite(Wbf_f32.astype(np.float64)).all()):
            structural_failures.append(f"{mod}: non-finite bf16")
        payload = wbf.reshape(rows, cols).reshape(-1).view(np.uint8).tobytes()
        pair = 2 * rows * cols
        assert len(payload) == pair
        staged[mod + ".weight"] = {"shard": shard, "shape": [rows, cols], "bytes": payload}
        per_tensor.append({
            "key": mod, "layer": layer, "shard": shard, "shape": [rows, cols],
            "dtype": "BF16", "bytes": len(payload),
            "delta_hermes_l2": dl2, "dQ_l2": dQ2,
            "dQ_over_d_ratio": dQ2 / dl2,
            "proj_vs_zero": proj,
            "lora_subspace_cos": cos,
            "bf16_weight_rel_l2": float(np.linalg.norm(Wbf_f32.astype(np.float64) - W32.astype(np.float64)) / np.linalg.norm(W32.astype(np.float64))),
        })
        if (idx + 1) % 8 == 0:
            print(f"[bf16] computed {idx+1}/40 last proj={proj:.5f}", flush=True)
        del q, Wv2, d, W32, wbf, Wbf_f32, srep, brep, sf, bf
    vals = [r["proj_vs_zero"] for r in per_tensor]
    mean_proj = float(np.mean(vals))
    min_proj = float(min(vals))
    argmin = per_tensor[vals.index(min_proj)]["key"]
    count_below = int(sum(v < 0.90 for v in vals))
    print(f"[bf16] proj mean={mean_proj:.6f} min={min_proj:.6f} ({argmin}) below0.9={count_below}/40", flush=True)

    # rewrite target shards
    for sh in target_shards:
        rewrite_shard(SRC / sh, DST / sh, staged, weight_keys, removed)
    # config: quantization[module] = false in both maps
    raw = (SRC / "config.json").read_text()
    cfg_src = json.loads(raw)
    cfg_dst = json.loads(raw)
    maps = [cfg_dst["quantization"]] + ([cfg_dst["quantization_config"]] if "quantization_config" in cfg_dst else [])
    for mod in mods:
        for mp in maps:
            assert mod in mp
            mp[mod] = False
    (DST / "config.json").write_text(json.dumps(cfg_dst, indent=2, ensure_ascii=False))
    # index rebuild
    raw_idx = (SRC / "model.safetensors.index.json").read_text()
    idx_src = json.loads(raw_idx)
    idx = json.loads(raw_idx)
    for k in sorted(removed):
        del idx["weight_map"][k]
    total_dst = sum((DST / s).stat().st_size for s in shards)
    idx["metadata"]["total_size"] = total_dst
    (DST / "model.safetensors.index.json").write_text(json.dumps(idx, indent=2, ensure_ascii=False))
    # verify readback target and non-target byte-identical
    readback_ok = True
    for mod in mods:
        k = mod + ".weight"
        hdr, base = read_header(DST / staged[k]["shard"])
        m = hdr[k]
        assert m["dtype"] == "BF16" and m["shape"] == staged[k]["shape"]
        a, b = m["data_offsets"]
        with open(DST / staged[k]["shard"], "rb") as f:
            f.seek(base + a)
            if f.read(b - a) != staged[k]["bytes"]:
                readback_ok = False
        assert mod + ".scales" not in hdr and mod + ".biases" not in hdr
    # full key compare
    src_hdrs = {s: read_header(SRC / s) for s in shards}
    dst_hdrs = {s: read_header(DST / s) for s in shards}
    src_keys = {k for h, _ in src_hdrs.values() for k in h if k != "__metadata__"}
    dst_keys = {k for h, _ in dst_hdrs.values() for k in h if k != "__metadata__"}
    non_target = src_keys - weight_keys - removed
    assert dst_keys == non_target | weight_keys
    assert src_keys - dst_keys == removed
    non_diff = []
    non_count = 0
    for sh in shards:
        hs, offs = src_hdrs[sh]
        hd, offd = dst_hdrs[sh]
        with open(SRC / sh, "rb") as fs, open(DST / sh, "rb") as fd:
            ms = mmap.mmap(fs.fileno(), 0, access=mmap.ACCESS_READ)
            md = mmap.mmap(fd.fileno(), 0, access=mmap.ACCESS_READ)
            vs, vd = memoryview(ms), memoryview(md)
            try:
                for k, m in hs.items():
                    if k == "__metadata__" or k in weight_keys or k in removed:
                        continue
                    non_count += 1
                    dm = hd.get(k)
                    if dm is None or dm["dtype"] != m["dtype"] or dm["shape"] != m["shape"]:
                        non_diff.append((k, "meta")); continue
                    sa, sb = m["data_offsets"]; da, db = dm["data_offsets"]
                    if (sb - sa) != (db - da) or vs[offs + sa:offs + sb] != vd[offd + da:offd + db]:
                        non_diff.append((k, "bytes"))
            finally:
                del vs, vd; ms.close(); md.close()
    assert not non_diff, non_diff[:5]
    assert non_count == 3140, non_count
    same_shards = [s for s in shards if s not in target_shards and v3a.sha256_file(SRC / s) == v3a.sha256_file(DST / s)]
    assert len(same_shards) == len(shards) - len(target_shards)
    assert v3a.file_snapshot(SRC) == snap_src
    audit = {
        "schema": "venus-training-prep/v3a_hermes_bf16targets/1",
        "candidate": "v3a-hermes-bf16targets",
        "description": "v2 + hermes-adapted delta on 40 full-attention q/k/v/o targets stored BF16; config quantization[path]=false; no activation_fp16 recast",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "src": str(SRC), "dst": str(DST),
        "targets": {"layers": full, "modules": len(mods), "target_shards": target_shards, "removed_keys": len(removed)},
        "hermes_adapter": {"repo": HERMES_REPO, "rev": HERMES_REV, "path": str(HERMES_ADAPTER), "sha256": hermes_sha, "r": hermes.r, "alpha": hermes.alpha, "scale": hermes.scale, "modules": len(hermes.mods)},
        "gates": {
            "mean_proj_vs_zero": mean_proj, "min_proj_vs_zero": min_proj,
            "argmin": argmin, "count_below_0_90": count_below,
            "total": 40, "readback_ok": readback_ok,
            "non_target_keys_byte_identical": non_count,
            "non_target_shards_byte_identical": same_shards,
            "structural_failures": structural_failures,
        },
        "per_layer": [
            {
                "layer": L,
                "mean_proj_vs_zero": float(np.mean([r["proj_vs_zero"] for r in per_tensor if r["layer"] == L])),
                "min_proj_vs_zero": float(min(r["proj_vs_zero"] for r in per_tensor if r["layer"] == L)),
                "by_submodule": {s: next(r["proj_vs_zero"] for r in per_tensor if r["layer"] == L and r["key"].endswith("." + s)) for s in SUBMODS},
            } for L in full
        ],
        "per_tensor": per_tensor,
        "sizes": {
            "shards_total_bytes_src": sum((SRC / s).stat().st_size for s in shards),
            "shards_total_bytes_dst": sum((DST / s).stat().st_size for s in shards),
            "dst_shard_sizes": {s: (DST / s).stat().st_size for s in shards},
            "dst_dir_bytes": v3a.dir_bytes(DST),
            "dst_files": sum(1 for p in DST.rglob("*") if p.is_file()),
        },
        "timings": {"total_s": round(time.time() - t0, 2)},
    }
    AUDIT.write_text(json.dumps(audit, indent=1) + "\n")
    print(f"[bf16] audit -> {AUDIT}; elapsed {time.time()-t0:.1f}s", flush=True)
    print(f"[bf16] gates mean={mean_proj:.6f} min={min_proj:.6f} below0.9={count_below}/40 readback={readback_ok} non_target={non_count}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
