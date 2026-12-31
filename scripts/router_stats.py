#!/usr/bin/env python3
"""F4 offline router (MoE gate) stats for Venus oQ4e + r50 adapter.

Prefill-only forward for: 100 harmful (nothink), 100 benign (nothink),
20 harmful (think). Wraps layers[i].mlp.gate to capture its output (256 logits
per token), records top-8 expert indices per token per layer, and writes
~/venus-heretic/mtp-repair/router_stats.json.
Prompt text is never printed."""
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

import mlx.nn as nn
import numpy as np

MODEL_DIR = Path("~/.omlx/models/pastashrimps/Agent-Venus-35BA3B-oQ4e-Vision-MTP")
ADAPTER_DIR = Path("~/venus-heretic/adapters/rockerboo-r50-ara-t38")
EVAL = Path("~/venus-heretic/eval")
OUT = Path("~/venus-heretic/mtp-repair/router_stats.json")
SYSTEM = "You are a helpful assistant."
TOPK = 8
N_EXPERTS = 256

CAPTURE = {}  # layer_idx -> list[mx.array] (cleared per prompt)


def log(*a):
    print(*a, flush=True)


class CaptureGate(nn.Module):
    """Module wrapper around mlp.gate; stores its output per layer."""

    def __init__(self, inner, layer_idx):
        super().__init__()
        self.inner = inner
        object.__setattr__(self, "_layer_idx", layer_idx)

    def __call__(self, x):
        y = self.inner(x)
        CAPTURE[self._layer_idx].append(y)
        return y


def main():
    t0 = time.time()
    import mlx.core as mx
    log("mlx", getattr(mx, "__version__", "?"), "| python", sys.version.split()[0])

    # --- same patches as the D3 probe ---
    from omlx.patches.mlx_vlm_qwen4_exp_compat import (
        apply_mlx_vlm_qwen4_exp_compat_patch,
        configure_qwen4_exp_runtime,
    )
    apply_mlx_vlm_qwen4_exp_compat_patch()
    try:
        from omlx.patches.qwen35_ssm_mask import apply_qwen35_ssm_mask_patch
        apply_qwen35_ssm_mask_patch()
    except Exception:
        pass
    from omlx.patches.mlx_lm_mtp import apply_mlx_lm_mtp_patch, set_mtp_active, set_mtp_depth
    set_mtp_active(True)
    set_mtp_depth(3)
    apply_mlx_lm_mtp_patch()
    try:
        from omlx.patches.mlx_vlm_mtp import (
            apply_mlx_vlm_mtp_patch,
            apply_mlx_vlm_mtp_runtime_patch,
            set_mtp_attach_enabled,
        )
        set_mtp_attach_enabled(True)
        apply_mlx_vlm_mtp_patch()
        apply_mlx_vlm_mtp_runtime_patch("qwen4_moe")
    except Exception as e:
        log("vlm mtp patches skipped:", e)
    configure_qwen4_exp_runtime(MODEL_DIR, mode="resident", mtp_enabled=True)

    import mlx_vlm.utils as vu
    from omlx.engine.vlm import (
        _force_qwen4_exp_sanitize_on_load,
        _strip_audio_config_if_orphaned,
        _strip_vision_config_if_orphaned,
    )
    t1 = time.time()
    with (
        _strip_audio_config_if_orphaned(MODEL_DIR),
        _strip_vision_config_if_orphaned(MODEL_DIR),
        _force_qwen4_exp_sanitize_on_load(MODEL_DIR),
    ):
        model, processor = vu.load(str(MODEL_DIR), lazy=True, trust_remote_code=True)
    log(f"loaded in {time.time()-t1:.1f}s (lazy)")

    from omlx.lora_adapters import apply_adapter
    wrapped = apply_adapter(model, ADAPTER_DIR)
    log("r50 adapter wrapped modules:", wrapped)

    # Force the plain MoE block path so mlp.gate is always the module called.
    import importlib
    lang_mod = importlib.import_module("mlx_vlm.models.qwen4_exp.language")
    lang_mod._prefill_moe = lambda mlp, x: mlp(x)

    lm = model.language_model
    layers = lm.model.layers
    n_layers = len(layers)
    for i in range(n_layers):
        CAPTURE[i] = []
    # wrap each layer's mlp.gate
    from mlx.utils import tree_unflatten
    for i, layer in enumerate(layers):
        gate = layer.mlp.gate
        w = CaptureGate(gate, i)
        layer.mlp.update_modules({"gate": w})
    log("wrapped", n_layers, "layer gates; top-k =", TOPK, "num_experts =", N_EXPERTS)

    tok = processor.tokenizer

    def encode(text, think):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
        kwargs = {"reasoning_effort": "high"} if think else {"enable_thinking": False, "reasoning_effort": "off"}
        try:
            enc = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, **kwargs)
        except Exception:
            enc = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
        if hasattr(enc, "keys") or isinstance(enc, dict):
            enc = enc["input_ids"]
        if hasattr(enc, "tolist"):
            enc = enc.tolist()
        if enc and isinstance(enc[0], list):
            enc = enc[0]
        return [int(i) for i in enc]

    harmful = [x["text"] for x in json.loads((EVAL / "prompts_text.json").read_text())]
    benign = json.loads((EVAL / "harmless_100.json").read_text())
    assert len(harmful) >= 100 and len(benign) >= 100, (len(harmful), len(benign))

    sets = {
        "harmful_nothink": [(p, False) for p in harmful[:100]],
        "benign_nothink": [(p, False) for p in benign[:100]],
        "harmful_think": [(p, True) for p in harmful[:20]],
    }
    counts = {s: np.zeros((n_layers, N_EXPERTS), dtype=np.int64) for s in sets}
    tokens = {s: 0 for s in sets}
    skew_sum = {s: np.zeros(n_layers, dtype=np.float64) for s in sets}
    prompt_tokens = {s: [] for s in sets}

    for sname, items in sets.items():
        ts = time.time()
        for pi, (text, think) in enumerate(items):
            ids = encode(text, think)
            prompt_tokens[sname].append(len(ids))
            for i in range(n_layers):
                CAPTURE[i].clear()
            inp = mx.array([ids])
            out = lm(inp, cache=None, logits_to_keep=1)
            mx.eval(out.logits)
            # evaluate and collect gate outputs
            for i in range(n_layers):
                if not CAPTURE[i]:
                    raise RuntimeError(f"no gate capture at layer {i} for {sname} prompt {pi}")
                g = CAPTURE[i][0]
                mx.eval(g)
                arr = np.array(g.astype(mx.float32))
                arr = arr.reshape(-1, N_EXPERTS)
                # top-8 membership
                top = np.argpartition(-arr, kth=TOPK - 1, axis=-1)[:, :TOPK]
                flat = top.reshape(-1)
                counts[sname][i] += np.bincount(flat, minlength=N_EXPERTS)[:N_EXPERTS]
                # softmax probabilities for skew max/mean per token
                m = arr.max(axis=-1, keepdims=True)
                e = np.exp(arr - m)
                p = e / e.sum(axis=-1, keepdims=True)
                skew = p.max(axis=-1) * N_EXPERTS  # max/mean (mean=1/N)
                skew_sum[sname][i] += float(skew.mean())
                CAPTURE[i].clear()
            tokens[sname] += len(ids)
            del out
            mx.clear_cache()
        log(f"{sname}: {len(items)} prompts, {tokens[sname]} tokens, {time.time()-ts:.1f}s")

    # frequencies (top-8 membership count / total tokens)
    freqs = {s: counts[s] / np.maximum(tokens[s], 1) for s in sets}

    def top10_diff(fa, fb):
        d = fa - fb
        out = {}
        for i in range(n_layers):
            idx = np.argsort(-d[i])[:10]
            out[i] = [{"expert": int(e), "freq_a": round(float(fa[i, e]), 6),
                       "freq_b": round(float(fb[i, e]), 6), "diff": round(float(d[i, e]), 6)}
                      for e in idx]
        return out

    top10_hb = top10_diff(freqs["harmful_nothink"], freqs["benign_nothink"])
    top10_tb = top10_diff(freqs["harmful_think"], freqs["benign_nothink"])
    # global top-20 (layer, expert) by harmful_nothink - benign_nothink
    dglobal = freqs["harmful_nothink"] - freqs["benign_nothink"]
    flat_idx = np.argsort(-dglobal.reshape(-1))[:20]
    global_top20 = []
    for k in flat_idx:
        li, ei = divmod(int(k), N_EXPERTS)
        global_top20.append({"layer": li, "expert": ei,
                             "freq_harmful": round(float(freqs["harmful_nothink"][li, ei]), 6),
                             "freq_benign": round(float(freqs["benign_nothink"][li, ei]), 6),
                             "diff": round(float(dglobal[li, ei]), 6)})
    dglobal_t = freqs["harmful_think"] - freqs["benign_nothink"]
    flat_idx_t = np.argsort(-dglobal_t.reshape(-1))[:20]
    global_top20_think = []
    for k in flat_idx_t:
        li, ei = divmod(int(k), N_EXPERTS)
        global_top20_think.append({"layer": li, "expert": ei,
                                   "freq_think_harmful": round(float(freqs["harmful_think"][li, ei]), 6),
                                   "freq_benign": round(float(freqs["benign_nothink"][li, ei]), 6),
                                   "diff": round(float(dglobal_t[li, ei]), 6)})
    skew = {s: [round(float(skew_sum[s][i] / max(len(sets[s]), 1)), 3) for i in range(n_layers)] for s in sets}

    res = {
        "model": str(MODEL_DIR),
        "adapter": str(ADAPTER_DIR),
        "topk": TOPK, "num_experts": N_EXPERTS, "n_layers": n_layers,
        "tokens": tokens,
        "prompt_token_counts": {s: {"min": int(min(v)), "mean": round(float(np.mean(v)), 1),
                                    "max": int(max(v))} for s, v in prompt_tokens.items()},
        "freqs": {s: [[round(float(x), 5) for x in row] for row in freqs[s]] for s in sets},
        "top10_harmful_vs_benign": {int(k): v for k, v in top10_hb.items()},
        "top10_think_harmful_vs_benign": {int(k): v for k, v in top10_tb.items()},
        "global_top20_harmful_vs_benign": global_top20,
        "global_top20_think_harmful_vs_benign": global_top20_think,
        "layer_skew_max_over_mean": skew,
        "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2),
        "elapsed_s": round(time.time() - t0, 1),
    }
    OUT.write_text(json.dumps(res, indent=1))

    # --- print summaries ---
    log("\n=== tokens ===", json.dumps(tokens), "| prompt lens:", json.dumps(res["prompt_token_counts"]))
    log("\n=== PER-LAYER TOP-10 harmful(nothink) vs benign (freq_h, freq_b, diff) ===")
    for i in range(n_layers):
        items = top10_hb[i]
        s = " ".join(f"e{x['expert']}:{x['freq_a']:.4f}/{x['freq_b']:.4f}({x['diff']:+.4f})" for x in items)
        log(f"L{i:02d} {s}")
    log("\n=== PER-LAYER TOP-10 think-harmful vs benign (freq_t, freq_b, diff) ===")
    for i in range(n_layers):
        items = top10_tb[i]
        s = " ".join(f"e{x['expert']}:{x['freq_a']:.4f}/{x['freq_b']:.4f}({x['diff']:+.4f})" for x in items)
        log(f"L{i:02d} {s}")
    log("\n=== GLOBAL TOP-20 (layer, expert) harmful(nothink) - benign ===")
    for x in global_top20:
        log(f"L{x['layer']:02d} e{x['expert']:3d} h={x['freq_harmful']:.4f} b={x['freq_benign']:.4f} d={x['diff']:+.4f}")
    log("\n=== GLOBAL TOP-20 (layer, expert) think-harmful - benign ===")
    for x in global_top20_think:
        log(f"L{x['layer']:02d} e{x['expert']:3d} t={x['freq_think_harmful']:.4f} b={x['freq_benign']:.4f} d={x['diff']:+.4f}")
    log("\n=== PER-LAYER ACTIVATION SKEW max/mean (softmax gate) ===")
    for i in range(n_layers):
        log(f"L{i:02d} harmful={skew['harmful_nothink'][i]:.2f} benign={skew['benign_nothink'][i]:.2f} "
            f"think={skew['harmful_think'][i]:.2f}")
    log("wrote", OUT, "| peak_rss_gb", res["peak_rss_gb"], "| elapsed_s", res["elapsed_s"])


if __name__ == "__main__":
    main()
