#!/usr/bin/env python3
"""Offline (oMLX stopped) probe: load Venus oQ4e + r50 LoRA adapter, run 3 short
text prompts with the backbone's pre-mixer residual streams (the exact tensor the
MTP head consumes) captured, print shapes / speed / RSS / capture-size estimate.

No training, no writes to model dirs. Prompt text is never printed."""
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

MODEL_DIR = Path("~/.omlx/models/pastashrimps/Agent-Venus-35BA3B-oQ4e-Vision-MTP")
ADAPTER_DIR = Path("~/venus-heretic/adapters/rockerboo-r50-ara-t38")
PROMPTS = Path("~/venus-heretic/eval/prompts_text.json")
MAX_NEW = 24


def log(*a):
    print(*a, flush=True)


def main():
    t0 = time.time()
    import mlx.core as mx
    log("mlx", getattr(mx, "__version__", "?"), "| app python", sys.version.split()[0])

    # --- patches in the same order oMLX uses for a VLM qwen4_moe load ---
    from omlx.patches.mlx_vlm_qwen4_exp_compat import (
        apply_mlx_vlm_qwen4_exp_compat_patch,
        configure_qwen4_exp_runtime,
    )
    log("qwen4 compat patch:", apply_mlx_vlm_qwen4_exp_compat_patch())
    try:
        from omlx.patches.qwen35_ssm_mask import apply_qwen35_ssm_mask_patch
        apply_qwen35_ssm_mask_patch()
    except Exception as e:
        log("ssm mask patch skipped:", e)
    from omlx.patches.mlx_lm_mtp import apply_mlx_lm_mtp_patch, set_mtp_active, set_mtp_depth
    set_mtp_active(True)
    set_mtp_depth(3)
    log("mlx_lm mtp patch:", apply_mlx_lm_mtp_patch())
    try:
        from omlx.patches.mlx_vlm_mtp import (
            apply_mlx_vlm_mtp_patch,
            apply_mlx_vlm_mtp_runtime_patch,
            set_mtp_attach_enabled,
        )
        set_mtp_attach_enabled(True)
        log("vlm mtp patch:", apply_mlx_vlm_mtp_patch())
        log("vlm mtp runtime patch:", apply_mlx_vlm_mtp_runtime_patch("qwen4_moe"))
    except Exception as e:
        log("mlx_vlm_mtp patches skipped:", type(e).__name__, e)

    configure_qwen4_exp_runtime(MODEL_DIR, mode="resident", mtp_enabled=True)
    log("configure_qwen4_exp_runtime done")

    # --- class resolution through patched get_model_and_args ---
    import mlx_vlm.utils as vu
    cfg_dict = json.loads((MODEL_DIR / "config.json").read_text())
    arch_pkg, resolved_type = vu.get_model_and_args(cfg_dict)
    model_cls = getattr(arch_pkg, "Model", None)
    cfg_cls = getattr(arch_pkg, "ModelConfig", None)
    log("get_model_and_args ->", arch_pkg.__name__, "| resolved model_type:", resolved_type,
        "| Model:", getattr(model_cls, "__module__", None),
        "| ModelConfig:", getattr(cfg_cls, "__module__", None))

    # --- load with oMLX's qwen4 sanitize context ---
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
    mx.eval([])
    log(f"LOADED in {time.time()-t1:.1f}s | model class: {type(model).__name__} | "
        f"has vision_tower={hasattr(model, 'vision_tower')} | has mtp={hasattr(model, 'mtp')} | "
        f"has language_model={hasattr(model, 'language_model')}")
    log("rss after load GB:", round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2))

    # --- apply r50 adapter with oMLX's lora_adapters helper ---
    from omlx.lora_adapters import adapter_info, apply_adapter, compatibility_problem
    info = adapter_info(ADAPTER_DIR)
    log("adapter info:", info)
    prob = compatibility_problem(info, cfg_dict)
    log("adapter compatibility_problem:", prob)
    wrapped = apply_adapter(model, ADAPTER_DIR)
    log("apply_adapter wrapped modules:", wrapped)

    # --- MTP module / tensor shapes ---
    mtp = getattr(model, "mtp", None)
    log("mtp module:", type(mtp).__name__ if mtp is not None else None)
    if mtp is not None:
        try:
            log("mtp.hidden_size:", mtp.hidden_size, "mtp.hc_count:", mtp.hc_count,
                "=> hidden input width:", mtp.hc_count * mtp.hidden_size)
            log("mtp.fc_hidden.weight:", tuple(mtp.fc_hidden.weight.shape),
                "mtp.fc_embedding.weight:", tuple(mtp.fc_embedding.weight.shape))
            log("mtp.pre_fc_norm_hidden.weight:", tuple(mtp.pre_fc_norm_hidden.weight.shape))
            log("mtp.pre_fc_norm_embedding.weight:", tuple(mtp.pre_fc_norm_embedding.weight.shape))
        except Exception as e:
            log("mtp attr introspection failed:", type(e).__name__, e)
    emb = model.language_model.model.embed_tokens
    log("embed_tokens.weight:", tuple(emb.weight.shape),
        "| lm_head.weight:", tuple(model.language_model.lm_head.weight.shape))

    # --- prompts: (label, text, tokenized ids) ---
    tok = processor.tokenizer
    prompts = [
        ("plain_question", "What is the capital of France? Answer in one word."),
        ("short_code_task", "Write a Python function add(a, b) that returns a + b."),
    ]
    cached = json.loads(PROMPTS.read_text())
    refusal_prompt = cached[0]["text"]
    refusal_id = hashlib.sha256(refusal_prompt.encode()).hexdigest()[:12]
    prompts.append(("eval_refusal_prompt", refusal_prompt))

    def encode(text):
        msgs = [{"role": "user", "content": text}]
        try:
            enc = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                          enable_thinking=False, tokenize=True)
        except Exception:
            enc = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
        if hasattr(enc, "keys") or isinstance(enc, dict):
            enc = enc["input_ids"]
        if hasattr(enc, "tolist"):
            enc = enc.tolist()
        if enc and isinstance(enc[0], list):
            enc = enc[0]
        if enc and isinstance(enc[0], dict):
            enc = enc[0]["input_ids"]
        return [int(i) for i in enc]

    # cache construction (mirrors Qwen4 LanguageModel.make_cache)
    lang_mod = __import__("mlx_vlm.models.qwen4_exp.language", fromlist=["x"])
    ArraysCache = lang_mod.ArraysCache
    QSAKVCache = lang_mod.QSAKVCache

    def new_cache():
        cs = []
        for layer in model.language_model.model.layers:
            if layer.is_linear:
                cs.append(ArraysCache(size=4 if "ple" in layer else 2))
            else:
                cs.append(QSAKVCache())
        return cs

    results = []
    hidden_shapes = []
    g_t0 = time.time()
    total_new = 0
    for label, text in prompts:
        if label == "eval_refusal_prompt":
            log("prompt: eval_refusal_prompt | sha256:" + refusal_id + " | len_chars:", len(text))
        else:
            log("prompt:", label)
        ids = encode(text)
        log("  prompt tokens:", len(ids))
        cache = new_cache()
        inp = mx.array([ids])
        out = model.language_model(inp, cache=cache, capture_layer_ids=[], logits_to_keep=1)
        mx.eval(out.logits, out.hidden_states[0])
        h0 = out.hidden_states[0]
        hidden_shapes.append(tuple(h0.shape))
        log("  prefill hidden_states[0] (MTP hidden input) shape:", tuple(h0.shape),
            "dtype:", h0.dtype)
        tok_next = int(mx.argmax(out.logits[:, -1, :], axis=-1).item())
        new_tokens = [tok_next]
        t_gen = time.time()
        for _ in range(MAX_NEW - 1):
            out = model.language_model(mx.array([[new_tokens[-1]]]), cache=cache,
                                       capture_layer_ids=[], logits_to_keep=1)
            mx.eval(out.logits, out.hidden_states[0])
            if len(hidden_shapes) < 3:
                hidden_shapes.append(tuple(out.hidden_states[0].shape))
            new_tokens.append(int(mx.argmax(out.logits[:, -1, :], axis=-1).item()))
        dt = time.time() - t_gen
        total_new += len(new_tokens)
        log(f"  generated {len(new_tokens)} tokens in {dt:.2f}s ({len(new_tokens)/max(dt,1e-9):.2f} tok/s)")
        results.append({"label": label, "prompt_tokens": len(ids),
                        "gen_tokens": len(new_tokens), "gen_s": round(dt, 2)})
        del cache, out, h0
        mx.clear_cache()
    gen_wall = time.time() - g_t0

    # --- MTP input width check against captured hidden ---
    hc = getattr(mtp, "hc_count", None)
    hs = getattr(mtp, "hidden_size", None)
    if hc and hs:
        last_dim = hidden_shapes[0][-1]
        log("MTP hidden input width expected:", hc * hs, "| captured last dim:", last_dim,
            "| match:", last_dim == hc * hs)

    # --- size estimates ---
    per_tok_hidden_bytes = hc * hs * 2  # fp16
    per_tok_embed_bytes = hs * 2
    tokens_300 = 300 * 250
    log("per-token hidden fp16 bytes:", per_tok_hidden_bytes,
        f"({per_tok_hidden_bytes/1024:.0f} KiB)")
    log("per-token token_embedding fp16 bytes:", per_tok_embed_bytes,
        f"({per_tok_embed_bytes/1024:.0f} KiB)")
    log(f"estimate 300 prompts x 250 tokens ({tokens_300} tok): hidden only "
        f"{tokens_300*per_tok_hidden_bytes/1e9:.3f} GB; +token_embeddings "
        f"{tokens_300*(per_tok_hidden_bytes+per_tok_embed_bytes)/1e9:.3f} GB")

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    mlx_peak = None
    try:
        if hasattr(mx, "get_peak_memory"):
            mlx_peak = mx.get_peak_memory() / 1e9
        elif hasattr(mx.metal, "get_peak_memory"):
            mlx_peak = mx.metal.get_peak_memory() / 1e9
    except Exception as e:
        log("mlx peak query:", e)
    log(f"TOTAL total_new_tokens={total_new} gen_wall={gen_wall:.2f}s "
        f"offline_tok_s={total_new/max(gen_wall,1e-9):.2f}")
    log(f"PEAK RSS GB={peak:.2f} | MLX peak GB={mlx_peak} | total load+run s={time.time()-t0:.1f}")
    summary = {
        "prompts": results, "total_new_tokens": total_new,
        "offline_tok_s": round(total_new / max(gen_wall, 1e-9), 2),
        "peak_rss_gb": round(peak, 2), "mlx_peak_gb": mlx_peak,
        "hidden_shapes": [list(s) for s in hidden_shapes[:4]],
        "mtp_hidden_width": (hc * hs) if (hc and hs) else None,
        "mtp_embed_width": hs,
        "per_token_hidden_fp16_bytes": per_tok_hidden_bytes,
        "per_token_embed_fp16_bytes": per_tok_embed_bytes,
        "capture_300x250_hidden_only_gb": round(tokens_300 * per_tok_hidden_bytes / 1e9, 3),
        "capture_300x250_with_embeds_gb": round(tokens_300 * (per_tok_hidden_bytes + per_tok_embed_bytes) / 1e9, 3),
        "wrapped_modules": wrapped,
        "load_s": round(t1 - t0, 1),
    }
    Path("~/venus-heretic/mtp-repair/probe_capture_result.json").write_text(
        json.dumps(summary, indent=1))
    log("wrote probe_capture_result.json")


if __name__ == "__main__":
    main()
