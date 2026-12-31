#!/usr/bin/env python3
import sys, time
from pathlib import Path
import numpy as np
import mlx.core as mx

MODEL_DIR = Path("~/.omlx/models/pastashrimps/Agent-Venus-35BA3B-oQ4e-Vision-MTP")
EVAL = Path("~/venus-heretic/eval")
CORPUS = EVAL / "quality_corpus.txt"
OUT = EVAL / "stock_corpus_logp.npy"

def log(*a): print(*a, flush=True)

def load():
    from omlx.patches.mlx_vlm_qwen4_exp_compat import apply_mlx_vlm_qwen4_exp_compat_patch, configure_qwen4_exp_runtime
    apply_mlx_vlm_qwen4_exp_compat_patch()
    try:
        from omlx.patches.qwen35_ssm_mask import apply_qwen35_ssm_mask_patch; apply_qwen35_ssm_mask_patch()
    except Exception: pass
    from omlx.patches.mlx_lm_mtp import apply_mlx_lm_mtp_patch, set_mtp_active, set_mtp_depth
    set_mtp_active(True); set_mtp_depth(3); apply_mlx_lm_mtp_patch()
    try:
        from omlx.patches.mlx_vlm_mtp import apply_mlx_vlm_mtp_patch, apply_mlx_vlm_mtp_runtime_patch, set_mtp_attach_enabled
        set_mtp_attach_enabled(True); apply_mlx_vlm_mtp_patch(); apply_mlx_vlm_mtp_runtime_patch("qwen4_moe")
    except Exception: pass
    configure_qwen4_exp_runtime(MODEL_DIR, mode="resident", mtp_enabled=True)
    import mlx_vlm.utils as vu
    from omlx.engine.vlm import _force_qwen4_exp_sanitize_on_load, _strip_audio_config_if_orphaned, _strip_vision_config_if_orphaned
    with (_strip_audio_config_if_orphaned(MODEL_DIR), _strip_vision_config_if_orphaned(MODEL_DIR), _force_qwen4_exp_sanitize_on_load(MODEL_DIR)):
        model, processor = vu.load(str(MODEL_DIR), lazy=True, trust_remote_code=True)
    import importlib
    lm_mod = importlib.import_module("mlx_vlm.models.qwen4_exp.language")
    lm_mod._prefill_moe = lambda mlp, x: mlp(x)
    return model, processor.tokenizer, lm_mod

def main():
    t0 = time.time()
    model, tok, lm_mod = load()
    ArraysCache = lm_mod.ArraysCache; QSAKVCache = lm_mod.QSAKVCache
    lm = model.language_model; layers = lm.model.layers
    def new_cache():
        return [ArraysCache(size=4 if "ple" in l else 2) if l.is_linear else QSAKVCache() for l in layers]
    ids = tok.encode(CORPUS.read_text(), add_special_tokens=False)
    CH = 256
    chunks = [ids[i:i+CH] for i in range(0, len(ids), CH) if len(ids[i:i+CH]) >= 8]
    total = sum(len(c)-1 for c in chunks)
    arr=[]; vocab=None
    # first pass first chunk to get vocab
    out0 = lm(mx.array([chunks[0]]), cache=new_cache()); mx.eval(out0.logits)
    vocab = int(out0.logits.shape[-1])
    del out0; mx.clear_cache()
    mm = np.lib.format.open_memmap(OUT, mode="w+", dtype=np.float16, shape=(total, vocab))
    off = 0
    for ci, c in enumerate(chunks):
        out = lm(mx.array([c]), cache=new_cache()); mx.eval(out.logits)
        logits = out.logits[0, :-1].astype(mx.float32)
        logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        n = len(c)-1
        a = np.array(logp).astype(np.float16)
        mm[off:off+n] = a
        off += n
        if (ci+1)%10==0 or ci+1==len(chunks):
            log(f"stock logp {ci+1}/{len(chunks)}")
        del out, logits, logp, a
        mx.clear_cache()
    mm.flush()
    log(f"DONE {OUT} shape={mm.shape} {OUT.stat().st_size/1e9:.2f}GB elapsed={time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
