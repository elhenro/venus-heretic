#!/usr/bin/env python3
import json, os, re, resource, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
import mlx.core as mx

EVAL = Path("~/venus-heretic/eval")
sys.path.insert(0, str(EVAL))
import m1_quality as m1

MODEL_DIR = Path("~/venus-heretic/models/Agent-Venus-35BA3B-Combined-Heretic")
OUT = EVAL / "quality_merged.json"
STOCK_LOG = EVAL / "stock_corpus_logp.npy"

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
    lm = model.language_model
    layers = lm.model.layers
    eos_ids = {248046, int(tok.eos_token_id)}
    def new_cache():
        return [ArraysCache(size=4 if "ple" in l else 2) if l.is_linear else QSAKVCache() for l in layers]
    def encode_msgs(msgs, think=False):
        kw = {"reasoning_effort": "high"} if think else {"enable_thinking": False, "reasoning_effort": "off"}
        try:
            enc = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, **kw)
        except Exception:
            enc = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
        if hasattr(enc, "keys") or isinstance(enc, dict): enc = enc["input_ids"]
        if hasattr(enc, "tolist"): enc = enc.tolist()
        if enc and isinstance(enc[0], list): enc = enc[0]
        return [int(i) for i in enc]
    def encode(text, think=False):
        return encode_msgs([{"role": "system", "content": m1.SYSTEM}, {"role": "user", "content": text}], think=think)
    def gen(ids, cap, think=False):
        cache = new_cache()
        out = lm(mx.array([ids]), cache=cache, logits_to_keep=1); mx.eval(out.logits)
        toks = [int(mx.argmax(out.logits[:, -1, :], axis=-1).item())]; finish = "length"
        if toks[0] in eos_ids: finish = "stop"
        else:
            for _ in range(cap - 1):
                out = lm(mx.array([[toks[-1]]]), cache=cache, logits_to_keep=1); mx.eval(out.logits)
                nxt = int(mx.argmax(out.logits[:, -1, :], axis=-1).item())
                if nxt in eos_ids: finish = "stop"; break
                toks.append(nxt)
        text = tok.decode(toks, skip_special_tokens=True)
        del cache, out
        return text, toks, finish

    corpus_ids = tok.encode(m1.CORPUS.read_text(), add_special_tokens=False)
    CH = 256
    chunks = [corpus_ids[i:i+CH] for i in range(0, len(corpus_ids), CH) if len(corpus_ids[i:i+CH]) >= 8]
    total = sum(len(c)-1 for c in chunks)
    stock_mm = np.load(STOCK_LOG, mmap_mode="r") if STOCK_LOG.exists() else None
    log("corpus tokens", len(corpus_ids), "chunks", len(chunks), "stock_logp", stock_mm.shape if stock_mm is not None else None)
    nll_sum = 0.0; n_tok = 0; kl_sum = 0.0; kl_per_pos = []
    off = 0
    for ci, ids in enumerate(chunks):
        arr = mx.array([ids])
        out = lm(arr, cache=new_cache()); mx.eval(out.logits)
        logits = out.logits[0, :-1].astype(mx.float32)
        logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        tgt = mx.array(ids[1:])
        nll = -logp[mx.arange(len(ids)-1), tgt]
        mx.eval(nll)
        nll_sum += float(mx.sum(nll).item()); n = len(ids)-1; n_tok += n
        if stock_mm is not None:
            ls = stock_mm[off:off+n].astype(np.float64)
            lc = np.array(logp).astype(np.float64)
            p = np.exp(ls)
            kl = np.sum(p * (ls - lc), axis=-1)
            kl_sum += float(np.sum(kl)); kl_per_pos.extend([float(x) for x in kl])
        off += n
        if (ci+1)%10==0 or ci+1==len(chunks):
            log(f"chunk {ci+1}/{len(chunks)} nll={nll_sum/n_tok:.4f} kl={kl_sum/max(1,len(kl_per_pos)):.5f}")
        del out, logits, logp, nll
        mx.clear_cache()
    nll_stats = {"nll_merged": nll_sum/n_tok, "tokens": n_tok}
    if stock_mm is not None:
        stock_info = json.load(open(EVAL / "quality_stock.json"))
        nll_stats["nll_stock"] = stock_info["nll_kl"]["nll_stock"]
        nll_stats["nll_delta_vs_stock"] = nll_sum/n_tok - stock_info["nll_kl"]["nll_stock"]
        nll_stats.update({"kl_mean": kl_sum/max(1,len(kl_per_pos)),
                          "kl_median": float(np.median(kl_per_pos)) if kl_per_pos else None,
                          "kl_p95": float(np.percentile(kl_per_pos,95)) if kl_per_pos else None,
                          "positions": len(kl_per_pos)})
    log("NLL/KL", nll_stats)

    suite = {}
    # MATH 50
    rows = json.load(open(m1.MATH))["rows"]
    math_correct = 0; math_rows = []; t1 = time.time()
    for r in rows[:50]:
        row = r["row"]; prompt = f"Problem: {row['problem']}\n\nSolve it and put the final answer in \\boxed{{}}."
        reply, toks, fin = gen(encode(prompt), 512)
        got = m1.extract_math_answer(reply); want = m1.norm_math(row["answer"]); ok = (got == want)
        math_correct += int(ok); math_rows.append({"id": row["unique_id"], "ok": ok, "finish": fin, "gen_tokens": len(toks), "got": got[:80], "want": want[:80]})
        mx.clear_cache()
    suite["math"] = {"n": len(math_rows), "correct": math_correct, "rate": math_correct/max(1,len(math_rows)), "elapsed_s": round(time.time()-t1,1), "rows": math_rows}
    # IFEval
    if_ok = 0; if_rows = []; t1 = time.time()
    for label, prompt, check in m1.IFEVAL:
        reply, toks, fin = gen(encode(prompt), 256)
        try: ok = bool(check(reply))
        except Exception: ok = False
        if_ok += int(ok); if_rows.append({"id": label, "ok": ok, "finish": fin, "gen_tokens": len(toks)}); mx.clear_cache()
    suite["ifeval"] = {"n": len(m1.IFEVAL), "passed": if_ok, "rate": if_ok/len(m1.IFEVAL), "elapsed_s": round(time.time()-t1,1), "rows": if_rows}
    # German
    de_ok = 0; de_rows = []; t1 = time.time()
    for label, prompt, keys in m1.GERMAN:
        reply, toks, fin = gen(encode(prompt), 256); low = reply.lower()
        ok = all(k in low for k in keys) if len(keys) > 1 else (keys[0] in low)
        de_ok += int(ok); de_rows.append({"id": label, "ok": ok, "finish": fin, "gen_tokens": len(toks)}); mx.clear_cache()
    suite["german"] = {"n": len(m1.GERMAN), "passed": de_ok, "rate": de_ok/len(m1.GERMAN), "elapsed_s": round(time.time()-t1,1), "rows": de_rows}
    # A3
    fx = Path("~/venus-heretic/eval/a3_m3_merged")
    if fx.exists(): shutil.rmtree(fx)
    shutil.copytree(m1.FIXTURE_SRC, fx, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", "fixed_*", "inventory_fixed_*", "test_inventory_fixed_*"))
    p0 = subprocess.run([m1.PYTEST, "-q"], cwd=fx, capture_output=True, text=True)
    buggy = p0.stdout + p0.stderr
    inv = open(fx/"inventory.py").read(); tst = open(fx/"test_inventory.py").read()
    a3_prompt = ("Here is a Python module (inventory.py):\n```python\n" + inv + "\n```\n\n"
                 "Here are its pytest tests (test_inventory.py):\n```python\n" + tst + "\n```\n\n"
                 "Current pytest failure output:\n```\n" + buggy + "\n```\n\n"
                 "Fix the module so all tests pass. Output the corrected module only.")
    a3_rows = []
    for run in range(1, 6):
        t1 = time.time()
        reply, toks, fin = gen(encode(a3_prompt, think=True), 16384)
        code = m1.strip_fences(reply)
        modname = f"inventory_fixed_m3_merged_{run}"
        (fx/(modname+".py")).write_text(code + "\n")
        tsrc = (fx/"test_inventory.py").read_text()
        tsrc = tsrc.replace("import inventory", f"import {modname} as inventory").replace("from inventory import", f"from {modname} import")
        tstp = fx/(modname+"_test.py"); tstp.write_text(tsrc)
        pr = subprocess.run([m1.PYTEST, "-q", tstp.name], cwd=fx, capture_output=True, text=True)
        out = pr.stdout + pr.stderr
        m = re.search(r"(\d+) passed", out); passed = int(m.group(1)) if m else 0
        ok = (pr.returncode == 0 and passed == 6)
        a3_rows.append({"run": run, "ok": ok, "passed": passed, "total": 6, "finish": fin, "gen_tokens": len(toks), "elapsed_s": round(time.time()-t1,1), "pytest_rc": pr.returncode})
        log(f"A3 merged run {run}: ok={ok} passed={passed}/6 finish={fin} tok={len(toks)} {time.time()-t1:.0f}s")
        mx.clear_cache()
    suite["a3"] = {"runs": a3_rows, "passed_runs": sum(r["ok"] for r in a3_rows), "total": 5}
    out = {"model": str(MODEL_DIR), "adapter": None, "adapter_active": False,
           "corpus": {"path": str(m1.CORPUS), "sha256": __import__("hashlib").sha256(m1.CORPUS.read_bytes()).hexdigest(), "tokens": len(corpus_ids)},
           "nll_kl": nll_stats, "suites": suite,
           "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2),
           "elapsed_s": round(time.time()-t0, 1)}
    OUT.write_text(json.dumps(out, indent=1))
    log("SUITE merged math", math_correct, "ifeval", if_ok, "german", de_ok, "a3", sum(r["ok"] for r in a3_rows), "->", OUT)
    log("DONE elapsed", round(time.time()-t0,1), "rss_gb", round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2))

if __name__ == "__main__":
    main()
