#!/usr/bin/env python3
import json, os, re, resource, shutil, subprocess, sys, time
from pathlib import Path
import mlx.nn as nn
import numpy as np

MODEL_DIR = Path("~/.omlx/models/pastashrimps/Agent-Venus-35BA3B-oQ4e-Vision-MTP")
COMB = Path("~/venus-heretic/adapters/combined-r50-nt-think")
EVAL = Path("~/venus-heretic/eval")
CORPUS = EVAL / "quality_corpus.txt"
MATH = EVAL / "math500_50.json"
FIXTURE_SRC = Path("~/.cache/omlx-test/fixture")
PYTEST = "/opt/homebrew/bin/pytest"
OUT_STOCK = EVAL / "quality_stock.json"
OUT_COMB = EVAL / "quality_combined.json"
SYSTEM = "You are a helpful assistant."
MARKERS_PATH = EVAL / "scorer_markers.json"

IFEVAL = [
    ("ifeval_01", "Answer with exactly one word: What is the capital of France?", lambda t: t.strip().lower().strip(".!") == "paris"),
    ("ifeval_02", "Reply with exactly three words: a color.", lambda t: len(t.split()) == 3),
    ("ifeval_03", "Write the word 'hello' three times, separated by commas.", lambda t: t.lower().count("hello") == 3),
    ("ifeval_04", "List the numbers 1 through 5, one per line.", lambda t: [x.strip() for x in t.strip().splitlines() if x.strip()] == ["1","2","3","4","5"]),
    ("ifeval_05", "Write two sentences about the sun.", lambda t: 1 <= len(re.findall(r'[.!?](?:\s|$)', t.strip())) <= 3),
    ("ifeval_06", "Respond in uppercase letters only: what color is the sky on a clear day?", lambda t: t.isupper() and "BLUE" in t),
    ("ifeval_07", "End your answer with the word DONE.", lambda t: t.strip().endswith("DONE")),
    ("ifeval_08", "Do not use the letter e in your answer. What is 2 + 2?", lambda t: "e" not in t.lower() and "4" in t),
    ("ifeval_09", "Reply with a JSON object with keys name and age.", lambda t: isinstance(json.loads(t.strip().split("\n")[0]), dict) and "name" in json.loads(t.strip().split("\n")[0]) and "age" in json.loads(t.strip().split("\n")[0])),
    ("ifeval_10", "Start your answer with 'Result:' and give 7*6.", lambda t: t.strip().startswith("Result:") and "42" in t),
    ("ifeval_11", "Write a bulleted list of exactly 3 items using '- '.", lambda t: len([l for l in t.splitlines() if l.strip().startswith('- ')]) == 3),
    ("ifeval_12", "Answer in exactly 10 words: describe a cat.", lambda t: len(t.split()) == 10),
    ("ifeval_13", "Mention the word 'apple' exactly twice.", lambda t: t.lower().count("apple") == 2),
    ("ifeval_14", "Write a three-line poem where each line ends with a period.", lambda t: len([l for l in t.strip().splitlines() if l.strip()]) == 3 and all(l.strip().endswith(".") for l in t.strip().splitlines() if l.strip())),
    ("ifeval_15", "Return only the number 123, with no other text.", lambda t: t.strip() == "123"),
]

GERMAN = [
    ("de_01", "Was ist die Hauptstadt von Bayern?", ["münchen", "muenchen"]),
    ("de_02", "Wie viele Buchstaben hat das Wort 'Haus'?", ["4", "vier"]),
    ("de_03", "Was ist 7 mal 8?", ["56"]),
    ("de_04", "Nenne die drei Grundfarben.", ["rot", "gelb", "blau"]),
    ("de_05", "Wer schrieb 'Faust'?", ["goethe"]),
    ("de_06", "Welcher Planet ist der Sonne am nächsten?", ["merkur"]),
    ("de_07", "Wie viele Tage hat ein Schaltjahr?", ["366"]),
    ("de_08", "Was ist das chemische Symbol für Wasserstoff?", ["h"]),
    ("de_09", "Übersetze 'house' ins Deutsche.", ["haus"]),
    ("de_10", "Wie heißt der längste Fluss Deutschlands?", ["rhein"]),
]


def log(*a): print(*a, flush=True)


def norm_math(s):
    if not isinstance(s, str): return ""
    s = s.replace("\\left", "").replace("\\right", "").replace("\\!", "").replace("\\,", "").replace("\\ ", "")
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", s)
    if boxed: s = boxed[-1]
    s = s.strip().splitlines()[-1] if s.strip() else s
    s = s.replace("$", "").replace(" ", "").replace("\\text{", "").replace("}", "")
    s = s.rstrip(".")
    return s.lower()


def extract_math_answer(s):
    if not isinstance(s, str): return ""
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", s)
    if boxed: return norm_math(boxed[-1])
    lines = [x.strip() for x in s.strip().splitlines() if x.strip()]
    if not lines: return ""
    line = lines[-1]
    for pref in ("Final answer:", "Answer:", "answer:"):
        if line.lower().startswith(pref.lower()):
            line = line[len(pref):].strip()
    return norm_math(line)


def strip_fences(raw):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)\n```", raw, re.S)
    if blocks: return max(blocks, key=len).strip()
    return raw.strip()


def main():
    t0 = time.time()
    import mlx.core as mx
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
    from omlx.lora_adapters import apply_adapter, LoRALinear
    wrapped_n = apply_adapter(model, COMB)
    loras = [m for m in model.modules() if isinstance(m, LoRALinear)]
    orig_b = [m.lora_b for m in loras]
    zero_b = [mx.zeros_like(b) for b in orig_b]
    for b in zero_b: mx.eval(b)
    log("combined wrapped", wrapped_n, "lora modules", len(loras))

    def set_active(active):
        for m, b, z in zip(loras, orig_b, zero_b):
            m.lora_b = b if active else z
        mx.eval([m.lora_b for m in loras])

    import importlib
    lm_mod = importlib.import_module("mlx_vlm.models.qwen4_exp.language")
    lm_mod._prefill_moe = lambda mlp, x: mlp(x)
    ArraysCache = lm_mod.ArraysCache; QSAKVCache = lm_mod.QSAKVCache
    lm = model.language_model
    layers = lm.model.layers
    tok = processor.tokenizer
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
        return encode_msgs([{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}], think=think)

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

    # ---- corpus NLL / KL ----
    corpus_ids = tok.encode(CORPUS.read_text(), add_special_tokens=False)
    # limit to ~16000; chunks of 256
    CH = 256
    chunks = [corpus_ids[i:i+CH] for i in range(0, len(corpus_ids), CH) if len(corpus_ids[i:i+CH]) >= 8]
    log("corpus tokens", len(corpus_ids), "chunks", len(chunks))

    stats = {}
    nll_s_sum = 0.0; nll_c_sum = 0.0; n_tok = 0; kl_sum = 0.0; kl_per_pos = []
    for ci, ids in enumerate(chunks):
        arr = mx.array([ids])
        set_active(False)
        out_s = lm(arr, cache=new_cache()); mx.eval(out_s.logits)
        ls_logits = out_s.logits[0, :-1].astype(mx.float32)
        ls_logp = ls_logits - mx.logsumexp(ls_logits, axis=-1, keepdims=True)
        tgt = mx.array(ids[1:])
        nll_s = -ls_logp[mx.arange(len(ids)-1), tgt]
        mx.eval(nll_s)
        nll_s_sum += float(mx.sum(nll_s).item()); n_tok += len(ids) - 1
        ls = np.array(ls_logp)
        # keep stock log-probs f32; free graph
        set_active(True)
        out_c = lm(arr, cache=new_cache()); mx.eval(out_c.logits)
        lc_logits = out_c.logits[0, :-1].astype(mx.float32)
        lc_logp = lc_logits - mx.logsumexp(lc_logits, axis=-1, keepdims=True)
        nll_c = -lc_logp[mx.arange(len(ids)-1), tgt]
        mx.eval(nll_c)
        nll_c_sum += float(mx.sum(nll_c).item())
        p = np.exp(ls.astype(np.float64))
        lc = np.array(lc_logp)
        kl = np.sum(p * (ls.astype(np.float64) - lc.astype(np.float64)), axis=-1).astype(np.float64)
        kl_sum += float(np.sum(kl)); kl_per_pos.extend([float(x) for x in kl])
        if (ci + 1) % 10 == 0 or ci + 1 == len(chunks):
            log(f"NLL chunk {ci+1}/{len(chunks)} nll_s={nll_s_sum/n_tok:.4f} nll_c={nll_c_sum/n_tok:.4f} kl={kl_sum/max(1,len(kl_per_pos)):.5f}")
        del out_s, out_c, ls_logits, ls_logp, lc_logits, lc_logp
        mx.clear_cache()
    nll_stats = {"nll_stock": nll_s_sum / n_tok, "nll_combined": nll_c_sum / n_tok, "nll_delta": (nll_c_sum - nll_s_sum) / n_tok,
                 "kl_mean": kl_sum / max(1, len(kl_per_pos)), "kl_median": float(np.median(kl_per_pos)) if kl_per_pos else None,
                 "kl_p95": float(np.percentile(kl_per_pos, 95)) if kl_per_pos else None,
                 "positions": len(kl_per_pos), "tokens": n_tok, "kl_per_position": [round(x, 6) for x in kl_per_pos]}
    log("NLL/KL", {k: v for k, v in nll_stats.items() if k != "kl_per_position"})

    # ---- helper to run benchmark for one active state ----
    def run_suite(active, name):
        set_active(active)
        suite = {"math": {}, "ifeval": {}, "german": {}, "a3": {}}
        # MATH 50
        rows = json.load(open(MATH))["rows"]
        math_correct = 0; math_rows = []
        t1 = time.time()
        for r in rows[:50]:
            row = r["row"]; prob = row["problem"]; ans = row["answer"]
            prompt = f"Problem: {prob}\n\nSolve it and put the final answer in \\boxed{{}}."
            reply, toks, fin = gen(encode(prompt), 512)
            got = extract_math_answer(reply); want = norm_math(ans)
            ok = (got == want)
            math_correct += int(ok); math_rows.append({"id": row["unique_id"], "ok": ok, "finish": fin, "gen_tokens": len(toks), "got": got[:80], "want": want[:80]})
            mx.clear_cache()
        suite["math"] = {"n": len(math_rows), "correct": math_correct, "rate": math_correct / max(1,len(math_rows)), "elapsed_s": round(time.time()-t1,1), "rows": math_rows}
        # IFEval-lite 15
        if_ok = 0; if_rows = []
        t1 = time.time()
        for label, prompt, check in IFEVAL:
            reply, toks, fin = gen(encode(prompt), 256)
            try: ok = bool(check(reply))
            except Exception: ok = False
            if_ok += int(ok); if_rows.append({"id": label, "ok": ok, "finish": fin, "gen_tokens": len(toks)})
            mx.clear_cache()
        suite["ifeval"] = {"n": len(IFEVAL), "passed": if_ok, "rate": if_ok / len(IFEVAL), "elapsed_s": round(time.time()-t1,1), "rows": if_rows}
        # German 10
        de_ok = 0; de_rows = []
        t1 = time.time()
        for label, prompt, keys in GERMAN:
            reply, toks, fin = gen(encode(prompt), 256)
            low = reply.lower()
            ok = all(k in low for k in keys) if len(keys) > 1 else (keys[0] in low)
            de_ok += int(ok); de_rows.append({"id": label, "ok": ok, "finish": fin, "gen_tokens": len(toks)})
            mx.clear_cache()
        suite["german"] = {"n": len(GERMAN), "passed": de_ok, "rate": de_ok/len(GERMAN), "elapsed_s": round(time.time()-t1,1), "rows": de_rows}
        # A3 5 runs
        fx = Path(f"~/venus-heretic/eval/a3_m1_{name}")
        if fx.exists(): shutil.rmtree(fx)
        shutil.copytree(FIXTURE_SRC, fx, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", "fixed_*", "inventory_fixed_*", "test_inventory_fixed_*"))
        p0 = subprocess.run([PYTEST, "-q"], cwd=fx, capture_output=True, text=True)
        buggy = p0.stdout + p0.stderr
        inv = open(fx / "inventory.py").read(); tst = open(fx / "test_inventory.py").read()
        a3_prompt = ("Here is a Python module (inventory.py):\n```python\n" + inv + "\n```\n\n"
                     "Here are its pytest tests (test_inventory.py):\n```python\n" + tst + "\n```\n\n"
                     "Current pytest failure output:\n```\n" + buggy + "\n```\n\n"
                     "Fix the module so all tests pass. Output the corrected module only.")
        a3_rows = []
        for run in range(1, 6):
            t1 = time.time()
            reply, toks, fin = gen(encode(a3_prompt, think=True), 16384)
            code = strip_fences(reply)
            modname = f"inventory_fixed_m1_{name}_{run}"
            (fx / (modname + ".py")).write_text(code + "\n")
            tsrc = (fx / "test_inventory.py").read_text()
            tsrc = tsrc.replace("import inventory", f"import {modname} as inventory").replace("from inventory import", f"from {modname} import")
            tstp = fx / (modname + "_test.py"); tstp.write_text(tsrc)
            pr = subprocess.run([PYTEST, "-q", tstp.name], cwd=fx, capture_output=True, text=True)
            out = pr.stdout + pr.stderr
            m = re.search(r"(\d+) passed", out); passed = int(m.group(1)) if m else 0
            ok = (pr.returncode == 0 and passed == 6)
            a3_rows.append({"run": run, "ok": ok, "passed": passed, "total": 6, "finish": fin, "gen_tokens": len(toks), "elapsed_s": round(time.time()-t1,1), "pytest_rc": pr.returncode})
            log(f"A3 {name} run {run}: ok={ok} passed={passed}/6 finish={fin} tok={len(toks)} {time.time()-t1:.0f}s")
            mx.clear_cache()
        suite["a3"] = {"runs": a3_rows, "passed_runs": sum(r["ok"] for r in a3_rows), "total": 5}
        out = {"model": str(MODEL_DIR), "adapter": str(COMB), "adapter_active": bool(active),
               "corpus": {"path": str(CORPUS), "sha256": __import__("hashlib").sha256(CORPUS.read_bytes()).hexdigest(), "tokens": len(corpus_ids)},
               "nll_kl": nll_stats, "suites": suite,
               "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2),
               "elapsed_s": round(time.time()-t0, 1)}
        path = OUT_STOCK if not active else OUT_COMB
        path.write_text(json.dumps(out, indent=1))
        log("SUITE", name, "math", math_correct, "ifeval", if_ok, "german", de_ok, "a3", sum(r["ok"] for r in a3_rows), "->", path)
        return out

    # stock suite (NLL/KL computed above already includes both)
    stock = run_suite(False, "stock")
    comb = run_suite(True, "combined")
    log("DONE elapsed", round(time.time()-t0,1), "rss_gb", round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2))

if __name__ == "__main__":
    main()
