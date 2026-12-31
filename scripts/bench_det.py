#!/usr/bin/env python3
"""F1 deterministic decode bench: fixed prompt, thinking closed, temp 0, max_tokens 384."""
import json
import statistics
import time
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8000"
CHAT = BASE + "/v1/chat/completions"
MODEL = "Agent-Venus-35BA3B-oQ4e-Vision-MTP"
SETTINGS = Path("~/.omlx/model_settings.json")
R50 = "~/venus-heretic/adapters/rockerboo-r50-ara-t38"
SYSTEM = "You are a helpful assistant."
PROMPT = "Explain what a Python dictionary is and give one short example."
MAX_TOKENS = 384


def api(method, path, data=None, timeout=180):
    req = urllib.request.Request(BASE + path, data=None if data is None else json.dumps(data).encode(),
                                 headers={"Content-Type": "application/json"}, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def ent():
    for m in api("GET", "/admin/api/models").get("models", []):
        if m.get("id") == MODEL:
            return m
    return None


def switch(lora):
    st = json.loads(SETTINGS.read_text())
    p = json.loads(json.dumps(st["models"][MODEL]))
    p["lora_adapter"] = lora
    p["mtp_enabled"] = True
    p["vlm_mtp_enabled"] = False
    p["mtp_fixed_depth"] = None
    r = api("PUT", f"/admin/api/models/{MODEL}/settings", p)
    assert r.get("settings", {}).get("lora_adapter") == lora, r
    e = ent()
    if e and e.get("loaded"):
        try:
            api("POST", f"/admin/api/models/{MODEL}/unload", {}, timeout=60)
        except Exception as ex:
            print("unload note:", ex, flush=True)
    for _ in range(120):
        e = ent()
        if e and not e.get("loaded") and not e.get("is_loading"):
            break
        time.sleep(1)
    for a in range(8):
        try:
            api("POST", f"/admin/api/models/{MODEL}/load", {}, timeout=300)
            break
        except Exception as ex:
            print("load retry:", ex, flush=True)
            time.sleep(3)
    for _ in range(180):
        e = ent()
        if e and e.get("loaded") and not e.get("is_loading"):
            return e
        time.sleep(1)
    raise RuntimeError("not ready")


def call(tag, idx, warm=False):
    body = {
        "model": MODEL,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": PROMPT}],
        "temperature": 0,
        "max_tokens": MAX_TOKENS,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"},
    }
    t0 = time.time()
    try:
        resp = api("POST", "/v1/chat/completions", body, timeout=600)
        wall = time.time() - t0
        ch = resp["choices"][0]
        usage = resp.get("usage") or {}
        ct = int(usage.get("completion_tokens") or 0)
        rec = {"tag": tag, "idx": idx, "wall_s": round(wall, 3), "completion_tokens": ct,
               "tok_s": round(ct / wall, 2) if wall else None,
               "finish_reason": ch.get("finish_reason"), "error": None}
    except Exception as e:
        rec = {"tag": tag, "idx": idx, "error": f"{type(e).__name__}: {e}"}
    rec["warmup"] = warm
    return rec


def stats(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    if not vals:
        return None
    return {"median": statistics.median(vals), "min": min(vals), "max": max(vals), "values": vals}


def main():
    out = {"prompt": PROMPT, "max_tokens": MAX_TOKENS, "system": SYSTEM,
           "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"},
           "stock": [], "r50": [], "stock_drift": []}
    switch(None)
    out["stock"].append(call("stock", 0, warm=True)); print("WARM stock", out["stock"][-1], flush=True)
    for i in range(1, 6):
        out["stock"].append(call("stock", i)); print("CALL stock", out["stock"][-1], flush=True)
    switch(R50)
    out["r50"].append(call("r50", 0, warm=True)); print("WARM r50", out["r50"][-1], flush=True)
    for i in range(1, 6):
        out["r50"].append(call("r50", i)); print("CALL r50", out["r50"][-1], flush=True)
    switch(None)
    for i in range(1, 4):
        out["stock_drift"].append(call("stock_drift", i)); print("CALL stock_drift", out["stock_drift"][-1], flush=True)

    for cfg in ("stock", "r50", "stock_drift"):
        rows = [r for r in out[cfg] if not r.get("warmup") and r.get("error") is None]
        toks = [r["completion_tokens"] for r in rows]
        out[cfg + "_stats"] = {
            "n": len(rows),
            "wall_s": stats(rows, "wall_s"), "tok_s": stats(rows, "tok_s"),
            "completion_tokens": stats(rows, "completion_tokens"),
            "finish_reasons": [r["finish_reason"] for r in rows],
            "identical_token_counts": len(set(toks)) == 1,
        }
    Path("~/venus-heretic/eval/bench_det.json").write_text(json.dumps(out, indent=1))
    print("SUMMARY:", json.dumps({k: out[k + "_stats"] for k in ("stock", "r50", "stock_drift")}), flush=True)


if __name__ == "__main__":
    main()
