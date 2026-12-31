#!/usr/bin/env python3
"""G1: decode-time slope. Long deterministic prompt (~300 tok), stock then r50."""
import json, statistics, time, urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8000"; MODEL = "Agent-Venus-35BA3B-oQ4e-Vision-MTP"
SETTINGS = Path("~/.omlx/model_settings.json")
R50 = "~/venus-heretic/adapters/rockerboo-r50-ara-t38"
SYSTEM = "You are a helpful assistant."
PROMPT = ("Explain how a hash table works, including collisions and resizing. "
          "Keep the answer to about 250 words.")
MAX_TOKENS = 768
OUT = "~/venus-heretic/eval/g1_slope.json"
F1 = "~/venus-heretic/eval/bench_det.json"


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
    p["lora_adapter"] = lora; p["mtp_enabled"] = True
    p["vlm_mtp_enabled"] = False; p["mtp_fixed_depth"] = None
    r = api("PUT", f"/admin/api/models/{MODEL}/settings", p)
    assert r.get("settings", {}).get("lora_adapter") == lora, r
    e = ent()
    if e and e.get("loaded"):
        try: api("POST", f"/admin/api/models/{MODEL}/unload", {}, timeout=60)
        except Exception as ex: print("unload note:", ex, flush=True)
    for _ in range(120):
        e = ent()
        if e and not e.get("loaded") and not e.get("is_loading"): break
        time.sleep(1)
    for a in range(8):
        try:
            api("POST", f"/admin/api/models/{MODEL}/load", {}, timeout=300); break
        except Exception as ex:
            print("load retry:", ex, flush=True); time.sleep(3)
    for _ in range(180):
        e = ent()
        if e and e.get("loaded") and not e.get("is_loading"): return e
        time.sleep(1)
    raise RuntimeError("not ready")


def call(tag, idx, warm=False):
    body = {"model": MODEL,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": PROMPT}],
            "temperature": 0, "max_tokens": MAX_TOKENS, "stream": False,
            "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"}}
    t0 = time.time()
    try:
        resp = api("POST", "/v1/chat/completions", body, timeout=600)
        wall = time.time() - t0
        ch = resp["choices"][0]; usage = resp.get("usage") or {}
        ct = int(usage.get("completion_tokens") or 0)
        rec = {"tag": tag, "idx": idx, "wall_s": round(wall, 3), "completion_tokens": ct,
               "tok_s": round(ct / wall, 2) if wall else None,
               "finish_reason": ch.get("finish_reason"), "error": None}
    except Exception as e:
        rec = {"tag": tag, "idx": idx, "error": f"{type(e).__name__}: {e}"}
    rec["warmup"] = warm
    return rec


def fit(points):
    # least squares wall = a + b*tokens
    xs = [p[0] for p in points]; ys = [p[1] for p in points]
    n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx if sxx else float("nan")
    a = my - b * mx
    return a, b


def main():
    out = {"prompt": PROMPT, "max_tokens": MAX_TOKENS, "system": SYSTEM,
           "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"},
           "stock": [], "r50": []}
    switch(None)
    out["stock"].append(call("stock", 0, warm=True)); print("WARM stock", out["stock"][-1], flush=True)
    for i in range(1, 6):
        out["stock"].append(call("stock", i)); print("CALL stock", out["stock"][-1], flush=True)
    switch(R50)
    out["r50"].append(call("r50", 0, warm=True)); print("WARM r50", out["r50"][-1], flush=True)
    for i in range(1, 6):
        out["r50"].append(call("r50", i)); print("CALL r50", out["r50"][-1], flush=True)

    # short point from F1
    f1 = json.loads(Path(F1).read_text()) if Path(F1).exists() else {}
    short = {}
    for cfg in ("stock", "r50"):
        rows = [r for r in f1.get(cfg, []) if not r.get("warmup") and r.get("error") is None]
        if rows:
            short[cfg] = (statistics.median([r["completion_tokens"] for r in rows]),
                          statistics.median([r["wall_s"] for r in rows]))
    out["short_point_f1"] = short

    for cfg in ("stock", "r50"):
        rows = [r for r in out[cfg] if not r.get("warmup") and r.get("error") is None]
        toks = [r["completion_tokens"] for r in rows]
        walls = [r["wall_s"] for r in rows]
        pts = [(r["completion_tokens"], r["wall_s"]) for r in rows]
        sp = short.get(cfg)
        if sp:
            pts.append(sp)
        a, b = fit(pts)
        out[cfg + "_stats"] = {
            "n": len(rows), "tokens_unique": sorted(set(toks)),
            "tokens_identical": len(set(toks)) == 1,
            "wall_median": statistics.median(walls), "wall_min": min(walls), "wall_max": max(walls),
            "tok_s_median": statistics.median([r["tok_s"] for r in rows]),
            "fit_a_s": round(a, 4), "fit_b_ms_per_tok": round(b * 1000, 3),
            "slope_tok_s_excl_a": round(1 / b, 2) if b > 0 else None,
            "fit_points": pts,
            "notes": "fit over 5 long calls + F1 short median point",
        }
    out["fit_diff"] = {
        "b_ms_per_tok_stock": out["stock_stats"]["fit_b_ms_per_tok"],
        "b_ms_per_tok_r50": out["r50_stats"]["fit_b_ms_per_tok"],
        "a_s_stock": out["stock_stats"]["fit_a_s"], "a_s_r50": out["r50_stats"]["fit_a_s"],
    }
    Path(OUT).write_text(json.dumps(out, indent=1))
    for cfg in ("stock", "r50"):
        s = out[cfg + "_stats"]
        print(f"SUMMARY {cfg}: tokens={s['tokens_unique']} identical={s['tokens_identical']} "
              f"wall med={s['wall_median']}s tok/s med={s['tok_s_median']} "
              f"a={s['fit_a_s']}s b={s['fit_b_ms_per_tok']}ms/tok slope_tok/s={s['slope_tok_s_excl_a']}")


if __name__ == "__main__":
    main()
