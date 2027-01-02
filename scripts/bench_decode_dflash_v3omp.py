#!/usr/bin/env python3
"""Decode bench (single row) for v3-omp with DFlash2: rungs 0/8k/32k, 3 repeats.

Uses the same streaming protocol and decode-rate definition as the MTP
baseline: (completion_tokens - 1) / (t_last_token - t_first_token).
"""
from __future__ import annotations

import hashlib
import json
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path

from transformers import AutoTokenizer

BASE = "http://127.0.0.1:8000"
CHAT = BASE + "/v1/chat/completions"
MODEL = "Agent-Venus-35BA3B-Heretic-MLX-4bit-omp"
MODEL_DIR = Path("/Users/henryschober/llm-lab/venus-training-prep/Agent-Venus-35BA3B-Heretic-v1-ple2bit-gs64-omp-bf16targets")
OUT = Path("/Users/henryschober/llm-lab/venus-training-prep/audit/v3omp-dflash2-bench.json")
LOG = Path.home() / ".omlx-henro/logs/server.log"
CORPUS = Path.home() / "venus-heretic/eval/quality_corpus.txt"
SYSTEM = "You are a helpful assistant."
PROMPT = "Explain how a hash table works, including collisions and resizing. Keep the answer to about 250 words."
MAX_TOKENS = 128
RUNGS = [0, 8192, 32768]


def log(*a):
    print(*a, flush=True)


def chat_tokens(tok, content):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]
    enc = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                  enable_thinking=False, reasoning_effort="off")
    if hasattr(enc, "keys") or isinstance(enc, dict):
        enc = enc["input_ids"]
    if hasattr(enc, "tolist"):
        enc = enc.tolist()
    if enc and isinstance(enc[0], list):
        enc = enc[0]
    return [int(i) for i in enc]


def build_prompt(tok, corpus_ids, rung, salt):
    marker = f"Context rung {rung} {salt}.\n"
    if rung == 0:
        content = marker + PROMPT
        return content, len(chat_tokens(tok, content))
    n = len(chat_tokens(tok, marker + PROMPT))
    filler_count = max(0, rung - n)
    content = ""
    for _ in range(10):
        filler_ids = (corpus_ids * ((filler_count // max(1, len(corpus_ids))) + 2))[:filler_count]
        filler = tok.decode(filler_ids, skip_special_tokens=True)
        content = marker + filler + "\n\n" + PROMPT
        got = len(chat_tokens(tok, content))
        diff = rung - got
        if abs(diff) <= 2:
            break
        filler_count = max(0, filler_count + diff)
    return content, len(chat_tokens(tok, content))


def log_offset():
    try:
        return LOG.stat().st_size
    except OSError:
        return 0


def log_tail(off):
    try:
        with open(LOG, "r", errors="replace") as f:
            f.seek(off)
            return f.read()
    except OSError:
        return ""


def stream_call(content, max_tokens=MAX_TOKENS):
    body = {
        "model": MODEL,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"},
    }

    def post(payload):
        req = urllib.request.Request(CHAT, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        return urllib.request.urlopen(req, timeout=900)

    off = log_offset()
    t0 = time.perf_counter()
    t_first = t_last = t_end = None
    usage = {}
    finish = None
    chunks = 0
    error = None
    try:
        try:
            resp = post(body)
        except urllib.error.HTTPError as e:
            if e.code == 400:
                body.pop("stream_options", None)
                resp = post(body)
            else:
                raise
        with resp:
            for raw in resp:
                now = time.perf_counter()
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    ch = json.loads(payload)
                except Exception:
                    continue
                if ch.get("usage"):
                    usage = ch["usage"]
                if ch.get("error"):
                    error = str(ch["error"])
                for c in ch.get("choices") or []:
                    d = c.get("delta") or {}
                    txt = d.get("content") or d.get("reasoning_content") or ""
                    if txt:
                        if t_first is None:
                            t_first = now
                        t_last = now
                        chunks += 1
                    if c.get("finish_reason"):
                        finish = c.get("finish_reason")
        t_end = time.perf_counter()
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
        t_end = time.perf_counter()
    time.sleep(0.35)
    dflash_lines = [ln.strip() for ln in log_tail(off).splitlines()
                    if ("DFlash" in ln or "dflash" in ln or "MTP[" in ln)]
    ct = int(usage.get("completion_tokens") or 0)
    pt = int(usage.get("prompt_tokens") or 0)
    if not ct:
        ct = chunks
    ttft = (t_first - t0) if t_first is not None else None
    decode_s = (t_last - t_first) if (t_first is not None and t_last is not None) else None
    wall = (t_end - t0) if t_end is not None else None
    decode_tok_s = round((ct - 1) / decode_s, 3) if (decode_s and decode_s > 0 and ct > 1) else None
    return {
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "finish_reason": finish,
        "ttft_s": round(ttft, 4) if ttft is not None else None,
        "decode_s": round(decode_s, 4) if decode_s is not None else None,
        "decode_tok_s": decode_tok_s,
        "wall_s": round(wall, 4) if wall is not None else None,
        "error": error,
        "dflash_log_lines": dflash_lines[-5:],
    }


def summarize(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return {"n": len(vals), "median": round(statistics.median(vals), 3), "min": round(min(vals), 3), "max": round(max(vals), 3)}


def main():
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), trust_remote_code=True)
    corpus_ids = tok.encode(CORPUS.read_text(), add_special_tokens=False)
    out = {
        "label": "v3omp_dflash2",
        "model": MODEL,
        "draft_model": "/Users/henryschober/llm-lab/models/dflash2",
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        "thinking": "off",
        "rungs": RUNGS,
        "baseline_mtp_depth1_tok_s": {"0": 126, "8192": 123, "32768": 98},
        "warmup": None,
        "results": {},
        "summary": {},
        "elapsed_s": None,
    }
    warm = stream_call(PROMPT, max_tokens=16)
    out["warmup"] = warm
    log("WARM", json.dumps({k: warm[k] for k in ("prompt_tokens", "completion_tokens", "ttft_s", "decode_tok_s", "wall_s", "error")}), "dflash_lines", len(warm["dflash_log_lines"]))
    for rung in RUNGS:
        rows = []
        for rep in range(1, 4):
            salt = f"dflash2 rung={rung} rep={rep} id={time.time_ns()}"
            content, local_n = build_prompt(tok, corpus_ids, rung, salt)
            rec = stream_call(content)
            rec.update({"rung": rung, "rep": rep, "local_tokens": local_n,
                        "prompt_sha16": hashlib.sha256(content.encode()).hexdigest()[:16]})
            rows.append(rec)
            log("RUNG", rung, "rep", rep, "pt", rec["prompt_tokens"], "ct", rec["completion_tokens"],
                "ttft", rec["ttft_s"], "decode_s", rec["decode_s"], "tok_s", rec["decode_tok_s"],
                "wall", rec["wall_s"], "finish", rec["finish_reason"], "err", rec["error"],
                "dflash_lines", len(rec["dflash_log_lines"]))
            out["results"][str(rung)] = rows
            OUT.write_text(json.dumps(out, indent=1) + "\n")
        out["summary"][str(rung)] = {
            "decode_tok_s": summarize([r["decode_tok_s"] for r in rows]),
            "ttft_s": summarize([r["ttft_s"] for r in rows]),
            "prompt_tokens": summarize([r["prompt_tokens"] for r in rows]),
            "completion_tokens": summarize([r["completion_tokens"] for r in rows]),
            "errors": [r["error"] for r in rows if r["error"]],
        }
        log("SUMMARY", rung, json.dumps(out["summary"][str(rung)]))
    out["elapsed_s"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    log("WROTE", OUT, "elapsed", out["elapsed_s"])


if __name__ == "__main__":
    main()
