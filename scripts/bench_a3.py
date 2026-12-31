#!/usr/bin/env python3
"""Run A3 from omlx_compare.py: 1 warmup + N measured, same caps/effort."""
import argparse, importlib.util, json, os, statistics, time

spec = importlib.util.spec_from_file_location("oc", "~/omlx-bench/omlx_compare.py")
oc = importlib.util.module_from_spec(spec); spec.loader.exec_module(oc)


def one(model, tag, idx):
    payload = oc.build_payload("A3", model)
    payload["reasoning_effort"] = "high"
    resp = oc.stream_request(model, payload)
    m = oc.metrics(resp)
    rec = {"run": idx, "wall_s": m["wall_s"], "finish_reason": m["finish_reason"],
           "content_tokens": m["content_tokens"], "reasoning_tokens": m["reasoning_tokens"],
           "total_tokens_output": m["total_tokens_output"],
           "content_tok_s": m["content_tok_s"], "total_tok_s": m["total_tok_s"], "error": m["error"]}
    if m["finish_reason"] == "length":
        rec["status"] = "VOID_LENGTH"; rec["passed"] = 0; rec["total"] = 6
        return rec
    path = os.path.join(oc.RUN_DIR, "A", f"inv_fixed_{tag}_{idx}.py")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ok, why = oc.write_code("A3", resp["content"], path)
    if not ok:
        rec["status"] = "NO_OUTPUT"; rec["passed"] = 0; rec["total"] = 6; rec["gate"] = why
        return rec
    tr = oc.test_a3(path, f"{tag}_{idx}_{int(time.time())}")
    rec["pytest"] = f"{tr['passed']}/{tr['total']}"
    rec["passed"] = tr["passed"]; rec["total"] = tr["total"]
    rec["status"] = "PASS" if (tr["rc"] == 0 and tr["passed"] == tr["total"]) else "FAIL"
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-warmup", action="store_true", help="skip the warm-up run")
    args = ap.parse_args()
    oc.RUN_DIR = oc.RUN_DIR + "-" + args.tag + "-" + str(os.getpid())
    oc.setup_run_dir()
    if not args.no_warmup:
        w = one(args.model, f"{args.tag}_warm", 0)
        print("WARMUP:", json.dumps(w), flush=True)
    runs = []
    for i in range(1, args.runs + 1):
        r = one(args.model, f"{args.tag}_{int(time.time())}", i)
        runs.append(r)
        print("RUN:", json.dumps(r), flush=True)
    med = lambda k: statistics.median([r[k] for r in runs if r.get(k) is not None])
    summary = {
        "model": args.model, "tag": args.tag, "run_dir": oc.RUN_DIR,
        "runs": runs,
        "median_wall_s": med("wall_s"),
        "median_content_tok_s": med("content_tok_s"),
        "median_total_tok_s": med("total_tok_s"),
        "median_reasoning_tokens": med("reasoning_tokens"),
        "median_content_tokens": med("content_tokens"),
        "all_pass": all(r["status"] == "PASS" for r in runs),
    }
    json.dump(summary, open(args.out, "w"), indent=1)
    print("SUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "runs"}), flush=True)


if __name__ == "__main__":
    main()
