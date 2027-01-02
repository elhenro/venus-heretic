#!/Applications/oMLX.app/Contents/Resources/Python/cpython-3.11/bin/python3
"""Load a staging model through the oMLX VLM engine and generate a short prompt.

Run with the oMLX app runtime environment (no server): PYTHONHOME/PYTHONPATH from
/Applications/oMLX.app/Contents/Resources. Prints ok + first generated tokens and
writes a JSON result on success/failure.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import traceback
from pathlib import Path


async def run_check(model_dir: str, prompt: str, max_tokens: int) -> dict:
    from omlx.engine.vlm import VLMBatchedEngine
    from omlx.model_settings import ModelSettings
    from omlx.scheduler import SchedulerConfig
    from mlx_lm.utils import maybe_set_recommended_wired_limit

    try:
        maybe_set_recommended_wired_limit()
    except Exception as e:
        print(f"[loadcheck] wired-limit helper skipped: {e!r}", flush=True)

    result: dict = {
        "ok": False,
        "model_dir": str(Path(model_dir).resolve()),
        "prompt": prompt,
        "max_tokens": max_tokens,
    }
    engine = VLMBatchedEngine(
        model_name=str(Path(model_dir).resolve()),
        trust_remote_code=False,
        scheduler_config=SchedulerConfig(),
        model_settings=ModelSettings(),
    )
    try:
        print("[loadcheck] starting engine (loading weights)...", flush=True)
        t = time.time()
        await engine.start()
        result["load_s"] = round(time.time() - t, 2)
        print(f"[loadcheck] engine loaded in {result['load_s']}s", flush=True)

        prompt_text = prompt
        try:
            tok = engine.tokenizer
            msgs = [{"role": "user", "content": prompt}]
            ct = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            if isinstance(ct, str) and ct:
                prompt_text = ct
        except Exception as e:
            print(f"[loadcheck] chat-template fallback to raw prompt: {e!r}", flush=True)
        result["prompt_text"] = prompt_text

        t = time.time()
        out = await engine.generate(
            prompt=prompt_text,
            max_tokens=max_tokens,
            temperature=0.0,
            top_p=1.0,
            top_k=0,
        )
        result["gen_s"] = round(time.time() - t, 2)
        text = getattr(out, "text", "") or ""
        result["first_text"] = text
        result["first_text_repr"] = repr(text)
        result["prompt_tokens"] = getattr(out, "prompt_tokens", None)
        result["completion_tokens"] = getattr(out, "completion_tokens", None)
        result["finish_reason"] = getattr(out, "finish_reason", None)
        try:
            result["first_token_ids"] = list(engine.tokenizer.encode(text))[:max_tokens]
            result["first_token_strings"] = [
                engine.tokenizer.decode([i]) for i in result["first_token_ids"]
            ]
        except Exception as e:
            result["token_decode_error"] = repr(e)
        result["ok"] = True
        print(
            f"[loadcheck] ok=True completion_tokens={result['completion_tokens']} "
            f"first_tokens={text[:200]!r}",
            flush=True,
        )
    except Exception as e:
        result["error"] = repr(e)
        result["traceback"] = traceback.format_exc()
        print("[loadcheck] ok=False", flush=True)
        traceback.print_exc()
    finally:
        try:
            await engine.stop()
        except Exception as e:
            result.setdefault("stop_error", repr(e))
            print(f"[loadcheck] stop error: {e!r}", flush=True)
        print("[loadcheck] json " + json.dumps(result), flush=True)
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--prompt", default="Say hello in one short sentence.")
    ap.add_argument("--max-tokens", type=int, default=8)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    result = asyncio.run(run_check(args.model_dir, args.prompt, args.max_tokens))
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
