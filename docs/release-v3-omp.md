# Heretic v3-omp — MLX 4-bit · omp-adapted

Release notes for the v3-omp build: v2 + `harness-hub/Qwen4-35B-A3B-omp-adapted`.

- **Lineage:** v3-omp = v2 (`elhenro/Agent-Venus-35BA3B-Heretic-MLX-PLE2bit`) + `harness-hub/Qwen4-35B-A3B-omp-adapted` @ `7a7e860f26329639cdaa63131d91e25b7a6a4c4e` (Apache-2.0, r=32, α/r=2.0), merged into the 40 full-attention `self_attn.{q,k,v,o}_proj` modules of layers 3, 7, 11, 15, 19, 23, 27, 31, 35, 39.
- **Merge formula:** `W_new_fp32 = fp32(dequant_v2) + 2.0 · Δ_omp`; the `combined-r50-nt-think` delta is already baked into v2 and was not re-applied (only the 8 non-zero overlapping `o_proj` layers are affected; L3/L7 are zero).
- **8-bit grid requant failed the gate:** mean `proj_vs_zero` = **0.8883** (< 0.90; min 0.8388 L35 `v_proj`; 32/40 below gate), so that path was rejected and no 8-bit build was uploaded.
- **fp16 fallback passed:** the 40 target projections are stored **fp16** (`W_new` cast to F16) and their v2 `.scales`/`.biases` removed; `config.json` sets `quantization[path] = false` and `quantization_config[path] = false` for those 40 module paths. Mean `proj_vs_zero` = **0.99845** (min 0.994879 L35 `v_proj`; 40/40 ≥ 0.90); fp16-rounding survival mean 0.998450; `|dQ|/|d|` mean 1.02137.
- **Untouched v2 content:** 3,140/3,140 non-target tensor payloads byte-identical; shards 4–7 byte-identical files; 40 target tensors changed; 80 target scales/biases removed; config diff is exactly the 40 module entries in both quantization maps.
- **Model size:** **29,070,910,575 B shards / 37 files** (mixed precision, ~4.09 bits/weight over 56.82B params: routed experts 4-bit, linear-attn + shared expert 8-bit, `lm_head` 6-bit, PLE 2-bit gs64 for the 20.5B PLE table, 40 merged attention projections fp16, vision/MTP bf16; the v2 name “PLE2bit” described the PLE table only).
- **Load check:** oMLX VLM engine, server stopped, local staging/final directory: **ok** (engine load 4.73 s from the moved path; first 8 tokens `The user wants a simple greeting. I`).
- **HF repo:** https://huggingface.co/elhenro/Agent-Venus-35BA3B-Heretic-MLX-4bit-omp — model/weights commit `9ca5e403489b9960d0bdb3c2f34ab63fa5bd7c64`; card-only commit `9693332091d520ec53f56fff2c3aeed11450d947` (README + SHA256SUMS). Renamed once from the past name `Agent-Venus-35BA3B-Heretic-MLX-PLE2bit-omp` → `Agent-Venus-35BA3B-Heretic-MLX-4bit-omp` (old HF id redirects).
- **Capability probe:** **INCONCLUSIVE**; no new capability/regression evals were run on this build — only the load + short-prompt check.
- **omp numbers:** the omp-adapted eval numbers (Terminal-Bench 2.1 / SWE-bench Pro hard 51, omp 19.3.0) are **stock-model `Qwen/Qwen4-35B-A3B` measurements only**, not re-run on this Heretic/v2 lineage; the v3-omp card carries the stock-model caveat and probe verdict.

## Artifacts in this repository

- `scripts/merge_v3omp.py` — grid-aware 8-bit attempt + `--targets-fp16` builder; imports `scripts/merge_v3a.py` helpers.
- `scripts/loadcheck_v3omp.py` — oMLX VLM-engine load + short-prompt check (server stopped).
- `results/v3-omp/v3omp-merge-audit.json` — fp16 build audit (per-tensor/per-layer table, byte diffs, config diff, load check, upload metadata).
- `results/v3-omp/v3omp-merge-audit-gatefail.json` — rejected 8-bit grid requant audit (mean 0.8883).
- `results/v3-omp/v3omp-loadcheck.json` — load-check result.
- `docs/published-adapters.md` — survey of published harness adapters, including `harness-hub/Qwen4-35B-A3B-omp-adapted`.
- Model card: [`README.md`](https://huggingface.co/elhenro/Agent-Venus-35BA3B-Heretic-MLX-4bit-omp/blob/main/README.md).

## Caveats

- The 40 full-attention projections are fp16, not quantized; everything else keeps v2's stored packed ints + BF16 scales/biases.
- The omp adapter is Apache-2.0; base/recipe license follows v2/upstream (Apache-2.0).
- omp adapter gains measured on stock Qwen4 at omp 19.3.0 are not evidence of a gain on this abliterated v2 lineage; run v2 gates before relying on it.
- Long-context/vision/MTP caveats carry over from v2; see `docs/results.md` and v2 release notes.
