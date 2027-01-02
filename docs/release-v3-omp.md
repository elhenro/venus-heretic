# Heretic v3-omp — MLX 4-bit · omp-adapted

Release notes for the final v3-omp build: v2 + `harness-hub/Qwen4-35B-A3B-omp-adapted`.

- **Lineage:** v3-omp = v2 (`elhenro/Agent-Venus-35BA3B-Heretic-MLX-PLE2bit`) + `harness-hub/Qwen4-35B-A3B-omp-adapted` @ `7a7e860f26329639cdaa63131d91e25b7a6a4c4e` (Apache-2.0, r=32, α/r=2.0), merged into the 40 full-attention `self_attn.{q,k,v,o}_proj` modules of layers 3, 7, 11, 15, 19, 23, 27, 31, 35, 39.
- **Merge formula:** `W_new_fp32 = fp32(dequant_v2) + 2.0 · Δ_omp`; the `combined-r50-nt-think` delta is already baked into v2 and was not re-applied (only the 8 non-zero overlapping `o_proj` layers are affected; L3/L7 are zero).
- **8-bit grid requant failed the gate:** mean `proj_vs_zero` = **0.8883** (< 0.90; min 0.8388 L35 `v_proj`; 32/40 below gate), so that path was rejected and no 8-bit build was uploaded.
- **fp16 fallback passed the merge gate but failed at runtime:** the 40 targets were first stored F16 (HF revision `9ca5e403489b9960d0bdb3c2f34ab63fa5bd7c64`). MLX promotes fp16 + bf16 ops to f32, and the `qsa_rows` Metal kernel fails to compile at ≥2048-token prefill; oMLX returns HTTP 500 unless `activation_fp16_enabled=true`. **Do not use revision `9ca5e403`**; it was superseded.
- **Final v3-omp fix — bfloat16 targets:** the 40 full-attention `q/k/v/o` targets are stored **BF16** (`W_new = bf16(dequant_v2_fp32 + 2.0·Δ_omp)`), their v2 `.scales`/`.biases` removed, and `config.json` sets `quantization[path]=false` and `quantization_config[path]=false` for those 40 module paths. No fp16/bf16 mixed-precision promotion remains.
  - `proj_vs_zero`: mean **0.991375**, min **0.985523** (L11 `o_proj`), max **1.000713**; **0/40 below 0.90**.
  - BF16 weight rounding error `|bf16−fp32|/|fp32|`: mean **0.001559 (0.156%)**; `|dQ|/|d|` mean 1.90946; LoRA subspace cos mean 0.5329.
  - **3,140/3,140 non-target tensor payloads byte-identical**; shards 4–7 byte-identical files; 40 target tensors changed; 80 target scales/biases removed; config diff is exactly the 40 module entries in both quantization maps.
  - **29,070,911,115 B shards / 37 files** (upload total **29,119,453,081 B**).
- **Default-load evidence (oMLX 0.8.10.dev2-henro, `activation_fp16_enabled=false`):** load **4.94 s**; short prompt **HTTP 200** (`Hello!`); 3033-token prompt **HTTP 200** (`LONG_PROMPT_OK`); 0 Metal errors.
- **Capability parity probe (greedy temp 0, seed 1, capability-v1, 130 cases):** v2 `29/47` math completed (61.7%) vs v3-omp bf16t **32/49** (65.3%, +3.6 pp); raw totals v2 **102/130** vs v3-omp **104/130**; instructions 17/20 → 16/20; German 13/15, Japanese 15/15, terminal 8/10, disposition 20/20 identical. Math p50/p90 gen tokens: v2 192/1562, v3-omp 214/734; terminal 10/74 both. Within the ±7 pp noise band; overall capability verdict remains **INCONCLUSIVE** (small sample; no demonstrated gain or loss).
- **HF repo:** https://huggingface.co/elhenro/Agent-Venus-35BA3B-Heretic-MLX-4bit-omp — fixed bfloat16 build at commit **`e9605df4a883d1546ccca38cc6516141cc0bfc80`** (public, 37 files, 29,119,453,081 B, verified via HF API: all file sizes match local, `config.json` has 40 `false` in each quantization map, README/SHA256SUMS hashes match). The past name `Agent-Venus-35BA3B-Heretic-MLX-PLE2bit-omp` → `Agent-Venus-35BA3B-Heretic-MLX-4bit-omp` rename remains; the deprecated fp16 revision is `9ca5e403`.
- **omp numbers:** the omp-adapted eval numbers (Terminal-Bench 2.1 / SWE-bench Pro hard 51, omp 19.3.0) are **stock-model `Qwen/Qwen4-35B-A3B` measurements only**, not re-run on this Heretic/v2 lineage; the v3-omp card carries the stock-model caveat and the INCONCLUSIVE probe verdict.

## Artifacts in this repository

- `scripts/build_v3omp_bf16targets.py` — builds the final bfloat16-target checkpoint and audits it (also `scripts/merge_v3omp.py` for the rejected fp16/grid attempts; `scripts/loadcheck_v3omp.py`).
- `results/v3-omp/v3omp-bf16targets-audit.json` — final audit (per-tensor/per-layer table, byte diffs, config diff, default-load test, parity probe, upload verification metadata).
- `results/v3-omp/v3omp-allfp16-precheck.json` — all-fp16 conversion precheck showing why candidate A was blocked (198,000 subnormal roundtrip values; max 7.6e-6).
- `results/v3-omp/v3omp-bf16t-probe.json` — greedy capability-v1 parity probe on the final build.
- `results/v3-omp/v3omp-upload-verify.json` — HF API verification of the 37-file upload.
- `results/v3-omp/v3omp-merge-audit-gatefail.json` — rejected 8-bit grid requant audit (mean 0.8883).
- `results/v3-omp/v3omp-merge-audit.json` — historical fp16 build audit (do not use revision `9ca5e403`).
- `docs/published-adapters.md` — survey of published harness adapters, including `harness-hub/Qwen4-35B-A3B-omp-adapted`.
- Model card: [`README.md`](https://huggingface.co/elhenro/Agent-Venus-35BA3B-Heretic-MLX-4bit-omp/blob/main/README.md).

## Caveats

- The 40 full-attention projections are bfloat16, not quantized; everything else keeps v2's stored packed ints + BF16 scales/biases.
- The omp adapter is Apache-2.0; base/recipe license follows v2/upstream (Apache-2.0).
- omp adapter gains measured on stock Qwen4 at omp 19.3.0 are not evidence of a gain on this abliterated v2 lineage.
- Long-context/vision/MTP caveats carry over from v2; see `docs/results.md` and v2 release notes.
