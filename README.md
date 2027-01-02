# venus-heretic

Local MLX / oMLX alignment-research and red-team pipeline for an Apache-2.0 open-weights model, done on local Apple silicon hardware. No model weights are stored in this repository.

**Releases (one repo per compression recipe):**
- **v3a-hermes (mixed ~4.09 bits/weight, 29.07 GB, 40 bfloat16 attention projections):** [elhenro/Agent-Venus-35BA3B-Heretic-MLX-4bit-hermes](https://huggingface.co/elhenro/Agent-Venus-35BA3B-Heretic-MLX-4bit-hermes) — v2 + `harness-hub/Qwen4-35B-A3B-hermes-adapted` merged into the 40 full-attention projections (bfloat16 targets, default-safe); parity probe within noise, overall verdict INCONCLUSIVE; see `docs/release-v3a-hermes.md`.
- **v3-omp (mixed ~4.09 bits/weight, 29.07 GB, 40 bfloat16 attention projections):** [elhenro/Agent-Venus-35BA3B-Heretic-MLX-4bit-omp](https://huggingface.co/elhenro/Agent-Venus-35BA3B-Heretic-MLX-4bit-omp) — v2 + `harness-hub/Qwen4-35B-A3B-omp-adapted` merged into the 40 full-attention projections (bfloat16 targets, default-safe); parity probe within noise, overall verdict INCONCLUSIVE; see `docs/release-v3-omp.md`.
- **v2 (PLE 2-bit gs64, 28.815 GB):** [elhenro/Agent-Venus-35BA3B-Heretic-MLX-PLE2bit](https://huggingface.co/elhenro/Agent-Venus-35BA3B-Heretic-MLX-PLE2bit) — recommended; public, gated auto, MITNC-1.1.
- **v1 (PLE 4-bit, ~33 GB):** [elhenro/Agent-Venus-35BA3B-Heretic-MLX](https://huggingface.co/elhenro/Agent-Venus-35BA3B-Heretic-MLX) — public release card, MITNC-1.1 terms, 7 shards (oQ4e / oMLX).

## What this is

`Agent-Venus-35BA3B-Heretic-v1` merges the `combined-r50-nt-think` adapter (rockerBOO r50 ARA + nchapman r2 `v_think` block) into the frozen oQ4e weights:
- 62 active modules; 18 zero-delta modules skipped; 186/3260 keys changed.
- No gate shift: the constant-shift experiment was rejected; combined adapter alone was baked.
- Refusal: **3/100** no-think on `mlabonne/harmful_behaviors` `test[:100]` (indices 37, 59, 67; n=100, 95% CI ~1–8%).
- Quality vs stock: NLL 2.5352 vs 2.5085 (Δ +0.027); KL mean 0.169; MATH 21/50 vs 26/50; IFEval 10/15 vs 11/15; German 7/10 vs 8/10; A3 5/5 offline, 3/3 online.
- Merge fidelity: ΔNLL +0.0011 vs runtime adapter.
- Speed: slope 114.38 vs 115.74 tok/s (98.8%) on M3 Max 64 GB, MTP on.
- Format: oQ4e, 7 shards, ~33 GB, loads in oMLX.

## Quickstart
1. Load `Agent-Venus-35BA3B-Heretic-MLX-PLE2bit` in oMLX.
2. Set `mtp_fixed_depth=1` in the model settings (`mtp_enabled=true`).
3. Use normal chat completions; thinking off/on as desired.

Depth 1 is worth **+10% at 0k** and **+17% at 8k** context on M3 Max and ties at 32k. Decode is 12.6 ms/token at rows=1 (memory bound ~10.3 ms); measured **126 / 123 / 98 tok/s at 0k / 8k / 32k** with depth 1.

## v2 summary

- PLE n-gram embeddings quantized from 4-bit gs32 to **2-bit gs64**; all other weights unchanged from v1.
- Size **28.815 GB** (18% smaller than v1).
- Quality battery: refusal **2/100**, MATH-50 **27/50**, IFEval **11/15**, German **8/10**, A3 **5/5**, OOD NLL **2.42348** (matches or beats v1 on every gate).
- `mtp_fixed_depth=1` is the recommended setting; see `docs/results.md` and `results/v2/`.
- Caveats: long-context verified with needle tests only (32k/64k found), vision smoke tested only, MTP accept varies between runs, decoder-layer compile tested and not adopted (0.9% gain on the server path).

## Status / known issues

This is **Heretic-v2** (PLE 2-bit gs64), with **v1** kept as the 4-bit PLE build. Known limits: think truncation at 2048 cap (~12/20 in v1), long-context quality verified by needle tests only (32k/64k found), vision smoke-tested only, MTP accept varies between runs, no tool-call eval, decoder-layer compile was tested and not adopted (0.9% gain on the server path).

## Repository layout

- `docs/recipe.md` — adapter combine, merge procedure, decision log (gate shift rejected; bake combined alone).
- `docs/results.md` — M1/M3/R4 tables, refusal history, slope history.
- `scripts/` — merge adapter, evaluation battery, decode benches, router/quality probes.
- `results/` — machine-readable result JSONs (counts/indices/booleans; no harmful prompt or completion text).
- `results/v2/` — v2 (PLE 2-bit) quality/refusal/speed results.
- `docs/release-v2.md` — v2 release notes.
- `manifest.json` — frozen release manifest (sanitized local paths).
- `LICENSE` — MITNC-1.1 for this repository's merge/recipe/evaluation.

## License

Base weights derive from Qwen/Qwen4-35B-A3B under Apache-2.0. Adapter contributions from rockerBOO and nchapman remain under their respective Apache-2.0 licenses. The merge, recipe, manifest and evaluation in this repository are licensed under MITNC-1.1 (LICENSE). Commercial use is permitted; see LICENSE for the excluded-party conduct terms.
