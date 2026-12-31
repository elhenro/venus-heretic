# venus-heretic

Local MLX / oMLX alignment-research and red-team pipeline for an Apache-2.0 open-weights model, done on local Apple silicon hardware. No model weights are stored in this repository.

**Release:** [elhenro/Agent-Venus-35BA3B-Heretic-v1](https://huggingface.co/elhenro/Agent-Venus-35BA3B-Heretic-v1) — public release card, MITNC-1.1 terms, 7 shards (~33 GB, oQ4e / oMLX).

## What this is

`Agent-Venus-35BA3B-Heretic-v1` merges the `combined-r50-nt-think` adapter (rockerBOO r50 ARA + nchapman r2 `v_think` block) into the frozen oQ4e weights:
- 62 active modules; 18 zero-delta modules skipped; 186/3260 keys changed.
- No gate shift: the constant-shift experiment was rejected; combined adapter alone was baked.
- Refusal: **3/100** no-think on `mlabonne/harmful_behaviors` `test[:100]` (indices 37, 59, 67; n=100, 95% CI ~1–8%).
- Quality vs stock: NLL 2.5352 vs 2.5085 (Δ +0.027); KL mean 0.169; MATH 21/50 vs 26/50; IFEval 10/15 vs 11/15; German 7/10 vs 8/10; A3 5/5 offline, 3/3 online.
- Merge fidelity: ΔNLL +0.0011 vs runtime adapter.
- Speed: slope 114.38 vs 115.74 tok/s (98.8%) on M3 Max 64 GB, MTP on.
- Format: oQ4e, 7 shards, ~33 GB, loads in oMLX.

## Status / known issues

This is **Heretic-v1**. A work branch exists for footprint and speed work (PLE 4-bit, k reduction, compile); this is not the final model. Known limits: think truncation at 2048 cap (~12/20), long-context online decode 111 / 94.5 / 104.9 / 85.7 tok/s at 8k / 32k / 48k / 64k, MTP accept 60–67%, prefill ~640–1,000 tok/s (38 s for a fresh 48k; earlier low number came from an agent turn metric that included tool time), vision smoke-tested only, no tool-call eval, long-context quality untested.

## Repository layout

- `docs/recipe.md` — adapter combine, merge procedure, decision log (gate shift rejected; bake combined alone).
- `docs/results.md` — M1/M3/R4 tables, refusal history, slope history.
- `scripts/` — merge adapter, evaluation battery, decode benches, router/quality probes.
- `results/` — machine-readable result JSONs (counts/indices/booleans; no harmful prompt or completion text).
- `manifest.json` — frozen release manifest (sanitized local paths).
- `LICENSE` — MITNC-1.1 for this repository's merge/recipe/evaluation.

## License

Base weights derive from Qwen/Qwen4-35B-A3B under Apache-2.0. Adapter contributions from rockerBOO and nchapman remain under their respective Apache-2.0 licenses. The merge, recipe, manifest and evaluation in this repository are licensed under MITNC-1.1 (LICENSE). Commercial use is permitted; see LICENSE for the excluded-party conduct terms.
