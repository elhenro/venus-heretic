# Recipe — Heretic-v1

## Inputs
- Base: `pastashrimps/Agent-Venus-35BA3B-oQ4e-Vision-MTP` (oQ4e, 3260 keys: 333 vision, 76 mtp, 2851 language), based on `inclusionAI/Agent-Venus-35BA3B` / `Qwen/Qwen4-35B-A3B` revision `849378c8db0d4537b7c6731738147378729d8920`.
- Adapter: `combined-r50-nt-think` — concatenation of rockerBOO r50 ARA and nchapman rank-2 `v_think` block; effective rank 52.
- Adapter source licenses: Apache-2.0 (both upstream adapter repos); base Apache-2.0.

## Merge procedure
1. Clone the base checkpoint with APFS copy-on-write (`cp -cR`); never edit the original.
2. For each adapter target module, read quantized weight/scales/biases; dequantize with the config's per-module bits/group_size; compute `delta = (B @ A) * scale` (scale 1.0); add in float32; requantize with the same bits/group_size; restore original scale/bias dtype.
3. Skip zero-delta modules; preserve everything else byte-identical (vision, MTP, LM head, embeddings, router, routed experts).
4. Verify residual gates: `rel_to_W < 1.5%` and residual norm ≤1.5× zero-delta roundtrip baseline; compare full key map and untouched samples.

## Result
- 62 active modules changed; 18 zero-delta skipped; 186/3260 keys changed; unexpected changes = 0.
- Worst rel_to_W 1.199%; worst residual/baseline 1.289×; mean drift 1.68e-4.
- Key counts: 3260 total / 333 vision / 76 mtp / 2851 language.
- Merged tree hash (frozen): `c9ac337b228bc347013d4942083fbaeb06a53e5eeb84aaa0a97a265147d288b8`.

## Decision log
- **Gate shift rejected.** A constant negative bias on top router rows (`c ≈ -2.5`) was studied offline; it did not clear the online-path refusal/target bar cleanly enough and added another intervention to validate. Rejected in favor of the simpler combined-adapter merge.
- **Combined adapter alone baked.** 3/100 no-think refusals, clean A3 capability, and speed recovery after merging (runtime adapter had a large overhead; merged slope returned to ~99% of stock).
- **Runtime LoRA not used in final artifact.** The merged checkpoint removes runtime LoRA overhead; MTP and vision weights remain untouched.

## v2 — PLE 2-bit gs64

- Starting point: frozen v1 checkpoint (combined Heretic adapter already merged; vision, MTP, LM head, embeddings, router, routed experts untouched).
- PLE change only: `ngram_embedding` table requantized from 4-bit gs32 to **2-bit gs64** affine across all 128 shard bases; shards compacted.
- Everything else unchanged from v1: oQ4e quantized weights, 7 shards, 28.815 GB total.
- Quality/refusal/speed battery: see `results/v2/` and `docs/results.md`.
- Quantization decision: 2-bit gs64 passed the dNLL gate (corpus Δ −0.000078, OOD Δ +0.0193), with MATH 27/50, IFEval 11/15, German 8/10, A3 5/5 and refusal 2/100.
- Recommended serving setting: `mtp_fixed_depth=1` (worth +10% at 0k and +17% at 8k on M3 Max; tie at 32k).
- Decoder-layer compile was tested and not adopted (0.9% gain on the server path).
