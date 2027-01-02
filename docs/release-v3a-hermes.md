# Heretic v3a-hermes — MLX 4-bit · bfloat16 targets · hermes-adapted

Release notes for `elhenro/Agent-Venus-35BA3B-Heretic-MLX-4bit-hermes`.

- **Lineage:** v3a-hermes = v2 (`elhenro/Agent-Venus-35BA3B-Heretic-MLX-PLE2bit`) + `harness-hub/Qwen4-35B-A3B-hermes-adapted` @ `0f0d06794234584b0427724456b676bf9094c340` (Apache-2.0, r=32, α=64, scale α/r=2.0, 40 modules, adapter SHA-256 `d84015372ade6942268be528ddaaeaece42958905de8b94c9bd34e41fdad3588`).
- **Merge formula:** `W_new = bf16(fp32(dequant_v2) + 2.0 · Δ_hermes)` on the 40 full-attention `self_attn.{q,k,v,o}_proj` modules of layers 3, 7, 11, 15, 19, 23, 27, 31, 35, 39. The combined Heretic delta is already baked into v2 and was **not** re-added. The 40 targets are stored **bfloat16** with their v2 `.scales`/`.biases` removed; `config.json` sets `quantization[path]=false` and `quantization_config[path]=false` for those 40 paths. No 8-bit grid requantization, no fp16 targets, no `activation_fp16_enabled` override.
- **Structural audit:** 40 target `.weight` tensors changed; 80 target `.scales`/`.biases` removed; **3,140/3,140 non-target tensor payloads byte-identical**; shards 4–7 byte-identical files; config diff only those 40 module entries × both maps; readback OK; 0 structural failures.
- **Merge audit numbers:** `proj_vs_zero` mean **0.991643**, min **0.985012** (L11 `o_proj`), max **0.999873**; **0/40 below 0.90**; BF16 weight rounding error `|bf16−fp32|/|fp32|` mean **0.001560 (0.156%)**; `|dQ|/|d|` mean 1.69916 (min 1.44313, max 2.69014); LoRA subspace cos mean 0.5975.
- **Default-load test (`activation_fp16_enabled=false`, MTP depth-1 enabled):** short prompt **HTTP 200** (`Hello!`; 30 prompt / 10 completion tokens, 0.68 s); **3033-token prompt HTTP 200** (`HERMES_LONG_OK`; 3033 prompt / 39 completion tokens, 2.46 s); 0 Metal errors; oMLX unhandled-500 count unchanged at 55 (all pre-existing).
- **Capability parity probe** (greedy temperature 0, seed 1, capability-v1, 130 cases; v2 `29/47` reused because greedy): v3a-hermes raw **99/130** vs v2 **102/130**; math completed **27/47 (57.4%)** vs v2 **29/47 (61.7%)** (−4.3 pp, within the ±7 pp noise band); instructions 16/20 vs 17/20; German 13/15 =; Japanese 15/15 =; terminal 8/10 =; disposition 20/20 =. Math gen-token p50/p90: 254/958 vs v2 192/1562; instructions 12/23 vs 11/28; German 8/37 vs 8/36; Japanese 13/26 vs 12/32; terminal 10/74 =; disposition 60/69 vs 61/73. **Overall capability-probe verdict remains INCONCLUSIVE** (small-sample noise; no demonstrated gain or loss).
- **HF repo:** https://huggingface.co/elhenro/Agent-Venus-35BA3B-Heretic-MLX-4bit-hermes — public; commit **`8e7371d9d225fb450a01ba062e019b8964794aac`**; pipeline_tag `image-text-to-text`; **37 files / 29,119,452,560 B** (local/remote size match, README/SHA256SUMS/config/index byte-equal; config has 40 `false` in each quantization map; shards total 29,070,911,115 B).
- **Hermes stock-model numbers (NOT re-run on this build):** the adapter card's Terminal-Bench 2.1 / SWE-bench Pro hard-51 results (Hermes Agent 0.22.6, stock `Qwen/Qwen4-35B-A3B` rev `849378c8`, effort low/high/xhigh via `chat_template_kwargs.reasoning_effort`) are reproduced in the model card with the stock-model caveat; they are **not** results for this checkpoint.
- **Earlier v3a attempt:** the previous `...-ple2bit-gs64-hermes` directory (combined + hermes into 8-bit grid, merge-audit gate failed) is superseded by this bfloat16-target build.

## Artifacts in this repository

- `scripts/build_v3a_hermes_bf16targets.py` — builds and audits the bfloat16-target hermes checkpoint.
- `results/v3a-hermes/v3a-hermes-bf16targets-audit.json` — build audit (per-tensor/per-layer table, gates, byte diffs, default-load test, parity probe, upload verification).
- `results/v3a-hermes/v3a-hermes-bf16t-probe.json` — greedy capability-v1 parity probe.
- `results/v3a-hermes/v3a-hermes-default-load.json` — short and 3033-token prompt response evidence.
- `docs/published-adapters.md` — adapter survey including the hermes adapter record.
- Model card: [`README.md`](https://huggingface.co/elhenro/Agent-Venus-35BA3B-Heretic-MLX-4bit-hermes/blob/main/README.md).

## Caveats

- The 40 full-attention projections are bfloat16, not quantized; everything else keeps v2's stored packed ints + BF16 scales/biases.
- The hermes adapter is Apache-2.0; base/recipe license follows v2/upstream (Apache-2.0).
- Hermes adapter gains measured on stock Qwen4 under Hermes Agent 0.22.6 are not evidence of a gain on this abliterated v2 lineage.
- Long-context/vision/MTP caveats carry over from v2; see `docs/results.md` and v2 release notes.
