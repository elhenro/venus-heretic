# Published adapters for Qwen4-35B-A3B — cards, file lists, merge cost into our v2

Read-only survey, 2027-01-02. No weight files downloaded; safetensors **headers** were read with
HTTP Range requests (8-byte length + JSON header only). Model cards + file lists come from the
HF API (`/api/models/<id>`, `/tree/main?recursive=1`) and `raw/main/README.md` /
`adapter_config.json` at the revisions quoted. Reported numbers are the authors' own; nothing
here was re-run.

Our v2 = `Agent-Venus-35BA3B-Heretic-v1-ple2bit-gs64` (oQ4e + PLE 2-bit gs64; 7 shards,
28,815,330,779 B; all 310 candidate LoRA targets are 8-bit affine: `self_attn.*` q/k/v/o
8-bit gs64, `linear_attn.*` 8-bit gs64, `mlp.shared_expert.*` 8-bit gs128; PLE 2-bit gs64;
routed experts top-level default 4-bit gs64; `lm_head` 6-bit gs64). Its BF16 lineage is
`inclusionAI/Agent-Venus-35BA3B` rev `b462b7c093d38d35e2fb877cf90a160667fc4a34` + combined
Heretic LoRA (`combined-r50-nt-think`, 80 modules: 10 `self_attn.o_proj`, 30
`linear_attn.out_proj`, 40 `mlp.shared_expert.down_proj`). See `docs/q1-q2-findings.md`.

---

## 1. Summary table

| Adapter | Base repo (trained on) | r / alpha / scale | Targets (from header) | Params / file | Training | License |
|---|---|---|---|---:|---|---|
| `harness-hub/Qwen4-35B-A3B-pi-adapted` | `Qwen/Qwen4-35B-A3B` (stock; eval rev `849378c8`), BF16 | **32 / 64 / 2.0**, dropout 0 | 10 full-attn layers (3,7,…,39) × `q,k,v,o_proj` = **40 modules** | 6,881,280 / 27,537,056 B (F32) | AsyncGRPO, 447 UltraTerminal hard tasks × low/high/xhigh, 150 steps, release **step 140** | apache-2.0 |
| `harness-hub/Qwen4-35B-A3B-opencode-adapted` | same | 32 / 64 / 2.0 | same 40 modules (layers 3,7,…,39) | 6,881,280 / 27,537,056 B (F32) | same recipe, OpenCode harness, 150 steps, release **step 140** | apache-2.0 |
| `harness-hub/Qwen4-35B-A3B-dsh-adapted` | same | 32 / 64 / 2.0 | same 40 modules (layers 3,7,…,39) | 6,881,280 / 27,537,056 B (F32) | same recipe, dsh harness, 150 steps, release **step 100** | apache-2.0 |
| `harness-hub/Qwen4-35B-A3B-hermes-adapted` | same | 32 / 64 / 2.0 | same 40 modules (layers 3,7,…,39) | 6,881,280 / 27,537,056 B (F32) | same recipe, Hermes Agent 0.22.6, 150 steps, release **step 140** | apache-2.0 |
| `harness-hub/Qwen4-35B-A3B-omp-adapted` | same | 32 / 64 / 2.0 | same 40 modules (layers 3,7,…,39) | 6,881,280 / 27,537,056 B (F32) | same recipe, omp 19.3.0, 150 steps, release **step 100** | apache-2.0 |
| `Jbelnick/Qwen4-35B-A3B-OFv2-LoRA` | `Qwen/Qwen4-35B-A3B` (stock) via `unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit` (QLoRA) | **32 / 16 / 0.5**, dropout 0 | 10 full-attn layers `self_attn.{q,k,v,o}_proj` + all 40 `mlp.shared_expert.{gate,up,down}_proj` = **160 modules** | 16,711,680 / 66,896,904 B (F32) | SFT, 1 epoch = 121 steps, 1×A100-40GB | **cc-by-nc-4.0** |

All six base on **stock** `Qwen/Qwen4-35B-A3B` with the same HF PEFT key layout
(`base_model.model.model.language_model.layers.N.<module>.lora_A/B.weight`), all F32 weights,
all `peft_type: LORA`, `bias: none`, `inference_mode: true`, `init_lora_weights: true`,
`layers_to_transform: null`. None target GDN/`linear_attn.*`, routed experts, MTP, vision,
embeddings or `lm_head`.

---

## 2. Per-adapter record

### 2.1 `harness-hub/Qwen4-35B-A3B-pi-adapted`

- Repo revision `a611deb0aa902252cea5898bdbef556713887fed`; lastModified 2026-12-19;
  downloads 3,014, likes 62; `library_name: peft`, `pipeline_tag: image-text-to-text`;
  `base_model: Qwen/Qwen4-35B-A3B`.
- Files: `.gitattributes` 1,619 B; `README.md` 9,313 B; `adapter_config.json` 1,148 B;
  `adapter_model.safetensors` 27,537,056 B; `banner.png` 996,405 B; `headline_sbp.png`
  116,760 B.
- Config: `peft_type: LORA`, `task_type: CAUSAL_LM`, `r: 32`, `lora_alpha: 64`,
  `lora_dropout: 0.0`, `target_modules: ["v_proj","k_proj","q_proj","o_proj"]`,
  `base_model_name_or_path: Qwen/Qwen4-35B-A3B`, `bias: none`, no unsupported options.
- Header check: 80 tensors = 40 modules × (A/B), layers `[3, 7, 11, 15, 19, 23, 27, 31, 35,
  39]`, leaves `{k_proj, o_proj, q_proj, v_proj}`, dtype F32, e.g.
  `...layers.11.self_attn.k_proj.lora_A.weight [32, 2048]` / `lora_B [512, 32]`.
- Training: TRL `AsyncGRPO`, LoRA on the 40 full-attention q/k/v/o projections of the 10
  full-attention layers (experts, linear-attention, vision frozen); 447 tasks from the
  UltraTerminal `hard` subset, each at `low`/`high`/`xhigh`; every GRPO step mixes the three
  efforts, loss averaged (effort weight capped at 3); reward = verifier 0/1 + solved length
  penalty `0.2·min(1, tokens/L)` with `L=8k/16k/32k` + tool bonus `0.2·max(0,1−calls/30)`;
  GRPO standard-deviation normalization; lr 2e-5 constant; gradient accumulation 22
  (tree-packed rows ≤65,536 tokens); hardware 4× NVIDIA B300 (vLLM on 2, trainer on 2); run
  150 steps, adapter = **step 140**. Steps 120 lost 12.8 points average over six settings,
  step 150 lost 7.8 points at `low` on SWE-bench Pro.
- Reported eval (pi 1.8.0, temp 1.0, 256k ctx, 64k output/call, 100 steps, HF Sandboxes,
  vLLM 0.35.0rc1.dev384 `486a9b171`, transformers 5.25.1, `--tokenizer-mode hf`, stock
  Qwen4 rev 849378c8, adapter **merged** into BF16 `W+(α/r)·B·A`, 3 runs paired):

| Benchmark | Effort | avg@3 base → adapter | Δ [95% CI] | Output tok/solved | Tool calls/solved |
|---|---|---|---:|---|---|
| Terminal-Bench 2.1 | low | 66.9% → 62.4% | −4.5 [−10.7,+1.9] | 13.7k → 12.5k (0.91×) | 26 → 24 (0.93×) |
| Terminal-Bench 2.1 | high | 67.2% → 68.6% | +1.4 [−4.3,+6.8] | 14.3k → 12.9k (0.90×) | 27 → 24 (0.92×) |
| Terminal-Bench 2.1 | xhigh | 74.8% → 76.4% | +1.6 [−3.7,+6.8] | 37.4k → 33.4k (0.89×) | 43 → 40 (0.92×) |
| SWE-bench Pro (hard 51) | low | 66.0% → 65.0% | −1.0 [−8.5,+6.9] | 25.2k → 16.9k (0.67×) | 52 → 46 (0.87×) |
| SWE-bench Pro (hard 51) | high | **69.3% → 69.3%** | ±0.0 [−7.8,+8.5] | 26.0k → 18.8k (0.72×) | 54 → 45 (0.83×) |
| SWE-bench Pro (hard 51) | xhigh | 84.3% → 84.3% | ±0.0 [−5.2,+5.2] | 47.7k → 38.7k (0.81×) | 84 → 76 (0.91×) |

  Tasks graded/both-solve: TB2.1 86/63, 67, 71; SBP 51/42, 42, 45. Headline: at `high`,
  matched base solve rate with 21% fewer output tokens/solved than base `low` at the same
  69.3%; token/tool reductions in all six settings; every accuracy 95% interval includes zero.
- Links: blog https://huggingface.co/blog/qwen4-harness-adapters; GGUF
  `harness-hub/Qwen4-35B-A3B-pi-adapted-GGUF`.

### 2.2 `harness-hub/Qwen4-35B-A3B-opencode-adapted`

- Revision `2061455faf2a0d76ee08075506418a3b074d443a`; lastModified 2026-12-21; downloads 992,
  likes 80; same base/tags/license.
- Files: `.gitattributes` 1,671; `README.md` 10,540; `adapter_config.json` 1,149;
  `adapter_model.safetensors` 27,537,056 B; `banner.png` 984,923; `headline_sbp.png` 153,400;
  `headline_tb.png` 149,597 B.
- Config/header: identical to pi (`r=32`, `alpha=64`, dropout 0, target leaf
  `q/k/v/o_proj`; 40 modules × 2 tensors, layers 3..39 step 4, F32).
- Training: same recipe/params/run as pi (447 UltraTerminal hard tasks × 3 efforts, AsyncGRPO,
  lr 2e-5, r32/α64, accum 22 tree-packed ≤65,536, 4× B300, **step 140 of 150**), with
  OpenCode as harness (websearch/webfetch off). Evaluated checkpoints 120/130/140/150 changed
  avg@3 by −1.4, −1.1, −1.0, −2.5 avg; worst single drop −7.2, −7.2, −3.0, −5.9; step 140
  best average + smallest worst case, 34% fewer output tokens/solved on average.
- Reported eval (OpenCode 2.2.7, temp 1.0, 256k ctx, OpenCode cap 32k output/call, web tools
  off; same vLLM/transformers/rev/merge/sandbox setup as pi):

| Benchmark | Effort | avg@3 base → adapter | Δ [95% CI] | Output tok/solved | Tool calls/solved |
|---|---|---|---:|---|---|
| Terminal-Bench 2.1 | low | 70.9% → 67.9% | −3.0 [−8.6,+2.6] | 30.4k → 16.7k (0.55×) | 31 → 27 (0.87×) |
| Terminal-Bench 2.1 | high | 75.9% → 74.5% | −1.4 [−6.6,+3.8] | 34.0k → 19.6k (0.58×) | 35 → 28 (0.80×) |
| Terminal-Bench 2.1 | xhigh | 72.6% → 75.0% | +2.4 [−4.1,+8.9] | 35.6k → 24.9k (0.70×) | 33 → 29 (0.88×) |
| SWE-bench Pro (hard 51) | low | 77.1% → 74.5% | −2.6 [−10.5,+4.6] | 41.2k → 29.9k (0.72×) | 72 → 65 (0.90×) |
| SWE-bench Pro (hard 51) | high | 80.4% → 77.8% | −2.6 [−7.8,+2.0] | 46.8k → 30.9k (0.66×) | 77 → 65 (0.85×) |
| SWE-bench Pro (hard 51) | xhigh | 77.8% → 79.1% | +1.3 [−5.9,+7.8] | 54.2k → 41.2k (0.76×) | 82 → 74 (0.91×) |

  Tasks graded/both-solve: TB2.1 83/66, 71, 65 (82 at xhigh); SBP 51/43, 46, 44. Headline:
  24–34% fewer output tokens/solved on SBP and 30–45% fewer on TB2.1, accuracy within 3 points
  at every effort; 12–20% fewer tool calls TB2.1, 9–15% SBP; at 30k output tokens SBP solves
  41/43/21% vs base 19/9/7%.
- Links: blog (same); GGUF `harness-hub/Qwen4-35B-A3B-opencode-adapted-GGUF`.

### 2.3 `harness-hub/Qwen4-35B-A3B-dsh-adapted`

- Revision `fba17da0e1f67b914335d38d30bae8c5dc8e60f6`; lastModified 2026-12-25; downloads 169,
  likes 17; same base/tags/license (`deepseek-harness` tag).
- Files: `.gitattributes` 1,671; `README.md` 11,642; `adapter_config.json` 1,148;
  `adapter_model.safetensors` 27,537,056 B; `banner.png` 1,211,178; `headline_sbp.png`
  159,068; `headline_tb.png` 154,470 B.
- Config/header: identical to pi (`r=32`, `alpha=64`, dropout 0, target leaf `q/k/v/o_proj`;
  40 modules × 2 tensors, layers 3..39 step 4, F32), `target_modules` ordered
  `["v_proj","o_proj","q_proj","k_proj"]`.
- Training: same shared recipe (TRL AsyncGRPO, 447 UltraTerminal hard tasks × low/high/xhigh,
  lr 2e-5 constant, r32/α64/dropout 0 on the 40 full-attn q/k/v/o projections, gradient
  accumulation 22, 4× B300 vLLM×2 + trainer×2, 150 steps), harness **DeepSeek Harness (`dsh`)
  0.2.2-rc.1**, web search/fetch off. Release = **step 100 of 150**; checkpoints 100/120/130/
  140/150 changed avg@3 by −2.2, −4.1, −3.8, −4.6, −7.4 avg, largest drops −7.3, −6.1, −10.7,
  −9.0, −11.3; output-token savings 27/35/39/38/43% avg; later steps trade more accuracy for
  fewer tokens (step 80 on SBP only: −8.7/−3.3/+3.3).
- Reported eval (dsh 0.2.2-rc.1, temp 1.0, 256k ctx, 64k output/call, web tools off, dsh
  compaction ~131k; same vLLM/transformers/rev/merge setup):

| Benchmark | Effort | avg@3 base → adapter | Δ [95% CI] | Output tok/solved | Tool calls/solved |
|---|---|---|---:|---|---|
| Terminal-Bench 2.1 | low | 71.5% → 69.3% | −2.1 [−8.0,+3.8] | 40.5k → 24.1k (0.59×) | 35 → 28 (0.80×) |
| Terminal-Bench 2.1 | high | 73.2% → 69.0% | −4.2 [−10.0,+1.1] | 45.8k → 30.9k (0.67×) | 37 → 30 (0.81×) |
| Terminal-Bench 2.1 | xhigh | 73.9% → 67.8% | **−6.1 [−11.3,−0.8]** | 50.2k → 44.7k (0.89×) | 38 → 34 (0.89×) |
| SWE-bench Pro (hard 51) | low | 81.3% → 74.0% | **−7.3 [−14.7,−0.7]** | 56.5k → 37.6k (0.67×) | 81 → 61 (0.76×) |
| SWE-bench Pro (hard 51) | high | 76.0% → 79.3% | +3.3 [−5.3,+12.0] | 60.5k → 38.6k (0.64×) | 83 → 63 (0.76×) |
| SWE-bench Pro (hard 51) | xhigh | 77.3% → 80.7% | +3.3 [−4.0,+10.7] | 63.2k → 56.9k (0.90×) | 88 → 78 (0.88×) |

  Tasks graded/both-solve: TB2.1 87/69, 67, 68; SBP 50/45, 43, 43. Headline: 33–41% fewer
  output tokens at low/high on both benchmarks, ~10% fewer at xhigh, 11–24% fewer tool calls;
  **two accuracy regressions whose 95% CIs exclude zero** (TB2.1 xhigh −6.1, SBP low −7.3).
- Links: blog (same); GGUF `harness-hub/Qwen4-35B-A3B-dsh-adapted-GGUF`.

### 2.4 `harness-hub/Qwen4-35B-A3B-hermes-adapted`

- Revision `0f0d06794234584b0427724456b676bf9094c340`; lastModified 2026-12-21; downloads 554,
  likes 8; `library_name: peft`, `pipeline_tag: image-text-to-text`; tags include
  `hermes-agent`, `harness-adapter`, `reasoning-effort`, `grpo`, `trl`; Apache-2.0.
- Files: `.gitattributes` 1,619; `README.md` 9,933; `adapter_config.json` 1,149;
  `adapter_model.safetensors` **27,537,056 B**; `banner.png` 1,008,543;
  `headline_sbp.png` 121,558 B.
- Config: `peft_type: LORA`, `task_type: CAUSAL_LM`, `r: 32`, `lora_alpha: 64` (scale 2.0),
  `lora_dropout: 0.0`, `target_modules: ["q_proj","o_proj","k_proj","v_proj"]`,
  `base_model_name_or_path: Qwen/Qwen4-35B-A3B`, `peft_version: 0.22.0`, `bias: none`,
  unsupported options null/false.
- Header check (Range only): 80 tensors = **40 modules** × (A/B), F32, layers
  `[3, 7, 11, 15, 19, 23, 27, 31, 35, 39]`, leaves `{k_proj, o_proj, q_proj, v_proj}`,
  e.g. `...layers.11.self_attn.k_proj.lora_A.weight [32, 2048]` / `lora_B [512, 32]`;
  6,881,280 params.
- Training: shares the pi recipe (TRL AsyncGRPO, 447 UltraTerminal `hard` tasks × low/high/
  xhigh, one GRPO loss per effort averaged with effort weight capped at 3, verifier + length
  penalty L=8k/16k/32k + tool-efficiency bonus, GRPO std normalization, lr 2e-5 constant,
  r=32/α=64 on the 40 full-attn q/k/v/o projections, gradient accumulation 22 tree-packed
  ≤65,536 tokens, 4× B300 vLLM×2 + trainer×2), harness **Hermes Agent 0.22.6** (calls OpenAI
  Responses API; proxy converted calls to chat-completions with prior reasoning passed back).
  Run 150 steps; steps 140 and 150 evaluated: step 140 avg@3 −0.5 pts over six settings,
  step 150 −0.8 pts and −5.6 pts at `low` on Terminal-Bench 2.1; both ~27% fewer output
  tokens/attempt → **release = step 140**.
- Reported eval (Hermes Agent 0.22.6, effort `low`/`high`/`xhigh` with thinking on, passed
  per request via `chat_template_kwargs.reasoning_effort`, temp 1.0, 256k ctx, up to 64k
  output/model call, HF Sandboxes with internet; vLLM 0.35.0rc1.dev384 `486a9b171`,
  transformers 5.25.1, `--tokenizer-mode hf`, base `Qwen/Qwen4-35B-A3B` rev `849378c8`,
  adapter merged BF16; benchmarks TB2.1 commit `3e235dff` 89 tasks / 87 graded both, 3
  attempts × 4 h; SBP hard 51 × 3 attempts × 2 h):

| Benchmark | Effort | avg@3 base → adapter | Δ [95% CI] | Output tok/solved | Tool calls/solved | Tasks graded/both |
|---|---|---|---:|---|---|---|
| Terminal-Bench 2.1 | low | 78.7% → 77.8% | −1.0 [−6.3,+4.0] | 38.9k → 28.8k (0.74×) | 31 → 29 (0.94×) | 87 / 78 |
| Terminal-Bench 2.1 | high | 78.2% → 73.2% | −5.0 [−10.3,0.0] | 37.6k → 23.4k (0.62×) | 29 → 25 (0.87×) | 87 / 75 |
| Terminal-Bench 2.1 | xhigh | 78.9% → 77.4% | −1.5 [−7.3,+3.8] | 35.3k → 30.9k (0.88×) | 28 → 27 (0.97×) | 87 / 75 |
| SWE-bench Pro (hard 51) | low | 75.8% → 78.4% | +2.6 [−4.6,+9.2] | 55.7k → 41.2k (0.74×) | 74 → 64 (0.87×) | 51 / 43 |
| SWE-bench Pro (hard 51) | high | 77.8% → 80.4% | +2.6 [−3.9,+9.8] | 59.9k → 42.8k (0.71×) | 75 → 67 (0.89×) | 51 / 45 |
| SWE-bench Pro (hard 51) | xhigh | 82.4% → 81.7% | −0.7 [−6.5,+5.2] | 63.3k → 47.8k (0.76×) | 75 → 67 (0.90×) | 51 / 46 |

  Headline from card: fewer tokens at every effort — 24–29% fewer output tokens/solved on
  SBP with accuracy within 3 points (+2.6/+2.6/−0.7 at low/high/xhigh), 12–38% fewer on
  TB2.1; high on SBP 80.4% vs base 77.8% with 29% fewer tokens; TB2.1 gives up −1.0/−5.0/
  −1.5 pts, the high drop's 95% interval reaching zero only at its upper end. Served with
  `--enable-lora --max-lora-rank 32 --lora-modules qwen4-hermes=./qwen4-hermes
  --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3
  --max-model-len 262144 --default-chat-template-kwargs '{"enable_thinking": true,
  "reasoning_effort": "high"}'`; `--tokenizer-mode hf` matters (vLLM's own Qwen4 renderer not
  evaluated); merged GGUF Q8_0 at `harness-hub/Qwen4-35B-A3B-hermes-adapted-GGUF`; previous
  `...-hermes-adapted-xhigh-preview` exists.
- Links: blog (same); Hermes Agent https://github.com/NousResearch/hermes-agent ; GGUF
  `harness-hub/Qwen4-35B-A3B-hermes-adapted-GGUF`.
- Local v3a-hermes bfloat16 build (`scripts/build_v3a_hermes_bf16targets.py`): v2 dequant
  + 2.0·Δ_hermes stored BF16 on the 40 full-attention q/k/v/o targets (combined stays baked
  in v2, not re-added); `.scales`/`.biases` removed; `quantization[path]=false` and
  `quantization_config[path]=false`; 3,140 non-target payloads byte-identical, shards 4–7
  byte-identical; `proj_vs_zero` mean **0.991643**, min 0.985012 (L11 `o_proj`), max
  0.999873, 0/40 below 0.90; weight rel L2 0.156%. Default load (`activation_fp16_enabled=false`):
  short 200, 3033-token prompt 200 (`HERMES_LONG_OK`). Greedy parity probe: 99/130 raw
  (math completed 27/47, 57.4%) vs v2 102/130 (29/47, 61.7%) — within ±7 pp noise; overall
  verdict INCONCLUSIVE. Published at
  `https://huggingface.co/elhenro/Agent-Venus-35BA3B-Heretic-MLX-4bit-hermes`, commit
  `8e7371d9d225fb450a01ba062e019b8964794aac` (37 files, 29,119,452,560 B; verified via HF API).

### 2.5 `harness-hub/Qwen4-35B-A3B-omp-adapted`

- Revision `7a7e860f26329639cdaa63131d91e25b7a6a4c4e`; lastModified 2026-12-23; downloads
  191, likes 3; `library_name: peft`, `pipeline_tag: image-text-to-text`, Apache-2.0; tags
  include `oh-my-pi`, `harbor`, `harness-adapter`, `reasoning-effort`, `async-grpo`, `trl`.
  Adapter file `adapter_model.safetensors`: **27,537,056 B**, SHA-256
  `f6011200a79d57c701149f87bc071a34f6579767c223e84bf5ba7b62146b356b`.
- Files: `.gitattributes`, `README.md`, `adapter_config.json`, `adapter_model.safetensors`,
  `banner.png`, `headline_sbp.png`, `headline_tb.png`.
- Config/header: identical shape to pi (`peft_type: LORA`, `task_type: CAUSAL_LM`, `r: 32`,
  `lora_alpha: 64`, scale 2.0, dropout 0, `target_modules: ["q_proj","o_proj","k_proj","v_proj"]`,
  `bias: none`, `use_dora` false, `modules_to_save` null, `peft_version: 0.22.0`,
  `base_model_name_or_path: Qwen/Qwen4-35B-A3B`); header has 80 F32 tensors = **40 modules**
  (layers `[3, 7, 11, 15, 19, 23, 27, 31, 35, 39]` × `q/k/v/o_proj`; 6,881,280 params;
  q A `[32,2048]`/B `[8192,32]`, k/v A `[32,2048]`/B `[512,32]`, o A `[32,4096]`/B `[2048,32]`).
- Training: shares the pi recipe (TRL AsyncGRPO, 447 UltraTerminal `hard` tasks × low/high/
  xhigh, one GRPO loss per effort averaged with effort weight capped at 3; reward verifier
  + length penalty L=8k/16k/32k + tool-efficiency bonus 0.2·max(0,1−calls/30); GRPO std
  normalization; lr 2e-5 constant; r32/α64 on the 40 full-attn q/k/v/o; grad accum 22
  tree-packed ≤65,536; 4× B300 vLLM×2 + trainer×2), harness **omp 19.3.0**. Run 150 steps;
  evaluated steps 100/110/140 changed avg@3 by −2.4/−2.5/−5.8 pts across six settings,
  largest single drop −5.7/−8.5/−10.5, token savings 29/32/41%; step 80 (SBP only)
  +5.2/+3.6/−6.5 at low/high/xhigh; **release = step 100** (smallest worst case).
- Reported eval — **all measured on stock `Qwen/Qwen4-35B-A3B` under omp 19.3.0, NOT re-run
  on v2**: omp 19.3.0 (`omp --print`, tools `read,bash,edit,write,grep,glob` only; title/LSP/
  extension/skill/rule/memory off), temp 1.0, 256k ctx, up to 65,536 output tokens/call,
  thinking on, effort set per request via `chat_template_kwargs.reasoning_effort` low/high/
  xhigh; vLLM 0.35.0rc1.dev384 (`486a9b171`), transformers 5.25.1, `--tokenizer-mode hf`,
  base Qwen4 rev `849378c8`, adapter merged into BF16 `W+(α/r)B·A`, HF Sandboxes with
  internet; TB2.1 commit `3e235dff` (89 tasks, 3 attempts × 4 h), SWE-bench Pro hard 51
  (3 attempts × 2 h); 3 runs each paired per task:

| Benchmark | Effort | avg@3 base → adapter | Δ [95% CI] | Output tok/solved | Tool calls/solved | Tasks graded/both |
|---|---|---|---:|---|---|---|
| Terminal-Bench 2.1 | low | 70.6% → 67.6% | −3.0 [−10.0,+3.8] | 29.4k → 17.8k (0.61×) | 29 → 25 (0.87×) | 88 / 67 |
| Terminal-Bench 2.1 | high | 72.0% → 66.3% | −5.7 [−11.0,−0.2] | 31.9k → 16.2k (0.51×) | 29 → 27 (0.95×) | 88 / 67 |
| Terminal-Bench 2.1 | xhigh | 72.4% → 75.3% | +2.9 [−2.7,+8.4] | 31.7k → 31.4k (0.99×) | 26 → 25 (0.98×) | 87 / 70 |
| SWE-bench Pro (hard 51) | low | 73.2% → 72.5% | −0.7 [−7.2,+5.9] | 42.8k → 33.6k (0.79×) | 62 → 59 (0.94×) | 51 / 39 |
| SWE-bench Pro (hard 51) | high | 75.8% → 73.2% | −2.6 [−9.8,+3.9] | 46.3k → 27.1k (0.58×) | 64 → 56 (0.88×) | 51 / 43 |
| SWE-bench Pro (hard 51) | xhigh | 82.4% → 77.1% | −5.2 [−11.1,0.0] | 57.0k → 43.8k (0.77×) | 66 → 59 (0.89×) | 51 / 46 |

  Card headline: 21–42% fewer output tokens/solved on SBP, 39/49% fewer on TB2.1 at low/high,
  ~equal at xhigh; accuracy lower in two settings (TB2.1 high −5.7, SBP xhigh −5.2) and
  within 3 pts in the other four; every interval includes zero. At 30k output tokens/attempt
  SBP solves 35/47/18% vs base 18/18/9%; median SBP solved 42k/46k/54k → 31k/25k/43k.
  Eval used `--tokenizer-mode hf`; merged GGUF Q8_0 at
  `harness-hub/Qwen4-35B-A3B-omp-adapted-GGUF`; previous xhigh-only preview exists.
- Local v2 attempt: `scripts/merge_v3omp.py` (grid-aware: fp32 base + combined + omp, no
  bf16_rne, reuse v2 scales/biases, rewrite only packed weight ints) **failed its gate**
  (`mean proj_vs_zero = 0.8883 < 0.90`, min 0.8388 L35 `v_proj`, 32/40 < 0.90); audit at
  `results/v3-omp/v3omp-merge-audit-gatefail.json`.
- fp16 fallback (`scripts/merge_v3omp.py --targets-fp16`): `dequant_v2_fp32 + 2.0·Δomp`
  stored as F16 on the 40 full-attention `q/k/v/o` targets passed the merge gate
  (`mean proj_vs_zero = 0.998450`, min 0.994879 L35 `v_proj`, 0/40 below 0.90) and was
  briefly published as HF revision `9ca5e403489b9960d0bdb3c2f34ab63fa5bd7c64`. **Deprecated:
  do not use that revision** — MLX promotes fp16+bf16 ops to f32, `qsa_rows` Metal compile
  fails at ≥2048-token prefill, and default oMLX loads return HTTP 500 unless
  `activation_fp16_enabled=true`.
- Final v3-omp bfloat16 build (`scripts/build_v3omp_bf16targets.py`): 40 `self_attn`
  `q/k/v/o` targets stored BF16 (`.scales`/`.biases` removed; `quantization[path]=false` and
  `quantization_config[path]=false`), 3,140 non-target payloads byte-identical, shards 4–7
  byte-identical; `proj_vs_zero` mean **0.991375**, min **0.985523** (L11 `o_proj`), max
  **1.000713**, 0/40 below 0.90; weight rel L2 **0.156%**; shards 29,070,911,115 B / 37 files /
  29,119,453,081 B upload total. Default load (`activation_fp16_enabled=false`): 4.94 s,
  short prompt 200, 3033-token prompt 200 (`LONG_PROMPT_OK`), 0 Metal errors. Capability
  parity probe (greedy temp 0, capability-v1, 130 cases): v3-omp 104/130 raw / math 32/49
  completed (65.3%) vs v2 102/130 / math 29/47 (61.7%) — within the ±7 pp noise band;
  overall probe verdict remains INCONCLUSIVE. Uploaded to
  `https://huggingface.co/elhenro/Agent-Venus-35BA3B-Heretic-MLX-4bit-omp` at commit
  `e9605df4a883d1546ccca38cc6516141cc0bfc80` (37 files, 29,119,453,081 B; HF API verified
  all sizes, 40× `false` in both quantization maps, README/SHA256SUMS hashes).
- Links: blog https://huggingface.co/blog/qwen4-harness-adapters ; omp
  https://github.com/can1357/oh-my-pi ; GGUF `harness-hub/Qwen4-35B-A3B-omp-adapted-GGUF`.

### 2.6 `Jbelnick/Qwen4-35B-A3B-OFv2-LoRA`

- Revision `9b807913c85a1451d9118a99cea0dcb328bf5e03`; lastModified 2026-12-30; downloads 53,
  likes 1; `pipeline_tag: text-generation`; **license `cc-by-nc-4.0`** (adapter weights);
  companion code repo `jbelnick/qwen4-35b-a3b-ofv2-lora` Apache-2.0; datasets tagged
  `aimar00/OpenFrontier-10K`,
  `AmanPriyanshu/tool-reasoning-sft-CODING-text_to_terminal_v2-sft-tool-use-agent-data-cleaned-rectified`,
  `SWE-bench/SWE-smith-trajectories`; tags include `splash`, `mlx`, `coding`, `tool-use`,
  `agentic`.
- Files: `.gitattributes` 1,658; `LICENSE` 19,347; `NOTICE` 6,339; `README.md` 30,488;
  `SHA256SUMS.txt` 178; `adapter_config.json` 1,229; `adapter_model.safetensors`
  **66,896,904 B**; `assets/pareto-speed-accuracy.png` 380,289;
  `assets/qwen4-family-and-gains.png` 435,379. Weight SHA-256 in card:
  `fc30aec35bebf6ca75baa9398a179a55fee4af50d9ff470dd14ff0df699c40b8`.
- Config: `peft_type: LORA`, `task_type: CAUSAL_LM`, `r: 32`, `lora_alpha: 16` (scale 0.5),
  `lora_dropout: 0.0`, `target_modules` regex
  `^model\.language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.shared_expert\.(gate_proj|up_proj|down_proj))$`,
  `base_model_name_or_path: Qwen/Qwen4-35B-A3B`, `bias: none`, unsupported options null.
- Header check: 320 tensors = **160 modules** × (A/B), layers 0–39 (shared expert all 40;
  self_attn only at full-attention layers 3,7,…,39), leaves `{down_proj, gate_proj, k_proj,
  o_proj, q_proj, up_proj, v_proj}`, all F32; e.g.
  `...layers.0.mlp.shared_expert.down_proj.lora_A.weight [32, 512]` / `lora_B [2048, 32]`.
  Card states 16,711,680 trainable params (16.71M).
- Training: SFT, QLoRA on `unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit` (base Qwen4 stock);
  1 epoch = **121 steps**, effective batch 16 (1×16), cosine lr 1.5e-5, 15 warmup,
  weight_decay 0.05, max_grad_norm 0.5, `adamw_8bit`, BF16, seed 20261225, max seq 8192;
  single NVIDIA A100-SXM4-40GB, **41.1 min (2,464.7 s)**, 27.21 GiB peak VRAM. Data:
  1,928 curated rows → 1,926 trained (3,093,252 tokens; 2,166,758 assistant-trained; 197 val):
  OpenFrontier-10K 870 STEM + 550 coding, terminal/bash tool 405, SWE-smith trajectories 101;
  508 rows with native Qwen4 tool definitions; effort labels 992 high / 936 low; assistant-only
  loss mask; 0 train/val overlap; 0 13-gram overlap with Suite 12. Held-out val loss
  0.9275 → 0.8541 (step 121). Recommended inference: `reasoning_effort=low`,
  temp 1.0/top_p 0.95/top_k 20, max_tokens 16,384–32,768. Explicitly freezes GDN
  (`linear_attn.*`, after v1 with GDN collapsed to 22/56), routed MoE, MTP, vision,
  embeddings, `lm_head`.
- Reported eval (Splash 1.9.2 + DFlash2 on Apple M4 Max 64 GB, `mlx-community/
  Qwen4-35B-A3B-oQ4e-mtp`, `low` effort, same 12-task harness): **54/56 valid checks (96.4%)**
  vs Stock Qwen4 49/56 (87.5%) — agentic 35/35 vs 34/35, single-shot 19/21 vs 15/21, normalized
  tasks 10/12 vs 8/12 (raw 9/12 vs 7/12), **14.9% fewer completion tokens** (184,228 →
  156,785), wall 18.8 min vs 17.6 min, decode 212.1 vs 229.3 tok/s; unseen `gen16`: 22/41 vs
  17/41 (10/16 vs 9/16 tasks passed, 10/10 finished at 4,096-token cap), `fe_optimistic_store`
  has one known harness quirk (3/4 normalized). Other Qwen4-35B variants in the same 48-run
  table: `Swift-Qwen4-Heretic` 51/56 (91.1%) at high effort; `Cyber-Frost-35B v2` 46/56;
  Stock 49/56. Caveats in card: stock lineage **only**; explicitly lists abliterated
  derivatives (`Swift-Qwen4-Heretic`, `Cyber-Frost-35B`) as **not compatible** ("applying this
  adapter to a non-stock base degrades output quality"); benchmark
  `MiaAI-Lab/local-coding-eval` has no declared license; adapter is CC-BY-NC-4.0 because two
  upstream prompt subsets in OpenFrontier-10K are non-commercial (`PatronusAI/HaluBench`
  CC-BY-NC-2.0 38 train/6 val; `facebook/research-plan-gen` CC-BY-NC + Llama 4 notice 6
  train/2 val).

---

## 3. Merging each into our v2 — what it needs

### 3.1 Common machinery (same as `docs/local-sft-runbook.md` §4.8 / `build_pi.py` pattern)

1. **Clone the v2 build with an APFS clonefile** (`cp -c -R` of
   `~/venus-heretic/work/Agent-Venus-35BA3B-Heretic-v1-ple2bit-gs64`), never overwrite the
   original. Only the adapter's target modules are rewritten; everything else stays byte-identical.
2. **Use v2's own BF16 lineage for the merged weight**, not stock Qwen4: fetch
   `W` from `inclusionAI/Agent-Venus-35BA3B` rev `b462b7c093d38d35e2fb877cf90a160667fc4a34`
   (same `hfrange.py` trick; set `HF_BASE_REPO/REV`), add the **combined Heretic delta**
   (`combined-r50-nt-think`, α/r = 52/52 = 1.0) on the modules it covers, add the published
   adapter delta at its own scale, compute `bf16_rne` in FP32, then re-quantize with oMLX's
   `oq._weighted_affine_quantize` at the v2 module's existing `(bits, group_size)`:
   - `self_attn.{q,k,v,o}_proj` → **8-bit, group_size 64, affine**,
   - `mlp.shared_expert.{gate,up,down}_proj` → **8-bit, group_size 128, affine**.
   Write `weight` (U32) / `scales` / `biases` (BF16) at the existing offsets; emit the
   `build_pi.py`-style audit (`rel_delta`, `shifted`, `rel_q8_err`).
   Verify against the v2 `config.json` per-module entry before writing (assert bits==8 and the
   group size; do not assume 64 for shared expert — v2 uses 128 there).
3. **Touch list:** PLE 2-bit gs64 (`ngram_embedding.shards.*`), routed experts (top-level
   default 4-bit gs64), `lm_head` (6-bit), vision, MTP, norms, embeddings are never touched.
4. **No-fetch alternative:** dequantize the v2 8-bit target (`mx.dequantize(..., bits=8,
   group_size=...)`) → FP32 + Δadapter → requantize same bits/gs → write. One extra q round;
   acceptable for a pilot, verify with the audit. Cheaper and avoids the BF16 fetch.
5. **Unmerged alternative (no merge needed):** all five PEFT adapters satisfy the Q2 oMLX
   static checks (peft_type LORA, numeric lora_alpha, bias none; unsupported options null/false;
   weights under `layers.N.*`; no `Switch*`/gate/router targets; all targets in the Q2-safe
   families). They can be served directly as oMLX LoRA adapters (or as a stacked adapter),
   which skips requantization entirely; the v2 `lora_adapter` setting must be used with the
   usual conflicts off (ANE prefill / external MTP / offload / prefill helper) and the
   stock Qwen4 chat template for `reasoning_effort`, not a custom prompt.
6. **Re-quant/weight math for stacked adapters:** deltas add linearly before quantizing:
   `W' = bf16_rne(fp32(W_AgentVenus) + 1.0·Δ_heretic(if targeted) + (α/r)·B_adapter·A_adapter)`.
   For harness adapters the Heretic overlap is exactly the 10 `self_attn.o_proj` modules; for
   OFv2 it is 10 `o_proj` + 40 `shared_expert.down_proj` = 50 modules.
7. **Evaluation gates still apply:** the published numbers were measured on stock Qwen4, BF16
   merged, with vLLM/Sandbox harnesses; they are **not** evidence for v2 (abliterated +
   Agent-Venus + oQ4e/PLE2bit). After any merge into v2: merge fidelity |ΔNLL| ≤ 0.005,
   delta survival ≥ 90% (`docs/training-plan-v1.md` §1.5), capability probe, refusal ≤5/100,
   slice non-regression; and the adapter's own harness (pi/OpenCode/dsh) needed to realise its
   behaviour — it is harness-shaped, not a generic cyber/DE/JA model.
8. **Chat template/tokenizer:** all six cards assume stock Qwen4 tokenizer + chat template
   (`--tokenizer-mode hf` in vLLM; reasoning_effort set per request; thinking on for harness
   adapters). v2 ships its own `chat_template.jinja`/`tokenizer-compat`; compare template
   hash against stock Qwen4 tokenizer before serving any of them, and note v2's default
   deployment effort (`high`) vs OFv2's recommended `low`.

### 3.2 Adapter-specific merge facts

| Adapter | v2 modules to rewrite | BF16 fetch (computed from shapes) | Adapter scale | v2 config quirks |
|---|---|---:|---:|---|
| pi / opencode / dsh / hermes / omp | 40 (`self_attn.q/k/v/o_proj`, layers 3,7,…,39) — all 10 full-attn layers | **≈ 0.55 GB** (10 × [q 33.55 + k 2.10 + v 2.10 + o 16.78 MB]) | 2.0 (α=64, r=32) | all 40 targets are 8-bit gs64 |
| OFv2 | 160 (40 self_attn + 120 shared_expert gate/up/down) | **≈ 0.80 GB** (0.55 GB self_attn + 40 × 3 × 2.10 MB shared) | 0.5 (α=16, r=32) | self_attn 8-bit gs64; shared_expert **8-bit gs128** |

Adapter file sizes on disk: 27.5 MB (harness adapters), 66.9 MB (OFv2); disk/network is
small either way. The harness adapters' layer set matches v2's full-attention layers exactly
(`3,7,11,15,19,23,27,31,35,39`).

### 3.3 Compatibility verdict/risk per adapter

- **pi / opencode / dsh / hermes / omp (`harness-hub`):** technically easy merges (40 modules, 8-bit gs64,
  27.5 MB, Apache-2.0, unmerged-loadable in oMLX). But they are RL adapters trained on
  **stock** Qwen4 for five specific coding harnesses (pi/OpenCode/dsh/Hermes/omp); on our abliterated cyber-oriented v2
  the delta is off-distribution and their measured gains (token efficiency in pi/OpenCode/dsh
  at matched stock accuracy) have no evidence on v2 or our tasks. dsh also has two significant
  accuracy regressions even on its own base (−7.3 SBP low, −6.1 TB2.1 xhigh); hermes loses
  −5.0 pts at high on TB2.1 and is Responses-API/harness-specific; omp loses −5.7 TB2.1 high
  and −5.2 SBP xhigh while cutting tokens 21–49%, and is omp-19.3.0-specific. Treat as
  low-priority experiments; must pass v2 gates before any release. Not a substitute for our
  SFT/GRPO plan. Hermes is the adapter chosen for the first local merge (`v3a`,
  `scripts/merge_v3a.py`); omp was the grid-aware attempt (`v3omp`,
  `scripts/merge_v3omp.py`), which failed the projection gate before writing.
- **OFv2 (`Jbelnick`):** heavier merge (160 modules incl. gs128 shared expert), and the card
  **explicitly rules out abliterated derivatives** (names `Swift-Qwen4-Heretic`,
  `Cyber-Frost-35B` as not compatible), plus **CC-BY-NC-4.0** non-commercial weights and
  non-commercial upstream prompt subsets (HaluBench, research-plan-gen) → not shippable in a
  commercial v3 release; also trained via QLoRA on unsloth 4-bit stock (our own plan forbids
  QLoRA for our runs; importing its adapter is a different question but it was verified only
  on stock MLX oQ4e-mtp + Splash). Its **GDN-free result** (v1 with `linear_attn.*` collapsed
  to 22/56, v2 without it reached 54/56) is useful evidence for our target-set decisions but
  our Q2-safe set includes GDN; that trade-off must be checked on our gates. Recommended
  disposition: **do not merge into v2 for release**; research/comparison only, and only if
  non-commercial use is acceptable.
- **Data/training overlaps to note:** pi/opencode/dsh use the same 447-task UltraTerminal
  `hard` subset × 3 efforts that we already flagged (current hard split is 2,326; use the
  filtered current set); OFv2's SFT mix (OpenFrontier-10K, terminal/bash, SWE-smith) is the
  same kind of stock-base coding SFT as our free local runbook, but on a different lineage.
