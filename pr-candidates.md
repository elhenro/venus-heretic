# PR candidates

Branch: `qwen4-fastpath-fixes` (off `upstream/main` `5883092a`, four commits, pushed to `elhenro/omlx`, no PR opened).

## P1 — Qwen4 context-copy drafts above the 16-row verify limit

- **Branch/commit:** `qwen4-fastpath-fixes` `39a63fe9a34899c4f377a607419aeb452b746568` (`fix(mtp): cap Qwen4 context-copy drafts at 16 verify rows`)
- **Problem:** Qwen4's row-exact verify kernels and fused attention assume at most 16 verify rows, but Qwen4 advertised a 512-row copy window. After a whole-copy accept, sampled/non-greedy context-copy could emit 63, 255, or 511 draft tokens, leaving the row-exact/fused path and creating a verify-cost cliff on repetitive copy prompts.
- **Fix:** cap Qwen4's `_omlx_mtp_wide_copy_rows` at 16 (at most 15 copied drafts plus the anchor row).
- **Test:** `tests/test_mlx_lm_mtp_patch.py::test_qwen4_sampled_context_copy_window_stays_within_row_exact_limit`; updated `test_whole_copies_widen_unless_greedy_rows_verify_alone`.
- **Needs real-model run:** No for correctness; optional real-model copy prompt for throughput confirmation.

## P2 — Router/gate errors abort requests instead of falling back

- **Branch/commit:** `qwen4-fastpath-fixes` `7b37d086c7fb62cbc2605c9a251e9c5fff4c3d96` (`fix(qwen4): guard router and gate failures with fallbacks`)
- **Problem:** In `patched_call` and `routed_verify_window`, gate/router projections, router logits, and routing ran outside the guarded `try`, so a router kernel/layout error propagated and aborted the request instead of falling back. The VLM `qwen35_moe_router` wrapper had no fallback `try` at all.
- **Fix:** move gate/router/routing/shared work inside the guarded blocks, return the composed original path on error, and add the missing VLM wrapper fallback.
- **Test:** `tests/test_qwen35_moe_routed_decode.py::test_router_error_falls_back_to_original`, `tests/test_qwen35_moe_verify_window.py::test_router_failure_falls_back_to_the_composed_verifier`, `tests/test_qwen35_moe_router.py::test_vlm_router_failure_falls_back_to_original`.
- **Needs real-model run:** No; synthetic bit-exact fallback tests cover the error path.

## P3 — Process-global failure latches disable fused paths for all models

- **Branch/commit:** `qwen4-fastpath-fixes` `df2ea4eb6835f8755f4e7cdb17aeaeca65790c88` (`fix(qwen4): scope fused-path failure latches to signatures and reset on load`)
- **Problem:** Module-level `_DISABLED` / `_WINDOW_DISABLED` / `_PROVEN` / `_WINDOW_PROVEN` flags in routed MoE, plus `attn_fused._DISABLED` and `qsa_fast._DECODE_SDPA_DISABLED`, were set on any exception and never reset. One bad request, shape, or model disabled fused kernels for every model in the process until restart.
- **Fix:** latch failures per plan/layout signature (like `_DECODE_SELECT_FAILED`), keep only manual kill switches global, and clear Qwen4 fused-path failure latches on model load/reload via `reset_qwen4_fast_path_failures()`.
- **Test:** `tests/test_qwen35_moe_routed_decode.py::test_failure_latches_only_failed_plan_signature` and existing failure-fallback tests; `tests/test_qwen4_hc_fused.py::test_transient_failure_latches_per_signature_and_resets`; full relevant suite passed.
- **Needs real-model run:** No for per-signature/reset logic; optional real reload to observe reset after a forced failure.

## P4 — `hc_fused` retries a failing kernel every token forever

- **Branch/commit:** `qwen4-fastpath-fixes` `df2ea4eb6835f8755f4e7cdb17aeaeca65790c88` (hc_fused portion of the failure-latch commit)
- **Problem:** `hc_fused` logged one failure via `_FAILURE_LOGGED` and returned `None`, but never latched the failure, so every decoder layer retried the failing fused kernel on every token (2 hyper-connections x 40 layers = 80 attempts per step).
- **Fix:** record failed layouts in `hc_fused._FAILED` by signature, log once, return `None` immediately for known-failed signatures, and expose `reset_failures()`.
- **Test:** `tests/test_qwen4_hc_fused.py::test_transient_failure_latches_per_signature_and_resets` (asserts one hook call across repeated calls, other signatures still fused, reset restores recovery).
- **Needs real-model run:** No; synthetic parity/failure tests cover it.

## P5 — `_call_backbone_captured` dropped the `sampled` flag

- **Branch/commit:** `qwen4-fastpath-fixes` `3ba945f1abc2a48012356dee433902cd29e3ff60` (`fix(qwen4): forward sampled flag through uncaptured verify backbone`)
- **Problem:** When no block-drafter layer captures were requested, `_call_backbone_captured` called `_call_backbone` without forwarding `sampled`. Sampled verify therefore still armed row-exact mode, so sampled multi-row verification was silently unreachable on capable GPUs.
- **Fix:** add `sampled` to `_call_backbone`, forward it through `_call_backbone_impl`, keep the `_call_backbone` seam for existing callers, and retain the row-exact gen-15 threshold with a regression test.
- **Test:** `tests/test_mlx_lm_mtp_patch.py::TestRowExactVerifyGate::test_row_exact_verify_arms_single_stream_only`; `tests/test_mlx_vlm_qwen4_exp_compat.py::test_gen15_sampled_verify_stays_row_exact`.
- **Needs real-model run:** No on gen 15 because the threshold stays row-exact; a real-model run on NAX or pre-gen-15 hardware is needed to observe sampled multi-row behavior.

## Do not propose

- **Decoder-layer compile (`qwen4-layer-compile`):** 40 backbone layers compiled, logits bit-exact, but only **0.9%** on the server path; not worth it.
- **Sampled multi-row verify at rows=2 on GPU gen 15:** real-model 8k interleaved test moved verify forward from **14.15 -> 16.14 ms/cycle** (decode **-1.48% ms/token**); rejected, gen-15 threshold kept row-exact.
- **`_TOPK_FOLD_MAX_ROWS=3`:** tuned on M5 Ultra; unknown on gen 15, so no change proposed.
- **Scheduler MTP queue drain:** design only; estimated **~0.2–0.6 ms/cycle**, touches handoff and cache rollback, not worth the risk without a measured target.
- **`attn_fused` dense decode off on `'s'`-class GPUs:** real gap, but needs an SDPA plan transcription for `'s'`; do not remove the guard without it.
