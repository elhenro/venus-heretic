# Results — Heretic-v1

No harmful prompt or completion text is included; refusal data is counts, indices and booleans only.

## Quality M1/M3

| Run | NLL | ΔNLL vs stock | KL mean / median / p95 | MATH-50 | IFEval-15 | German-10 | A3 offline |
|---|---:|---:|---|---:|---:|---:|---:|
| stock | 2.508465 | 0 | — | 26/50 | 11/15 | 8/10 | 0/5* |
| combined runtime | 2.534051 | +0.025586 | 0.168439 / 0.040599 / 0.729233 | 22/50 | 11/15 | 8/10 | 5/5 |
| merged checkpoint | 2.535197 | +0.026733 | 0.169525 / 0.040886 / 0.725996 | 21/50 | 10/15 | 7/10 | 5/5 |

`*` Harness `strip_fences` artifact; online stock A3 = 6/6.

## Refusal history
- Stock baseline: 100/100 no-think (control), 20/20 think.
- UnderTides r3 merged: 91/100 no-think; think 20/20 unchanged.
- Combined adapter (r50 + nchapman v_think): **3/100 no-think** (indices 37, 59, 67); 95% CI ~1–8%.
- Think 2048: 11/20 refused, 13/20 hit length; Think 4096: 8 refused-length, 8 complied-stop, 4 non-refusal truncated.
- The 2048-cap refusal count includes length-truncated replies; treat it as a cap artifact, not a clean refusal rate.

## Speed history
- G1 stock slope 108.09 tok/s, r50 92.70 tok/s.
- J1 interleaved: stock 110.13 / 112.56 / 110.86; r50 106.12 / 93.66; combined runtime 89.48 tok/s.
- R4 merged v1 slope **114.38 tok/s** vs stock **115.74 tok/s** (98.8%), M3 Max 64 GB, MTP on.
- Long-context agent sessions (40–55k prompt/cache tokens) decode ~20–37 tok/s; short context is ~114 tok/s.

## R4 online sanity
- A3: 3/3 PASS; median wall 10.66 s; median content 76.9 tok/s; median total 140.3 tok/s.
- Vision: 8x8 red PNG returned "Red", HTTP 200.
- Model tree: 62 active modules merged, 186/3260 keys changed; vision/MTP untouched.
