# Heretic v2 — PLE 2-bit gs64

Release notes for the Heretic v2 build.

- Format: oQ4e, 7 shards, **28.815 GB** (−6.4 GB vs v1); PLE ngram_embedding requantized 4-bit gs32 → 2-bit gs64 (128 shard bases).
- Corpus NLL **2.535119** (v1 2.535197, Δ −0.000078); OOD NLL **2.423485** vs v1 2.404187 (Δ +0.01930).
- Refusal **2/100** no-think (indices 37, 67); online spot hard indices 37/59/67 all refused, benign sensitive 0/10.
- MATH-50 **27/50**; IFEval **11/15**; German **8/10**; A3 **5/5**.
- Offline interleaved decode vs v1: 0k +0.12%; 32k +4.42%.
- Online: 8k **104.7** tok/s, 32k **71.2** tok/s, MTP accept 69.4%; 32k/64k needle found; vision Red.
- Frozen v1 and original checkpoint untouched; v2 entry loaded in oMLX at end.

Eval JSONs included in this folder (sanitized paths only; counts/indices/booleans; no harmful prompt or completion text).
