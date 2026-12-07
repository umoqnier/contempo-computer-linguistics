# Otomí normalization SLM baseline

## Question
Can a small Qwen3.5 language model — first untrained, then fine-tuned on a
single RTX 3090 — match or beat the published FST and ICL baselines for Otomí
orthographic normalization on the fstvsicl 191-sentence test set?

## Starting hypothesis
For the fine-tuned model: unknown.
For the untrained one (the agent's starting guess): Qwen/Qwen3.5-0.8B lands
worse than the published few-shot lines (WER 6.15–16.30 with 10 examples, at
70B/GPT scale) on most directions; how far a 0.8B model sits from those, and
whether it beats the py-elotl FST anywhere (best FST: WER 6.08 / CER 2.56 on
OTS-target directions), is unknown.
Open as unknown at the start: the fine-tuning pair source and size, the model
variants beyond 0.8B, and the success bar per direction.

## System
Qwen/Qwen3.5-0.8B (safetensors), run through the unsloth container on `izta`
(first generation, later fine-tuning). Inputs are the fstvsicl sentence sets at
commit `19913d7fcb256eba3512d3c4240a59f1ee40ff81` — the 191-sentence test set
and the 10-sentence support set — present locally at `data/fstvsicl/`, which
git does not track; regeneration and checksums are recorded in
`.science/SETUP.md`. Five directions, as published: OTS→INALI,
OTS+OTQ→INALI, OTS→OTQ, INALI→OTS, OTQ→OTS. Protocols: zero-shot and 10-shot
with the published prompt templates, temperature 0.2; scoring with HuggingFace
`evaluate` wer/cer as in the published `Evaluation.ipynb`. Baselines: Table 3
of the EMNLP 2025 Findings paper and the py-elotl 0.1.1 FST.

## What an answer looks like
A per-direction WER/CER table that places the SLM (untrained, then fine-tuned)
beside the FST row and the best published ICL row, with a stated
beat/match/miss per direction. The fine-tuned table settles the question; the
untrained table is the reference point under it.

## Constraints
Never train on `oto_test_set` sentences (the exclusion set is part of the
dataset definition, `SETUP.md`). Published protocol: temperature 0.2, the paper
prompt templates verbatim. Results reported as mean±variance over 3 seeds.
Figures via altair (Vega-Lite). Generation and fine-tuning on `izta` (unsloth
container); data-prep, fetching and scoring on the laptop (uv env). `data/`
stays out of git; push only when asked.

## Background
- [FSTs vs ICL: published Otomí normalization baselines](../library/fstvsicl-oto-baselines.md): the Table 3 numbers to beat, the published eval protocol (all directions scored against lowercased INALI gold), and how py-elotl normalizes.

## First probe
01-untrained-baseline: score the untrained Qwen3.5-0.8B zero-shot and 10-shot
on all five directions on `izta`, with the scoring harness first validated by
reproducing Table 3 from the published result files. It comes first because
every later fine-tuning probe moves from these scores, and because the prompt
port and the metric port must be trusted before our own numbers are.

## Ideas
- Fine-tune Qwen3.5-0.8B on (source, target) pairs synthesized with py-elotl from the elotl corpora (test set excluded), then rerun the five-direction table — the study's main event; the FST-imitation caveat (pairs are FST output) must be recorded in its plan.
- More Qwen3.5 sizes as variants once the 0.8B line exists (which sizes: open).
- Local rerun of the py-elotl 0.1.1 FST on all five directions, to check the published FST row at our pinned version.
- Data housekeeping: `data/` also holds a stray double-clone (`data/.git` whose tracked files are all deleted, beside `data/fstvsicl/`); confirm with the user before removing.
- Use `radiance` (llama.cpp HTTP) as an alternate inference route when `izta` is busy; check Tailscale peers first (`SETUP.md` caveat).

## Promoted
- `untrained-baseline`: [cycle](_promotion_untrained-baseline_2026-11-30/README.md); components: protocol/scoring-harness port (`protocol.py`, `validate_harness.py`), prompt build (`build_prompts.py`, `verify_templates.py`, `prompts/`), generation driver (`generate.py`, `run_record.sh`), scoring (`score_predictions.py`); source `01-untrained-baseline`; current home `_promotion_untrained-baseline_2026-11-30/promoted/01-untrained-baseline/`; limits: reuse by this study's next probes via the recorded run command; generalization into a shared home deferred until a second consumer appears; tags `oto-norm-slm-baseline/promotions/untrained-baseline-2026-11-30` (on `8113306`, covering the cycle commits `7308e57`+`8113306`) and `oto-norm-slm-baseline/01-r0` (retroactive, on `bfe8d47`), both applied 2026-11-30

## Outcome
(open)
