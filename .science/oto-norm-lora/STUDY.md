# LoRA fine-tuning for Otomí normalization

## Question
Can LoRA fine-tuning of Qwen3.5-0.8B on FST-synthesized normalization pairs
(test set excluded), trained on a single RTX 3090, match or beat the published
FST and ICL baselines for Otomí orthographic normalization on the fstvsicl
191-sentence test set?

## Starting hypothesis
Unknown for the trained model. Agent prior: PEFT recovers most of the gap to
the untrained few-shot floor (WER 12.25–28.76) — oto-norm-slm-baseline probe 01
showed the residual failures are format/echo failures, which training on the
prompted format can fix. Matching the FST (6.08/2.56) on the OTS-target
directions is plausible because the training labels ARE FST output; reaching
the GPT-4o few-shot line (6.15/1.36) on the INALI-target directions is a reach
under pure FST imitation — a known ceiling risk, not a surprise result.

## System
Qwen3.5-0.8B via the unsloth mirror `unsloth/Qwen3.5-0.8B` from the HF hub
store `/mnt/7ea6676a-0ff8-4bd5-9d9a-b8bbb20671cf/models/.cache/huggingface/hub`
on `izta` (the 0.8B weight blobs were evicted since probe 01; re-download
expected and recorded). Training and inference run **bare metal on `izta`** in
the repo uv env with `peft` 0.22 + `trl` 1.19 — no unsloth container; unsloth
is only the model source. Training pairs: Otomí sentences from the elotl 0.1.1
corpus (`corpora/tsunkua.csv`, 4,923 rows), both sides produced by the py-elotl
FST (source-norm form, target-norm form) — decision B, see Constraints.
Exclusion: any sentence matching any cell of the paper's 191-sentence test set
or 10-sentence support set is dropped (the exclusion set is part of the dataset
definition). Evaluation reuses the `oto-norm-slm-baseline` promoted harness
(protocols, prompts, scoring, target-norm gold), temperature 0.2, 3 seeds,
mean±variance, five directions.

## What an answer looks like
A per-direction WER/CER table for the LoRA model beside the FST row, the best
published ICL row, and the untrained floor, with a stated beat/match/miss per
direction. Minimum movement: every cell beats the untrained few-shot floor.
Ambition: FST-level on OTS-target, GPT-4o-few-shot-level on INALI-target.

## Constraints
- Never train on test-set or support-set sentences (exclusion by matched text
  against every column of both sets).
- **Decision B (agreed 2026-11-30):** training targets are FST output only;
  native human spellings are not used as targets. The corpus has no sentence
  that appears in two norms (verified: one Otomí text per row; only 48 Spanish
  sources have >1 Otomí text, all same-dialect duplicates), so the FST is the
  only available pair producer. Consequence on record: the labels inherit the
  FST's errors; the model imitates the FST, and the published GPT-4o few-shot
  numbers set a bar the FST itself misses on INALI-target directions. Probe 01
  measures FST-vs-native agreement so the ceiling is quantified, not assumed.
- Published protocol: prompt templates verbatim, temperature 0.2; 3 seeds,
  mean±variance; figures via altair.
- GPU and docker/socket access need user authorization (agent sandbox cannot
  see the GPU). Heavy outputs stay out of git; model checkpoints stay in the
  `izta` hub store with checksums recorded in the probe.

## Background
- [FSTs vs ICL: published Otomí normalization baselines](../library/fstvsicl-oto-baselines.md): Table 3 numbers to beat, target-norm-gold eval protocol, py-elotl normalizer behavior.
- [oto-norm-slm-baseline notebook](../oto-norm-slm-baseline/NOTEBOOK.md): the untrained floor per direction and the promoted harness this study's probes build on.

## First probe
01-pair-synthesis: run the pair recipe on the elotl Otomí rows (test+support
excluded, both sides FST) for all five directions and audit the result without
training — surviving counts, share of pairs whose surface actually changes,
FST-vs-native agreement per norm family, example diffs. It comes first because
probe 02's GPU time is only worth spending if the pair sets have enough
trainable signal in the right shape.

## Ideas
- LoRA rank/alpha/learning-rate sweep once one trained line exists.
- Per-direction adapters if the mixed-direction model underperforms somewhere.
- Scale variant: Qwen3.5-4B (already in the `izta` hub store) once the 0.8B line exists.
- Desk-research: does a sentence-parallel multi-norm Otomí corpus exist outside the paper's own 201 (Bible/norm-commission material)? Would let a later probe replace FST targets and lift the ceiling.

## Promoted
- `adapter-pipeline`: [cycle](_promotion_adapter-pipeline_2026-12-01/README.md); components pair recipe (build_and_audit_pairs.py + pairs.tsv) and adapter pipeline (build_training_set/train_lora/generate_predictions/score + leak/overfit audits), from 01-pair-synthesis and 03-lora-training; homes `_promotion_adapter-pipeline_2026-12-01/promoted/01-pair-synthesis/` and `…/promoted/03-lora-training/` (reuse in place; shared-home generalization waits for a second consumer); limits rerun-verified byte-identical for the pair build and scoring from the new homes — no GPU rerun; adapters/predictions stay gitignored with the workflow; 02/04 retained as evidence; tag `oto-norm-lora/promotions/adapter-pipeline-2026-12-01`

## Outcome
**Yes** (closed 2026-12-01). One mixed-direction LoRA adapter on Qwen3.5-0.8B
(10.8M params, 76 min × 3 seeds on one RTX 3090, bare metal on `izta`),
trained on FST-synthesized pairs with test+support excluded, beats the
untrained few-shot floor by 3.5–6.2×, the published FST, and every published
ICL system on **all five** directions of the fstvsicl 191-sentence test set
(completion-mode WER mean over seeds: 4.46 / 3.51 / 5.10 / 4.67 / 4.72 vs FST
20.27 / 10.78 / 20.97 / 6.08 / 6.08 and floor 25.99 / 12.25 / 24.55 / 28.76 /
27.40); chat mode matches completion when sampled clean. The starting
hypothesis's ceiling risk did not bind: the FST's failure map (probe 02)
bounded the *teacher*, not the student — probe 04 showed the adapter
selectively smooths the teacher's large systematic over-rewrite (the j↔h
class lands on gold rates) while faithfully copying its small residuals, so a
memorized FST-imitating student generalizes better than the FST itself.
Behind this: probes 01 (pair synthesis + exclusion + FST-vs-native ceiling),
02 (target-source criterion → decision B by measurement), 03 (the five-
direction table, + leak and overfit audits), 04 (mechanism check). Optional
depth (rank/LR sweep, 4B, per-direction adapters, parallel-corpus targets)
was declined and stays in the notebook Ideas.
