# LoRA fine-tuning for Otomí normalization: notebook

**Question:** Can LoRA fine-tuning of Qwen3.5-0.8B on FST-synthesized normalization pairs (test set excluded), trained on a single RTX 3090, match or beat the published FST and ICL baselines for Otomí orthographic normalization on the fstvsicl 191-sentence test set?
**Branch:** experiment/oto-norm-peft

## Current direction
The study's main event has run and answers the question in the affirmative
(reading agreed in the probe-03 discussion): one mixed-direction LoRA on the
probe-01 decision-B pairs beats the untrained floor (3.5–6.2×), the published
FST (4.67–5.10 vs 6.08–20.27) and every published ICL system on all five
directions in completion mode, with chat mode matching it when sampled clean.
Probe 02's failure map described the *teacher*; the student escaped it — the
named INALI accent-hypercorrection ceiling did not bind (OTS→INALI 4.46 vs
FST 20.27), and the follow-up receipts show why: the adapter fits the
teacher's mapping exactly but smooths it at test time (matches the FST's own
outputs on 6–48% only). The conditional conflict-filtered INALI mix idea is
dormant (its trigger — probe 03 near the floor on INALI — did not fire). The
mechanism check (probe 04) ran and its reading is agreed: the student
selectively smooths the teacher's large systematic over-rewrites (the j↔h
class lands on gold) while copying its small residuals, and the á/í defect
probe 02 named never reaches the eval inputs.

**Closed 2026-12-01.** The answer is yes: LoRA on FST-synthesized pairs beats
the floor, the published FST and best ICL on all five directions, and the
mechanism is selective smoothing of the teacher's systematic over-rewrite
(STUDY.md Outcome; probes 01–04). The sweep/4B/per-direction and
parallel-corpus ideas remain open depth for any future re-opening.

**Promotion cycle** [_promotion_adapter-pipeline_2026-12-01](_promotion_adapter-pipeline_2026-12-01/README.md)
(2026-12-01): the whole batch rolled. Probes 01 and 03 are promoted in place
(`promoted/01-pair-synthesis/`, `promoted/03-lora-training/` — the pair recipe
and the adapter pipeline; reuse from those homes via `uv run --frozen python
<script>` with cwd = probe dir, rerun-verified byte-identical); probes 02 and
04 are retained (`retained/…`). `probes/` holds only `.gitkeep`, ready for new
questions. Generalizing the two promoted homes into a shared step waits for a
second consumer.

## Map

### Training data
The pairs the adapter learns from: which sentences survive exclusion, what the
The FST makes of them, whether each direction has enough signal, and which text
should supply the target spelling. Probe 01 established volume and quantified
the FST-vs-native ceiling; probe 02 settled the recipe question by measurement
— FST targets (B) win every norm, with the INALI decision hanging on the
mixing-conflict clause rather than on style.

- **[01 pair-synthesis](_promotion_adapter-pipeline_2026-12-01/promoted/01-pair-synthesis/README.md)** · promoted · rev 0 · `oto-norm-lora/01-r0`
  - **asked:** execute decision B — synthesize (FST→source, FST→target) pairs for all five directions from the elotl Otomí rows, drop every sentence that appears in the paper's test or support sets, and audit the result before any training: surviving counts per direction, share of pairs that actually change spelling, FST-vs-native agreement, example diffs.
  - **expected:** agent guess: ≈4.7k of 4,923 rows survive exclusion; OTS/OTQ-target sets mostly change surface, INALI-target sets built from Mezquital rows mostly do not; ≥1k usable non-identity pairs per direction.
  - **found:** method gate PASS 5/5 — non-identity pairs: OTS→INALI 3,802; OTS+OTQ→INALI 4,128 (distinct 8,494); OTS→OTQ 3,847; INALI→OTS 3,802; OTQ→OTS 3,847; 4,647 texts survive (199 matched the exclusion sets, 76 intra-corpus duplicates). Non-identity share 81.8–82.8% everywhere except the mixed direction (44.4%): its OTQ-source half is 93.0% identity — FST_OTQ ≈ FST_INALI. FST-vs-native sentence agreement: Mezquital vs FST_INALI 70.4% (2,255/3,204), Toluca/Edomex vs FST_OTS 25.8% (372/1,443). Diffs are systematic grapheme rewrites (j↔h, ts↔th, kj↔j class), matching py-elotl's documented behavior.
  - **means:** Decision B stands only where it must — every direction has enough real signal to train on, but the published FST row plus these agreement rates say the FST is a good teacher for OTS targets and a weak one for INALI targets, while the corpus's native Mezquital spelling is a plausible third candidate closer to gold INALI style. That asymmetry moves the recipe decision to a per-norm measurement ([probe 02](_promotion_adapter-pipeline_2026-12-01/retained/02-target-source-audit/README.md)); the identity-pair policy (down-weight ×0.1, mixed-direction OTQ half first) survives either recipe and belongs to the training probe. The success bar follows the recipe: beat the untrained floor everywhere; FST parity as upside; the GPT-4o bar only if native targets land on the INALI directions.

  The discussion (2026-11-30) reopened decision B toward option A on the INALI side; the probe itself ran as asked and its unplanned agreement measurement became its consequential output.
- **[02 target-source-audit](_promotion_adapter-pipeline_2026-12-01/retained/02-target-source-audit/README.md)** · evidence · rev 0 · `oto-norm-lora/02-r0`
  - **asked:** per target norm, decide FST targets vs corpus-native targets by measurement (option A reopening agreed in the probe-01 discussion): compare FST output and native spelling against test-set gold spelling style on character distributions, and measure the word-conflict rate of the mixed recipe; pre-registered criterion — adopt native iff native is closer to gold AND conflicts stay under 2%.
  - **expected:** evidence-based (published FST asymmetry + probe-01 agreement): A wins INALI-target directions, B wins OTS-target directions, OTQ stays all-B by construction (no native OTQ text exists).
  - **found:** criterion decides **B for all three norms**. JS-to-gold: FST 0.0111 vs native 0.0081 (INALI), FST 0.0124 vs native 0.122 (OTS), OTQ native has 0 rows. The INALI style condition favors native but the 3.17% word-conflict rate (>2% bar) rejects the mix; OTS is decisive B — native Toluca writes 0.0 j per 1k (gold 41.9, FST 45.4), h at 53.2 (gold 7.0), accents at ~7× gold. Diagnostic detail: FST_INALI hypercorrects á/í (5.2/5.4 per 1k vs gold 2.3/1.75) — the one teacher defect named by the audit.
  - **means:** Decision B is chosen on evidence, not elimination: probe 03's data plan is unchanged (probe-01 pairs, identity ×0.1). The audit leaves a failure map for probe 03 — an INALI-target shortfall has a named suspect (accent hypercorrection) and a named remedy (conflict-filtered native mix, INALI only); an OTS-target shortfall cannot blame teacher style, because FST_OTS tracks gold j/h closely. Option A is closed unless probe 03 shows the INALI shortfall.

  The user accepted the criterion's verdict as recorded (it was fixed before
  running, so post-hoc bar-shopping would weaken it); probe 03 opens with B.

### Adapter training
One mixed-direction LoRA on the decision-B pairs, then the five-direction
table. Probe 03 answered the question (reading agreed); probe 04 ran the
mechanism check on its outputs: the student selectively smooths the teacher's
large systematic over-rewrites (the j↔h class) while copying its small
residuals.

- **[03 lora-training](_promotion_adapter-pipeline_2026-12-01/promoted/03-lora-training/README.md)** · promoted · rev 0 · `oto-norm-lora/03-r0`
  - **asked:** the study's main event (agreed across rounds Q9/Q11/Q13): train ONE mixed-direction LoRA adapter (rank 16/alpha 32/LR 2e-4 defaults, sweep is a later idea) on the probe-01 decision-B pairs for all five directions, identity pairs down-weighted ×0.1 (deterministic 1-in-10 subsample), trained bare metal on `izta` in the uv env (`peft`/`trl`) from the shared-store `unsloth/Qwen3.5-0.8B` weights, 3 seeds. Training examples use the published **zero-shot** template as prompt (exact harness bytes — the training prompt is the eval prompt; ≤605 tokens) and " "+target as completion (space keeps the loss boundary on a token boundary). Then generate the 5 zero-shot directions (published prompt templates, temperature 0.2) in both completion and chat modes — plus the untrained base on the same prompts as a within-probe control — and score with the promoted harness. Completion mode is the trained model's native slot (prompt ends at the published `TARGET: [Your prediction here]` stub and the model completes it — training teaches exactly that continuation, which targets probe 01-parent's stub-echo failure directly); chat mode mirrors the untrained floor's protocol so the floor comparison stays same-protocol on both metrics. Success criterion: every direction's completion-mode WER beats the untrained few-shot floor (12.25–28.76), reported mean±sd over the 3 seeds; chat mode expected above completion (unseen container). Ambition line, not a criterion: FST-level (6.08/2.56) on OTS-target; INALI-target 10.78–20.27 with the accent hypercorrection expected as the limiter. Base weights reused from `/mnt/7ea6676a-0ff8-4bd5-9d9a-b8bbb20671cf/models/.cache/huggingface/hub` (no re-download; probe 03 corrects the "evicted" claim). Adapter checkpoints (~43 MB, above the 5 MB threshold) stay with the workflow on `izta` — committed to the probe folder's gitignored `adapters/`, SHA-256 checksums recorded in `adapters.sha256` — per SETUP's "run outputs stay with their workflow"; regenerable from the committed scripts.
  - **expected:** agent prior (STUDY.md) + probe 01-parent: LoRA recovers most of the gap from the floor (12.25–28.76) toward the FST band (6.08–20.27); OTS-target directions land near the FST's own level because the teacher tracks that gold closely (j rate 45.4 vs gold 41.9 per 1k); INALI-target directions land above the FST, limited by accent hypercorrection (á/í at ~2.3× gold rate); strict floor beat 5/5 in completion mode; chat mode 1–3 pp worse. All agent guesses except the named teacher defects.
  - **found:** criterion met 5/5 with room to spare — completion-mode WER (mean of seeds 0/1/2, sd ≤ 0.6): OTS→INALI **4.46**, mixed **3.51**, OTS→OTQ **5.10**, INALI→OTS **4.67**, OTQ→OTS **4.72** (CER 0.67–1.27). Floor beaten 3.5–6.2×; published FST beaten in all five (4.67 vs its best 6.08; its OTS→INALI 20.27 is worse than echoing the input, 18.90); best published ICL beaten in all five. Chat mode matches completion within 0.3 pp for seeds 0/2; seed 1's INALI→OTS chat run is an outlier (9.02) from 4/191 unprompted `INALI:`-label outputs the published cleaner can't strip. Base control: completion-mode WER 100 (raw stub is not the base's slot either — it emits chain-of-thought or re-echoes), chat mode reproduces the promoted floor (42–95 vs 45–101) — protocol confirmed. 20,262 examples, 3,801 steps × 3 seeds, ~76 min/seed on one 3090; adapters 10.8M params each, checksums in `adapters.sha256`; caveats on record (1/191 verbatim test-source overlap; temperature-0.2 single draws).
  - **means:** The study question answers yes: LoRA on FST-synthesized pairs doesn't just clear the floor, it outranks the teacher and every published system at 76 min × 3 of GPU and 42 MB of weights. The follow-up receipts (`leak_audit.txt`, `overfit_check.txt`) sharpen this: the adapter fits the teacher exactly (greedy replay reproduces 749/750 sampled training targets; loss ~3e-4, 100% token accuracy) yet at test time its outputs match the FST's own on only 6–48% per direction — a memorized-but-smoothed student, not a rule copier and not a parrot; the single train/eval leak (test row 140 via `tsunkua.csv:959`, whose raw text evades probe 01's raw-text exclusion by one character while its FST_inali/FST_otq outputs equal the row's INALI/OTQ cells) costs the adapter 0.03 pp WER, working against it. The probe-01/02 failure map bound the *teacher*, not the student: a distributional learner imitating the FST generalizes its rules more consistently than the FST's word-level round-trip applies them, and identity pairs teach where not to rewrite (loanwords) — where the rigid FST still pays (its OTS→INALI is worse than do-nothing). Probe 02's target-style-error ceiling doesn't transfer to the student; the named INALI limiter didn't bind, so the conditional conflict-filtered mix stays dormant. Single mixed-direction adapter and the completion/chat split both cost nothing. Remaining uncertainty: which mechanism carries the win (style-audit the adapter's own outputs vs gold), and whether closure is the right next step.

- **[04 adapter-style-audit](_promotion_adapter-pipeline_2026-12-01/retained/04-adapter-style-audit/README.md)** · evidence · rev 0 · `oto-norm-lora/04-r0`
  - **asked:** agreed in the probe-03 discussion: locate the mechanism of probe 03's win by running probe 02's character-style audit on the adapter's own outputs (probe 03's predictions, 5 directions × 3 seeds) over the same 191 eval inputs — JS-to-gold and per-1k diagnostic-grapheme rates, FST (re-applied locally) vs adapter vs gold, with probe 02's named á/í defect tracked explicitly. Descriptive check, no pass/fail bar.
  - **expected:** agent guess from probe 03's reading: if smoothing carries the win, the adapter sits closer to gold than the FST in every direction and the named á/í hypercorrection is damped in its INALI-target outputs.
  - **found:** smoothing confirmed and **selective**: JS-to-gold 11–100× lower for the adapter in all five directions (OTS→INALI 0.00019 vs 0.02109); on the teacher's dominant INALI defect — the wholesale j↔h rewrite (FST j 41.8 vs gold 9.5 per 1k) — the student lands on gold (j ~10.6–12.9, h 36–39 vs gold 39.9), carrying the 4.46-vs-20.27 win. But on OTS targets it **copies** the teacher's small residuals (j 46.5 vs gold 41.9; h 2.3 vs gold 7.0) and wins anyway via smoothed c/s/t; and probe 02's named á/í defect does not manifest on the eval inputs at all (FST 2.31/1.73 vs gold 2.33/1.75) — the expectation's named mechanism is a no-op; the real defect class is j↔h.
  - **means:** The win is selective smoothing of the teacher's large systematic over-rewrite (learning *when not to apply* the j→h rule), not a uniform pull to gold: the student stays a faithful copy of the teacher on its minor deviations. Probe 02's failure map holds only for the defects large enough to be systematic; the á/í line was a corpus-slice artifact that never reached the eval inputs. (Reading agreed with the user 12-01; closes probe 03's open mechanism question and the study.)

## Log
- 11-30 · 01 · probe started: pair synthesis + audit, CPU-only on `izta`; test criterion ≥1,000 non-identity pairs per direction
- 11-30 · 01 · completed: gate PASS 5/5 (3,802–4,128 non-identity pairs/direction); mixed direction's OTQ-source half 93% identity; FST-vs-native agreement 70.4% / 25.8% — ceiling quantified
- 11-30 · 01 · discussed: ceiling + published FST asymmetry reopen the target-source recipe toward option A (per-norm); bar = beat untrained floor everywhere, FST parity upside, GPT-4o only under A
- 11-30 · 01 · state evidence
- 11-30 · 02 · probe started: gold-style audit FST vs native per target norm + conflict rate; criterion pre-registered (native iff closer to gold AND conflicts <2%)
- 11-30 · 02 · completed: criterion decides B all three norms; INALI style favored native (JS 0.0081 vs 0.0111) but 3.17% conflict rejected the mix; FST accent hypercorrection named as the one teacher defect
- 11-30 · 02 · discussed: user accepted the criterion's verdict; state evidence
- 11-30 · 03 · probe started: scripts written; training set built (20,262 examples: 19,426 non-identity + 836 deterministic 1-in-10 identity subsample); train/generate smoke-tested on the `izta` GPU
- 11-30 · 03 · job submitted: 3-seed LoRA training + both-mode generation queued on `izta` (nohup pipeline, run.log)
- 11-30 · 03 · state: job snapshot + ssh monitoring/resume/collection commands recorded in the probe README (pipeline pid 3042693; ETA ≈ 17:15–17:30 local; session handoff to laptop via ssh)
- 11-30 · 03 · completed: criterion met 5/5 — completion-mode WER 3.51–5.10 (3 seeds, sd ≤ 0.6); floor beaten 3.5–6.2×, published FST and best ICL beaten in all five directions; chat mode matches completion (one seed-1 cleaning outlier); base control confirms protocol split
- 12-01 · 03 · analysis: leak_audit.py + overfit_check.py recorded — leak is exactly 1 test row (140) via corpus line 959 (FST output collides with its INALI/OTQ cells; raw text differs from ORIGIN by one character); adapter replays the teacher target there, excluding the row lowers INALI→OTS/OTQ→OTS WER by 0.03 pp; greedy replay reproduces 749/750 training targets (exact teacher fit) while test outputs match the FST on only 6–48% — overfitting-to-teacher confirmed, harmful overfitting not demonstrated
- 12-01 · 03 · discussed: user accepted the agent reading (memorized-but-smoothed student; teacher failure map bounded the teacher, not the student); next probe 04 = probe-02 style audit on adapter outputs, then close
- 12-01 · 04 · probe started: style audit of probe 03's adapter outputs vs local FST vs gold (probe-02 metrics, CPU-only on `izta`)
- 12-01 · 04 · completed: selective smoothing confirmed — adapter JS-to-gold 11–100× below FST in all 5 directions; j↔h over-rewrite smoothed onto gold (the 4.46-vs-20.27 win); OTS-target small residuals copied yet WER still better; named á/í defect absent test-side (expectation's named mechanism a no-op)
- 12-01 · 04 · discussed: user accepted the reading (selective smoothing of the teacher's large systematic over-rewrite, faithful copy on minor deviations; á/í was a corpus-slice artifact) — closes probe 03's open mechanism question
- 12-01 · 04 · state evidence
- 12-01 · — · study closed: question answered yes (probes 01–04; see STUDY.md Outcome)
- 12-01 · 01+03 · promotion adapter-pipeline: batch rolled (01/03 → promoted/, 02/04 → retained/, probes/ empty); reuse from cycle homes verified byte-identical (pair build + scoring); map refreshed with both tabs
- 11-30 · — · study opened; decision B recorded (ADR-0001); peft 0.22 + trl 1.19 added to the repo env by the user

## Ideas
- Conditional (from 02): if probe 03 lands near the untrained floor on INALI-target directions, run a conflict-filtered native mix for INALI targets only (native targets kept where native and FST agree, ~97% of words), not a wholesale option A.
- LoRA rank/alpha/learning-rate sweep once one trained line exists.
- Per-direction adapters if the mixed-direction model underperforms somewhere.
- Scale variant: Qwen3.5-4B (already in the `izta` hub store) once the 0.8B line exists.
- Desk-research: does a sentence-parallel multi-norm Otomí corpus exist outside the paper's own 201 (Bible/norm-commission material)? Would let a later probe replace FST targets and lift the ceiling.

## Lessons
- Exclusion against eval sets must key the **forms the model will actually
  train on** (here the synthesized FST outputs), not only the raw corpus text:
  the FST collapses near-duplicate texts onto identical standardized forms, so
  a raw text one character away from a test sentence can still inject that
  sentence's eval string into training (probe 03 leak audit, test row 140).

## Library
- [FSTs vs ICL: published Otomí normalization baselines](../library/fstvsicl-oto-baselines.md): Table 3 numbers to beat, target-norm-gold eval protocol, py-elotl normalizer behavior.

## Dead ends
(none yet)

## Drift log
- [01-pair-synthesis](_promotion_adapter-pipeline_2026-12-01/promoted/01-pair-synthesis/README.md): the FST-vs-native ceiling measurement, read against the published FST row, reopened the training-target recipe (decision B → per-norm A/B audit); the direction now waits on probe 02's verdict instead of assuming FST targets for every norm. Raised in the probe-01 discussion (user ask, 2026-11-30).
- [02-target-source-audit](_promotion_adapter-pipeline_2026-12-01/retained/02-target-source-audit/README.md): the audit settles the reopened recipe back to option B (FST targets) for every norm, now by measurement under the pre-registered criterion; the direction returns to its starting point with the excursion recorded, and carries one new named lever (FST accent hypercorrection → conditional conflict-filtered INALI mix).

## Spin-offs
(none)
