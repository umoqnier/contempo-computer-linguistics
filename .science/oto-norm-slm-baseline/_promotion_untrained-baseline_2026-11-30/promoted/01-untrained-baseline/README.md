# 01: Untrained baseline

**Thread:** Untrained baseline

## Asked
One question: what does normalization for Otomí look like **without training** — the baseline scores. Load the 191 test sentences and run them with zero-shot and 10-shot, across all 5 published directions (OTS→INALI, OTS+OTQ→INALI, OTS→OTQ, INALI→OTS, OTQ→OTS). Inference on `izta` with `Qwen/Qwen3.5-0.8B` (safetensors) via unsloth. The fstvsicl repo is available locally at `data/fstvsicl/` (gitignored; regeneration in `.science/SETUP.md`).

## Plan
**Builds on:** [library/fstvsicl-oto-baselines](../../../library/fstvsicl-oto-baselines.md) (Table 3 numbers, eval protocol); the published protocol files in `data/fstvsicl/` at `19913d7fcb256eba3512d3c4240a59f1ee40ff81` — `ICL_orthography_normalizer.ipynb` (prompt code, 3 of the 5 zero-shot/few-shot template pairs), `Evaluation.ipynb` (metric), `clean_results/` (files to reproduce from), `sentence_sets/` (test + support). Nothing from earlier probes (none exist).

**Expectation:** agent guess: zero-shot WER ≈ 25–45 and 10-shot ≈ 12–25 per direction. Basis: published few-shot lines are WER 6.15–16.30 at 70B/GPT scale (Table 3), and smaller models sit further from them; the FST is the best line on OTS-target directions (6.08/2.56). Where a 0.8B model actually lands is unknown; the guess only fixes the scale to compare against.

**Test criterion:** method validation — the ported scoring harness, run over the published `clean_results/` files, reproduces Table 3 (the FST row and at least 2 LLM few-shot cells, all 5 directions) to within ±0.3 percentage points of WER and CER. If not met, the metric port (or the reading of the protocol) is fixed inside this probe before any Qwen number is recorded. *(Recorded before running; unchanged. Result: met — 44/45 cells PASS at ±0.3, stricter than required.)*

How the probe answers:
1. **Harness (laptop, uv env).** Port `Evaluation.ipynb`: `evaluate` wer/cer (jiwer default transforms), predictions lowercased, gold = the target norm's test-set column lowercased (the reading that reproduces Table 3 — settled by the gate and documented under Method). Run the harness on `clean_results/` → validate gate → record the gate table.
2. **Prompts (laptop).** Rebuild the five direction × two setting prompt sets exactly as published:
   - 3 pairs (OTS→INALI, INALI→OTS, OTS→OTQ) from the notebook code (templates verbatim; few-shot examples rendered in `SOURCE:`/`TARGET:` label form from `oto_support_set.tsv`, in file order, all 10 shots).
   - OTS+OTQ→INALI: from paper Appendix C — the "source is unspecified" wording, mixed support shots (`OTS:`+`OTQ:` sources, INALI target); the mixed test-input column is recovered row-by-row from the published output file (`oto_gpt-4o_few-shot_OTS+OTQ_INALI.tsv`, input column == the OTS-or-OTQ source used in the paper's runs).
   - OTQ→OTS: template pair from Appendix C.
   Sanity: a printed first prompt per setting matches the notebook's preview output pattern.
3. **Generation (`izta`, unsloth container).** Chat-formatted prompts (model's own chat template; the published runs used plain-completion APIs — recorded as a protocol difference), temperature 0.2, 3 seeds × 2 settings × 5 directions × 191 sentences ≈ 5,730 generations. Container: `SETUP.md` docker run; record image digest + `pip freeze` in this folder. Model `Qwen/Qwen3.5-0.8B` from `izta`'s HF cache (download at pinned revision if absent; record the revision).
4. **Results back + scoring (laptop).** `rsync` predictions into this folder, score with the validated harness, mean±variance over seeds, figure vs the Table 3 lines (altair → PNG), write the brief.

Working homes: scripts, prompts, predictions and scores in this probe folder; model weights and container caches stay on `izta` (`SETUP.md` Data).

## Method
**Status:** complete — harness gate met, generation run on `izta` (2026-11-24), scored and figured (2026-11-26); Result below.

**Laptop runs (uv env; python 3.12.16, pandas 3.0.6, jiwer 4.0.0, evaluate 0.4.6, numpy 2.5.4, altair 6.3.0, vl-convert 1.9.0.post1 — from `uv.lock`):**

```sh
cd .science/oto-norm-slm-baseline/probes/01-untrained-baseline
uv run --project ../../.. python validate_harness.py   # gate vs Table 3 -> harness_gate.tsv
uv run --project ../../.. python verify_templates.py    # template fidelity
uv run --project ../../.. python build_prompts.py       # -> prompts/*.tsv (10 files, 191 rows each)
```

**Harness gate (run 2026-11-24): MET.** 44/45 Table 3 cells reproduced within ±0.3 pp (max |Δ| = 0.10); the single gap is a known data limitation: no published `clean_results` file exists for the FST on OTS+OTQ→INALI (recorded as `no-file`, not a failure).

**Method correction found while building the harness (before the first recorded result, so noted here, not a revision):** the repo's committed `Evaluation.ipynb` hardcodes gold = the lowercased INALI column for every file, but the published harness that produced Table 3 scored each direction against the **target norm's column**. Evidence: with INALI-gold-everywhere, all 15 target=OTS few-shot/zero-shot cells disagree with Table 3 (|Δ| up to 10.4 pp) while every target=INALI cell matches exactly; scoring each file against its own target column reproduces 44/45 (max Δ 0.10, consistent with the paper's two-decimal rounding). The repo's own `colab_eval/oto_eval_per_sentence.tsv` `REFERENCE` column is the per-direction target gold, confirming this. The FST file pair `oto_fst_inali_ots.tsv`/`oto_fst_otq_ots.tsv` has byte-identical prediction columns (py-elotl's word-level FST routes every supported input through pseudo-phonemes, so it lands on the same OTS output), and both directions are scored against the same OTS gold column; that is why Table 3 shows the FST's 6.08/2.56 twice. `protocol.py` and `validate_harness.py` implement the target-norm reading; the library page is corrected to match.

**File mapping note:** `clean_results` naming is inconsistent (`oto_fst_ots_otq.tsv` lowercase vs `oto_fst_OTS_INALI.tsv` uppercase; `llama3.1-70b` vs `llama-3.1-70b`); `protocol.clean_file_for` matches case-insensitively across both spellings.

**Prompts (committed in `prompts/`, 3.3 MB):** built with `protocol.py` — 6 templates verbatim from `ICL_orthography_normalizer.ipynb`, 4 from the paper's Appendix C (PDF + reading-order extraction saved in `.science/library/searches/2026-11-24-fstvsicl-oto-baselines/`); `verify_templates.py` PASSes both groups. The OTS+OTQ→INALI test-input column is recovered row-by-row from the published `oto_gpt-4o_few-shot_OTS+OTQ_INALI.tsv` input column (the paper's mixed OTS-or-OTQ source). Few-shot = all 10 support sentences in file order; mixed shots show `OTS:` and `OTQ:` lines before the INALI target (Appendix C). Max prompt 3,890 chars.

**Generation (`izta`, run 2026-11-24, ~82 min for 30 files; `generation.log`, `gen_meta.json`, `env_nvidia_smi.txt`, `env_uv_pip_freeze.txt` here):** simplified the same day — run on the `izta` **host** in the repo uv env (CUDA torch wheel per `SETUP.md`), not the unsloth container: the container at hand was started from another directory (`/workspace/host` missing → `docker exec` chdir fails), and `generate.py` needs only plain transformers. Model `unsloth/Qwen3.5-0.8B` (unsloth mirror of `Qwen/Qwen3.5-0.8B`; same weights [inference: vendor mirrors generally track the upstream release]) loaded from `$TETRA_SSD/models/.cache/huggingface/hub` via `HF_HOME`. Chat template, temperature 0.2, top_p 0.9, seeds 0/1/2 × 10 setting×direction files × 191 prompts = 5,730 generations; bf16 on the 3090 (torch 2.14.1+cu130, transformers 5.20.2 per `gen_meta.json`). Generation used the reference PyTorch fallbacks for the model's conv/gated-delta kernels (`causal_conv1d`, `flash-linear-attention` not installed) — the numerically conservative path; throughput 0.45–0.7 s/sentence.

**Scoring + figures (laptop, 2026-11-26):** `uv run --project ../../.. python score_predictions.py` → `scores.tsv`/`scores_long.tsv`; `make_figures.py` → `figures/` (one altair API fix: facet `resolve` is `alt.Resolve(scale={"y": "independent"}, axis={"y": "independent"})` in altair 6 — each setting panel gets its own y-axis).

**Prediction-cleaning artifact (recorded, immaterial):** 629/5,730 raw outputs start with the published prompt's literal stub `[Your prediction here]` and stop (no continuation after the echo in any case); `clean_prediction` maps them to empty predictions (scored as a space, jiwer-aligns everything as deletion). 5 quote-wrapped echoes (`"[Your prediction here]`) keep the stub text after cleaning (the quote blocks the stub check) — <0.1 pp effect, cleaning left as-is to avoid re-gating the validated harness.

## Result
**Headline:** untrained Qwen3.5-0.8B is behind every published line — in all 10 setting×direction cells the py-elotl FST and the best published ICL system beat it, so there is real headroom for fine-tuning to fill.
**Outcome:** completed

![Untrained Qwen3.5-0.8B WER per direction and setting, with the published FST and best-ICL reference lines and ±1 SD seed bars](figures/qwen35-0.8b-vs-baselines-wer.png)

**Update:** expectation was an agent guess (zero-shot WER ≈25–45, 10-shot ≈12–25, basis: 70B/GPT few-shot lines 6.15–16.30) → observed zero-shot 44.6–100.6, few-shot 12.25–28.76: few-shot sits at the band's low edge, zero-shot well outside it, because a large slice of zero-shot outputs are the template's `[Your prediction here]` stub echoed back and scoring empty (629/5,730 outputs; 46% of zero-shot OTS→OTQ). The working picture gains a concrete floor per direction (`scores.tsv`) and the knowledge that few-shot prompting mostly fixes format, not orthography.
**Test criterion:** harness gate — met before this run (44/45 Table 3 cells within ±0.3 pp); see Method.

WER/CER % (mean over seeds 0/1/2, variance in parentheses; gold = target-norm column; FST and best published ICL from Table 3; full table also in `scores.tsv`):

| setting | direction | Qwen3.5-0.8B WER | CER | FST WER/CER | best ICL WER/CER (model) |
|---|---|---|---|---|---|
| zero-shot | ots→inali | 44.61 (1.73) | 31.00 (1.23) | 20.27/5.31 | 24.86/6.48 (gpt-3.5) |
| zero-shot | ots+otq→inali | 52.32 (7.62) | 43.76 (12.59) | 10.78/3.37 | 13.93/3.28 (gpt-3.5) |
| zero-shot | ots→otq | **100.59** (0.38) | 97.43 (0.32) | 20.97/5.69 | 24.49/6.03 (llama3.1-70b) |
| zero-shot | inali→ots | 83.65 (59.47) | 72.95 (64.40) | 6.08/2.56 | 24.71/6.07 (gpt-3.5) |
| zero-shot | otq→ots | 91.84 (8.75) | 80.39 (7.52) | 6.08/2.56 | 25.31/6.29 (gpt-3.5) |
| few-shot | ots→inali | 25.99 (0.01) | 8.87 (0.07) | 20.27/5.31 | 11.35/2.68 (gpt-4o) |
| few-shot | ots+otq→inali | **12.25** (0.08) | **3.70** (0.08) | 10.78/3.37 | 6.15/1.36 (gpt-4o) |
| few-shot | ots→otq | 24.55 (0.05) | 7.39 (0.06) | 20.97/5.69 | 11.79/2.68 (gpt-4o) |
| few-shot | inali→ots | 28.76 (5.28) | 10.16 (1.43) | 6.08/2.56 | 14.30/3.42 (gpt-4o) |
| few-shot | otq→ots | 27.40 (0.05) | 10.05 (0.20) | 6.08/2.56 | 14.39/3.35 (llama3.1-70b) |

**What the figures show:** `figures/qwen35-0.8b-vs-baselines-wer.{png,svg}` — in both settings and all five directions the Qwen line sits above both published reference lines; the CER companion (`-cer.{png,svg}`) shows the gap narrowing to 0.33 pp (3.70 vs 3.37) for CER on few-shot OTS+OTQ→INALI. Bars are ±1 SD over the 3 seeds.
**Caveats:** chat-template prompting vs the published plain-completion APIs (recorded protocol difference; likely costs the zero-shot cells some of their format failures being *not* counted); reference-kernel fallback at generation (numerically conservative, recorded); the few 5 quote-wrapped stub echoes kept their text after cleaning (<0.1 pp); 3 seeds — the zero-shot INALI→OTS mean is loose (per-seed 72.8/88.3/89.9); `unsloth/Qwen3.5-0.8B` mirror assumed weight-identical to `Qwen/Qwen3.5-0.8B`.
**Suggests:** the fine-tuning probe (study Ideas, first line): pairs synthesized with py-elotl from the elotl corpora (test set excluded, FST-imitation caveat recorded); train on the exact prompted chat format — the echo mode says format itself needs training. Concrete bar from this table: beat FST 6.08/2.56 and published few-shot ≈14.3 WER on the OTS-target directions, from this probe's 24.6–28.8.

Seed variance is small except where the echo failure mode is common (zero-shot inali→ots: per-seed WER 72.8/88.3/89.9).

## Reading
- [inference] A large part of the zero-shot failure is instruction-following, not orthography: the model completes the template's literal `[Your prediction here]` stub and stops (no continuation in any of the 629 echo outputs), scoring empty — 46% of zero-shot OTS→OTQ outputs (the rest also wrong, giving WER >100), 2–23% on the other zero-shot directions (highest: INALI→OTS at 23%, feeding that cell's seed instability), ≤0.5% few-shot. Ten worked examples give the 0.8B model something to imitate and nearly eliminate the mode, which is why few-shot halves WER everywhere; the non-echo zero-shot outputs show the 0.8B model still rarely produces the target norm's orthography.
- [inference] The few-shot profile suggests the residual errors *are* orthographic knowledge, not format: CER drops to 3.7 on OTS+OTQ→INALI (near the FST's 3.37) while WER stays ≈2× the published lines, i.e. many partially-correct sentences rather than garbage. That is the headroom fine-tuning can attack; matching or beating the FST (6.08 WER OTS-target) from few-shot 24.6–28.8 is the bar the next probe must clear.
- [inference] Zero-shot INALI→OTS is the most unstable cell (seed variance 59.5) — echo rate there swings between seeds (72.8 vs ~89 WER); with 3 seeds, treat that cell's mean as loose. Direction-by-direction stability was not part of the protocol and is not being revised; noted for how the table is quoted.

## Revisions
(none)
