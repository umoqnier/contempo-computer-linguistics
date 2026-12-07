# Otomí normalization SLM baseline: notebook

**Question:** Can a small Qwen3.5 language model — first untrained, then fine-tuned on a single RTX 3090 — match or beat the published FST and ICL baselines for Otomí orthographic normalization on the fstvsicl 191-sentence test set?
**Branch:** feature/probe-baseline

## Current direction
The study opened on the untrained baseline. Probe 01 scores Qwen/Qwen3.5-0.8B (unsloth on `izta`) zero-shot and 10-shot on all five published directions, against Table 3 of the EMNLP 2025 FST-vs-ICL paper. The scoring harness is built and its gate is MET: 44/45 published cells reproduce within ±0.3 pp once gold is read as each direction's **target-norm** column (the committed `Evaluation.ipynb` hardcodes INALI gold — the published reading is target-norm; the library page is corrected). Prompts built and template-verified. **Probe 01 is complete:** generation ran on `izta` 2026-11-24 (5,730 outputs, 3 seeds, `unsloth/Qwen3.5-0.8B` in the host uv env), scored 2026-11-26 — the untrained model is behind the FST and every published ICL line in all 10 cells; few-shot reaches 12.25 WER on OTS+OTQ→INALI (CER 3.70, near the FST's 3.37 there). A large zero-shot failure mode is template-stub echoing (`[Your prediction here]` completed verbatim, scoring empty; 46% of zero-shot OTS→OTQ). Promotion cycle `untrained-baseline-2026-11-30` rolled probe 01 into [`_promotion_untrained-baseline_2026-11-30/promoted/01-untrained-baseline/](_promotion_untrained-baseline_2026-11-30/promoted/01-untrained-baseline/README.md)` — the harness, prompts, generation driver and scoring stay there as the working home; probe 02 imports them from that path (run command from the new home: `uv run --project ../../../.. python <script>`). `probes/` is empty; the next probe takes number 02. Next in the study: the fine-tuning probe. Open unknowns parked in **Ideas**: fine-tuning pair source and size, model variants beyond 0.8B, the per-direction success bar.

## Map

### Untrained baseline
The reference point for all fine-tuning work: what the small model does with no training, under the published protocols. Probe 01 opens the thread; it runs after the harness reproduces the published numbers.

- **[01 untrained-baseline](_promotion_untrained-baseline_2026-11-30/promoted/01-untrained-baseline/README.md)** · promoted · rev 0 · `oto-norm-slm-baseline/01-r0` (tag marks `bfe8d47` — probe 01's first-result commit)
  - **asked:** run normalization for Otomí without training — one question: what are the baseline scores. Load the 191 test sentences, run zero-shot and 10-shot, all 5 directions (OTS→INALI, OTS+OTQ→INALI, OTS→OTQ, INALI→OTS, OTQ→OTS). Inference on `izta` with Qwen/Qwen3.5-0.8B safetensors via unsloth; `data/fstvsicl` available locally.
  - **expected:** agent guess: zero-shot WER ≈ 25–45 and 10-shot ≈ 12–25 per direction, below the 70B/GPT few-shot lines (WER 6.15–16.30) and behind the FST (best 6.08/2.56); the exact position of a 0.8B model is unknown.
  - **found:** harness gate MET before any model ran: 44/45 Table 3 cells reproduced within ±0.3 pp (max Δ 0.10; the published FST file for the mixed direction does not exist). The published harness scores each direction against the **target norm's** gold column, not INALI-everywhere as the repo's `Evaluation.ipynb` hardcodes; that reading reproduces every cell. The two identical FST cells (6.08/2.56) are real: the FST's INALI→OTS and OTQ→OTS prediction files are byte-identical. Prompts built from verified templates (6 from the notebook, 4 from Appendix C, plus the recovered mixed source column). Generation complete (30 files × 191, seeds 0/1/2, ~82 min on the 3090): the untrained 0.8B model is **behind every published line in all 10 cells** — zero-shot WER 44.6–100.6, 10-shot 12.25–28.76; the FST beats it in all five directions. Big zero-shot failure mode: the model echoes the template's `[Your prediction here]` stub and stops (629/5,730 outputs, scoring empty; 46% of zero-shot OTS→OTQ → WER >100). 10-shot nearly kills the echo mode and halves WER; best cell 12.25/3.70 on OTS+OTQ→INALI, CER within 0.33 pp of the FST there.
  - **means:** [inference] every comparison this study reports is trustworthy against Table 3 on the same metric; the untrained Qwen numbers sit on identical footing. The OTS-target directions must be scored against OTS/OTQ gold — anyone reusing the repo's committed eval notebook for them gets wrong numbers. [inference] The untrained table is the floor the fine-tuning probe must move from: few-shot CER already near FST level where echo failures are rare suggests residual error is orthographic knowledge (trainable), while format failure argues for training on the exact prompted format; matching the FST's 6.08 on OTS-target directions is the concrete bar.

## Log
- 11-24 · — · study opened; library page `fstvsicl-oto-baselines` holds Table 3; `data/` (fstvsicl clone) stays out of git, regeneration in `SETUP.md`
- 11-24 · 01 · probe started: protocol ported from published notebooks + Appendix C prompts; plan agreed (3 seeds, temp 0.2, harness gate ±0.3 vs Table 3)
- 11-24 · 01 · harness gate MET (44/45 cells, max Δ 0.10); protocol reading corrected to target-norm gold; templates verified; 10 prompt files built; generation pending on `izta`
- 11-24 · 01 · `izta` unreachable from the laptop; run instructions handed to the user (`run_record.sh`)
- 11-24 · 01 · run simplified: the `unsloth` container wasn't started from this checkout (`/workspace/host` missing), so generation moves to the `izta` host in the uv env with `HF_HOME=$TETRA_SSD/models/.cache/huggingface` and model `unsloth/Qwen3.5-0.8B` from the local hub cache
- 11-24 · 01 · generation run on `izta` and completed (`GENERATION COMPLETE 2026-11-24T21:51:58-06:00`; 30/30 files × 191 rows; receipts: `gen_meta.json`, `generation.log`, `env_*`)
- 11-26 · 01 · scored + figured: untrained model behind FST and all published ICL lines in 10/10 cells; stub-echo failure mode documented; README Result/Reading written; next: fine-tuning probe
- 11-30 · 01 · promotion cycle `untrained-baseline-2026-11-30`: probe 01 rolled whole into `_promotion_…/promoted/` (state promoted); `protocol.py` repo-anchor depth fix; harness gate re-MET from the new home (44/45, max Δ 0.10, byte-identical table); `probes/` empty

## Ideas
- Fine-tune Qwen3.5-0.8B on py-elotl-synthesized pairs from the elotl corpora (test set excluded), then rerun the five-direction table; record the FST-imitation caveat in its plan.
- More Qwen3.5 sizes as variants once the 0.8B line exists (which sizes: open).
- Local rerun of the py-elotl 0.1.1 FST on all five directions, to check the published FST row at our pinned version.

- Use `radiance` (llama.cpp HTTP) as an alternate inference route when `izta` is busy; check Tailscale peers first (`SETUP.md` caveat).

## Lessons
- When reproducing published numbers, do not trust the eval code shipped beside the data as the published reading — gate the port against the paper's table cell-by-cell and let the data arbitrate which gold column was used (from probe 01 harness gate).

## Library
- [FSTs vs ICL: published Otomí normalization baselines](../library/fstvsicl-oto-baselines.md): Table 3 WER/CER per model × setting × direction; eval protocol (each direction scored against its target-norm gold, lowercased — corrected 2026-11-24 by probe 01's harness gate); py-elotl normalizer behavior.

## Dead ends
(none yet)

## Drift log
(no entries — the direction holds)

## Spin-offs
(none)
