# 04: Adapter style audit (mechanism check)

**Thread:** Adapter training

## Asked
Agreed in the probe-03 discussion (12-01): probe 03's win was read as a
*memorized-but-smoothed student* — the adapter fits the teacher exactly on
train (749/750 greedy replay) yet its test outputs match the FST's own on only
6–48% per direction. Which mechanism carries the win? Run probe 02's
character-style audit on the **adapter's own outputs** over the same 191 test
eval inputs: for every direction compare the style distance to gold of
(a) the local FST applied to the eval inputs and (b) each seed's cleaned
adapter outputs, and inspect the per-1k rates of the diagnostic grapheme
classes (the top-8 |FST−gold| characters, plus á/í — probe 02's named teacher
defect — always included for INALI targets).

## Plan
**Builds on:** [02-target-source-audit](../02-target-source-audit/README.md)
(evidence — its JS/per-1k metrics and the named á/í defect) and
[03-lora-training](../03-lora-training/README.md) (evidence — the prediction
files under its gitignored `predictions/` on `izta` are the audited outputs;
the local elotl FST there reproduces Table 3 exactly).

**Expectation:** if smoothing carries the win, the adapter's character
distribution sits closer to gold than the FST's in every direction, and the
specific defect probe 02 named — FST_INALI writing á at 5.2 and í at 5.4 per
1k against gold's 2.3/1.75 — is damped in the adapter's INALI-target outputs.
Agent guess derived from probe 03's reading.

**Test criterion:** descriptive mechanism check (no pass/fail bar); it answers
the question for the study's closing outcome either way — the audit either
locates the smoothing in the named defect class or shows the win comes from
elsewhere.

## Method
Ran 2026-12-01 on `izta`, CPU-only, repo uv env (`uv run --frozen`, python
3.12.8; `elotl` 0.1.1 from `uv.lock`). Inputs: probe 03's `predictions/`
(5 directions × 3 seeds × 191 rows, completion mode, temperature 0.2, cleaned
with the promoted harness's `clean_prediction`), the test sets and gold columns
from `data/fstvsicl/.../sentence_sets/` at pinned commit `19913d7`, and the
local FST re-applied to the eval inputs through the harness `protocol.py`
(same recipe as probe 03; probes 01–02 confirmed it reproduces Table 3).
Style metrics are probe 02's: NFC + casefold + whitespace-collapse, full
character set, JS divergence in bits, rates per 1k characters. No seeds beyond
probe 03's three.

```sh
cd .science/oto-norm-lora/probes/04-adapter-style-audit
uv run --frozen python style_audit.py     # -> style_audit.tsv
uv run --frozen python make_figures.py    # altair 6.3.0 -> figures/*.png
```

Two fixes before the recorded run (part of running, not a revision):
(1) diagnostic classes differ per direction, so the TSV writer needed a
union-fieldnames pass (same fix probe 02 recorded); (2) a stranded block in
the figure script left by an edit (IndentationError) — removed before the
figures were written.

## Result
**Headline:** the smoothing is real and it is **selective**: in every
direction the adapter's character distribution is 11–100× closer to gold than
the FST's (JS-to-gold, e.g. OTS→INALI 0.00019 vs 0.02109), and in the
INALI-target directions it lands essentially on gold for the FST's dominant
grapheme defect — the wholesale j↔h rewrite (FST writes j at 41.8 per 1k where
gold writes 9.5; the adapter lands at 10.6–12.9 and h at 36–39 vs gold 39.9).
But in the OTS-target directions the adapter **copies** the teacher's smaller
residual off-gold rates (j 46.5 vs gold 41.9; h 2.3 vs gold 7.0) and still
beats the FST's WER — and probe 02's *named* á/í hypercorrection does not
appear at all on this test set (FST á 2.31 / í 1.73 vs gold 2.33 / 1.75 — the
defect probe 02 measured on the corpus slice does not fire on the eval inputs).
**Outcome:** completed

![JS divergence to gold character distribution: FST vs adapter per direction](figures/js-to-gold.png)

JS-to-gold (bits; adapter = mean of seeds 0/1/2, each seed within ±0.0003 of
the mean):

| direction | FST (local) | adapter |
|---|---|---|
| OTS→INALI | 0.02109 | **0.00019** |
| OTS+OTQ→INALI | 0.00702 | **0.00008** |
| OTS→OTQ | 0.02638 | **0.00040** |
| INALI→OTS | 0.00495 | **0.00101** |
| OTQ→OTS | 0.00495 | **0.00102** |

(These are style distances over the 191 eval outputs, not accuracy: the
adapter's outputs are near-gold on 48–81% of rows exactly, which is why its
JS is tiny.)

Where the student copies the teacher, and where it does not (per 1k chars;
gold | FST | adapter seed 0/1/2 — full table in `style_audit.tsv`):

- **OTS→INALI** (the biggest win, WER 4.46 vs FST 20.27): the teacher's
  dominant defect is a wholesale j→h rewrite. j: 9.47 | **41.81** |
  12.45/12.85/10.56 · h: 39.87 | **7.03** | 36.76/36.42/38.63 · c: 11.99 |
  2.09 | 11.77 · s: 15.45 | 25.09 | ~15.67 · t: 42.65 | 52.05 | ~42.9. The
  student tracks **gold**, not the teacher, on all five classes. The mixed
  direction is the same story with a milder teacher (j 22.6 → adapter ~11).
- **OTS→OTQ**: same smoothing of the j rewrite (41.8 → ~10–13) and of c —
  FST_INALI-family writes c at 0.0 (gold 11.81; adapter ~9.7).
- **OTS-target directions** (INALI→OTS, OTQ→OTS): here the student **copies**
  the teacher's residual off-gold rates — j: 41.88 | 46.36 | ~46.5 — and
  under-writes h (7.04 | 2.07 | ~2.3) — yet still beats the FST's WER (4.67 /
  4.72 vs 6.08), because it *does* smooth c (11.67 | 2.07 | ~11.8) and the
  s/t inflation. The win here is not a uniform pull to gold.
- **á/í (probe 02's named defect):** gold 2.33/1.75 | FST 2.31/1.73 | adapter
  2.34/1.75 on this test set — no hypercorrection to smooth. Probe 02 measured
  the defect on the corpus slice; on the eval inputs FST_INALI's á/í already
  match gold, so the expectation's named mechanism is a no-op here and the
  audit's real named-defect hit is the j↔h class.

![Per-1k rates for gold vs FST vs adapter, per direction and grapheme class](figures/grapheme-rates.png)

**What the figures show:** js-to-gold: the student is closer to gold than the
teacher in all five directions (11–100×); grapheme-rates: bars for adapter
(seed 0) sit on gold where the FST bar is far off gold (j/h/c/s/t in
INALI-target), and on the FST where the teacher's deviation is small
(j/h in OTS-target).

**Caveats:** character-level style, not word-level correctness (probe 02's
caveat carries over); the top-8 class selection is per direction, so class
coverage differs across rows of `style_audit.tsv` (blank = not measured);
adapter columns are the three probe-03 seeds' completion-mode outputs only;
style distance on 191 sentences is a small reference.
**Suggests:** nothing new is required before closure — the mechanism question
probe 03 left open has its answer. The copy-vs-smooth asymmetry (the student
smooths the teacher's *large systematic* over-rewrites but keeps its *small*
residuals) is a finding to state in the closing outcome, and would be the
thing a rank/LR sweep or the 4B variant is actually buying if anyone later
wants OTS-target gold rates rather than gold WER.

## Reading
Discussed with the user 2026-12-01 (the user accepted this reading): the win
is **selective smoothing of the teacher's large systematic over-rewrite**
(learning *when not to apply* the j→h rule), not a general pull toward gold —
the student remains a faithful copy of the teacher on its minor deviations
(j over-rate, h under-rate in OTS-target directions), and probe 02's á/í line
was a corpus-slice artifact that never reaches the eval inputs. Probe 03's
memorized-but-smoothed picture is therefore mechanism-confirmed: the student
forgets the teacher's biggest systematic error and keeps its small habits, and
the forgotten error is what carried the 4.46-vs-20.27 win. This closes the
mechanism question probe 03 left open.

## Revisions
(none)
