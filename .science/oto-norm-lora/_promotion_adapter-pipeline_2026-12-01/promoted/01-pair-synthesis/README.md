# 01: Pair synthesis and audit

**Thread:** Training data

## Asked
Execute decision B (ADR-0001, agreed 2026-11-30): synthesize the training pairs
for all five published directions from the elotl Otomí corpus — both sides FST
output, source-norm form and target-norm form — dropping every sentence that
appears in the paper's data (the 191-sentence test set and 10-sentence support
set, matched against any of their columns). Audit the result **before any
training**: surviving counts per direction, share of pairs whose surface
actually changes, FST-vs-native agreement per norm family, example diffs. This
answers "is there enough trainable signal, in the right shape?" before probe 02
spends GPU time or re-downloads weights.

## Plan
**Builds on:** [oto-norm-slm-baseline/01-untrained-baseline](../../oto-norm-slm-baseline/_promotion_untrained-baseline_2026-11-30/promoted/01-untrained-baseline/README.md) (direction list, protocol reading); the library page [fstvsicl-oto-baselines](../../../library/fstvsicl-oto-baselines.md) (elotl `Normalizer` interface, sentence sets); `elotl` 0.1.1 `corpora/tsunkua.csv` (4,923 Otomí rows); `data/fstvsicl/normalization/sentence_sets/` at the pinned commit `19913d7` (exclusion source). No earlier probe in this study.

**Expectation:** agent guess: ≈4.7k of 4,923 rows survive exclusion (the 191
test and 10 support sentences appear verbatim in the corpus — measured earlier:
184 test sentences via the ORIGIN column, 10/10 support via ORIGIN or a norm
column); OTS/OTQ-target sets mostly change surface, INALI-target sets built
from Mezquital rows mostly do not; ≥1k usable non-identity pairs per direction.

**Test criterion:** method gate for probe 02 — every direction yields ≥1,000
distinct non-identity pairs after exclusion. A direction below the bar goes
back to the table before any training (options then on record: per-direction
reweighting, source augmentation, revisiting decision B).

How the probe answers:
1. `build_and_audit_pairs.py` (uv env, CPU, on `izta`): load the exclusion
   strings from both sentence-set TSVs (all columns except index/rank/SOURCE,
   casefolded + whitespace-collapsed); load the Otomí rows of
   `corpora/tsunkua.csv` (language label starting `Otom`); drop excluded and
   duplicate texts; for each surviving text compute `FST_ots`, `FST_inali`,
   `FST_otq` with elotl 0.1.1 `Normalizer`; emit `pairs.tsv` with one row per
   (direction, source form, target form) — the mixed OTS+OTQ→INALI direction
   contributes both source forms; audit into `audit.tsv`: per direction the
   pair count, distinct count and non-identity share, and FST-vs-native
   agreement per provenance group (Mezquital rows vs `FST_inali`, Toluca/Edomex
   rows vs `FST_ots`) — the decision-B ceiling measurement.
2. `make_figures.py` (altair → PNG): non-identity pair count per direction with
   the ≥1,000 criterion as a reference line.
3. Spot-check: print sample diffs per direction into `method` notes; check a
   handful of FST outputs against py-elotl's documented behavior (word-level,
   failures return the word unchanged).

Assumption recorded up front: the corpus language labels are treated as
norm-family hints only (Mezquital ≈ INALI-family, Toluca/Edomex ≈ OTS-family)
for the agreement measurement; no training pair uses a native spelling as a
target (decision B). Agreement is reported as a rate, not used as a label.

Working homes: scripts, `pairs.tsv`, `audit.tsv`, `figures/` in this probe
folder; the elotl corpora are read from the installed package (pinned by
`uv.lock`); `data/fstvsicl/` stays out of git (regeneration in `SETUP.md`).

## Method
Ran 2026-11-30 on `izta` (the GPU desktop; this checkout lives there), CPU-only, repo uv env (`uv sync --frozen`; python 3.12.8; `elotl` 0.1.1 from `uv.lock`; input `elotl/corpora/tsunkua.csv` SHA-256 `8791607d9e873077b37658b2a244d1dbd437254536f15addee136d69138d7143`; exclusion source `data/fstvsicl/normalization/sentence_sets/` at pinned commit `19913d7`, checksums in `SETUP.md`). No seeds needed (no sampling).

```sh
cd .science/oto-norm-lora/probes/01-pair-synthesis
uv run --frozen python build_and_audit_pairs.py   # -> pairs.tsv (4.2 MB, gitignored), audit.tsv, sample_diffs.tsv
uv run --frozen python make_figures.py             # altair 6.3.0 -> figures/*.png via vl-convert
```

Comparison keys are NFC-normalized, casefolded, whitespace-collapsed — so the
FST's lowercase output is compared fairly against sentence-initial-capital
native text. Spot-check of `sample_diffs.tsv`: changes are systematic grapheme
substitutions through the pseudo-phoneme round-trip (`j`→`h` in `majye̱gi→
mahye̱gi`, `bátjá→báthá`; `ts`/`th`, `kj`/`j` shifts), matching py-elotl's
documented word-level behavior; no failure-to-passthrough storms observed.
Corpus quirk recorded: 10 of the 4,647 surviving rows are Spanish text in the
Otomí column (source-row artifacts of the corpus); left in — negligible share,
the FST passes them through nearly unchanged.

## Result
**Headline:** all five directions clear the ≥1,000 non-identity pair gate with
3,802–4,128 real training pairs each, but the FST rewrites far more than
expected and agrees with native human spelling on only 70.4% (Mezquital vs
FST_INALI) and 25.8% (Toluca/Edomex vs FST_OTS) of sentences — the decision-B
ceiling, quantified.
**Outcome:** completed

![Non-identity pair count per direction with the ≥1,000 gate line and % labels](figures/pairs-per-direction.png)

![FST-vs-native sentence agreement per provenance group](figures/fst-vs-native-agreement.png)

**Update:** expectation (agent guess) → observed:
- ≈4.7k survive → **4,647** of 4,923 (dropped: 199 matched the exclusion sets,
  76 intra-corpus duplicates). ✓
- OTS/OTQ-target sets "mostly change" → ✓ (81.8% OTS↔INALI, 82.8% OTS↔OTQ
  non-identity). ✗ reversed for the INALI side: the guess said INALI-target
  sets built from Mezquital rows "mostly do not change"; they change at the
  same 81.8% — the corpus's INALI-family spelling is not what the FST emits
  as INALI (j↔h-class rewrites apply regardless).
- ≥1k usable non-identity pairs per direction → ✓ **gate PASS 5/5**
  (OTS→INALI 3,802; mixed 4,128 distinct-source 8,494 rows; OTS→OTQ 3,847;
  INALI→OTS 3,802; OTQ→OTS 3,847).
- New, unplanned: the mixed direction's **OTQ-source half is 93.0% identity**
  (326/4,647 non-identity) — the FST's OTQ and INALI outputs are near-
  identical, reproducing the paper's own reason for omitting OTQ→INALI.
- New, unplanned: **FST-vs-native sentence agreement** (the ceiling
  measurement decision B asked for): Mezquital vs FST_INALI 70.4%
  (2,255/3,204), Toluca/Edomex vs FST_OTS 25.8% (372/1,443).
**Test criterion:** ≥1,000 distinct non-identity pairs per direction — **met,
all five** (`audit.tsv`, rows `gate_1000_nonidentity = PASS`).
**What the figures show:** pairs-per-direction: every bar clears the gate line
with margin; fst-vs-native-agreement: the FST's distance from human spelling
per norm family, which bounds how close an FST-imitator can land to human
gold.
**Caveats:** agreement is sentence-exact-match after case/whitespace folding
(a word-level WER-style rate would read higher); provenance labels are dialect
labels, used as norm-family hints only; `elotl`'s FST was never validated
against these corpora (no ground truth exists for them).
**Suggests:** probe 02 trains one mixed-direction LoRA on these pairs; at
training time decide the identity-pair policy — at minimum down-weight or
drop identity pairs in the mixed direction's OTQ-source half (93% of it is
copy-noise). The agreement rates predict a train→eval distribution shift
(train inputs/outputs are FST style; eval is human test-set style) — probe
02's five-direction table measures it concretely.

## Reading
Discussed with the user 2026-11-30. The pair sets are real enough to train
on: ≥3.8k non-identity pairs per direction, systematic direction-consistent
rewrites, no direction data-starved — the method gate needs no rework.

What the conversation changed: the ceiling measurement (70.4% / 25.8%
FST-vs-native sentence agreement) reframed the thread's open question. Read
against the published FST row (the FST lands near-perfect on OTS targets,
WER 6.08, but far on INALI targets, 10.78–20.27), the 25.8% Toluca-vs-FST_OTS
disagreement most likely marks the *native Toluca* spelling as the outlier,
while the 70.4% Mezquital agreement makes the corpus's INALI-family sources
plausibly closer to gold INALI style than FST_INALI is. The user asked to
reopen decision B toward option A (native targets where the row's provenance
is already the target norm). The per-norm A/B decision is a new question and
moves to [probe 02](../02-target-source-audit/README.md): measure, per target
norm, which candidate sits closer to gold spelling style, with the
word-conflict cost of mixing on record. Decision B stays the operating
recipe until that audit decides; the ADR gets a status note once the recipe
settles. The identity-pair policy (down-weight ×0.1, the mixed direction's
OTQ-source half above all) survives either recipe and is the training probe's
to apply. The success bar follows the recipe: beat the untrained floor
everywhere; FST parity as upside; the GPT-4o bar only if A lands on
INALI-target directions.

The probe ran as asked; the agreement measurement (unplanned at design time)
became its consequential output.

## Revisions
(none)
