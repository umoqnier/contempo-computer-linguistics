# 02: Target-source audit (FST vs native, per norm)

**Thread:** Training data

## Asked
From the probe-01 discussion (user, 2026-11-30): reopen decision B toward
option A — native targets where the row's provenance already is the target
norm — but decide it **per target norm by measurement**, not by assumption.
For each target norm (INALI, OTS, OTQ), compare two target candidates against
the spelling style of the test-set gold column for that norm: (1) FST output
(`FST_norm(text)` over the probe-01 surviving corpus) and (2) corpus-native
text of the matching provenance family. Also measure the **word-conflict rate**
— the share of words where native and FST target disagree on the same input
sentence — because the mixed recipe would teach the model both spellings.

## Plan
**Builds on:** [probe 01](../01-pair-synthesis/README.md) (same corpus slice,
exclusion, FST forms; the 70.4%/25.8% agreement numbers that raised this
question); [library/fstvsicl-oto-baselines](../../../library/fstvsicl-oto-baselines.md)
(published FST asymmetry: FST lands at 6.08 WER on OTS-target, 10.78–20.27 on
INALI-target — the prior that the FST is a good teacher for OTS and a weak one
for INALI); `oto_test_set.tsv` gold columns (the eval reference style).

**Expectation:** evidence-based (published FST asymmetry + probe-01
agreement): A wins INALI-target directions, B wins OTS-target directions,
OTQ stays all-B by construction (no native OTQ text exists).

**Test criterion:** pre-registered before running — per target norm, adopt
native targets (option A) **iff** (1) the native candidate's Jensen–Shannon
divergence from the gold character distribution (NFC, casefolded,
whitespace-collapsed, over the whole character set) is **lower** than the FST
candidate's, **and** (2) the native-vs-FST word-conflict rate is **below 2%**.
Otherwise keep FST targets (option B) for that norm. OTQ has no native
candidate: B by construction.

How the probe answers:
1. `audit_target_sources.py` (uv env, CPU, on `izta`): rebuild the probe-01
   slice (4,647 surviving texts) and their `FST_ots/inali/otq` forms; per
   target norm compute (a) JS divergence FST-candidate → gold and
   native-candidate → gold on character unigrams; (b) rates per 1k chars of
   the top-8 most divergent characters between the two candidates (the
   diagnostic classes, selected data-driven); (c) word-level conflict rate
   between native text and FST target on the provenance-family rows.
2. Decide each norm by the criterion; write `audit_results.tsv`.
3. `make_figures.py` (altair → PNG): one chart — JS divergence to gold per
   candidate per norm, with the criterion's "closer to gold" side visible.

Fairness notes recorded up front: gold style is read from the 191 test
sentences (used for style comparison only — they stay excluded from
training); candidate texts differ in content from gold, so the comparison is
about character style, not sentence identity; casefolded comparison removes
the FST's lowercasing as an artifact.

Working homes: scripts + `audit_results.tsv` + `figures/` in this probe
folder; no heavy outputs.

## Method
Ran 2026-11-30 on `izta`, CPU-only, repo uv env (`uv sync --frozen`; python
3.12.8; `elotl` 0.1.1 from `uv.lock`; input `elotl/corpora/tsunkua.csv`
SHA-256 `8791607d9e873077b37658b2a244d1dbd437254536f15addee136d69138d7143`;
gold + exclusion `data/fstvsicl/.../sentence_sets/` at pinned commit `19913d7`,
checksums in `SETUP.md`). The probe-01 slice is rebuilt from the same recipe
and asserted to be 4,647 texts. No seeds (no sampling).

```sh
cd .science/oto-norm-lora/probes/02-target-source-audit
uv run --frozen python audit_target_sources.py   # -> audit_results.tsv
uv run --frozen python make_figures.py             # altair 6.3.0 -> figures/*.png
```

Two fixes before the first recorded result (part of running, not a revision):
(1) OTQ has no native candidate — its row crashed the diagnostic-rate writer;
(2) diagnostic characters differ per norm, so the TSV writer needed a
union-fieldnames pass. Criterion, JS definition (NFC + casefold + whitespace
fold, full character set) and the <2% conflict bar were fixed in the README
before running.

## Result
**Headline:** by the pre-registered criterion, option B (FST targets) wins
every target norm — FST output sits closer to gold character style than native
corpus spelling (JS 0.011 vs 0.012 for INALI, 0.012 vs 0.122 for OTS) — but
the INALI decision hangs on the conflict clause: on style alone the native
Mezquital spelling is closer to gold INALI than the FST is, and native text
mixing fails only because 3.17% of words disagree between the two teachers.
**Outcome:** completed

![JS divergence to gold character distribution per candidate per target norm](figures/js-to-gold-by-candidate.png)

**Update:** expectation (evidence-based: A wins INALI, B wins OTS, OTQ all-B)
→ observed: **B for all three**, the expectation half-right — the asymmetry it
predicted is real and visible in the diagnostic rates, but it does not flip
any norm's decision under the criterion:
- **OTS** — decisive B, and for the predicted reason: the native Toluca
  spelling is the outlier. It writes **0.0 j per 1k** (gold: 41.9; FST: 45.4)
  and h at 53.2 per 1k (gold: 7.0; FST: 1.3); it carries acute accents at
  ~7× the gold rate (á 31.8 vs 2.3 per 1k). Training targets from Toluca
  native text would teach a style the gold does not use.
- **INALI** — split verdict: JS-to-gold native 0.0081 < FST 0.0111 (condition
  1 met — Mezquital native is stylistically closer), but the word-conflict
  rate of mixing is 3.17% ≫ 2% (condition 2 failed → B). The split has a
  concrete mechanism in the diagnostics: FST_INALI **hypercorrects accents**
  (á 5.2 / í 5.4 per 1k vs gold 2.3 / 1.75), which the near-accent-free
  Mezquital native text avoids; in exchange it would conflict with the FST on
  1 word in 32.
- **OTQ** — B by construction (no native OTQ text exists; 0 rows).
**Test criterion:** recorded before running (JS-to-gold + <2% conflict, per
norm). Result: **B adopted for INALI, OTS, OTQ** — criterion met as designed
(the criterion is a decision rule; it was evaluated, not passed/failed).
**What the figures show:** js-to-gold-by-candidate: FST output is the closer
style candidate in all three norms; the OTS gap is an order of magnitude, the
INALI gap small and in the other direction on style alone (conflict decides).
**Caveats:** character-level style, not word-level correctness (a word-level
distance could rank differently); gold style is read from 191 sentences —
small reference; provenance labels are dialect labels used as family hints;
FST forms recomputed here match probe 01's recipe exactly (same slice, same
pinned elotl).
**Suggests:** probe 03 trains on the decision-B pairs (probe 01's sets,
identity pairs down-weighted ×0.1) as originally planned — decision B is now
*chosen on evidence*, not by elimination. The one open lever probe 02 leaves:
if probe 03 lands near the untrained floor on INALI-target directions, the
next data probe is a **conflict-filtered A-mix** for INALI targets only (keep
native targets on the ~97% of words where the teachers agree, keeping the
accent-style signal without the contradiction), not a wholesale A.

## Reading
Discussed with the user 2026-11-30 (the user accepted the pre-registered
criterion's verdict as recorded): decision B stands as the training recipe,
now chosen on measurement rather than necessity — probe 03's data plan is
unchanged (probe 01's pairs + ×0.1 identity down-weight). The audit's real
product is a sharper failure map: the FST's INALI hypercorrection (á/í at
~2.3× gold) is the one identified teacher defect, so an INALI-target shortfall
in probe 03 has a named suspect and a named remedy (conflict-filtered
mixing); an OTS-target shortfall cannot blame teacher style, because
FST_OTS tracks gold j/h closely. The A option is closed for now by
measurement, not taste: its INALI upside is real on style but costs a 3.17%
label contradiction, which the pre-registered rule rejects — and probe 03 can
re-open it only with the filter as described. How much the accent
hypercorrection actually costs WER is a training-and-eval question this audit
cannot answer; probe 03 measures it.

## Revisions
(none)
