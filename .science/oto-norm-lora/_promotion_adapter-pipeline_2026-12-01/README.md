# Promotion cycle: adapter-pipeline — 2026-12-01

Study `oto-norm-lora` (closed 2026-12-01), branch `experiment/oto-norm-peft`.
The user approved the exact tree below on 2026-12-01, then separately
authorized the two cycle commits and the checkpoint tag. Batch rolled:
`probes/` (four members, all evidence, study closed — nothing unfinished).
After rollover `probes/` holds only `.gitkeep`, ready for new questions.

## Approved tree and physical dispositions

| Old path | New path | Disposition |
|---|---|---|
| `.science/oto-norm-lora/probes/01-pair-synthesis/` (complete directory, name preserved) | `promoted/01-pair-synthesis/` | **promote** — whole probe; state evidence → promoted (agreed whole-probe transfer); outcome `completed` unchanged by organization |
| `.science/oto-norm-lora/probes/03-lora-training/` (complete directory, incl. gitignored `adapters/` 182 MB, `predictions/`, `train_set.tsv`, logs) | `promoted/03-lora-training/` | **promote** — whole probe; state evidence → promoted; outcome `completed` unchanged |
| `.science/oto-norm-lora/probes/02-target-source-audit/` | `retained/02-target-source-audit/` | **retain** as evidence; state evidence unchanged |
| `.science/oto-norm-lora/probes/04-adapter-style-audit/` | `retained/04-adapter-style-audit/` | **retain** as evidence; state evidence unchanged |

`discarded/` is not created (nothing retired) and `active/` is not created
(nothing unfinished; the study is closed). No symlinks. One physical home per
payload; no copies, no compatibility aliases, no `records/` or cycle `probes/`
layer. No earlier-cycle moves. Nothing enters shared data: `pairs.tsv`,
`adapters/`, `predictions/` and `train_set.tsv` stay with their workflow per
SETUP ("run outputs stay with their workflow").

## Technical dispositions of the components

- **Promote (reuse from these homes — the working home stays here until a
  second study consumes it; same rule as the 2026-11-30 precedent):**
  probe 01's pair recipe (`build_and_audit_pairs.py` + `pairs.tsv`: FST
  both-sides synthesis, test/support exclusion, audit gate — observed consumer
  probe 03, and the named base for the Ideas sweep/4B variants) and probe 03's
  adapter pipeline (`build_training_set.py`, `train_lora.py`,
  `generate_predictions.py`, `score.py`, plus the hygiene audits
  `leak_audit.py`/`overfit_check.py`; reuse limit: this study's lines and
  their Ideas extensions via the recorded run commands below).
- **Evidence (preserved in place):** probes 02 and 04 whole — each settled
  one study-internal decision/mechanism; no external consumer today. All four
  READMEs keep frozen statements and captured receipts byte-for-byte.
- **Retire:** none. **Defer:** generalizing the pair recipe or the training
  pipeline into a study-level shared home (wait for a second consumer);
  rank/alpha/LR sweep, 4B, per-direction adapters stay notebook Ideas.

## Intentional live changes (the only ones; digests in `manifest.json`)

- Six scripts in the two promoted probes: `REPO = HERE.parents[3]` →
  `parents[4]` (the cycle folder adds one level; same fix class as
  `protocol.py` in the untrained-baseline cycle), and in
  `build_training_set.py` + `leak_audit.py` the `PAIRS` constant repointed to
  the `promoted/01-pair-synthesis/pairs.tsv` home. Scripts in retained probes
  (02, 04) were NOT patched (frozen evidence); rerunning them from their new
  homes needs the same +1 anchor fix.
- `dashboard.py`: figure glob extended with
  `_promotion_*/retained/*/figures/*` so retained probes keep their dashboard
  figures; `dashboard.html` regenerated (7 figures; every emitted href
  exists on disk).

Replacement commands from the new homes (cwd = probe dir) are the same
`uv run --frozen python <script>` — the scripts locate the repo by anchor, so
no flag change was needed (unlike the 2026-11-30 cycle). The READMEs'
captured `cd …/probes/0N-…` commands stay frozen as history pointing at the
old home.

Frozen links recorded, not edited (full old→new table in `manifest.json`):
cross-probe links that crossed the promoted/retained boundary (01→02, 02→01,
03→02, 04→03) and library links (depth +1) no longer resolve from their
frozen text; current navigation goes through the notebook Map hrefs. Links
03→01 (both promoted) and 04→02 (both retained) still resolve. Two
harness-README links (01, 03) were already broken before the move
(pre-existing off-by-one, recorded).

## Live consumers updated

- `NOTEBOOK.md`: Map hrefs → this cycle's homes; states 01/03 promoted,
  02/04 evidence; Current direction names the cycle, the reuse homes and the
  replacement commands; Log line added.
- `STUDY.md`: one append-only Promoted line; starting sections frozen.
- `dashboard.py` glob + regenerated `dashboard.html` (7 figures; every
  emitted href exists on disk).
- Shared study assets (`STUDY.md`, `dashboard.py` home, `data/`,
  `.science/library/`) were not moved: not part of the batch.

## Verification (all run 2026-12-01, on `izta`)

1. **Preservation:** pre-move SHA-256 of all 106 batch files vs post-move:
   every file byte-identical except the six approved script fixes; `probes/`
   holds only `.gitkeep`; no record or history disappeared. Manifest carries
   old/new paths, digests and git status per file, gitignored payloads
   included.
2. **Adapter blobs:** `sha256sum -c adapters.sha256` → 3/3 OK after the move.
3. **Reuse regression from the new homes (relocation checks, not new
   experiments; tolerance: byte-identical):**
   `promoted/01-pair-synthesis`: `uv run --frozen python
   build_and_audit_pairs.py` → `audit.tsv` + `sample_diffs.tsv`
   byte-identical; regenerated `pairs.tsv` digest identical to pre-move
   (`01c8115b…`). `promoted/03-lora-training`: `uv run --frozen python
   score.py` (moved `predictions/` + promoted harness) → `scores.tsv` +
   `scores_long.tsv` byte-identical. No GPU rerun of training/generation.
4. **Dashboard:** rebuilt from the extended glob; all emitted hrefs exist.
5. **Scientific map:** `uv run --frozen python build_scientific_map.py
   oto-norm-lora` (build source home: repo root, as SETUP records) — rebuilt
   with both studies' tabs, `activeStudy = oto-norm-lora`. Verification below.

## Scientific map evidence

`scientific-map.html` (repo root) rebuilt 2026-12-01 from the current
records of both in-scope studies via `build_scientific_map.py` +
`scientific-map.template.html`. Checks (headless Firefox, `file://`, same
limits as the 2026-11-30 build): embedded JSON parses; the `oto-norm-lora`
tab draws the question, probes 01–04 (states promoted/promoted/evidence/
evidence, outcomes completed), promotion cycle, idea cards and the close
record; every edge resolves to an existing card; every emitted local link
target exists on disk (probe READMEs at their cycle homes, cycle README +
manifest, notebook, STUDY, library page, dashboard); desktop 1440×900 and
narrow mobile 390×844 render non-blank with the card palette drawn; tab
switching is data-driven with `oto-norm-lora` selected. Limits: interactive
clicks not driven programmatically; `bitacora/` and `notebooks/` excluded per
SETUP.

## Git checkpoint (authorized 2026-12-01: two commits + one tag, no push)

Commit 1 (cycle): the rollover (git rename detection preserves history), the
six script fixes, records, dashboard, manifest. Commit 2 (map):
`scientific-map.html`. Tag `oto-norm-lora/promotions/adapter-pipeline-2026-12-01`
on commit 2, covering both; no tag existed at that name; no overwrites.
Heavy payloads (`adapters/`, `predictions/`, `pairs.tsv`, `train_set.tsv`,
`run.log`, `*.err`) never staged. The untracked `nca.py` at repo root is
foreign work, untouched. No push: the branch on origin sits at `ab3e05f`
(pre-rollover); publishing awaits the user.
