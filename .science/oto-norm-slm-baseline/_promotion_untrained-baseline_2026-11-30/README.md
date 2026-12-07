# Promotion cycle: untrained-baseline — 2026-11-30

Study `oto-norm-slm-baseline`, branch `feature/probe-baseline`. The user approved the
exact tree below on 2026-11-30, then separately authorized the cycle commits, tags,
and the retroactive `01-r0` tag. Batch rolled: `probes/` (one member, probe 01).
After rollover `probes/` holds only `.gitkeep`, ready for new questions.

## Approved tree and physical dispositions

| Old path | New path | Disposition |
|---|---|---|
| `.science/oto-norm-slm-baseline/probes/01-untrained-baseline/` (complete directory, name preserved) | `_promotion_untrained-baseline_2026-11-30/promoted/01-untrained-baseline/` | **promoted** — whole probe; state open → promoted (agreed whole-probe transfer); scientific outcome `completed` unchanged by organization |

`retained/`, `discarded/` and `active/` are not created: nothing in the batch was
evidence-only, retired, or unfinished. No symlinks were created. One physical home
per payload; no copies, no compatibility aliases, no `records/` or cycle `probes/`
layer. `__pycache__/` (regenerable bytecode) was deleted in place, as approved.

## Technical dispositions of the components

- **Promote (reuse from this home — the working home stays here until a second
  consumer appears):** the protocol/scoring-harness port (`protocol.py`,
  `validate_harness.py`, `harness_gate.tsv`; gate MET, 44/45 Table 3 cells,
  max |Δ| 0.10), the prompt build (`build_prompts.py`, `verify_templates.py`,
  `prompts/*.tsv`), the generation driver (`generate.py`, `run_record.sh`) and the
  scoring (`score_predictions.py`). Probe 02 (fine-tuning) imports them from the
  promoted home; reuse limit: this study's probes via the recorded run command —
  generalizing into a study-level shared home is deferred until a second consumer.
- **Evidence (preserved in place):** README (frozen statements intact),
  `predictions/` (30 files, gitignored), `generation.log`, `gen_meta.json`,
  `env_*`, `scores*.tsv`, `make_figures.py`, `figures/`.
- **Retire (no consumer today; preserved, not deleted):** `_diag_check_orig.py`.
- **Defer:** any refactor/parameterization — organization first, generalization
  only after observed reuse justifies it.

## Intentional live change (the only one)

`protocol.py`: `REPO = Path(__file__).resolve().parents[4]` → `parents[5]`. The
cycle folder adds one directory level; without the fix every script loses
`data/fstvsicl`. Recorded with before/after digests in `manifest.json`. The
replacement run command from the new home (cwd = probe dir) is
`uv run --project ../../../.. python <script>`; the README's captured `cd …/probes/01-…`
+ `--project ../../..` commands stay frozen as history.

Frozen link recorded, not edited: README's `../../../library/fstvsicl-oto-baselines.md`
resolved under `probes/`; from the cycle home the equivalent is `../../../../library/fstvsicl-oto-baselines.md`;
current navigation goes through the notebook Map href. Details in `manifest.json`.

## Live consumers updated

- `NOTEBOOK.md`: Map href → this cycle's `promoted/01-untrained-baseline/README.md`;
  state promoted; Current direction points at the cycle home and probe-02 reuse
  command; Branch corrected to `feature/probe-baseline`; resolved `data/.git` idea
  line dropped; Log line added.
- `STUDY.md`: one Promoted line appended; starting sections frozen.
- `dashboard.py` figure glob now also covers `_promotion_*/promoted/*/figures/*`;
  `dashboard.html` regenerated (6/6 local refs resolve).
- Shared study assets (`STUDY.md` body, `dashboard.py` home, `data/`, `.science/library/`)
  were **not** moved: they are not part of the batch.

## Verification (all run 2026-11-30)

1. **Preservation:** pre-move SHA-256 snapshot of all 64 files vs post-move: every
   surviving file byte-identical except `protocol.py` (the approved fix);
   `__pycache__/` deleted as approved. Manifest lists every file's old/new path,
   digest and git status, including the gitignored `predictions/` + `generation.log`.
2. **Harness regression from the new home:** `uv run --project ../../../.. python
   validate_harness.py` → **PASS 44 / FAIL 0 / no-file 1, GATE MET**; emitted
   `harness_gate.tsv` byte-identical to the committed record (tolerance: identical
   gate, max |Δ| 0.10 — met). No scientific rerun of generation (relocation check,
   not a new experiment).
3. **Dashboard:** rebuilt; all emitted hrefs exist on disk.
4. **Scientific map:** first build of the shared root `scientific-map.html`
   (`uv run --frozen python build_scientific_map.py oto-norm-slm-baseline`, template
   `scientific-map.template.html` vendored from the scientific-map skill; build
   source home: repo root, as `SETUP.md` records). Verified 2026-11-30: embedded
   JSON parses; 7 cards / 7 links drawn (question, probe 01 [promoted], promotion
   cycle, 4 idea cards); every edge resolves to existing cards; every emitted local
   link target exists on disk (probe README, cycle README + manifest, notebook,
   STUDY, library page, dashboard). Headless render check (Firefox, since Chrome
   aborts in the agent sandbox): JS app renders at desktop 1440×900 and narrow
   mobile 390×844 — distinctive card palette drawn, not a blank page; tab
   selection is data-driven (`activeStudy = oto-norm-slm-baseline`). Limits:
   interactive clicks (card selection, tab switch) not driven programmatically;
   single in-scope study — other repo work (`bitacora/`, `notebooks/`) excluded
   per `SETUP.md`.

## Git checkpoint

Commit 1 (cycle): the rollover (git rename detection preserves history), records,
manifest. Commit 2 (map): `scientific-map.html` + `build_scientific_map.py` +
`scientific-map.template.html`. Tags: `oto-norm-slm-baseline/promotions/untrained-baseline-2026-11-30`
on the map commit (covers both), and retroactive `oto-norm-slm-baseline/01-r0` on
`bfe8d47` (the commit that recorded probe 01's first result; never tagged). No tag
existed before; no overwrites. `predictions/`, `generation.log`, `__pycache__/` and
the unrelated untracked `nca.py` are never staged. No push (not requested).
