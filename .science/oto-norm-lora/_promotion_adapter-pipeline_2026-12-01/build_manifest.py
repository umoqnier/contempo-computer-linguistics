#!/usr/bin/env python3
"""One-off: build manifest.json for the adapter-pipeline cycle. Run at commit time."""

import hashlib
import json
import pathlib

REPO = pathlib.Path(".").resolve()
STUDY = REPO / ".science/oto-norm-lora"
OLD_BATCH = STUDY / "probes"
CY = STUDY / "_promotion_adapter-pipeline_2026-12-01"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


pre = {}
for line in pathlib.Path("/tmp/pre_move.sha256").read_text().splitlines():
    digest, path = line.split("  ", 1)
    pre[(REPO / path).resolve()] = digest

moved = {
    "01": ("01-pair-synthesis", "promoted"),
    "02": ("02-target-source-audit", "retained"),
    "03": ("03-lora-training", "promoted"),
    "04": ("04-adapter-style-audit", "retained"),
}
states = {
    "01": "promoted (agreed whole-probe transfer, 2026-12-01)",
    "02": "evidence (unchanged by organization)",
    "03": "promoted (agreed whole-probe transfer, 2026-12-01)",
    "04": "evidence (unchanged by organization)",
}
components = {
    "01": {
        "promote (technical reuse from this home)": [
            "build_and_audit_pairs.py (pair recipe: FST both-sides synthesis + test/support exclusion + audit gate; observed consumer probe 03, and named base for Ideas sweep/4B)",
            "pairs.tsv (4.1 MB, gitignored; regenerable; consumed by 03's build_training_set.py and leak_audit.py)",
            "audit.tsv + sample_diffs.tsv + figures/ (evidence of the gate PASS 5/5)",
        ],
        "defer": [
            "generalize the pair recipe into a shared home only when a second study consumes it"
        ],
    },
    "02": {
        "evidence (preserved in place)": [
            "audit_target_sources.py + audit_results.tsv + figures/ + README (pre-registered criterion; decision B by measurement; study-specific decision, no external consumer today)",
        ],
    },
    "03": {
        "promote (technical reuse from this home)": [
            "build_training_set.py (published zero-shot template as prompt, identity x0.1 policy)",
            "train_lora.py (peft/trl LoRA r16/a32/LR2e-4, 3 seeds, bare metal izta)",
            "generate_predictions.py (5 directions x 3 seeds x completion/chat, temp 0.2)",
            "score.py (promoted harness scoring; rerun from new home byte-identical)",
            "leak_audit.py + overfit_check.py + .txt receipts (train/eval hygiene checks)",
            "adapters/ (182 MB, gitignored, with adapters.sha256 verified after move) + predictions/ + train_set.tsv + run.log (workflow outputs stay with the workflow)",
            "scores.tsv + scores_long.tsv + figures/ + gen_meta.json (the five-direction table)",
        ],
        "defer": [
            "rank/alpha/LR sweep, 4B variant, per-direction adapters (notebook Ideas)"
        ],
    },
    "04": {
        "evidence (preserved in place)": [
            "style_audit.py + style_audit.tsv + figures/ + README (mechanism check; no consumer today)",
        ],
    },
}
frozen_links = [
    {
        "probe": "01",
        "frozen_target": "../../oto-norm-slm-baseline/_promotion_untrained-baseline_2026-11-30/promoted/01-untrained-baseline/README.md",
        "resolved_before_move": False,
        "note": "pre-existing off-by-one (missing one ../) at the old probes/ home; not introduced by the move",
        "current_equivalent_from_new_home": "../../../../oto-norm-slm-baseline/_promotion_untrained-baseline_2026-11-30/promoted/01-untrained-baseline/README.md",
    },
    {
        "probe": "01",
        "frozen_target": "../../../library/fstvsicl-oto-baselines.md",
        "resolved_before_move": True,
        "current_equivalent_from_new_home": "../../../../library/fstvsicl-oto-baselines.md",
    },
    {
        "probe": "01",
        "frozen_target": "../02-target-source-audit/README.md",
        "resolved_before_move": True,
        "current_equivalent_from_new_home": "../../retained/02-target-source-audit/README.md",
    },
    {
        "probe": "02",
        "frozen_target": "../01-pair-synthesis/README.md",
        "resolved_before_move": True,
        "current_equivalent_from_new_home": "../../promoted/01-pair-synthesis/README.md",
    },
    {
        "probe": "02",
        "frozen_target": "../../../library/fstvsicl-oto-baselines.md",
        "resolved_before_move": True,
        "current_equivalent_from_new_home": "../../../../library/fstvsicl-oto-baselines.md",
    },
    {
        "probe": "03",
        "frozen_target": "../01-pair-synthesis/README.md",
        "resolved_before_move": True,
        "current_equivalent_from_new_home": "../01-pair-synthesis/README.md (still resolves: 01 and 03 share promoted/)",
    },
    {
        "probe": "03",
        "frozen_target": "../02-target-source-audit/README.md",
        "resolved_before_move": True,
        "current_equivalent_from_new_home": "../../retained/02-target-source-audit/README.md",
    },
    {
        "probe": "03",
        "frozen_target": "../../oto-norm-slm-baseline/_promotion_untrained-baseline_2026-11-30/promoted/01-untrained-baseline/README.md",
        "resolved_before_move": False,
        "note": "pre-existing off-by-one at the old probes/ home; not introduced by the move",
        "current_equivalent_from_new_home": "../../../../oto-norm-slm-baseline/_promotion_untrained-baseline_2026-11-30/promoted/01-untrained-baseline/README.md",
    },
    {
        "probe": "04",
        "frozen_target": "../02-target-source-audit/README.md",
        "resolved_before_move": True,
        "current_equivalent_from_new_home": "../02-target-source-audit/README.md (still resolves: 02 and 04 share retained/)",
    },
    {
        "probe": "04",
        "frozen_target": "../03-lora-training/README.md",
        "resolved_before_move": True,
        "current_equivalent_from_new_home": "../../promoted/03-lora-training/README.md",
    },
]

live_changes = [
    {
        "file": "promoted/01-pair-synthesis/build_and_audit_pairs.py",
        "change": "REPO anchor parents[3] -> parents[4] (cycle depth adds one level); header comment updated to the new home",
    },
    {
        "file": "promoted/03-lora-training/build_training_set.py",
        "change": "REPO parents[3] -> parents[4]; PAIRS repointed to the promoted/01 pairs.tsv home",
    },
    {
        "file": "promoted/03-lora-training/generate_predictions.py",
        "change": "REPO parents[3] -> parents[4]",
    },
    {
        "file": "promoted/03-lora-training/leak_audit.py",
        "change": "REPO parents[3] -> parents[4]; PAIRS repointed to the promoted/01 pairs.tsv home",
    },
    {
        "file": "promoted/03-lora-training/overfit_check.py",
        "change": "REPO parents[3] -> parents[4]",
    },
    {
        "file": "promoted/03-lora-training/score.py",
        "change": "REPO parents[3] -> parents[4]",
    },
    {
        "file": ".science/oto-norm-lora/dashboard.py",
        "change": "figure glob extended with _promotion_*/retained/*/figures/* so retained probes' figures stay on the dashboard",
    },
]

import subprocess

tracked = set(
    subprocess.run(
        ["git", "ls-files", "--", str(STUDY)], capture_output=True, text=True, cwd=REPO
    ).stdout.split()
)


def is_ignored(rel):
    r = subprocess.run(["git", "check-ignore", "-q", str(rel)], cwd=REPO)
    return r.returncode == 0


probes = []
inventory = []
for pid, (name, disp) in moved.items():
    old_dir = OLD_BATCH / name
    new_dir = CY / disp / name
    files = []
    for p in sorted(new_dir.rglob("*")):
        if p.is_dir():
            continue
        rel_new = p.relative_to(REPO)
        rel_old = old_dir.name and (STUDY / "probes" / name / p.relative_to(new_dir))
        digest = sha(p)
        oldp = STUDY / "probes" / name / p.relative_to(new_dir)
        before = pre.get(oldp.resolve())
        files.append(
            {
                "path": str(rel_new),
                "old_path": str(rel_old),
                "sha256": digest,
                "preserved_byte_identical": before == digest if before else None,
                "git": "tracked"
                if str(rel_new) in tracked
                else ("ignored" if is_ignored(rel_new) else "untracked"),
            }
        )
    probes.append(
        {
            "id": pid,
            "name": name,
            "rev": 0,
            "physical_disposition": disp,
            "old_path": str(old_dir.relative_to(REPO)),
            "new_path": str(new_dir.relative_to(REPO)),
            "current_record_href": f"_promotion_adapter-pipeline_2026-12-01/{disp}/{name}/README.md",
            "scientific_state": states[pid],
            "components": components[pid],
        }
    )
    inventory.extend(files)

for lc in live_changes:
    f = (
        (CY / lc["file"])
        if not lc["file"].startswith(".science")
        else (REPO / lc["file"])
    )
    rel = f.relative_to(REPO)
    if "promoted/" in lc["file"]:
        parts = pathlib.PurePosixPath(lc["file"]).parts
        oldp = STUDY / "probes" / parts[1] / parts[2]
        lc["sha256_before"] = pre.get(oldp.resolve())
    else:
        lc["sha256_before"] = None  # dashboard.py: not in the probe-batch snapshot
    lc["sha256_after"] = sha(f)

manifest = {
    "schema": "promotion-cycle/1",
    "study": "oto-norm-lora",
    "cycle": {
        "title": "adapter-pipeline",
        "date": "2026-12-01",
        "folder": str(CY.relative_to(REPO)),
        "branch": "experiment/oto-norm-peft",
    },
    "approval": "exact tree approved by the user on 2026-12-01 (chat, this session); see README.md",
    "batch": {
        "old_batch_path": ".science/oto-norm-lora/probes/",
        "members": [moved[p][1] + "/" + moved[p][0] for p in sorted(moved)],
        "post_rollover": "probes/ contains only .gitkeep; no copies, no compatibility aliases",
    },
    "probes": probes,
    "intentional_live_changes": live_changes,
    "frozen_links_recorded_not_edited": frozen_links,
    "consumers_updated": [
        "NOTEBOOK.md: Map hrefs -> cycle homes; 01/03 state promoted, 02/04 evidence; Current direction names cycle + reuse home + run command; Log line",
        "STUDY.md: one append-only Promoted line",
        "dashboard.py glob + regenerated dashboard.html (7 figures; all hrefs verified on disk)",
    ],
    "data_to_shared": "none (pairs.tsv, adapters/, predictions/, train_set.tsv stay with their workflow per SETUP)",
    "verification": {
        "preservation": "pre-move SHA-256 of all 106 files vs post-move: all byte-identical except the 6 approved script fixes; probes/ holds only .gitkeep",
        "adapters": "sha256sum -c adapters.sha256: 3/3 OK after move",
        "reuse_regression_01": "build_and_audit_pairs.py rerun from promoted home: audit.tsv + sample_diffs.tsv byte-identical; pairs.tsv digest identical to pre-move (01c8115b...)",
        "reuse_regression_03": "score.py rerun from promoted home (moved predictions + promoted harness): scores.tsv + scores_long.tsv byte-identical",
        "tolerance": "identical (relocation check; no GPU rerun of training/generation)",
    },
    "inventory": inventory,
    "inventory_note": "compressed: one entry per file, digest + preservation + git status; gitignored payloads included",
}
out = CY / "manifest.json"
out.write_text(
    json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
)
print(
    "wrote",
    out.relative_to(REPO),
    "| files:",
    len(inventory),
    "| preservation failures:",
    sum(1 for f in inventory if f["preserved_byte_identical"] is False),
)
