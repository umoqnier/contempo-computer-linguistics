#!/usr/bin/env python3
"""Probe 03 (oto-norm-lora): build the LoRA training set from probe 01's pairs.

Shape (agreed in the probe-03 design, notebook block rev 0):
 - one mixed-direction example pool over all five published directions, from
   probe 01's pairs.tsv (decision-B pairs: both sides py-elotl FST output);
 - identity pairs (source == target) down-weighted x0.1 as a deterministic
   1-in-10 subsample: keep the example iff
   sha1("<direction>|<source_form>")[:8] as int % 10 == 0 (no RNG, reruns
   identical);
 - the example TEXT is exactly what the trained model's native slot will see
   at eval: prompt = the published zero-shot template for the direction +
   "SRC: <source_form>\n\nTGT: [Your prediction here]" (protocol.build_prompt,
   the promoted harness — same bytes as eval prompts), completion = " " + the
   target form (the leading space puts the prompt/completion boundary on a
   token boundary: without it TRL finds ']' merging with the first character
   and drops it from ~3% of sequences; eval cleaning strips the space anyway);
   the loss covers the completion only (completion_only_loss in
   train_lora.py).

Run from this probe folder:
  uv run --frozen python build_training_set.py
Writes train_set.tsv (gitignored): direction, prompt, completion, is_identity.
"""

import csv
import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[4]
HARNESS = (
    REPO
    / ".science/oto-norm-slm-baseline/_promotion_untrained-baseline_2026-11-30/promoted/01-untrained-baseline"
)
PAIRS = REPO / ".science/oto-norm-lora/_promotion_adapter-pipeline_2026-12-01/promoted/01-pair-synthesis/pairs.tsv"

sys.path.insert(0, str(HARNESS))
import protocol as P  # noqa: E402


def keep_identity(direction: str, source: str) -> bool:
    """Deterministic 1-in-10 subsample of identity pairs (x0.1 down-weight)."""
    h = hashlib.sha1(f"{direction}|{source}".encode()).hexdigest()
    return int(h[:8], 16) % 10 == 0


def main():
    test, support = (
        P.load_sets()
    )  # only for the template's few-shot support (unused in zero-shot)
    rows = list(csv.DictReader(PAIRS.open(encoding="utf-8"), delimiter="\t"))
    out, n_id, n_id_kept = [], 0, 0
    per_dir = {}
    for r in rows:
        src, tgt = r["direction"].split("->")
        key = (src.lower(), tgt.lower())
        is_id = r["source_form"] == r["target_form"]
        if is_id:
            n_id += 1
            if not keep_identity(r["direction"], r["source_form"]):
                continue
            n_id_kept += 1
        prompt = P.build_prompt("zero-shot", key, support, r["source_form"])
        out.append(
            {
                "direction": r["direction"],
                "prompt": prompt,
                "completion": " " + r["target_form"],
                "is_identity": int(is_id),
            }
        )
        per_dir[r["direction"]] = per_dir.get(r["direction"], 0) + 1

    with (HERE / "train_set.tsv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["direction", "prompt", "completion", "is_identity"],
            delimiter="\t",
        )
        w.writeheader()
        w.writerows(out)
    print(
        f"train_set.tsv: {len(out)} examples "
        f"(non-identity {len(out) - n_id_kept}, identity kept {n_id_kept}/{n_id})"
    )
    for d, n in sorted(per_dir.items()):
        print(f"  {d}: {n}")


if __name__ == "__main__":
    main()
