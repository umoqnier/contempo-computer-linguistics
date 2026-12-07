#!/usr/bin/env python3
"""Probe 03 (oto-norm-lora): score predictions/<mode>__<sys>__<dir>.tsv with
the promoted harness (clean_prediction + jiwer wer/cer against the target
norm's lowercased test column), aggregate over the 3 seeds (base = its single
seed-0 run), and attach the comparison rows: published FST (protocol.TABLE3),
best published ICL few-shot, and the untrained 0.8B few-shot CHAT floor from
oto-norm-slm-baseline probe 01's scores.tsv (the success criterion is
completion-mode WER below that floor's per-direction value in every
direction).

Run from this probe folder:
  uv run --frozen python score.py
Writes scores.tsv and scores_long.tsv.
"""

import pathlib
import statistics
import sys
from collections import defaultdict

import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[4]
HARNESS = (
    REPO
    / ".science/oto-norm-slm-baseline/_promotion_untrained-baseline_2026-11-30/promoted/01-untrained-baseline"
)
sys.path.insert(0, str(HARNESS))
import protocol as P  # noqa: E402

TGT_LABELS = {"ots": "ots", "otq": "otq", "inali": "inali"}
# untrained 0.8B few-shot floor (chat mode), WER/CER, from the promoted
# harness home's scores.tsv (setting=few-shot rows)
FLOOR = {
    ("ots", "inali"): (25.99, 8.87),
    ("ots+otq", "inali"): (12.25, 3.7),
    ("ots", "otq"): (24.55, 7.39),
    ("inali", "ots"): (28.76, 10.16),
    ("otq", "ots"): (27.4, 10.05),
}


def main():
    test, _ = P.load_sets()
    per = defaultdict(list)  # (mode, sys, dir) -> [(wer, cer)]
    for f in sorted((HERE / "predictions").glob("*__*__*2*.tsv")):
        mode, sysn, dpart = f.stem.split("__")
        src, tgt = dpart.split("2")
        d = (src, tgt)
        gold = P.gold_column(test, d)
        df = pd.read_csv(f, sep="\t")
        preds = [P.clean_prediction(o, TGT_LABELS[tgt]) for o in df.output.astype(str)]
        if len(preds) != len(gold):
            raise SystemExit(f"{f}: {len(preds)} rows != {len(gold)} gold")
        per[(mode, sysn, d)].append(P.score(preds, gold))

    rows = []
    for mode in ("completion", "chat"):
        for sysn in ["base"] + [f"seed{s}" for s in (0, 1, 2)]:
            for d in P.DIRECTIONS:
                vals = per.get((mode, sysn, d))
                if not vals:
                    continue
                wers = [v[0] for v in vals]
                cers = [v[1] for v in vals]
                pub_fst = P.TABLE3[("fst", None, d)]
                best_icl = min(
                    (P.TABLE3[(m, "few-shot", d)], m)
                    for m in ["gpt-4o", "gpt-3.5-turbo", "llama3.3-70b", "llama3.1-70b"]
                )
                rows.append(
                    {
                        "mode": mode,
                        "system": sysn,
                        "direction": "→".join(d),
                        "n_seeds": len(vals),
                        "wer_mean": round(statistics.mean(wers), 2),
                        "wer_sd": round(statistics.pstdev(wers), 2),
                        "cer_mean": round(statistics.mean(cers), 2),
                        "cer_sd": round(statistics.pstdev(cers), 2),
                        "fst_wer": pub_fst[0],
                        "fst_cer": pub_fst[1],
                        "best_icl_model": best_icl[1],
                        "best_icl_wer": best_icl[0][0],
                        "best_icl_cer": best_icl[0][1],
                        "floor_wer": FLOOR[d][0],
                        "floor_cer": FLOOR[d][1],
                        "beats_floor": (
                            ""
                            if sysn == "base"
                            else str(statistics.mean(wers) < FLOOR[d][0]).lower()
                        ),
                    }
                )
    out = pd.DataFrame(rows)
    out.to_csv("scores.tsv", sep="\t", index=False)
    long = out.melt(
        id_vars=["mode", "system", "direction"],
        value_vars=["wer_mean", "cer_mean"],
        var_name="metric",
        value_name="value",
    )
    long.to_csv("scores_long.tsv", sep="\t", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
