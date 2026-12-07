"""Score the predictions (laptop): clean each raw output, score with the
validated harness (gold = the target norm's lowercased test-set column; see
protocol), aggregate per setting x direction as mean +/- variance over seeds,
and compare against Table 3 (FST row and best published ICL).

Run: uv run python score_predictions.py   (from this probe folder)
Writes scores.tsv and scores_long.tsv.
"""

import statistics
from collections import defaultdict
from pathlib import Path

import pandas as pd
import protocol as P

TGT_LABELS = {"ots": "OTS", "otq": "OTQ", "inali": "INALI"}


def main():
    test, _ = P.load_sets()
    per = defaultdict(list)  # (setting, dir) -> [(wer, cer)]
    for f in sorted(Path("predictions").glob("*__*__*2*.tsv")):
        _, setting, dpart = f.stem.split("__")
        src, tgt = dpart.split("2")
        d = (src, tgt)
        gold = P.gold_column(test, d)
        df = pd.read_csv(f, sep="\t")
        preds = [
            P.clean_prediction(o, TGT_LABELS[tgt].lower())
            for o in df.output.astype(str)
        ]
        if len(preds) != len(gold):
            raise SystemExit(f"{f}: {len(preds)} rows != {len(gold)} gold")
        wer, cer = P.score(preds, gold)
        per[(setting, d)].append((wer, cer))

    rows = []
    for setting in P.SETTINGS:
        for d in P.DIRECTIONS:
            vals = per.get((setting, d))
            if not vals:
                continue
            wers = [v[0] for v in vals]
            cers = [v[1] for v in vals]
            pub_fst = P.TABLE3[("fst", None, d)]
            best = min(
                (P.TABLE3[(m, setting, d)], m)
                for m in ["gpt-4o", "gpt-3.5-turbo", "llama3.3-70b", "llama3.1-70b"]
            )
            rows.append(
                {
                    "setting": setting,
                    "direction": "→".join(d),
                    "wer_mean": round(statistics.mean(wers), 2),
                    "wer_var": round(statistics.pvariance(wers), 3),
                    "cer_mean": round(statistics.mean(cers), 2),
                    "cer_var": round(statistics.pvariance(cers), 3),
                    "fst_wer": pub_fst[0],
                    "fst_cer": pub_fst[1],
                    "best_icl_model": best[1],
                    "best_icl_wer": best[0][0],
                    "best_icl_cer": best[0][1],
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv("scores.tsv", sep="\t", index=False)
    long = out.melt(
        id_vars=["setting", "direction"],
        value_vars=["wer_mean", "cer_mean"],
        var_name="metric",
        value_name="value",
    )
    long.to_csv("scores_long.tsv", sep="\t", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
