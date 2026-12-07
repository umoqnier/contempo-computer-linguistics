"""Harness gate (laptop): score every published clean_results file with the
ported metric and compare against Table 3 (DOI 10.18653/v1/2025.findings-emnlp.867).

Gate criterion (recorded before the first run): all present files reproduce
their Table 3 cell within +/-0.3 pp (WER and CER); the known gap (no published
clean file for the FST on the mixed direction) is reported, not failed.

Scoring gold: the TARGET norm's test-set column, lowercased. Evidence that
this is the published reading: under INALI-gold-everywhere (what the repo's
committed Evaluation.ipynb hardcodes) every target=OTS cell disagrees with
Table 3 while every cell reproduces exactly under target-norm gold; the repo's
own colab_eval per-sentence file carries the per-direction target gold in its
REFERENCE column (see this probe's Method).

Run: uv run python validate_harness.py   (from this probe folder)
Writes harness_gate.tsv and prints the table.
"""

import pandas as pd
import protocol as P

TOL = 0.3

SYSTEMS = [
    ("fst", None),
    ("gpt-4o", "zero-shot"),
    ("gpt-4o", "few-shot"),
    ("gpt-3.5-turbo", "zero-shot"),
    ("gpt-3.5-turbo", "few-shot"),
    ("llama3.1-70b", "zero-shot"),
    ("llama3.1-70b", "few-shot"),
    ("llama3.3-70b", "zero-shot"),
    ("llama3.3-70b", "few-shot"),
]


def main():
    test, _ = P.load_sets()
    rows = []
    for system, setting in SYSTEMS:
        for d in P.DIRECTIONS:
            if (system, setting, d) not in P.TABLE3:
                continue
            pub_wer, pub_cer = P.TABLE3[(system, setting, d)]
            f = P.clean_file_for(system, setting, d)
            if f is None:
                rows.append(
                    [
                        system,
                        setting or "-",
                        "→".join(d),
                        pub_wer,
                        None,
                        pub_cer,
                        None,
                        None,
                        "no-file",
                    ]
                )
                continue
            df = pd.read_csv(f, sep="\t")
            preds = df.iloc[:, 1].astype(str).str.lower().fillna("").tolist()
            if len(preds) != len(test):
                rows.append(
                    [
                        system,
                        setting or "-",
                        "→".join(d),
                        pub_wer,
                        None,
                        pub_cer,
                        None,
                        None,
                        f"row-count {len(preds)}",
                    ]
                )
                continue
            wer, cer = P.score(preds, P.gold_column(test, d))
            delta = max(abs(wer - pub_wer), abs(cer - pub_cer))
            rows.append(
                [
                    system,
                    setting or "-",
                    "→".join(d),
                    pub_wer,
                    round(wer, 2),
                    pub_cer,
                    round(cer, 2),
                    round(delta, 3),
                    "PASS" if delta <= TOL else "FAIL",
                ]
            )
    out = pd.DataFrame(
        rows,
        columns=[
            "system",
            "setting",
            "direction",
            "wer_table3",
            "wer_harness",
            "cer_table3",
            "cer_harness",
            "max_abs_delta",
            "gate",
        ],
    )
    out.to_csv("harness_gate.tsv", sep="\t", index=False)
    print(out.to_string(index=False))
    n_pass = (out.gate == "PASS").sum()
    n_fail = (out.gate == "FAIL").sum()
    n_nofile = (out.gate == "no-file").sum()
    print(f"\nPASS {n_pass}  FAIL {n_fail}  no-file {n_nofile}")
    print("GATE:", "MET" if n_fail == 0 and n_pass >= 40 else "NOT MET")


if __name__ == "__main__":
    main()
