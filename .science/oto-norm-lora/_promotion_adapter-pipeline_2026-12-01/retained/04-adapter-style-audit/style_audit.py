#!/usr/bin/env python3
"""Probe 04 (oto-norm-lora): mechanism check for probe 03's win — did the
adapter SMOOTH the teacher's named style defects, or does its edge come from
somewhere else?

Same 191 test inputs, three distributions per direction: the local FST applied
to the test eval inputs (what the teacher does on this data), each seed's
cleaned adapter outputs (predictions/ from probe 03), and the test gold column.
Measurements (character-level style, probe 02's metrics — JS divergence and
per-1k character rates over NFC+casefold+collapsed text):

 (1) JS(adapter outputs, gold) vs JS(FST outputs, gold): if smoothing carries
     the win, the student's style sits CLOSER to gold than the teacher's;
 (2) the named INALI defect (probe 02): FST_INALI hypercorrects á/í — the
     a-acute/i-acute rate in FST vs adapter vs gold on this test set;
 (3) diagnostic table: the 8 characters with the largest |FST - gold| rate on
     this test set, rates for FST/gold/per-seed adapter.

Run from this probe folder:
  uv run --frozen python style_audit.py
Writes style_audit.tsv.
"""

import csv
import math
import pathlib
import re
import statistics
import sys
import unicodedata
import warnings
from collections import Counter

import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[3]
HARNESS = (
    REPO
    / ".science/oto-norm-slm-baseline/_promotion_untrained-baseline_2026-11-30/promoted/01-untrained-baseline"
)
PRED = REPO / ".science/oto-norm-lora/probes/03-lora-training/predictions"
sys.path.insert(0, str(HARNESS))

TGT = {"ots": "ots", "otq": "otq", "inali": "inali"}


def key(text):
    return (
        re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(text))).strip().casefold()
    )


def dist(texts):
    c = Counter()
    for t in texts:
        c.update(key(t))
    return c


def jsd(d1, d2):
    n1, n2 = sum(d1.values()), sum(d2.values())
    h = 0.0
    for k in set(d1) | set(d2):
        p, q = d1.get(k, 0) / n1, d2.get(k, 0) / n2
        m = (p + q) / 2
        h += 0.5 * (p * math.log2(p / m) if p else 0) + 0.5 * (
            q * math.log2(q / m) if q else 0
        )
    return h


def per1k(d, chars):
    n = sum(d.values())
    return {c: 1000.0 * d.get(c, 0) / n for c in chars}


def main():
    import protocol as P

    test, _ = P.load_sets()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from elotl.otomi.orthography import Normalizer

        norms = {n: Normalizer(n) for n in ("ots", "inali", "otq")}

    rows = []
    for d in P.DIRECTIONS:
        srcs = [str(s) for s in P.source_column(test, d[0])]
        gold = P.gold_column(test, d)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fst = [norms[d[1]].normalize(s) for s in srcs]

        gold_d = dist(gold)
        fst_d = dist(fst)
        js_fst = jsd(fst_d, gold_d)

        # adapter outputs per seed (cleaned exactly as scored in probe 03)
        ad_d, per_seed_js = {}, {}
        for s in (0, 1, 2):
            f = PRED / f"completion__seed{s}__{d[0]}2{d[1]}.tsv"
            preds = [
                P.clean_prediction(o, TGT[d[1]])
                for o in pd.read_csv(f, sep="\t").output.astype(str)
            ]
            ad_d[s] = dist(preds)
            per_seed_js[s] = jsd(ad_d[s], gold_d)

        # diagnostic classes on this test side: top-8 |FST - gold| rates, plus
        # the named á/í defect from probe 02 (always reported for INALI target)
        n_f, n_g = sum(fst_d.values()), sum(gold_d.values())
        diag = sorted(
            set(fst_d) | set(gold_d),
            key=lambda c: abs(fst_d.get(c, 0) / n_f - gold_d.get(c, 0) / n_g),
            reverse=True,
        )[:8]
        if d[1] == "inali":
            diag = diag + [c for c in ("\xe1", "\xed") if c not in diag]
        rf, rg = per1k(fst_d, diag), per1k(gold_d, diag)
        ra = {s: per1k(ad_d[s], diag) for s in ad_d}

        row = {
            "direction": f"{d[0]}->{d[1]}",
            "js_fst_to_gold": round(js_fst, 5),
            **{f"js_seed{s}_to_gold": round(per_seed_js[s], 5) for s in (0, 1, 2)},
            "js_adapter_mean_minus_fst": round(
                statistics.mean(per_seed_js.values()) - js_fst, 5
            ),
        }
        for c in diag:
            label = repr(c)[1:-1] or "space"
            row[f"per1k_gold_{label}"] = round(rg[c], 2)
            row[f"per1k_fst_{label}"] = round(rf[c], 2)
            for s in (0, 1, 2):
                row[f"per1k_seed{s}_{label}"] = round(ra[s][c], 2)
        rows.append(row)
        print(
            f"{row['direction']:16s} js_fst={js_fst:.5f} "
            f"js_adapter(mean)={statistics.mean(per_seed_js.values()):.5f} "
            f"delta={row['js_adapter_mean_minus_fst']:+.5f}",
            flush=True,
        )

    # focused view: the named á/í defect on the INALI-target directions
    print("á/í per 1k (gold | FST | seeds) on INALI-target test sets:")
    for row in rows:
        if not row["direction"].endswith("inali"):
            continue
        for c, lab in (("\xe1", "a-acute"), ("\xed", "i-acute")):
            vals = []
            for who in ("gold", "fst") + tuple(f"seed{s}" for s in (0, 1, 2)):
                col = f"per1k_{who}_{c}"
                if col in row:
                    vals.append(f"{who}={row[col]}")
            if vals:
                print(f"  {row['direction']} {lab}: " + " ".join(vals))

    out = HERE / "style_audit.tsv"
    fieldnames = list(rows[0])
    for r in rows:  # diagnostic classes differ per direction: union, ordered
        for k in r:
            if k not in fieldnames:
                fieldnames.append(k)
    with out.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(
            fh, fieldnames=fieldnames, delimiter="\t", extrasaction="ignore"
        )
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    sys.exit(main())
