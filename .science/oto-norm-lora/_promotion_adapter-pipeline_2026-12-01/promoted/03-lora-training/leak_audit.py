#!/usr/bin/env python3
"""Probe 03 (oto-norm-lora): train/eval leak audit — collision scan, root
cause, and scoring impact.

Probe 01's exclusion drops corpus texts whose RAW form key-matches a test or
support cell (columns ORIGIN/OTS/INALI/OTQ/fon; key = NFC + casefold +
whitespace-collapse). It never keys the SYNTHESIZED (FST) forms: a surviving
raw text whose FST output equals a test cell re-introduces that test row
through the back door (the FST collapses near-duplicate raw variants onto
identical standardized forms). This script measures that leak end-to-end:

 (A) collision scan (training-example level): per direction, training source
     forms (probe 01 pairs.tsv) that key-match the eval input of a test row,
     and test gold cells that appear verbatim as a trained target;
 (B) root cause (corpus level): rerun elotl's Normalizer over all Otomí corpus
     rows, flag surviving rows whose FST output collides with any eval input
     or gold cell, and show the raw-text difference from the test cell that
     let the row survive exclusion;
 (C) impact: per-seed completion-mode WER with and without the colliding rows,
     and what the adapters actually emit on them (trained FST target vs gold).

Run from this probe folder:
  uv run --frozen python leak_audit.py
Writes leak_audit.txt.
"""

import csv
import pathlib
import re
import sys
import unicodedata
import warnings

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[4]
HARNESS = (
    REPO
    / ".science/oto-norm-slm-baseline/_promotion_untrained-baseline_2026-11-30/promoted/01-untrained-baseline"
)
PAIRS = REPO / ".science/oto-norm-lora/_promotion_adapter-pipeline_2026-12-01/promoted/01-pair-synthesis/pairs.tsv"
sys.path.insert(0, str(HARNESS))


def key(text):
    return (
        re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(text))).strip().casefold()
    )


def char_diffs(a, b):
    """Position-by-position differences (up to the common prefix length)."""
    a, b = str(a), str(b)
    d = [(i, x, y) for i, (x, y) in enumerate(zip(a, b)) if x != y]
    if len(a) != len(b):
        d.append(("len", len(a), len(b)))
    return d


def main():
    import pandas as pd
    import protocol as P

    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    test, _ = P.load_sets()
    eval_inputs = {d: P.source_column(test, d[0]) for d in P.DIRECTIONS}
    row_of = {
        d: {key(s): i for i, s in enumerate(eval_inputs[d])} for d in P.DIRECTIONS
    }
    gold_of = {d: P.gold_column(test, d) for d in P.DIRECTIONS}
    gold_row = {d: {key(g): i for i, g in enumerate(gold_of[d])} for d in P.DIRECTIONS}

    # ---------------------------------------------------------------- (A)
    say("=== (A) collision scan: probe-01 training source/target forms vs the eval set")
    pairs = list(csv.DictReader(PAIRS.open(encoding="utf-8"), delimiter="\t"))
    say(f"pairs.tsv rows: {len(pairs)}")
    hits = {}
    n_src_hit = {d: 0 for d in P.DIRECTIONS}
    tgt_in_gold = {d: set() for d in P.DIRECTIONS}
    for r in pairs:
        src, tgt = r["direction"].split("->")
        d = (src.lower(), tgt.lower())
        ks = key(r["source_form"])
        if ks in row_of[d]:
            n_src_hit[d] += 1
            hits.setdefault(d, {}).setdefault(row_of[d][ks], set()).add(
                (r["source_form"], r["target_form"])
            )
        ig = gold_row[d].get(key(r["target_form"]))
        if ig is not None:
            tgt_in_gold[d].add(ig)
    for d in P.DIRECTIONS:
        rows = sorted(hits.get(d, {}))
        say(
            f"{d[0]}->{d[1]}: {n_src_hit[d]} training pair rows have source == a "
            f"test row's eval input (rows {rows}); distinct test rows whose gold "
            f"appears verbatim as some trained target: {len(tgt_in_gold[d])} "
            f"{sorted(tgt_in_gold[d])}"
        )
        for idx in rows:
            say(
                f"  test df-row {idx} (paper index {test.at[idx, 'index']}), "
                f"eval input {eval_inputs[d][idx]!r}:"
            )
            for srcf, tgtf in sorted(hits[d][idx]):
                say(f"    trained source: {srcf!r}")
                say(
                    f"    trained target: {tgtf!r} | gold: "
                    f"{str(test.at[idx, d[1].upper()])!r} | target==gold (keyed): "
                    f"{key(tgtf) == key(test.at[idx, d[1].upper()])}"
                )

    # ---------------------------------------------------------------- (B)
    say("=== (B) root cause: corpus rows whose FST OUTPUT collides with the eval set")
    SETS = REPO / "data/fstvsicl/normalization/sentence_sets"
    excl = set()
    for name in ("oto_test_set.tsv", "oto_support_set.tsv"):
        for row in csv.DictReader((SETS / name).open(encoding="utf-8"), delimiter="\t"):
            for col in ("ORIGIN", "OTS", "INALI", "OTQ", "fon"):
                v = (row.get(col) or "").strip()
                if v:
                    excl.add(key(v))
    say(f"exclusion keys (raw text of every test/support cell): {len(excl)}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from elotl.otomi.orthography import Normalizer

        norms = {n: Normalizer(n) for n in ("ots", "inali", "otq")}
    corpus = (
        pathlib.Path(__import__("elotl").__file__).parent / "corpora" / "tsunkua.csv"
    )

    # which (norm, test-row) eval inputs and golds a FST_n output can hit
    eval_keys = {
        n: {d: row_of[d] for d in P.DIRECTIONS if d[0] == n}
        for n in ("ots", "inali", "otq")
    }
    gold_keys = {
        n: {d: gold_row[d] for d in P.DIRECTIONS if d[1] == n}
        for n in ("ots", "inali", "otq")
    }

    n_surv, n_fstcoll = 0, 0
    with corpus.open(encoding="utf-8") as fh:
        for lineno, row in enumerate(csv.reader(fh), 1):
            if len(row) <= 3 or not row[2].startswith("Otom"):
                continue
            raw = row[1].strip()
            kr = key(raw)
            survived = bool(kr) and kr not in excl
            if not survived:
                continue
            n_surv += 1
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                f = {n: norms[n].normalize(raw) for n in ("ots", "inali", "otq")}
            for n, outs in f.items():
                ko = key(outs)
                for d, rmap in eval_keys[n].items():
                    if ko in rmap:
                        n_fstcoll += 1
                        say(
                            f"  SURVIVING corpus row tsunkua.csv:{lineno} "
                            f"({row[2]} | {row[3]})"
                        )
                        say(f"    raw text: {raw!r}")
                        idx = rmap[ko]
                        say(
                            f"    FST_{n} == eval input of test row {idx} "
                            f"(paper index {test.at[idx, 'index']}) in direction "
                            f"{d[0]}->{d[1]}: {outs!r}"
                        )
                        say(
                            f"      raw text in exclusion set: {kr in excl} "
                            f"(raw vs that row's ORIGIN diffs, char index: raw: origin: "
                            f"{char_diffs(raw, test.at[idx, 'ORIGIN'])})"
                        )
                for d, gmap in gold_keys[n].items():
                    if ko in gmap and ko not in eval_keys[n].get(d, {}):
                        idx = gmap[ko]
                        say(
                            f"  NOTE surviving corpus row tsunkua.csv:{lineno}: "
                            f"FST_{n} == gold of test row {idx} in {d[0]}->{d[1]} "
                            f"(as a trained TARGET, not source): {outs!r}"
                        )
    say(
        f"surviving corpus rows checked: {n_surv}; FST-output collisions found: {n_fstcoll}"
    )

    # ---------------------------------------------------------------- (C)
    say("=== (C) scoring impact: completion-mode WER with vs without colliding rows")
    TGT = {"ots": "ots", "otq": "otq", "inali": "inali"}
    for d in P.DIRECTIONS:
        rows = sorted(hits.get(d, {}))
        if not rows:
            say(f"{d[0]}->{d[1]}: no colliding rows")
            continue
        keep = [i for i in range(len(gold_of[d])) if i not in rows]
        parts = []
        for s in (0, 1, 2):
            f = HERE / "predictions" / f"completion__seed{s}__{d[0]}2{d[1]}.tsv"
            preds = [
                P.clean_prediction(o, TGT[d[1]])
                for o in pd.read_csv(f, sep="\t").output.astype(str)
            ]
            w_all, _ = P.score(preds, gold_of[d])
            w_ex, _ = P.score([preds[i] for i in keep], [gold_of[d][i] for i in keep])
            parts.append(f"seed{s}: {w_all:.2f} -> {w_ex:.2f}")
        say(f"{d[0]}->{d[1]} (exclude rows {rows}): " + " | ".join(parts))
        for idx in rows:
            trained = sorted({t for _, t in hits[d][idx]})
            gold = str(test.at[idx, d[1].upper()])
            for s in (0, 1, 2):
                f = HERE / "predictions" / f"completion__seed{s}__{d[0]}2{d[1]}.tsv"
                out = pd.read_csv(f, sep="\t").iloc[idx]
                pred = P.clean_prediction(str(out.output), TGT[d[1]])
                say(f"  {d[0]}->{d[1]} row {idx} seed{s}: adapter output {pred!r}")
                say(
                    f"    == trained FST target (keyed): "
                    f"{key(pred) in {key(t) for t in trained}} | == gold (keyed): "
                    f"{key(pred) == key(gold)}"
                )

    (HERE / "leak_audit.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
