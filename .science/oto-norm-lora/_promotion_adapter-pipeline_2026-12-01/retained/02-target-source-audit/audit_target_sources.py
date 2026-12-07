#!/usr/bin/env python3
"""Probe 02 (oto-norm-lora): per target norm, decide FST targets vs native
targets by measuring each candidate against test-set gold spelling style, and
measure the word-conflict rate of the mixed recipe. No training here.

Run from this probe folder:
    uv run --frozen python audit_target_sources.py

Outputs (here): audit_results.tsv. Pre-registered criterion (probe README):
adopt native (option A) per norm iff JS-to-gold(native) < JS-to-gold(FST)
AND word-conflict rate < 2%.
"""

import csv
import math
import pathlib
import re
import sys
import unicodedata
from collections import Counter

import elotl
from elotl.otomi.orthography import Normalizer

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[3]
SETS = REPO / "data/fstvsicl/normalization/sentence_sets"
CORPUS = pathlib.Path(elotl.__file__).parent / "corpora" / "tsunkua.csv"

EXCLUDE_COLS = ("ORIGIN", "OTS", "INALI", "OTQ", "fon")
NORMS = ("ots", "inali", "otq")
# native provenance family per target norm (probe 01's families; OTQ has none)
NATIVE_FAMILY = {"inali": "Mezquital", "ots": "Estado de México", "otq": None}
CONFLICT_BAR = 0.02


def key(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip().casefold()


def chars(text):
    """Character multiset for distribution comparison (style, not identity)."""
    return key(text)


def dist(texts):
    c = Counter()
    for t in texts:
        c.update(chars(t))
    return c


def jsd(d1, d2):
    n1, n2 = sum(d1.values()), sum(d2.values())
    keys = set(d1) | set(d2)
    h = 0.0
    for k in keys:
        p, q = d1.get(k, 0) / n1, d2.get(k, 0) / n2
        m = (p + q) / 2
        h += 0.5 * (p * math.log2(p / m) if p else 0) + 0.5 * (
            q * math.log2(q / m) if q else 0
        )
    return h


def rate(d, chars_of_interest):
    n = sum(d.values())
    return {c: 1000.0 * d.get(c, 0) / n for c in chars_of_interest}


def main():
    # exclusion + surviving slice exactly as probe 01
    excl = set()
    for name in ("oto_test_set.tsv", "oto_support_set.tsv"):
        for row in csv.DictReader((SETS / name).open(encoding="utf-8"), delimiter="\t"):
            for col in EXCLUDE_COLS:
                v = (row.get(col) or "").strip()
                if v:
                    excl.add(key(v))
    seen, texts = set(), []
    for row in csv.reader(CORPUS.open(encoding="utf-8")):
        if len(row) > 3 and row[2].startswith("Otom"):
            k = key(row[1])
            if k and k not in excl and k not in seen:
                seen.add(k)
                texts.append((row[1].strip(), row[2]))
    assert len(texts) == 4647, f"expected the probe-01 slice of 4,647, got {len(texts)}"

    norms = {n: Normalizer(n) for n in NORMS}
    fst = {n: [norms[n].normalize(t) for t, _ in texts] for n in NORMS}

    gold = {}
    for row in csv.DictReader(
        (SETS / "oto_test_set.tsv").open(encoding="utf-8"), delimiter="\t"
    ):
        for n in NORMS:
            gold.setdefault(n, []).append(row[n.upper()])

    rows = []
    for n in NORMS:
        fst_d = dist(fst[n])
        gold_d = dist(gold[n])
        js_fst = jsd(fst_d, gold_d)
        fam = NATIVE_FAMILY[n]
        native = [t for t, lab in texts if fam and fam in lab] if fam else []
        if native:
            nat_d = dist(native)
            js_nat = jsd(nat_d, gold_d)
            # word-conflict rate: native word vs FST target word, same sentence
            conf = tot = 0
            for t, lab in texts:
                if fam in lab:
                    w_nat = chars(t).split()
                    w_fst = chars(norms[n].normalize(t)).split()
                    for a, b in zip(w_nat, w_fst):
                        tot += 1
                        if a != b:
                            conf += 1
            conflict = conf / tot if tot else float("nan")
        else:
            js_nat, conflict = float("nan"), float("nan")

        # diagnostic classes: top-8 characters ranked by |FST rate - native rate|
        # (or vs gold when no native candidate)
        ref = nat_d if native else gold_d
        all_c = set(fst_d) | set(ref)
        nf, nr = sum(fst_d.values()), sum(ref.values())
        diag = sorted(
            all_c,
            key=lambda c: abs(fst_d.get(c, 0) / nf - ref.get(c, 0) / nr),
            reverse=True,
        )[:8]
        rf = rate(fst_d, diag)
        rn = rate(nat_d, diag) if native else {}

        if native:
            decision = "A" if (js_nat < js_fst and conflict < CONFLICT_BAR) else "B"
        else:
            decision = "B (no native candidate)"
        rows.append(
            {
                "target_norm": n,
                "n_native_rows": len(native),
                "js_fst_to_gold": round(js_fst, 5),
                "js_native_to_gold": round(js_nat, 5) if native else "",
                "word_conflict_rate": round(conflict, 4) if native else "",
                "criterion": f"js_native<js_fst AND conflict<{CONFLICT_BAR}",
                "decision": decision,
                **{f"fst_per1k_{c}": round(rf[c], 2) for c in diag},
                **{
                    f"nat_per1k_{c}": (round(rn[c], 2) if c in rn else "") for c in diag
                },
            }
        )

    out = HERE / "audit_results.tsv"
    fieldnames = list({k for r in rows for k in r})
    # stable order: decision columns first, diagnostic per1k columns after
    fieldnames.sort(key=lambda k: (k.startswith(("fst_per1k_", "nat_per1k_")), k))
    with out.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(
            fh, fieldnames=fieldnames, delimiter="\t", extrasaction="ignore"
        )
        w.writeheader()
        w.writerows(rows)

    for r in rows:
        print(
            f"target {r['target_norm']:5s} js_fst={r['js_fst_to_gold']} "
            f"js_native={r['js_native_to_gold']} conflict={r['word_conflict_rate']} "
            f"-> {r['decision']}"
        )
    print(f"wrote {out}")


if __name__ == "__main__":
    sys.exit(main())
