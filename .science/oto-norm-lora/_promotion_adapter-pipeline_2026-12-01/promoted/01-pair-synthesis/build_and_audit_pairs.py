#!/usr/bin/env python3
"""Probe 01 (oto-norm-lora): synthesize FST pair sets for the five published
directions from the elotl Otomí corpus, excluding every sentence that appears
in the paper's test or support sets, and audit them. No training here.

Run from this probe folder:
    uv run --frozen python build_and_audit_pairs.py

Outputs (here): pairs.tsv (gitignored if >5 MB), audit.tsv, sample_diffs.tsv.
Decision B (ADR-0001): both sides of every pair are py-elotl FST output.
"""

import collections
import csv
import pathlib
import re
import sys
import unicodedata

import elotl
from elotl.otomi.orthography import Normalizer

HERE = pathlib.Path(__file__).resolve().parent
# data/fstvsicl lives at the repo root (4 levels up from this probe folder:
# _promotion_.../promoted/01-pair-synthesis -> cycle -> oto-norm-lora -> .science -> repo root)
REPO = HERE.parents[4]
SETS = REPO / "data/fstvsicl/normalization/sentence_sets"
CORPUS = pathlib.Path(elotl.__file__).parent / "corpora" / "tsunkua.csv"

EXCLUDE_COLS = ("ORIGIN", "OTS", "INALI", "OTQ", "fon")  # skip index/rank/SOURCE
NORMS = ("ots", "inali", "otq")
DIRECTIONS = {
    "OTS->INALI": ("ots", "inali"),
    "OTS+OTQ->INALI": (("ots", "otq"), "inali"),  # mixed: both source forms
    "OTS->OTQ": ("ots", "otq"),
    "INALI->OTS": ("inali", "ots"),
    "OTQ->OTS": ("otq", "ots"),
}


def key(text: str) -> str:
    """Comparison key: NFC, casefolded, whitespace-collapsed."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip().casefold()


def load_exclusion() -> set:
    out = set()
    for name in ("oto_test_set.tsv", "oto_support_set.tsv"):
        with (SETS / name).open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
        for row in rows:
            for col in EXCLUDE_COLS:
                v = (row.get(col) or "").strip()
                if v:
                    out.add(key(v))
    return out


def load_corpus():
    """Otomí rows of tsunkua.csv: (text, label, source_title), in file order."""
    rows = []
    with CORPUS.open(encoding="utf-8") as fh:
        for row in csv.reader(fh):
            if len(row) > 3 and row[2].startswith("Otom"):
                rows.append((row[1].strip(), row[2], row[3]))
    return rows


def main():
    excl = load_exclusion()
    corpus = load_corpus()
    assert len(corpus) == 4923, f"expected 4,923 Otomí rows, got {len(corpus)}"

    norms = {n: Normalizer(n) for n in NORMS}

    texts, seen, n_excl = [], set(), 0
    for text, label, src in corpus:
        k = key(text)
        if not k or k in excl or k in seen:
            n_excl += 1
            continue
        seen.add(k)
        texts.append((text, label, src))

    # Canonical FST forms per surviving text
    forms = []
    for text, label, src in texts:
        forms.append((text, label, src, {n: norms[n].normalize(text) for n in NORMS}))

    # Pairs per direction + audit
    pair_rows = []
    audit = collections.defaultdict(lambda: collections.Counter())
    diffs = collections.defaultdict(list)
    for text, label, src, f in forms:
        for d, (srcs, tgt) in DIRECTIONS.items():
            for s in srcs if isinstance(srcs, tuple) else (srcs,):
                a, b = f[s], f[tgt]
                pair_rows.append((d, a, b))
                c = audit[("pairs", d)]
                c["n_rows"] += 1
                c["n_distinct"] = None  # fixed after dedup below
                if a != b:
                    c["n_nonidentity"] += 1
                    if len(diffs[d]) < 20:
                        diffs[d].append((a, b))

    distinct = collections.defaultdict(set)
    for d, a, b in pair_rows:
        distinct[d].add((a, b))
    for d in DIRECTIONS:
        audit[("pairs", d)]["n_distinct"] = len(distinct[d])

    # FST-vs-native agreement per provenance group (decision-B ceiling
    # measurement; labels used as hints only, never as training targets)
    agree = {
        "Mezquital(ote) vs FST_inali": ("Mezquital", "inali"),
        "Edomex(ots) vs FST_ots": ("Estado de México", "ots"),
    }
    for gname, (frag, n) in agree.items():
        c = audit[("agreement", gname)]
        for text, label, src, f in forms:
            if frag in label:
                c["n_rows"] += 1
                if key(text) == key(f[n]):
                    c["n_agree"] += 1
        c["agreement_rate"] = (
            c["n_agree"] / c["n_rows"] if c["n_rows"] else float("nan")
        )

    with (HERE / "pairs.tsv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["direction", "source_form", "target_form"])
        w.writerows(pair_rows)

    with (HERE / "audit.tsv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["scope", "key", "metric", "value"])
        w.writerow(["corpus", "tsunkua.csv", "n_otomi_rows", len(corpus)])
        w.writerow(["corpus", "tsunkua.csv", "n_dropped_excluded_or_dup", n_excl])
        w.writerow(["corpus", "tsunkua.csv", "n_surviving_texts", len(forms)])
        for (scope, k), c in audit.items():
            for metric, v in c.items():
                w.writerow([scope, k, metric, v])
                if metric == "n_rows" and scope == "pairs":
                    d = audit[(scope, k)]
                    w.writerow(
                        [scope, k, "pct_nonidentity", 100.0 * d["n_nonidentity"] / v]
                    )
                if metric == "n_distinct" and scope == "pairs":
                    d = audit[(scope, k)]
                    gate = 1000
                    w.writerow(
                        [
                            scope,
                            k,
                            "gate_1000_nonidentity",
                            "PASS" if d["n_nonidentity"] >= gate else "FAIL",
                        ]
                    )

    with (HERE / "sample_diffs.tsv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["direction", "source_form", "target_form"])
        for d in DIRECTIONS:
            for a, b in diffs[d]:
                w.writerow([d, a, b])

    print(f"surviving texts: {len(forms)} (dropped {n_excl})")
    for d in DIRECTIONS:
        c = audit[("pairs", d)]
        print(
            f"{d:16s} rows={c['n_rows']:5d} distinct={c['n_distinct']:5d} "
            f"nonidentity={c['n_nonidentity']:5d} "
            f"({100.0 * c['n_nonidentity'] / c['n_rows']:.1f}%)"
        )
    for gname in agree:
        c = audit[("agreement", gname)]
        print(
            f"agreement {gname}: {c['agreement_rate']:.3f} "
            f"({c['n_agree']}/{c['n_rows']})"
        )


if __name__ == "__main__":
    sys.exit(main())
