#!/usr/bin/env python3
"""Probe 01 figures (oto-norm-lora): two claims, from audit.tsv.
1) pairs-per-direction: every direction clears the >=1,000 non-identity gate.
2) fst-vs-native-agreement: how far FST output sits from native spelling.
Run from this probe folder: uv run --frozen python make_figures.py"""

import csv
import pathlib

import altair as alt

HERE = pathlib.Path(__file__).resolve().parent
FIGS = HERE / "figures"
FIGS.mkdir(exist_ok=True)

rows = list(csv.DictReader((HERE / "audit.tsv").open(encoding="utf-8"), delimiter="\t"))
pairs = [
    {
        "direction": r["key"],
        "n": int(r["value"]),
        "pct": next(
            float(x["value"])
            for x in rows
            if x["scope"] == "pairs"
            and x["key"] == r["key"]
            and x["metric"] == "pct_nonidentity"
        ),
    }
    for r in rows
    if r["scope"] == "pairs" and r["metric"] == "n_nonidentity"
]
order = [p["direction"] for p in pairs]
agree = [
    {
        "group": r["key"],
        "rate_pct": 100.0 * float(r["value"]),
        "n": next(
            int(x["value"])
            for x in rows
            if x["scope"] == "agreement"
            and x["key"] == r["key"]
            and x["metric"] == "n_rows"
        ),
    }
    for r in rows
    if r["scope"] == "agreement" and r["metric"] == "agreement_rate"
]

base = alt.Chart(alt.Data(values=pairs)).encode(
    x=alt.X("n:Q", title="non-identity pairs (count)"),
    y=alt.Y("direction:N", title="direction", sort=order),
)
gate = (
    alt.Chart(alt.Data(values=[{"g": 1000}]))
    .mark_rule(color="firebrick", strokeDash=[6, 4])
    .encode(x="g:Q")
)
labels = base.mark_text(align="left", dx=4).encode(
    text=alt.Text("pct:Q", format=".1f", title=None)
)
(
    (base.mark_bar(size=22) + gate + labels)
    .properties(
        title="Every direction clears the ≥1,000 non-identity pair gate (labels: % non-identity)",
        width=520,
        height=220,
    )
    .configure(view={"stroke": None})
    .save(FIGS / "pairs-per-direction.png", ppi=150)
)

base_a = alt.Chart(alt.Data(values=agree)).encode(
    x=alt.X(
        "rate_pct:Q",
        title="agreement (%, sentence exact match after FST)",
        scale=alt.Scale(domain=[0, 100]),
    ),
    y=alt.Y("group:N", title="provenance group vs FST norm"),
)
lab_a = base_a.mark_text(align="left", dx=4).encode(
    text=alt.Text("n:Q", title=None, format=","),
)
(
    (base_a.mark_bar(size=22, color="#4c78a8") + lab_a)
    .properties(
        title="FST-vs-native sentence agreement (decision-B ceiling; n = sentences per group)",
        width=520,
        height=140,
    )
    .configure(view={"stroke": None})
    .save(FIGS / "fst-vs-native-agreement.png", ppi=150)
)
print("wrote figures/pairs-per-direction.png, figures/fst-vs-native-agreement.png")
