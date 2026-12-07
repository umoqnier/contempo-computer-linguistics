#!/usr/bin/env python3
"""Probe 02 figure (oto-norm-lora): one claim — FST targets sit closer to gold
character style than native spelling for every target norm. JS divergence to
the test-set gold distribution per candidate per norm.
Run from this probe folder: uv run --frozen python make_figures.py"""

import csv
import pathlib

import altair as alt

HERE = pathlib.Path(__file__).resolve().parent
FIGS = HERE / "figures"
FIGS.mkdir(exist_ok=True)

rows = list(
    csv.DictReader((HERE / "audit_results.tsv").open(encoding="utf-8"), delimiter="\t")
)
data = []
for r in rows:
    data.append(
        {
            "norm": r["target_norm"].upper(),
            "candidate": "FST output",
            "js": float(r["js_fst_to_gold"]),
        }
    )
    if r["js_native_to_gold"]:
        data.append(
            {
                "norm": r["target_norm"].upper(),
                "candidate": "corpus-native",
                "js": float(r["js_native_to_gold"]),
            }
        )

chart = (
    alt.Chart(alt.Data(values=data))
    .mark_bar(size=22)
    .encode(
        x=alt.X(
            "js:Q",
            title="JS divergence to gold character distribution (bits)",
            scale=alt.Scale(nice=True),
        ),
        y=alt.Y("norm:N", title="target norm", sort=["INALI", "OTS", "OTQ"]),
        color=alt.Color(
            "candidate:N",
            title=None,
            scale=alt.Scale(scheme="tableau20", domain=["FST output", "corpus-native"]),
        ),
        tooltip=["norm:N", "candidate:N", "js:Q"],
    )
    .properties(
        title="FST targets are closer to gold style than native spelling, in every target norm",
        width=520,
        height=180,
    )
    .configure(view={"stroke": None})
)
chart.save(FIGS / "js-to-gold-by-candidate.png", ppi=150)
print("wrote figures/js-to-gold-by-candidate.png")
