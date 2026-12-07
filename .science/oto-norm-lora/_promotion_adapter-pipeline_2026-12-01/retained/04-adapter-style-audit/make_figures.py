#!/usr/bin/env python3
"""Probe 04 figures (oto-norm-lora), from style_audit.tsv.
1) js-to-gold: per direction, character-style JS divergence to gold for the
   local FST vs the adapter (mean of 3 seeds) — the smoothing claim.
2) grapheme-rates: gold vs FST vs adapter (seed 0) per 1k chars for the
   diagnostic grapheme classes (j, h, c, s, t) per direction — where the
   student copies the teacher and where it does not.
Run from this probe folder: uv run --frozen python make_figures.py"""

import csv
import pathlib

import altair as alt

HERE = pathlib.Path(__file__).resolve().parent
FIGS = HERE / "figures"
FIGS.mkdir(exist_ok=True)

rows = list(
    csv.DictReader((HERE / "style_audit.tsv").open(encoding="utf-8"), delimiter="\t")
)
order = [r["direction"] for r in rows]

data = []
for r in rows:
    data.append(
        {
            "direction": r["direction"],
            "system": "FST (local)",
            "js": float(r["js_fst_to_gold"]),
        }
    )
    data.append(
        {
            "direction": r["direction"],
            "system": "LoRA adapter (mean of 3 seeds)",
            "js": round(sum(float(r[f"js_seed{s}_to_gold"]) for s in (0, 1, 2)) / 3, 5),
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
        y=alt.Y("direction:N", title=None, sort=order[::-1]),
        color=alt.Color(
            "system:N",
            title=None,
            scale=alt.Scale(
                scheme="tableau20",
                domain=["FST (local)", "LoRA adapter (mean of 3 seeds)"],
            ),
        ),
        tooltip=["direction:N", "system:N", "js:Q"],
    )
    .properties(
        width=640,
        height=240,
        title="Character style vs gold: the student is closer than the teacher",
    )
)
chart.save(FIGS / "js-to-gold.png")

# grapheme-class rates (j, h, c, s, t) where measured
RATE_CLASSES = ["j", "h", "c", "s", "t"]
rdata = []
for r in rows:
    for c in RATE_CLASSES:
        for col, label in (
            ("per1k_gold_" + c, "gold"),
            ("per1k_fst_" + c, "FST (local)"),
            ("per1k_seed0_" + c, "adapter (seed 0)"),
        ):
            if col in r and r[col] != "":
                rdata.append(
                    {
                        "direction": r["direction"],
                        "class": c,
                        "system": label,
                        "per1k": float(r[col]),
                    }
                )

chart2 = (
    alt.Chart(alt.Data(values=rdata))
    .mark_bar(size=10)
    .encode(
        x=alt.X("per1k:Q", title="rate per 1k characters"),
        y=alt.Y("class:N", title="grapheme class", sort=RATE_CLASSES[::-1]),
        row=alt.Row("direction:N", sort=order[::-1], title=None),
        color=alt.Color("system:N", title=None, scale=alt.Scale(scheme="tableau20")),
        tooltip=["direction:N", "class:N", "system:N", "per1k:Q"],
    )
    .properties(
        width=300,
        height=110,
        title="Where the student copies the teacher, and where it does not",
    )
)
chart2.save(FIGS / "grapheme-rates.png")
print("wrote figures/js-to-gold.png, figures/grapheme-rates.png")
