#!/usr/bin/env python3
"""Probe 03 figures (oto-norm-lora), from scores.tsv.
1) wer-by-direction: per direction, bars for the untrained control and the
   LoRA adapter (mean of 3 seeds, error bars = +-1 sd) in completion mode,
   against the three reference lines: untrained few-shot floor (chat), the
   published FST, and best published ICL few-shot.
2) mode-gap: completion vs chat WER per direction for the adapter (mean over
   seeds) — how much the unseen chat container costs.
Run from this probe folder: uv run --frozen python make_figures.py"""

import pathlib

import altair as alt
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
FIGS = HERE / "figures"
FIGS.mkdir(exist_ok=True)

df = pd.read_csv(HERE / "scores.tsv", sep="\t")
comp = df[df["mode"] == "completion"]
order = list(dict.fromkeys(comp["direction"]))  # protocol order
LORA = "LoRA (mean of 3 seeds)"

bars = pd.concat(
    [
        comp[comp["system"] == "base"].assign(system="untrained (same prompts)"),
        (
            comp[comp["system"] != "base"]
            .assign(_lora=LORA)
            .groupby("direction", sort=False)
            .agg(
                system=("_lora", "first"),
                wer_mean=("wer_mean", "mean"),
                wer_seed_sd=("wer_mean", lambda x: pd.Series(x).std(ddof=0)),
            )
            .reset_index()
        ),
    ],
    ignore_index=True,
)
seed_rows = (
    comp[comp["system"] != "base"]
    .groupby("direction", sort=False)["wer_mean"]
    .agg(["mean", lambda x: pd.Series(x).std(ddof=0)])
    .reset_index()
)
seed_rows.columns = ["direction", "wer_mean", "wer_seed_sd"]
err = seed_rows.assign(
    system=LORA,
    x=seed_rows.wer_mean - seed_rows.wer_seed_sd,
    x2=seed_rows.wer_mean + seed_rows.wer_seed_sd,
)

ref_rows = []
for d in order:
    r = comp[comp["direction"] == d].iloc[0]
    ref_rows += [
        {
            "direction": d,
            "ref": "untrained few-shot floor (chat)",
            "wer": r["floor_wer"],
        },
        {"direction": d, "ref": "published FST", "wer": r["fst_wer"]},
        {
            "direction": d,
            "ref": "best published ICL few-shot",
            "wer": r["best_icl_wer"],
        },
    ]

base_chart = (
    alt.Chart(alt.Data(values=bars.to_dict("records")))
    .encode(
        x=alt.X("wer_mean:Q", title="WER % (completion mode, lower is better)"),
        y=alt.Y("direction:N", title=None, sort=order),
        yOffset="system:N",
        color="system:N",
    )
    .mark_bar(height=14)
)
err_bar = (
    alt.Chart(
        alt.Data(values=err[["direction", "system", "x", "x2"]].to_dict("records"))
    )
    .mark_rule(color="black")
    .encode(
        x="x:Q",
        x2="x2:Q",
        y=alt.Y("direction:N", sort=order),
        yOffset="system:N",
    )
)
refs = (
    alt.Chart(alt.Data(values=ref_rows))
    .mark_rule(strokeDash=[5, 3], strokeWidth=2)
    .encode(
        x=alt.X("wer:Q"),
        y=alt.Y("direction:N", sort=order),
        color=alt.Color("ref:N", title="reference", scale=alt.Scale(scheme="set1")),
    )
)
seed_pts = (
    alt.Chart(
        alt.Data(
            values=comp[comp["system"] != "base"][["direction", "wer_mean", "system"]]
            .assign(system=LORA)
            .to_dict("records")
        )
    )
    .mark_point(color="black", size=45, filled=True)
    .encode(
        x=alt.X("wer_mean:Q"),
        y=alt.Y("direction:N", sort=order),
        yOffset=alt.YOffset("system:N"),
    )
)
(
    (base_chart + err_bar + seed_pts + refs)
    .resolve_scale(x="shared")
    .properties(
        title="Completion-mode WER: untrained control and LoRA vs published references",
        width=560,
        height=260,
    )
    .configure(view={"stroke": None})
    .save(FIGS / "wer-by-direction.png", ppi=150)
)

# --- 2) completion vs chat, adapter only ------------------------------------
ad = df[df["system"] != "base"]
mode_chart = (
    alt.Chart(alt.Data(values=ad.to_dict("records")))
    .encode(
        x=alt.X("wer_mean:Q", title="WER % (mean of 3 seeds)"),
        y=alt.Y("direction:N", title=None, sort=order),
        yOffset="mode:N",
        color="mode:N",
    )
    .mark_bar(height=14)
)
mode_refs = (
    alt.Chart(alt.Data(values=[r for r in ref_rows if r["ref"] == "published FST"]))
    .mark_rule(strokeDash=[5, 3], strokeWidth=1.5, color="firebrick")
    .encode(x=alt.X("wer:Q"), y=alt.Y("direction:N", sort=order))
)
(
    (mode_chart + mode_refs)
    .properties(
        title="Completion vs chat mode (LoRA, WER %; dashed = published FST)",
        width=560,
        height=240,
    )
    .configure(view={"stroke": None})
    .save(FIGS / "mode-gap.png", ppi=150)
)
print("wrote figures/wer-by-direction.png, figures/mode-gap.png")
