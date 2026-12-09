#!/usr/bin/env python3
"""Figuras del proyecto (altair), desde out/scores.tsv.

1) wer-by-direction: por dirección, barras del control sin entrenar y del
   adapter LoRA (media de seeds, barras de error ±1 sd, puntos por seed) en
   modo completion, contra las líneas de referencia: piso sin entrenar
   (few-shot chat), FST publicado y mejor ICL few-shot publicado.
2) mode-gap: WER completion vs chat del adapter por dirección (media sobre
   seeds) — lo que cuesta el contenedor chat no visto en entrenamiento.

Salidas en out/figures/ (PNG vía vl-convert-python).

Uso (cwd = proyecto/pipeline/):
    uv run --frozen --no-sync python make_figures.py
"""

import argparse
import pathlib
import sys

import altair as alt
import pandas as pd

argparse.ArgumentParser(description="Figuras altair desde out/scores.tsv").parse_args()

HERE = pathlib.Path(__file__).resolve().parent
SCORES = HERE / "out" / "scores.tsv"
FIGS = HERE / "out" / "figures"
if not SCORES.exists():
    sys.exit(f"no existe {SCORES}: corre primero 05_score.py")
FIGS.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(SCORES, sep="\t")
comp = df[df["mode"] == "completion"]
order = list(dict.fromkeys(comp["direction"]))  # orden del protocolo
n_seeds = int(comp[comp["system"] != "base"]["n_seeds"].max())
LORA = f"LoRA (media de {n_seeds} seeds)"

bars = pd.concat(
    [
        comp[comp["system"] == "base"].assign(system="sin entrenar (mismos prompts)"),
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
            "ref": "piso sin entrenar few-shot (chat)",
            "wer": r["floor_wer"],
        },
        {"direction": d, "ref": "FST publicado", "wer": r["fst_wer"]},
        {
            "direction": d,
            "ref": "mejor ICL few-shot publicado",
            "wer": r["best_icl_wer"],
        },
    ]

base_chart = (
    alt.Chart(alt.Data(values=bars.to_dict("records")))
    .encode(
        x=alt.X("wer_mean:Q", title="WER % (modo completion, menor es mejor)"),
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
        color=alt.Color("ref:N", title="referencia", scale=alt.Scale(scheme="set1")),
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
        title="WER modo completion: control sin entrenar y LoRA vs referencias publicadas",
        width=560,
        height=260,
    )
    .configure(view={"stroke": None})
    .save(FIGS / "wer-by-direction.png", ppi=150)
)

# --- 2) completion vs chat, solo adapter ------------------------------------
ad = df[df["system"] != "base"]
mode_chart = (
    alt.Chart(alt.Data(values=ad.to_dict("records")))
    .encode(
        x=alt.X("wer_mean:Q", title=f"WER % (media de {n_seeds} seeds)"),
        y=alt.Y("direction:N", title=None, sort=order),
        yOffset="mode:N",
        color="mode:N",
    )
    .mark_bar(height=14)
)
mode_refs = (
    alt.Chart(alt.Data(values=[r for r in ref_rows if r["ref"] == "FST publicado"]))
    .mark_rule(strokeDash=[5, 3], strokeWidth=1.5, color="firebrick")
    .encode(x=alt.X("wer:Q"), y=alt.Y("direction:N", sort=order))
)
(
    (mode_chart + mode_refs)
    .properties(
        title="Modo completion vs chat (LoRA, WER %; discontinua = FST publicado)",
        width=560,
        height=240,
    )
    .configure(view={"stroke": None})
    .save(FIGS / "mode-gap.png", ppi=150)
)
print("escritas out/figures/wer-by-direction.png, out/figures/mode-gap.png")
