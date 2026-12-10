#!/usr/bin/env python3
"""Figuras del proyecto (altair).

0) learning-curves: curvas de entrenamiento del LoRA (pérdida, exactitud de
   token, entropía, tasa de aprendizaje) por semilla, leídas de los recibos que
   escribe 03_train_lora.py. No depende de 04/05: se puede generar con 1, 2 o 3
   semillas ya entrenadas.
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
import json
import pathlib
import sys

import altair as alt
import pandas as pd

argparse.ArgumentParser(
    description="Figuras altair (curvas de train y out/scores.tsv)"
).parse_args()

HERE = pathlib.Path(__file__).resolve().parent
SCORES = HERE / "out" / "scores.tsv"
ADAPTERS = HERE / "out" / "adapters"
FIGS = HERE / "out" / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

# --- 0) curvas de aprendizaje, desde log_history de los recibos de train -----
# (key del log, título del eje, escala). El objetivo real de train es la
# exactitud de token de la destilación; la pérdida es su proxy optimizado.
CURVES = [
    ("loss", "Pérdida (escala log)", "log"),
    ("mean_token_accuracy", "Exactitud de token (objetivo de train)", None),
    ("entropy", "Entropía de la política", None),
    ("learning_rate", "Tasa de aprendizaje (coseno)", None),
]

curve_rows = []
for receipt in sorted(ADAPTERS.glob("seed*/train_receipt.json")):
    seed = receipt.parent.name.removeprefix("seed")
    for entry in json.loads(receipt.read_text()).get("log_history", []):
        if entry.get("step") is None:
            continue
        # el recibo trae filas de train (loss, mean_token_accuracy, ...) y, si se
        # corrio con --val-frac, filas de eval (eval_loss, eval_mean_token_...).
        # Se vuelcan a formato largo: (semilla, paso, split, metrica, valor).
        for k, v in entry.items():
            if k in ("step", "num_tokens") or not isinstance(v, (int, float)):
                continue
            split, metric = ("dev", k[5:]) if k.startswith("eval_") else ("train", k)
            curve_rows.append(
                {
                    "seed": seed,
                    "step": entry["step"],
                    "split": split,
                    "metric": metric,
                    "value": v,
                }
            )

if curve_rows:
    cdf = pd.DataFrame(curve_rows)
    seeds = sorted(cdf["seed"].unique())
    splits_present = [s for s in ("train", "dev") if s in set(cdf["split"])]
    panels = []
    for i, (key, title, scale_type) in enumerate(CURVES):
        sub = cdf[cdf["metric"] == key]
        if sub.empty:
            continue
        if scale_type == "log" and sub["value"].min() <= 0:
            scale_type = None  # la escala log no admite ceros
        base = alt.Chart(alt.Data(values=sub.to_dict("records"))).encode(
            x=alt.X("step:Q", title="paso de optimización" if i == 0 else None),
            y=alt.Y(
                "value:Q",
                title=title,
                scale=alt.Scale(type=scale_type) if scale_type else None,
            ),
            color=alt.Color(
                "seed:N",
                title="semilla",
                legend=alt.Legend(orient="top", titleOrient="top") if i == 0 else None,
                scale=alt.Scale(domain=seeds, range=["#1f77b4", "#d62728", "#2ca02c"]),
            ),
            tooltip=["step:Q", "seed:N", "split:N", "value:Q"],
        )
        # train en continuo; dev (si existe) en discontinuo: el gap entre las dos
        # curvas ES el overfitting, y es lo que esta figura tiene que dejar ver
        panel = None
        for s in splits_present:
            sub_s = sub[sub["split"] == s]
            kwargs = {"point": len(sub_s) < 200, "strokeWidth": 1.5}
            if s != "train":
                kwargs["strokeDash"] = [5, 3]
            layer = base.mark_line(**kwargs).transform_filter(
                alt.FieldEqualPredicate(field="split", equal=s)
            )
            panel = layer if panel is None else panel + layer
        panels.append(
            panel.properties(
                title=alt.TitleParams(title, anchor="start", fontSize=12),
                width=230,
                height=190,
            )
        )
    curves_png = FIGS / "learning-curves.png"
    n_dev = int((cdf["split"] == "dev").sum())
    (
        alt.concat(*panels)
        .resolve_scale(y="independent", color="shared")
        .properties(
            title=f"Curvas de aprendizaje del LoRA: {len(seeds)} semilla(s), "
            f"{len(cdf)} registros de log"
            + (" (continuo=train, discontinuo=validación)" if n_dev else ""),
            usermeta={"seeds": seeds, "metrics": [k for k, _, _ in CURVES]},
        )
        .configure(view={"stroke": None})
        .configure_axis(labelFontSize=10, titleFontSize=11)
        .save(curves_png, ppi=150)
    )
    print(
        f"escrita {curves_png.relative_to(HERE)} ({len(cdf)} registros, seeds {seeds}, "
        f"{n_dev} de validación)"
    )
else:
    print(
        f"aviso: no hay recibos en {ADAPTERS}/seed*/train_receipt.json; "
        "sin curvas de aprendizaje",
        file=sys.stderr,
    )

if not SCORES.exists():
    if not curve_rows:
        sys.exit(f"no existe {SCORES}: corre primero 05_score.py")
    sys.exit(0)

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
