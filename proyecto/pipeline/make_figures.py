#!/usr/bin/env python3
"""Figuras del proyecto (altair).

0) learning-curves: pérdida de train y validación por semilla, leída de los
   recibos que escribe 03_train_lora.py. No depende de 04/05: se puede generar
   con 1, 2 o 3 semillas ya entrenadas.
1) wer-by-direction: resultados LoRA por semilla y medias del Qwen sin entrenar
   (0-shot y 10-shot), frente a FST e ICL publicados.
2) mode-gap: LoRA completion/chat y baseline sin entrenar en paneles separados.
   Las direcciones van en X y el WER (%) en Y en ambas figuras.

Salidas en out/figures/ (PNG vía vl-convert-python).

Uso (cwd = proyecto/pipeline/):
    uv run --frozen --no-sync python make_figures.py
"""

import json
import pathlib
import sys

import altair as alt
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
SCORES = HERE / "out" / "scores.tsv"
BASELINE = HERE / "out" / "untrained_baseline.tsv"
ADAPTERS = HERE / "out" / "adapters"
FIGS = HERE / "out" / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

# --- 0) pérdida de train y validación, desde log_history de los recibos ------
curve_rows = []
for receipt in sorted(ADAPTERS.glob("seed*/train_receipt.json")):
    seed = receipt.parent.name.removeprefix("seed")
    for entry in json.loads(receipt.read_text()).get("log_history", []):
        if entry.get("step") is None:
            continue
        for key, split in (("loss", "train"), ("eval_loss", "validación")):
            value = entry.get(key)
            if isinstance(value, (int, float)):
                curve_rows.append(
                    {
                        "seed": seed,
                        "step": entry["step"],
                        "split": split,
                        "loss": value,
                    }
                )

if curve_rows:
    cdf = pd.DataFrame(curve_rows)
    seeds = sorted(cdf["seed"].unique())
    base = alt.Chart(alt.Data(values=cdf.to_dict("records"))).encode(
        x=alt.X("step:Q", title="Paso de entrenamiento"),
        y=alt.Y("loss:Q", title="Pérdida (escala log)", scale=alt.Scale(type="log")),
        color=alt.Color(
            "seed:N",
            title="Semilla",
            scale=alt.Scale(
                domain=seeds,
                range=["#0072B2", "#D55E00", "#009E73"],
            ),
        ),
        strokeDash=alt.StrokeDash(
            "split:N",
            legend=None,
            scale=alt.Scale(
                domain=["train", "validación"],
                range=[[1, 0], [6, 3]],
            ),
        ),
        detail=["seed:N", "split:N"],
        tooltip=[
            alt.Tooltip("seed:N", title="Semilla"),
            alt.Tooltip("split:N", title="Partición"),
            alt.Tooltip("step:Q", title="Paso"),
            alt.Tooltip("loss:Q", title="Pérdida", format=".4f"),
        ],
    )
    curves = base.mark_line(strokeWidth=2)
    validation_points = (
        base.transform_filter(alt.FieldEqualPredicate(field="split", equal="validación"))
        .mark_point(size=35, filled=True)
    )
    curves_png = FIGS / "learning-curves.png"
    chart = (curves + validation_points).properties(
        title=alt.TitleParams(
            text="Pérdida de entrenamiento y validación por semilla",
            subtitle="Train: línea continua · Validación: línea discontinua",
        ),
        width=800,
        height=440,
        usermeta={"seeds": seeds, "metrics": ["loss", "eval_loss"]},
    )
    chart.configure(view={"stroke": None}).configure_axis(
        labelFontSize=11, titleFontSize=12
    ).save(curves_png, ppi=150)
    n_validation = int((cdf["split"] == "validación").sum())
    print(
        f"escrita {curves_png.relative_to(HERE)} ({len(cdf)} puntos, "
        f"seeds {seeds}, {n_validation} de validación)"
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
if not BASELINE.exists():
    sys.exit(f"no existe {BASELINE}: trae el resumen del baseline sin fine-tuning")

df = pd.read_csv(SCORES, sep="\t")
baseline = pd.read_csv(BASELINE, sep="\t")
comp = df[df["mode"] == "completion"]
order = list(dict.fromkeys(comp["direction"]))  # orden del protocolo
seed_rows = comp[comp["system"] != "base"]
n_seeds = seed_rows["system"].nunique()
baseline_columns = {"setting", "direction", "n_seeds", "wer_mean", "wer_variance"}
missing_baseline_columns = baseline_columns - set(baseline.columns)
if missing_baseline_columns:
    sys.exit(f"{BASELINE}: faltan columnas {sorted(missing_baseline_columns)}")
if baseline[list(baseline_columns)].isna().any().any():
    sys.exit(f"{BASELINE}: hay valores vacíos en las métricas requeridas")
if (
    set(baseline["direction"]) != set(order)
    or set(baseline["setting"]) != {"zero-shot", "few-shot"}
    or baseline.duplicated(["setting", "direction"]).any()
    or baseline["n_seeds"].ne(3).any()
    or baseline["wer_mean"].lt(0).any()
    or baseline["wer_variance"].lt(0).any()
):
    sys.exit(f"datos inesperados en {BASELINE}: se requieren 5 direcciones × 2 settings")

LORA = "LoRA fine-tuned"
BASE_ZERO = "Qwen base · 0-shot"
BASE_FEW = "Qwen base · 10-shot"
series_order = [LORA, BASE_ZERO, BASE_FEW, "FST publicado", "Mejor ICL publicado"]
series_colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]
lora_summary = (
    seed_rows.groupby("direction", sort=False)["wer_mean"]
    .agg(mean="mean", sd=lambda x: pd.Series(x).std(ddof=0))
    .reset_index()
)
lora_summary["series"] = LORA
lora_summary["wer"] = lora_summary["mean"]
lora_summary["lower"] = lora_summary["mean"] - lora_summary["sd"]
lora_summary["upper"] = lora_summary["mean"] + lora_summary["sd"]
seed_points = seed_rows.assign(series=LORA, wer=seed_rows["wer_mean"])
baseline["series"] = baseline["setting"].map(
    {"zero-shot": BASE_ZERO, "few-shot": BASE_FEW}
)
baseline["wer"] = baseline["wer_mean"]
baseline["sd"] = baseline["wer_variance"].pow(0.5)
baseline["lower"] = (baseline["wer"] - baseline["sd"]).clip(lower=0)
baseline["upper"] = baseline["wer"] + baseline["sd"]

ref_rows = []
for d in order:
    r = comp[comp["direction"] == d].iloc[0]
    ref_rows += [
        {
            "direction": d,
            "series": "FST publicado",
            "wer": r["fst_wer"],
        },
        {
            "direction": d,
            "series": "Mejor ICL publicado",
            "wer": r["best_icl_wer"],
        },
    ]
ref_rows.extend(
    baseline[["direction", "series", "wer", "sd", "n_seeds"]].to_dict("records")
)

wer_x = alt.X(
    "direction:N",
    title="Set / dirección",
    sort=order,
    axis=alt.Axis(labelAngle=-35, labelLimit=180),
)
wer_y = alt.Y(
    "wer:Q",
    title="WER en test (%) · menor es mejor",
    scale=alt.Scale(domain=[0, 110]),
    axis=alt.Axis(values=[0, 20, 40, 60, 80, 100]),
)
wer_offset = alt.XOffset("series:N", sort=series_order)
wer_color = alt.Color(
    "series:N",
    title="Comparación",
    scale=alt.Scale(domain=series_order, range=series_colors),
)
wer_refs = (
    alt.Chart(alt.Data(values=ref_rows))
    .mark_point(size=95, filled=True)
    .encode(
        x=wer_x,
        y=wer_y,
        xOffset=wer_offset,
        color=wer_color,
        tooltip=[
            alt.Tooltip("direction:N", title="Dirección"),
            alt.Tooltip("series:N", title="Comparación"),
            alt.Tooltip("wer:Q", title="WER", format=".2f"),
        ],
    )
)
spread_rows = pd.concat(
    [
        lora_summary[["direction", "series", "lower", "upper", "mean", "sd"]],
        baseline[["direction", "series", "lower", "upper", "wer", "sd"]].rename(
            columns={"wer": "mean"}
        ),
    ],
    ignore_index=True,
)
wer_spread = (
    alt.Chart(alt.Data(values=spread_rows.to_dict("records")))
    .mark_rule(strokeWidth=2, opacity=0.7)
    .encode(
        x=wer_x,
        xOffset=wer_offset,
        y=alt.Y("lower:Q", title="WER en test (%) · menor es mejor"),
        y2="upper:Q",
        color=wer_color,
        tooltip=[
            alt.Tooltip("direction:N", title="Dirección"),
            alt.Tooltip("series:N", title="Serie"),
            alt.Tooltip("mean:Q", title="WER medio", format=".2f"),
            alt.Tooltip("sd:Q", title="DE entre semillas", format=".2f"),
        ],
    )
)
wer_seeds = (
    alt.Chart(alt.Data(values=seed_points.to_dict("records")))
    .mark_point(color="#555555", size=48, filled=True, opacity=0.75)
    .encode(
        x=wer_x,
        xOffset=wer_offset,
        y=wer_y,
        tooltip=[
            alt.Tooltip("direction:N", title="Dirección"),
            alt.Tooltip("system:N", title="Semilla"),
            alt.Tooltip("wer_mean:Q", title="WER", format=".2f"),
        ],
    )
)
wer_mean = (
    alt.Chart(alt.Data(values=lora_summary.to_dict("records")))
    .mark_point(shape="diamond", size=150, filled=True)
    .encode(
        x=wer_x,
        y=wer_y,
        xOffset=wer_offset,
        color=wer_color,
    )
)
(
    (wer_spread + wer_seeds + wer_refs + wer_mean)
    .properties(
        title=alt.TitleParams(
            text="WER por dirección: LoRA y baseline sin fine-tuning",
            subtitle=(
                f"Qwen base: 0-shot y 10-shot (media ±1 DE, 3 semillas); "
                f"gris = semillas LoRA (n={n_seeds}); ICL/FST publicados. "
                "El baseline usa prompts publicados y plantilla chat"
            ),
        ),
        width=900,
        height=450,
    )
    .configure(view={"stroke": None})
    .configure_axis(labelFontSize=11, titleFontSize=12)
    .save(FIGS / "wer-by-direction.png", ppi=150)
)

# --- 2) completion vs chat, solo adapter ------------------------------------
ad = df[df["system"] != "base"]
mode_summary = (
    ad.groupby(["direction", "mode"], sort=False)["wer_mean"]
    .agg(mean="mean")
    .reset_index()
)
mode_order = ["completion", "chat", "FST publicado"]
mode_colors = alt.Scale(
    domain=mode_order, range=["#D55E00", "#0072B2", "#222222"]
)
mode_x = alt.X(
    "direction:N",
    title="Set / dirección",
    sort=order,
    axis=alt.Axis(labelAngle=-35, labelLimit=180),
)
mode_y = alt.Y(
    "wer:Q",
    title="WER en test (%) · menor es mejor",
    scale=alt.Scale(domain=[0, 23]),
)
mode_offset = alt.XOffset("series:N", sort=mode_order)
mode_color = alt.Color("series:N", title="Modo / referencia", scale=mode_colors)
mode_seed_points = ad.rename(columns={"wer_mean": "wer", "mode": "series"})
mode_mean_points = mode_summary.rename(
    columns={"mean": "wer", "mode": "series"}
)
fst_points = pd.DataFrame(
    [
        {"direction": r["direction"], "wer": r["wer"], "series": "FST publicado"}
        for r in ref_rows
        if r["series"] == "FST publicado"
    ]
)
mode_seed_lines = mode_seed_points[
    ["direction", "system", "series", "wer"]
].to_dict("records")
mode_mean_lines = mode_mean_points[
    ["direction", "series", "wer"]
].to_dict("records")
seed_connectors = (
    alt.Chart(alt.Data(values=mode_seed_lines))
    .mark_line(color="#AAAAAA", opacity=0.45, strokeWidth=1)
    .encode(
        x=mode_x,
        xOffset=mode_offset,
        y=mode_y,
        detail=["direction:N", "system:N"],
        order=alt.Order("series:N", sort="ascending"),
    )
)
mean_connectors = (
    alt.Chart(alt.Data(values=mode_mean_lines))
    .mark_line(color="#444444", strokeWidth=2.5)
    .encode(
        x=mode_x,
        xOffset=mode_offset,
        y=mode_y,
        detail="direction:N",
        order=alt.Order("series:N", sort="ascending"),
    )
)
mode_seed_points = (
    alt.Chart(alt.Data(values=mode_seed_points.to_dict("records")))
    .mark_point(size=45, filled=True, opacity=0.4)
    .encode(
        x=mode_x,
        xOffset=mode_offset,
        y=mode_y,
        color=mode_color,
        tooltip=[
            alt.Tooltip("direction:N", title="Dirección"),
            alt.Tooltip("system:N", title="Semilla"),
            alt.Tooltip("series:N", title="Modo"),
            alt.Tooltip("wer:Q", title="WER", format=".2f"),
        ],
    )
)
mode_means = (
    alt.Chart(alt.Data(values=mode_mean_points.to_dict("records")))
    .mark_point(size=130, filled=True)
    .encode(
        x=mode_x,
        xOffset=mode_offset,
        y=mode_y,
        color=mode_color,
        tooltip=[
            alt.Tooltip("direction:N", title="Dirección"),
            alt.Tooltip("series:N", title="Modo"),
            alt.Tooltip("wer:Q", title="WER medio", format=".2f"),
        ],
    )
)
mode_fst = (
    alt.Chart(alt.Data(values=fst_points.to_dict("records")))
    .mark_point(shape="diamond", size=150, filled=True)
    .encode(
        x=mode_x,
        xOffset=mode_offset,
        y=mode_y,
        color=mode_color,
        tooltip=[
            alt.Tooltip("direction:N", title="Dirección"),
            alt.Tooltip("wer:Q", title="WER FST", format=".2f"),
        ],
    )
)
lora_panel = (
    seed_connectors + mean_connectors + mode_seed_points + mode_means + mode_fst
).properties(title="LoRA: completion y chat", width=470, height=330)

baseline_mode_order = [BASE_ZERO, BASE_FEW, "FST publicado"]
baseline_mode_offset = alt.XOffset("series:N", sort=baseline_mode_order)
baseline_mode_color = alt.Color(
    "series:N",
    title="Serie",
    scale=alt.Scale(
        domain=baseline_mode_order,
        range=["#D55E00", "#009E73", "#222222"],
    ),
)
baseline_fst = pd.DataFrame(
    [r for r in ref_rows if r["series"] == "FST publicado"]
)
baseline_spread = (
    alt.Chart(alt.Data(values=baseline.to_dict("records")))
    .mark_rule(strokeWidth=2, opacity=0.7)
    .encode(
        x=mode_x,
        xOffset=baseline_mode_offset,
        y=alt.Y("lower:Q", title="WER (%)"),
        y2="upper:Q",
        color=baseline_mode_color,
    )
)
baseline_points = (
    alt.Chart(alt.Data(values=baseline.to_dict("records")))
    .mark_point(size=110, filled=True)
    .encode(
        x=mode_x,
        xOffset=baseline_mode_offset,
        y=alt.Y(
            "wer:Q",
            title="WER (%)",
            scale=alt.Scale(domain=[0, 110]),
            axis=alt.Axis(values=[0, 20, 40, 60, 80, 100]),
        ),
        color=baseline_mode_color,
        tooltip=[
            alt.Tooltip("direction:N", title="Dirección"),
            alt.Tooltip("series:N", title="Setting"),
            alt.Tooltip("wer:Q", title="WER medio", format=".2f"),
            alt.Tooltip("sd:Q", title="DE entre semillas", format=".2f"),
        ],
    )
)
baseline_fst_points = (
    alt.Chart(alt.Data(values=baseline_fst.to_dict("records")))
    .mark_point(shape="diamond", size=140, filled=True)
    .encode(
        x=mode_x,
        xOffset=baseline_mode_offset,
        y=alt.Y(
            "wer:Q",
            scale=alt.Scale(domain=[0, 110]),
            axis=alt.Axis(values=[0, 20, 40, 60, 80, 100]),
        ),
        color=baseline_mode_color,
    )
)
baseline_panel = (
    baseline_spread + baseline_points + baseline_fst_points
).properties(title="Qwen base sin fine-tuning", width=470, height=330)

(
    alt.hconcat(lora_panel, baseline_panel)
    .resolve_scale(y="independent", x="shared", xOffset="independent", color="independent")
    .properties(
        title=alt.TitleParams(
            text="Modos de generación frente al baseline sin fine-tuning",
            subtitle=(
                "Qwen base: prompts publicados con plantilla chat, 0-shot y 10-shot; "
                "puntos = medias, barras = ±1 DE (3 semillas). Protocolo de prompt "
                "distinto al de LoRA"
            ),
        )
    )
    .configure(view={"stroke": None})
    .configure_axis(labelFontSize=10, titleFontSize=11)
    .save(FIGS / "mode-gap.png", ppi=150)
)
print("escritas out/figures/wer-by-direction.png, out/figures/mode-gap.png")
