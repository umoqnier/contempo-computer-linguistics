"""Figure for probe 01 (laptop): untrained Qwen3.5-0.8B WER per direction and
setting, with the FST row and the best published ICL as labelled reference
lines (altair -> figures/*.png, SVG beside).

Run: uv run python make_figures.py   (from this probe folder)
"""

import altair as alt
import pandas as pd
import protocol as P

DIRS = ["→".join(d) for d in P.DIRECTIONS]


def main():
    scores = pd.read_csv("scores.tsv", sep="\t")
    refs = []
    for setting in ["zero-shot", "few-shot"]:
        for d in P.DIRECTIONS:
            dn = "→".join(d)
            refs.append(
                {
                    "setting": setting,
                    "direction": dn,
                    "value": P.TABLE3[("fst", None, d)][0],
                    "series": "FST (py-elotl, published)",
                }
            )
            best = min(
                P.TABLE3[(m, setting, d)][0]
                for m in ["gpt-4o", "gpt-3.5-turbo", "llama3.3-70b", "llama3.1-70b"]
            )
            refs.append(
                {
                    "setting": setting,
                    "direction": dn,
                    "value": best,
                    "series": "best published ICL (70B/GPT, published)",
                }
            )
    ref = pd.DataFrame(refs)
    ours = scores.melt(
        id_vars=["setting", "direction"], value_vars=["wer_mean"], value_name="value"
    )
    ours["series"] = "Qwen3.5-0.8B (this probe)"
    ours["cer"] = (
        scores.set_index(["setting", "direction"])
        .loc[list(zip(ours.setting, ours.direction)), "cer_mean"]
        .values
    )
    # spread: ±1 SD over the 3 seeds (scores.tsv holds population variance)
    ours["wer_sd"] = scores.wer_var.pow(0.5).values
    ours["cer_sd"] = scores.cer_var.pow(0.5).values

    cols = ["setting", "direction", "value", "series", "cer", "wer_sd", "cer_sd"]
    data = pd.concat([ref.assign(cer=None, wer_sd=None, cer_sd=None)[cols], ours[cols]])
    for metric, col, sdcol in [("WER", "value", "wer_sd"), ("CER", "cer", "cer_sd")]:
        m = data.dropna(subset=[col]).copy()
        m["value"] = m[col]
        m["sd"] = m[sdcol]
        m["lo"] = m["value"] - m["sd"]
        m["hi"] = m["value"] + m["sd"]
        base = alt.Chart(m).encode(
            x=alt.X("direction:N", title="direction", sort=DIRS),
            y=alt.Y(f"value:Q", title=f"{metric} (%, lower is better)"),
            color=alt.Color(
                "series:N",
                title="system",
                sort=[
                    "FST (py-elotl, published)",
                    "best published ICL (70B/GPT, published)",
                    "Qwen3.5-0.8B (this probe)",
                ],
            ),
            tooltip=[
                "setting:N",
                "direction:N",
                "series:N",
                alt.Tooltip("value:Q", format=".2f"),
            ],
        )
        chart = (
            base.mark_line(point=True, strokeWidth=2)
            + base.mark_point(size=70)
            # seed spread (±1 SD over 3 seeds) for this probe's points only
            + alt.Chart(m.dropna(subset=["sd"]))
            .mark_rule(opacity=0.5)
            .encode(
                x="direction:N",
                y=alt.Y("lo:Q"),
                y2="hi:Q",
                color="series:N",
                tooltip=[alt.Tooltip("sd:Q", format=".2f", title="SD over seeds")],
            )
        )
        facet = chart.properties(
            title=f"Untrained Qwen3.5-0.8B vs published baselines, {metric} "
            "(mean over 3 seeds)",
            width=330,
            height=260,
        ).facet(
            column=alt.Column("setting:N", title="ICL setting"),
            # VL: {"facet": {"scale": {"y": "independent"}, "axis": {"y": ...}}}
            # per-panel y scale (zero-shot WER reaches ~100, few-shot ~29);
            # x (direction) stays shared
            resolve=alt.Resolve(scale={"y": "independent"}, axis={"y": "independent"}),
        )
        name = f"figures/qwen35-0.8b-vs-baselines-{metric.lower()}"
        chart_full = facet
        chart_full.save(name + ".png", ppi=140)
        chart_full.save(name + ".svg")
        print("wrote", name + ".png/.svg")


if __name__ == "__main__":
    main()
