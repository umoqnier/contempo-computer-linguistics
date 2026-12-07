#!/usr/bin/env python3
"""Probe 03 (oto-norm-lora): overfitting check — does the adapter memorize the
teacher mapping, and what does that leave for generalization?

Three measurements (the receipts' loss curve is read directly, not recomputed):

 (A) memorization (GPU): greedy (do_sample=False) completion of a deterministic
     150-per-direction sample of TRAINING prompts (seed 0 adapter), scored as
     exact agreement (probe key) with the trained target. The training loss
     already reached ~3e-4 with 100% token accuracy; this shows the fit in the
     model's own generation slot (free-running, not teacher-forced).
 (B) test-side exactness (CPU): fraction of the adapter's test predictions
     exactly equal to gold, per direction and seed — the contrast with (A).
 (C) teacher fidelity (CPU): run the local elotl FST over the same test eval
     inputs; report the FST's own WER here (sanity-check of the published
     Table 3 row), its exact agreement with gold, and the adapter-vs-FST exact
     agreement — how much of the adapter's test behavior IS the teacher's
     output versus smoothed toward gold style.

Run from this probe folder (GPU; shared hub store read-only):
  HF_HUB_OFFLINE=1 HF_HOME=/mnt/7ea6676a-0ff8-4bd5-9d9a-b8bbb20671cf/models/.cache/huggingface \
    uv run --frozen python overfit_check.py
Writes overfit_check.txt.
"""

import pathlib
import re
import sys
import unicodedata
import warnings

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[4]
HARNESS = (
    REPO
    / ".science/oto-norm-slm-baseline/_promotion_untrained-baseline_2026-11-30/promoted/01-untrained-baseline"
)
sys.path.insert(0, str(HARNESS))

N_PER_DIR = 150


def key(text):
    return (
        re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(text))).strip().casefold()
    )


def main():
    import pandas as pd
    import protocol as P

    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    test, _ = P.load_sets()
    TGT = {"ots": "ots", "otq": "otq", "inali": "inali"}

    # ------------------------------------------------------------- (A) GPU
    say(
        f"=== (A) memorization: greedy replay of {N_PER_DIR} training prompts/direction (seed 0 adapter)"
    )
    df = pd.read_csv(HERE / "train_set.tsv", sep="\t")
    samples = {}
    for d in P.DIRECTIONS:
        dname = f"{d[0].upper()}->{d[1].upper()}"
        if d[0] == "ots+otq":
            dname = "OTS+OTQ->INALI"
        sub = df[(df.direction == dname) & (df.is_identity == 0)]
        step = max(1, len(sub) // N_PER_DIR)
        samples[d] = sub.iloc[::step].head(N_PER_DIR)
        say(
            f"  {dname}: sampled {len(samples[d])} of {len(sub)} non-identity training rows (stride {step})"
        )

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained("unsloth/Qwen3.5-0.8B")
    tok.padding_side = "left"
    base = AutoModelForCausalLM.from_pretrained(
        "unsloth/Qwen3.5-0.8B", dtype=torch.bfloat16, device_map="cuda:0"
    )
    base.eval()
    model = PeftModel.from_pretrained(base, str(HERE / "adapters" / "seed0"))
    model.eval()

    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    results_a = {}
    for d in P.DIRECTIONS:
        sub = samples[d]
        prompts = sub.prompt.astype(str).tolist()
        targets = sub.completion.astype(str).tolist()
        preds, gen = [], 0
        while gen < len(prompts):
            chunk = prompts[gen : gen + 32]
            enc = tok(chunk, return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                out = model.generate(
                    **enc,
                    max_new_tokens=192,
                    do_sample=False,
                    pad_token_id=tok.eos_token_id,
                )
            new = out[:, enc.input_ids.shape[1] :]
            preds.extend(tok.decode(new, skip_special_tokens=True))
            gen += len(chunk)
        clean = [P.clean_prediction(p, TGT[d[1]]) for p in preds]
        exact = [key(c) == key(t.strip()) for c, t in zip(clean, targets)]
        results_a[d] = (len(exact), sum(exact))
        say(
            f"  {d[0]}->{d[1]}: exact agreement with trained target: "
            f"{sum(exact)}/{len(exact)} = {100.0 * sum(exact) / len(exact):.1f}%"
        )
        bad = [
            (c, t.strip()) for c, t in zip(clean, targets) if key(c) != key(t.strip())
        ][:3]
        for c, t in bad:
            say(f"    miss: pred={c!r}")
            say(f"          tgt={t!r}")

    del model, base
    torch.cuda.empty_cache()

    # ------------------------------------------------------------- (B) CPU
    say(
        "=== (B) test-side exactness: adapter prediction == gold (keyed), by direction and seed"
    )
    for d in P.DIRECTIONS:
        gold = P.gold_column(test, d)
        parts = []
        for s in (0, 1, 2):
            f = HERE / "predictions" / f"completion__seed{s}__{d[0]}2{d[1]}.tsv"
            preds = [
                P.clean_prediction(o, TGT[d[1]])
                for o in pd.read_csv(f, sep="\t").output.astype(str)
            ]
            n = sum(key(p) == key(g) for p, g in zip(preds, gold))
            parts.append(f"seed{s}: {n}/{len(gold)} = {100.0 * n / len(gold):.1f}%")
        say(f"  {d[0]}->{d[1]}: " + " | ".join(parts))

    # ------------------------------------------------------------- (C) CPU
    say(
        "=== (C) teacher fidelity on the test set: local elotl FST vs gold vs adapter (seed 0)"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from elotl.otomi.orthography import Normalizer

        norms = {n: Normalizer(n) for n in ("ots", "inali", "otq")}
    for d in P.DIRECTIONS:
        srcs = P.source_column(test, d[0])
        gold = P.gold_column(test, d)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fst = [norms[d[1]].normalize(s) for s in srcs]
        fwer, _ = P.score([str(x) for x in fst], gold)
        agree_g = sum(key(f_) == key(g) for f_, g in zip(fst, gold))
        f = HERE / "predictions" / f"completion__seed0__{d[0]}2{d[1]}.tsv"
        preds = [
            P.clean_prediction(o, TGT[d[1]])
            for o in pd.read_csv(f, sep="\t").output.astype(str)
        ]
        agree_a = sum(key(p) == key(f_) for p, f_ in zip(preds, fst))
        say(
            f"  {d[0]}->{d[1]}: local FST WER here {fwer:.2f}; FST==gold exact "
            f"{agree_g}/{len(gold)} = {100.0 * agree_g / len(gold):.1f}%; "
            f"adapter==FST exact {agree_a}/{len(gold)} = {100.0 * agree_a / len(gold):.1f}%"
        )

    say(
        "=== (A-summary) train exact agreement overall: "
        f"{sum(v[1] for v in results_a.values())}/{sum(v[0] for v in results_a.values())}"
    )

    (HERE / "overfit_check.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
