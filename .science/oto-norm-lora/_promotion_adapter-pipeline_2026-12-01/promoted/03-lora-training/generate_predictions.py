#!/usr/bin/env python3
"""Probe 03 (oto-norm-lora): generate the five-direction predictions for the
untrained base and each trained adapter, in BOTH modes, with the promoted
harness prompts (zero-shot templates, temperature 0.2, top_p 0.9, max_new_
tokens 256 — same sampling stack as the untrained floor's generate.py).

 - completion mode: the published prompt (which ends at the
   "<TARGET>: [Your prediction here]" stub) is tokenized raw — the trained
   model's native slot; training taught exactly this continuation.
 - chat mode: the same prompt wrapped in the model's own chat template
   (one user message), mirroring the untrained floor's protocol so the
   floor comparison stays same-protocol.

Writing the base rows (no adapter) in both modes is a within-probe control:
it measures the adapter's delta per mode on identical prompts and seeds
(base uses the seed-0 draw, exactly like the floor's generate.py).

Run from this probe folder on izta (GPU), with the shared hub store read-only:
  HF_HUB_OFFLINE=1 HF_HOME=/mnt/7ea6676a-0ff8-4bd5-9d9a-b8bbb20671cf/models/.cache/huggingface \
    uv run --frozen python generate_predictions.py --seeds 0 1 2
Resumable: existing predictions/<mode>__<sys>__<dir>.tsv are skipped.
Writes predictions/<mode>__<sys>__<src>2<tgt>.tsv (idx, input, output);
sys is base or seed<S>, mode is completion or chat.
"""

import argparse
import importlib.metadata
import json
import pathlib
import sys
import time
from contextlib import nullcontext

import pandas as pd
import torch
from peft import PeftModel
from tqdm import tqdm

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[4]
HARNESS = (
    REPO
    / ".science/oto-norm-slm-baseline/_promotion_untrained-baseline_2026-11-30/promoted/01-untrained-baseline"
)
sys.path.insert(0, str(HARNESS))


def gen_batch(model, tok, prompts, chat, max_new_tokens):
    if chat:
        texts = [
            tok.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for p in prompts
        ]
    else:
        texts = prompts
    enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.2,
            top_p=0.9,
            pad_token_id=tok.eos_token_id,
        )
    new = gen[:, enc.input_ids.shape[1] :]
    return tok.decode(new, skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unsloth/Qwen3.5-0.8B")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="sentences per generate() call (batch-1 is ~30x GPU-idle on this hybrid model)",
    )
    ap.add_argument(
        "--systems",
        nargs="+",
        default=None,
        help="subset like 'base' or 'seed0'; default: base + all seeds",
    )
    args = ap.parse_args()

    import protocol as P  # promoted harness (sys.path above)

    out_dir = pathlib.Path("predictions")
    out_dir.mkdir(exist_ok=True)
    test, support = P.load_sets()

    systems = args.systems or ["base"] + [f"seed{s}" for s in args.seeds]
    jobs = [
        (mode, sysn, d)
        for mode in ("completion", "chat")
        for sysn in systems
        for d in P.DIRECTIONS
    ]

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"  # required for batched decoder-only generation
    try:  # transformers >= 4.56 names this 'dtype'; older stacks use 'torch_dtype'
        base = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map="cuda:0"
        )
    except TypeError:
        base = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, device_map="cuda:0"
        )
    base.eval()
    peft_model = None  # lazy: wrapped once the first adapter is needed
    active = None  # adapter name currently set inside peft_model

    meta = {
        "model": args.model,
        "torch": torch.__version__,
        "transformers": importlib.metadata.version("transformers"),
        "peft": importlib.metadata.version("peft"),
        "cuda": torch.version.cuda,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "temperature": 0.2,
        "top_p": 0.9,
        "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size,
        "seeds": args.seeds,
        "systems": systems,
        "modes": ["completion", "chat"],
        "setting": "zero-shot",
    }
    pathlib.Path("gen_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2), flush=True)

    done = sum(
        1
        for mode, sysn, d in jobs
        if (out_dir / f"{mode}__{sysn}__{d[0]}2{d[1]}.tsv").exists()
    )
    print(f"{len(jobs)} files, {done} already done", flush=True)
    for mode, sysn, d in jobs:
        out = out_dir / f"{mode}__{sysn}__{d[0]}2{d[1]}.tsv"
        if out.exists():
            continue
        if sysn == "base":
            fwd = peft_model if peft_model is not None else base
            off = (
                peft_model.disable_adapter()
                if peft_model is not None
                else nullcontext()
            )
        else:
            if peft_model is None:
                peft_model = PeftModel.from_pretrained(base, f"adapters/{sysn}")
                peft_model.eval()
            elif active != sysn:
                peft_model.load_adapter(f"adapters/{sysn}", adapter_name=sysn)
                peft_model.set_adapter(sysn)
            active = sysn
            fwd, off = peft_model, nullcontext()
        # per-file seeding: seed 0 for base (the floor's draw), S for seed<S>
        seed = 0 if sysn == "base" else int(sysn.removeprefix("seed"))
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        srcs = P.source_column(test, d[0])
        prompts = [P.build_prompt("zero-shot", d, support, s) for s in srcs]
        preds = []
        bar = tqdm(
            total=len(srcs),
            unit="sent",
            desc=f"{mode} {sysn} {d[0]}->{d[1]}",
            mininterval=5.0,
        )
        t0 = time.time()
        with off:
            for i in range(0, len(prompts), args.batch_size):
                chunk = prompts[i : i + args.batch_size]
                preds.extend(
                    gen_batch(fwd, tok, chunk, mode == "chat", args.max_new_tokens)
                )
                bar.update(len(chunk))
        bar.close()
        pd.DataFrame({"idx": range(len(srcs)), "input": srcs, "output": preds}).to_csv(
            out, sep="\t", index=False
        )
        done += 1
        rate = (time.time() - t0) / len(srcs)
        left = (len(jobs) - done) * len(srcs) * rate
        print(
            f"{out}: {len(preds)} sentences in {time.time() - t0:.0f}s "
            f"({rate:.2f}s/sentence); {done}/{len(jobs)} files, ETA {left / 60:.0f} min",
            flush=True,
        )
    print("GENERATION COMPLETE", flush=True)


if __name__ == "__main__":
    main()
