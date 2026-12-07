"""Generate with Qwen3.5-0.8B (runs on the izta host in the repo uv env; see
run_record.sh for the exact invocation). Chat-formatted with the model's own
chat template (protocol difference vs the published plain-completion APIs,
recorded), temperature 0.2, seeds x settings x directions x 191 prompts.

Dependencies: torch, transformers, tqdm (the repo's uv env; CUDA torch wheel).
Run from this probe folder on izta:
  uv run --project ../../.. python generate.py --model unsloth/Qwen3.5-0.8B --seeds 0 1 2
Shows a tqdm bar per file and a per-file rate + overall ETA line.
Writes predictions/<seed>__<setting>__<dir>.tsv (idx, input, output).
"""

import argparse
import importlib.metadata
import json
import time
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm  # in uv.lock via transformers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--max-new-tokens", type=int, default=256)
    args = ap.parse_args()

    out_dir = Path("predictions")
    out_dir.mkdir(exist_ok=True)

    meta = {
        "model": args.model,
        "torch": torch.__version__,
        "transformers": importlib.metadata.version("transformers"),
        "cuda": torch.version.cuda,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "temperature": 0.2,
        "max_new_tokens": args.max_new_tokens,
        "seeds": args.seeds,
        "chat_template": True,
    }
    Path("gen_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2), flush=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    t_load = time.time()
    try:  # transformers >= 4.56 names this 'dtype'; older stacks use 'torch_dtype'
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map="cuda:0"
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, device_map="cuda:0"
        )
    load_s = time.time() - t_load
    model.eval()

    files = sorted(Path("prompts").glob("*.tsv"))
    assert files, "run build_prompts.py first (copy the prompts/ folder here)"
    n_done = sum(
        1
        for s in args.seeds
        for f in files
        if (out_dir / f"{s}__{f.stem}.tsv").exists()
    )
    print(
        f"model loaded in {load_s:.1f}s; {len(files)} prompt files x "
        f"{len(args.seeds)} seeds, {n_done} files already done"
        f"{f' ({load_s:.1f}s model load is one-time)' if n_done else ''}",
        flush=True,
    )
    for seed in args.seeds:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        for f in files:
            out = out_dir / f"{seed}__{f.stem}.tsv"
            if out.exists():
                print("skip (exists):", out, flush=True)
                continue
            df = pd.read_csv(f, sep="\t")
            preds = []
            bar = tqdm(
                total=len(df),
                unit="sent",
                desc=f"seed {seed} · {f.stem}",
                mininterval=5.0,
            )
            t0 = time.time()
            for i, prompt in zip(df.idx, df.prompt):
                msgs = [{"role": "user", "content": prompt}]
                text = tok.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True
                )
                enc = tok(text, return_tensors="pt").to(model.device)
                with torch.no_grad():
                    gen = model.generate(
                        **enc,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=True,
                        temperature=0.2,
                        top_p=0.9,
                        pad_token_id=tok.eos_token_id,
                    )
                new = gen[0][enc.input_ids.shape[1] :]
                preds.append(tok.decode(new, skip_special_tokens=True))
                bar.update(1)
            bar.close()
            pd.DataFrame({"idx": df.idx, "input": df.input, "output": preds}).to_csv(
                out, sep="\t", index=False
            )
            n_done += 1
            rate = (time.time() - t0) / len(df)
            left = (len(args.seeds) * len(files) - n_done) * len(df) * rate
            print(
                f"{out}: {len(preds)} sentences in {time.time() - t0:.0f}s "
                f"({rate:.2f}s/sentence); {n_done}/{len(args.seeds) * len(files)} "
                f"files done, ETA {left / 60:.0f} min",
                flush=True,
            )


if __name__ == "__main__":
    main()
