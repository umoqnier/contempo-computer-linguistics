"""Generate with Qwen/Qwen3.5-0.8B (runs on izta, inside the unsloth
container; see run_record.sh for the exact invocation). Chat-formatted with
the model's own chat template (protocol difference vs the published
plain-completion APIs, recorded), temperature 0.2, seeds x settings x
directions x 191 prompts.

Dependencies: torch, transformers (the container's own stack).
Run from this probe folder inside the container:
  python generate.py --model Qwen/Qwen3.5-0.8B --seeds 0 1 2
Writes predictions/<seed>__<setting>__<dir>.tsv (idx, input, output).
"""

import argparse
import importlib.metadata
import json
from pathlib import Path

import pandas as pd
import torch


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
    print(json.dumps(meta, indent=2))

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    try:  # transformers >= 4.56 names this 'dtype'; older stacks use 'torch_dtype'
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map="cuda:0"
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, device_map="cuda:0"
        )
    model.eval()

    files = sorted(Path("prompts").glob("*.tsv"))
    assert files, "run build_prompts.py first (copy the prompts/ folder here)"
    for seed in args.seeds:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        for f in files:
            out = out_dir / f"{seed}__{f.stem}.tsv"
            if out.exists():
                print("skip (exists):", out)
                continue
            df = pd.read_csv(f, sep="\t")
            preds = []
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
            pd.DataFrame({"idx": df.idx, "input": df.input, "output": preds}).to_csv(
                out, sep="\t", index=False
            )
            print(f"{out}: {len(preds)}")


if __name__ == "__main__":
    main()
