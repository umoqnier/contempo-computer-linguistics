#!/usr/bin/env python3
"""Probe 03 (oto-norm-lora): train ONE mixed-direction LoRA adapter per seed.

Bare metal on izta (no unsloth runtime; unsloth is only the weights source),
repo uv env (peft 0.22, trl 1.19, torch 2.14 CUDA). Base weights come from the
shared hub store read-only: run with
  HF_HOME=/mnt/7ea6676a-0ff8-4bd5-9d9a-b8bbb20671cf/models/.cache/huggingface
  HF_HUB_OFFLINE=1
(the store's blobs were written by root inside the container; offline mode
reads without touching .lock files — same trick the promoted baseline used).

Design (notebook block rev 0): LoRA r=16, alpha=32, dropout 0.05 on every
linear in the transformer blocks (the model is hybrid: 6 full-attention layers
q/k/v/o_proj + 18 linear-attention layers in_proj_*/out_proj + MLP
gate/up/down_proj; lm_head frozen); prompt-completion examples with
completion_only_loss (loss on the target sentence only — the prompt is the
published zero-shot template the model also sees at eval); identity pairs are
already the 1-in-10 subsample from build_training_set.py; LR 2e-4, cosine with
5 warmup steps, 3 epochs, bf16, batch 16 x grad-accum 1 (20,262 examples ->
~1,267 steps/epoch, ~3,800 steps/seed). Seeds 0/1/2 -> adapters/seed<S>/.

Run from this probe folder (one process per seed keeps the GPU schedule dumb):
  uv run --frozen python train_lora.py --seed 0 [--max-steps N]   # --max-steps for the smoke test
"""

import argparse
import datetime
import json
import pathlib

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

HERE = pathlib.Path(__file__).resolve().parent
MODEL = "unsloth/Qwen3.5-0.8B"

TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",  # full-attention layers (6)
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_b",
    "in_proj_a",
    "out_proj",  # linear-attn (18)
    "gate_proj",
    "up_proj",
    "down_proj",  # MLP (24)
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--max-steps", type=int, default=-1, help="smoke test cap")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    try:  # transformers >= 4.56 names this 'dtype'; older stacks use 'torch_dtype'
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map="cuda:0"
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, device_map="cuda:0"
        )
    model.config.use_cache = False

    import pandas as pd

    df = pd.read_csv(HERE / "train_set.tsv", sep="\t")
    ds = Dataset.from_dict(
        {
            "prompt": df.prompt.astype(str).tolist(),
            "completion": df.completion.astype(str).tolist(),
        }
    )

    lora = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=TARGET_MODULES,
    )
    out = HERE / "adapters" / f"seed{args.seed}"
    cfg = SFTConfig(
        output_dir=str(out),
        run_name=f"seed{args.seed}",
        per_device_train_batch_size=16,
        gradient_accumulation_steps=1,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=5,
        optim="adamw_torch",
        bf16=True,
        seed=args.seed,
        data_seed=args.seed,
        logging_steps=10,
        save_strategy="no",
        gradient_checkpointing=True,
        report_to=[],
        completion_only_loss=True,
        max_length=768,
    )
    trainer = SFTTrainer(
        model=model,
        args=cfg,
        train_dataset=ds,
        peft_config=lora,
        processing_class=tok,
    )
    trainer.train()
    trainer.save_model(str(out))

    n_train = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    (out / "train_receipt.json").write_text(
        json.dumps(
            {
                "seed": args.seed,
                "finished": datetime.datetime.now().isoformat(timespec="seconds"),
                "model": args.model,
                "n_examples": len(ds),
                "epochs": args.epochs,
                "max_steps": args.max_steps,
                "lr": args.lr,
                "rank": args.rank,
                "alpha": args.alpha,
                "target_modules": TARGET_MODULES,
                "trainable_params": n_train,
                "log_history": trainer.state.log_history,
            },
            indent=2,
        )
    )
    print(f"seed{args.seed}: adapter saved to {out} ({n_train} trainable params)")


if __name__ == "__main__":
    main()
