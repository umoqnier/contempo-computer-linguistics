#!/usr/bin/env python3
"""Paso 03 — Entrenamiento LoRA (PEFT) de un adapter de dirección mixta.

Diseño (estudio, rev 0): LoRA r=16, alpha=32, dropout 0.05 sobre TODOS los
módulos lineales de los bloques del transformer (el modelo es híbrido: 6
capas de atención completa q/k/v/o_proj + 18 capas de atención lineal
in_proj_*/out_proj + MLP gate/up/down_proj; lm_head congelado). Ejemplos
prompt-completion con pérdida solo en el completion. LR 2e-4 coseno, 5 pasos
de warmup, 3 épocas, batch 16. Seeds 0/1/2 -> out/adapters/seed<S>/.

Dispositivo: --device auto (cuda si hay, si no cpu). GPU: bf16 (como el
registro). CPU: fp32 (bf16 en CPU no está soportado de forma fiable para
entrenar) y --smoke recomendado (5 pasos + submuestra: valida el mecanismo,
no el resultado).

En la GPU de la corrida canónica (izta), pesos base desde el hub store
compartido (la red se deja activa para que huggingface_hub traiga lo que falte;
los kernels de hub de la atención lineal se cachean la primera vez):
    export HF_HOME=/mnt/.../models/.cache/huggingface

Uso (cwd = proyecto/pipeline/):
    uv run --frozen --no-sync python 03_train_lora.py --seed 0
    uv run --frozen --no-sync python 03_train_lora.py --seed 0 --smoke   # CPU
"""

import argparse
import datetime
import importlib.metadata as md
import importlib.util
import json
import pathlib
import sys

import pandas as pd
import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

HERE = pathlib.Path(__file__).resolve().parent
TRAIN_SET = HERE / "out" / "train_set.tsv"
ADAPTERS = HERE / "out" / "adapters"
MODEL = "unsloth/Qwen3.5-0.8B"

TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",  # capas de atención completa (6)
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_b",
    "in_proj_a",
    "out_proj",  # atención lineal (18)
    "gate_proj",
    "up_proj",
    "down_proj",  # MLP (24)
]


def resolve_report_to() -> list[str]:
    """TensorBoard es OPCIONAL: solo se usa si está instalable.

    El tracking solo toca el logging: no consume RNG ni cambia el orden de los
    lotes, así que las semillas siguen siendo comparables pase lo que pase aquí
    (y un seed entrenado sin tracker y los demás con él lo son).

    El registro canónico de las curvas es `log_history` del recibo JSON (texto,
    commiteable, y de él sale learning-curves.png); los event files de
    TensorBoard son binarios, quedan fuera de git y sirven para vigilar la
    corrida en vivo:  tensorboard --logdir out/adapters
    """
    if importlib.util.find_spec("tensorboard") is None:
        return []
    try:
        from torch.utils.tensorboard import SummaryWriter  # noqa: F401
    except Exception as exc:  # instalación rota → se prefiere entrenar sin tracker
        print(
            f"aviso: tensorboard presente pero no utilizable ({exc}); sin dashboard en vivo",
            file=sys.stderr,
        )
        return []
    return ["tensorboard"]


def make_tb_callback(out_dir: pathlib.Path):
    """Callback de TensorBoard que escribe en `out_dir/runs`, o None si no hay TB.

    En transformers 5.x `TrainingArguments` ya no tiene `logging_dir` (el callback
    deriva el suyo de `output_dir`), así que se le pasa el writer con la ruta
    explícita: así los event files de cada seed quedan en un directorio fijo y
    `tensorboard --logdir out/adapters` agrupa las tres semillas.
    """
    if not resolve_report_to():
        return None
    try:
        from torch.utils.tensorboard import SummaryWriter
        from transformers.integrations import TensorBoardCallback
    except Exception as exc:
        print(f"aviso: sin callback de tensorboard ({exc})", file=sys.stderr)
        return None
    return TensorBoardCallback(tb_writer=SummaryWriter(log_dir=str(out_dir / "runs")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--max-steps", type=int, default=-1, help="tope para smoke test")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="auto: cuda:0 si hay GPU, si no cpu",
    )
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="prueba rápida: 5 pasos sobre 512 ejemplos deterministas",
    )
    args = ap.parse_args()

    if args.device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device if args.device != "cuda" else "cuda:0"
    on_cpu = device == "cpu"
    if on_cpu and not args.smoke:
        print(
            "AVISO: entrenamiento en CPU completo = días. Usa --smoke en laptop;"
            " la corrida canónica corre en la GPU (izta, --extra cu130).",
            file=sys.stderr,
        )

    if not TRAIN_SET.exists():
        sys.exit(f"no existe {TRAIN_SET}: corre primero 02_build_training_set.py")

    tok = AutoTokenizer.from_pretrained(args.model)
    dtype = torch.float32 if on_cpu else torch.bfloat16
    try:  # transformers >= 4.56 llama 'dtype' a esto; stacks viejos usan 'torch_dtype'
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=dtype, device_map=device
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=dtype, device_map=device
        )
    model.config.use_cache = False

    df = pd.read_csv(TRAIN_SET, sep="\t")
    if args.smoke:
        # submuestra determinista estratificada simple: paso 40 (no RNG)
        df = df.iloc[::40].head(512)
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
    out = ADAPTERS / f"seed{args.seed}"
    cfg = SFTConfig(
        output_dir=str(out),
        run_name=f"seed{args.seed}",
        per_device_train_batch_size=1 if (on_cpu or args.smoke) else 16,
        gradient_accumulation_steps=1,
        num_train_epochs=args.epochs,
        max_steps=5 if args.smoke else args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=5,
        optim="adamw_torch",
        bf16=not on_cpu,
        seed=args.seed,
        data_seed=args.seed,
        logging_steps=1 if (on_cpu or args.smoke) else 10,
        save_strategy="no",
        gradient_checkpointing=not on_cpu,
        # el tracking va por callback explícito (ver make_tb_callback): en
        # transformers 5.x ya no existe logging_dir, así que el writer se crea aquí
        report_to=[],
        completion_only_loss=True,
        max_length=768,
        use_cpu=on_cpu,
    )
    tb_callback = make_tb_callback(out)
    trainer = SFTTrainer(
        model=model,
        args=cfg,
        train_dataset=ds,
        peft_config=lora,
        processing_class=tok,
        callbacks=[tb_callback] if tb_callback else None,
    )
    trainer.train()
    trainer.save_model(str(out))

    n_train = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    (out / "train_receipt.json").write_text(
        json.dumps(
            {
                "seed": args.seed,
                "smoke": bool(args.smoke),
                "finished": datetime.datetime.now().isoformat(timespec="seconds"),
                "model": args.model,
                "device": device,
                "dtype": str(dtype),
                "versions": {
                    m: md.version(m)
                    for m in ("torch", "transformers", "peft", "trl", "datasets")
                },
                # dónde quedaron los event files (None si no hay tracker); el resto
                # de las curvas está en log_history, que es el registro canónico
                "tensorboard_dir": str(out / "runs") if tb_callback else None,
                "n_examples": len(ds),
                "epochs": args.epochs,
                "max_steps": cfg.max_steps,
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
    print(f"seed{args.seed}: adapter guardado en {out} ({n_train} params entrenables)")


if __name__ == "__main__":
    main()
