#!/usr/bin/env python3
"""Paso 03 — Entrenamiento LoRA (PEFT) de un adapter de dirección mixta.

Diseño (estudio, rev 1): LoRA r=16, alpha=32, dropout 0.05 sobre TODOS los
módulos lineales de los bloques del transformer (el modelo es híbrido: 6
capas de atención completa q/k/v/o_proj + 18 capas de atención lineal
in_proj_*/out_proj + MLP gate/up/down_proj; lm_head congelado). Ejemplos
prompt-completion con pérdida solo en el completion. LR 2e-4 coseno, 5 pasos
de warmup, 3 épocas, batch 16. Seeds 0/1/2 -> out/adapters/seed<S>/.

VALIDACIÓN OBLIGATORIA (rev 1): cada seed entrena con el (100 - --val-frac)%
del set y evalúa el resto cada --eval-steps pasos (y en el paso 0, que es el
modelo base). Sin dev el recibo solo registra pérdida de entrenamiento, y de
ahí no se puede AFIRMAR nada sobre sobreentrenamiento: la curva de dev en
textos nunca vistos es parte del experimento, no un extra. La división es por
TEXTO FUENTE (columna text_index de 02, ver val_split) y el dev se vuelca a
disco (out/dev_seed<S>.tsv) para que sea auditable.

POLÍTICA DE PARADA (rev 1): se para tras --early-stopping evaluaciones sin
mejora de eval_loss (3 por defecto) y, como load_best_model_at_end está
activo, el adapter que se guarda es el del mejor eval_loss, no el del último
paso. La parada es una red de seguridad contra el overfitting; el beneficio
que se cobra siempre es que el modelo final es el mejor medido en dev. Con 0
se desactiva (y entonces se ven los 3 epochs completos con los pesos finales).

Dispositivo: --device auto (cuda si hay, si no cpu). GPU: bf16 (como el
registro). CPU: fp32 (bf16 en CPU no está soportado de forma fiable para
entrenar) y --smoke recomendado (5 pasos + submuestra: valida el mecanismo,
no el resultado).

En la GPU de la corrida canónica (izta), pesos base desde el hub store
compartido (la red se deja activa para que huggingface_hub traiga lo que falte;
los kernels de hub de la atención lineal se cachean la primera vez):
    export HF_HOME=/mnt/.../models/.cache/huggingface

Salida: out/adapters/seed<S>/ (adapter + train_receipt.json con el log_history
completo, filas train y eval + runs/ si hay TensorBoard) y out/dev_seed<S>.tsv.

Uso (cwd = proyecto/pipeline/):
    uv run --frozen --no-sync python 03_train_lora.py --seed 0
    uv run --frozen --no-sync python 03_train_lora.py --seed 0 --smoke   # CPU
    uv run --frozen --no-sync python 03_train_lora.py --seed 0 --early-stopping 3
"""

import argparse
import datetime
import hashlib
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
OUT_DIR = HERE / "out"
MODEL = "unsloth/Qwen3.5-0.8B"
# fracción del set dejada como validación y frecuencia de evaluación: son el
# diseño de la corrida, no un extra opcional (ver el docstring del módulo)
VAL_FRAC = 0.02
EVAL_STEPS = 100
# política de parada: con eval cada 100 pasos, 3 sin mejora = 300 pasos (24 % de
# una época) sin que el dev mejore. Es una red de seguridad: en la curva medida el
# dev baja de forma monótona, así que lo que hace el trabajo es load_best_model_at_end
EARLY_STOPPING_PATIENCE = 3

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


def val_split(df, ds, frac: float, seed: int, min_dev: int = 256):
    """Divis (train, dev) SIN FUGA por TEXTO FUENTE, no por ejemplo.

    La unidad es `text_index`, la columna que 02 escribe para decir de qué texto
    del corpus sale cada ejemplo. Hace falta: de un mismo texto fuente 02 produce
    HASTA 6 ejemplos (uno por dirección, y la mixta aporta dos con formas de
    entrada distintas que comparten texto y target). Dividir ejemplo a ejemplo
    deja ~95 % de los ejemplos de dev con su TEXTO en train (medido: 384 de 409
    con 2 %), y la curva de validación es optimista hasta no servir: el modelo ya
    vio ese texto. Agrupar por texto garantiza que los 6 hermanos caigan siempre
    del mismo lado. NO se puede sustituir por la forma de entrada: en la dirección
    mixta los dos hermanos tienen OTS y OTQ distintos, y agrupar por esa cadena
    vuelve a separarlos (mismo 95 % medido).

    Determinista y sin RNG: los grupos se ordenan por el md5 de (semilla, nº de
    texto) y la cabecera se toma como dev, así que el corte no depende del orden
    de las filas ni de PYTHONHASHSEED. `frac` es un objetivo: la unidad es el
    grupo, así que el tamaño logrado es el más cercano, con un mínimo de `min_dev`
    ejemplos para que la curva no sea ruido.

    Devuelve también los índices de dev sobre `df`: son la definición del corte, y
    03 los vuelca a disco (dev_seed<S>.tsv) para que el conjunto de validación sea
    auditable y el train sea reconstruible restando esas filas a train_set.tsv.
    """
    import collections

    if "text_index" not in df.columns:
        sys.exit(
            "--val-frac necesita la columna text_index de out/train_set.tsv: "
            "regenera el set con 02_build_training_set.py"
        )
    groups = collections.defaultdict(list)
    for i, text_index in enumerate(df["text_index"]):
        h = hashlib.md5(f"{seed}\x00{text_index}".encode()).hexdigest()
        groups[(h, int(text_index))].append(i)
    ordered = sorted(groups)
    target = max(1, round(frac * len(ordered)))
    dev: list[int] = []
    n_take = 0
    # toma grupos por cabecera del orden barajado: al menos `target` (el objetivo
    # de --val-frac) y al menos los ejemplos suficientes para `min_dev`
    while n_take < len(ordered) and (n_take < target or len(dev) < min_dev):
        dev.extend(groups[ordered[n_take]])
        n_take += 1
    dev_set = set(dev)
    dev_idx = sorted(dev_set)
    tr_idx = [i for i in range(len(df)) if i not in dev_set]
    return ds.select(tr_idx), ds.select(dev_idx), len(ordered), n_take, dev_idx


def write_dev_set(df, dev_idx, path):
    """Vuelca el dev a TSV: el conjunto de validación queda en disco, auditable.

    Escribe las filas de train_set.tsv que cayeron en dev, con text_index y
    direction delante para que se pueda leer a mano y cruzar contra 01 (el texto
    fuente de la fila i es pairs.tsv[i*6]). No hay columnas que 03 no lea: es el
    mismo subconjunto, no un set nuevo. Con el dev en disco, train = train_set.tsv
    menos estas filas, así que el corte queda reproducible sin volver a entrenar.

    OJO: el dev sale del CORPUS DE ENTRENAMIENTO (textos que 01 ya filtró contra
    el test publicado). Es un subconjunto de train, no un segundo test: sirve para
    vigilar el overfitting, y el número del proyecto sigue siendo el WER del test.
    """
    cols = ["text_index", "direction", "prompt", "completion", "is_identity"]
    sub = df.iloc[list(dev_idx)][cols]
    sub.to_csv(path, sep="\t", index=False)
    return len(sub)


def as_dataset(df):
    return Dataset.from_dict(
        {
            "prompt": df.prompt.astype(str).tolist(),
            "completion": df.completion.astype(str).tolist(),
        }
    )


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


def make_stop_recorder():
    """Callback que anota SI la parada anticipada se disparo de verdad.

    Hace falta porque `control.should_training_stop` NO la distingue del final
    normal: transformers lo pone a True tambien al llegar a max_steps, asi que
    leerlo daria "parada: SI" en toda corrida que complete sus epochs (medido en
    el smoke: 5 pasos, dev mejorando en cada evaluacion, y la bandera valia True).
    La parada real se ve solo dentro de `on_control_checkpoint`, que el trainer
    invoca con la bandera que cada callback deja puesta.

    Import diferido: la clase base no existe en stacks viejos y el recibo no vale
    un arranque roto. Devuelve (callback, dict_de_estado).
    """
    from transformers import TrainerCallback

    fired = {"fired": False}

    class _StopRecorder(TrainerCallback):
        def on_control_checkpoint(self, args, state, control, **_kw):
            if control.should_training_stop:
                fired["fired"] = True

    return _StopRecorder(), fired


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
    ap.add_argument(
        "--val-frac",
        type=float,
        default=VAL_FRAC,
        help="fracción del set de entrenamiento dejada como validación (por "
        "defecto %(default)s, y no puede ser 0: ver val_split). La división es por "
        "TEXTO FUENTE (columna text_index de 02).",
    )
    ap.add_argument(
        "--eval-steps",
        type=int,
        default=EVAL_STEPS,
        help="cada cuántos pasos evaluar en dev",
    )
    ap.add_argument(
        "--early-stopping",
        type=int,
        default=EARLY_STOPPING_PATIENCE,
        help="politica de parada: evaluaciones consecutivas sin mejora de eval_loss "
        "que tolerar antes de parar (por defecto %(default)s; 0 la desactiva). "
        "Activada implica guardar los 3 mejores checkpoints y cargar el mejor al "
        "final, de modo que el adapter publicado es el de menor perdida en dev",
    )
    args = ap.parse_args()

    if not 0 < args.val_frac < 0.5:
        sys.exit(
            f"--val-frac={args.val_frac}: la validación es obligatoria y tiene que "
            "estar entre 0 y 0.5. Un entrenamiento sin dev no deja medir "
            "sobreentrenamiento (README §5c)."
        )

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

    # Validación OBLIGATORIA: se parte por TEXTO FUENTE, se entrena con el resto y
    # el dev se escribe a disco para que se pueda auditar fila por fila.
    ds = as_dataset(df)
    ds_tr, ds_dev, n_groups, n_dev_groups, dev_idx = val_split(
        df, ds, args.val_frac, args.seed, min_dev=32 if args.smoke else 256
    )
    # el dev se escribe ANTES de entrenar: se puede inspeccionar durante la
    # corrida, y el corte es función pura de (semilla, text_index), así que el
    # archivo se reproduce sin re-entrenar
    dev_file = OUT_DIR / f"dev_seed{args.seed}.tsv"
    n_dev_written = write_dev_set(df, dev_idx, dev_file)
    # en el smoke solo hay 5 pasos: con eval_steps=100 no se vería más que el
    # punto inicial, y el smoke existe para ejercitar la tuberia de evaluación
    eval_steps_eff = 1 if (on_cpu or args.smoke) else args.eval_steps
    val_info = {
        "val_frac_target": args.val_frac,
        "n_groups": n_groups,
        "n_dev_groups": n_dev_groups,
        "n_train": len(ds_tr),
        "n_dev": len(ds_dev),
        "dev_file": str(dev_file),
        "n_dev_written": n_dev_written,
        "eval_steps": eval_steps_eff,
        "early_stopping_patience": args.early_stopping or None,
        "val_unit": "text_index: los hasta 6 ejemplos del mismo texto fuente "
        "caen siempre del mismo lado",
    }
    ds = ds_tr
    ds_val = ds_dev
    print(
        f"validación: {len(ds_tr)} train / {len(ds_dev)} dev "
        f"({n_dev_groups} de {n_groups} grupos) -> {dev_file.name}",
        flush=True,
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
    # Args extra del SFTConfig en UN solo dict: save_strategy no puede aparecer
    # tambien como keyword literal (TypeError por argumento duplicado) y en
    # transformers 5.x su defecto es "steps", que dejaria checkpoints cada 500
    # pasos si no se fija.
    extra_cfg = {
        "save_strategy": "no",
        "eval_strategy": "steps",
        "eval_steps": eval_steps_eff,
        "per_device_eval_batch_size": 1 if (on_cpu or args.smoke) else 16,
        # un punto antes de entrenar: donde esta el modelo base en dev
        "eval_on_start": True,
    }
    callbacks = []
    if args.early_stopping > 0:
        # EarlyStoppingCallback exige metric_for_best_model y depende de
        # load_best_model_at_end, que a su vez exige save_strategy != "no": por
        # eso el early stopping arrastra checkpoints (limitados, ~41 MB cada uno).
        extra_cfg |= {
            "save_strategy": "steps",
            "save_steps": eval_steps_eff,
            "save_total_limit": 3,
            "load_best_model_at_end": True,
            "metric_for_best_model": "eval_loss",
            "greater_is_better": False,
        }
        from transformers import EarlyStoppingCallback

        callbacks.append(
            EarlyStoppingCallback(early_stopping_patience=args.early_stopping)
        )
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
        gradient_checkpointing=not on_cpu,
        # el tracking va por callback explícito (ver make_tb_callback): en
        # transformers 5.x ya no existe logging_dir, así que el writer se crea aquí
        report_to=[],
        completion_only_loss=True,
        max_length=768,
        use_cpu=on_cpu,
        **extra_cfg,
    )
    tb_callback = make_tb_callback(out)
    # el recorder va siempre (con --early-stopping 0 solo confirma que no pare);
    # on_control_checkpoint se invoca al cerrar cada paso, con la bandera que
    # dejaron los demas callbacks, asi que su posicion en la lista no importa
    stop_cb, stop_state = make_stop_recorder()
    callbacks = [
        c for c in (*([tb_callback] if tb_callback else []), *callbacks, stop_cb) if c
    ]
    trainer = SFTTrainer(
        model=model,
        args=cfg,
        train_dataset=ds,
        eval_dataset=ds_val,
        peft_config=lora,
        processing_class=tok,
        callbacks=callbacks or None,
    )
    trainer.train()
    trainer.save_model(str(out))

    # evidencia de la politica de parada: donde estaba el mejor dev y si la parada
    # se disparo. best_model_checkpoint es None si load_best_model_at_end esta
    # desactivado (--early-stopping 0), y entonces el adapter guardado son los
    # pesos del ultimo paso
    best_info = {
        "patience": args.early_stopping or None,
        "metric": "eval_loss" if cfg.metric_for_best_model else None,
        # en transformers 5.x el campo se llama best_global_step (best_step es de
        # la serie 4.x): si se lee el nombre viejo, el recibo revienta al final de
        # una corrida de 49 minutos
        "best_step": trainer.state.best_global_step,
        "best_metric": trainer.state.best_metric,
        "best_checkpoint": str(trainer.state.best_model_checkpoint)
        if trainer.state.best_model_checkpoint
        else None,
        # del recorder, NO de trainer.control.should_training_stop: ese vale True
        # tambien al agotar max_steps, y daria "parada: SI" en toda corrida buena
        "stopped_early": bool(stop_state["fired"]),
        "last_step": trainer.state.global_step,
    }
    if best_info["best_step"] is not None:
        print(
            f"parada anticipada: {'SI' if best_info['stopped_early'] else 'NO'} | mejor paso "
            f"{best_info['best_step']} (eval_loss {best_info['best_metric']:.5f}) "
            f"de {best_info['last_step']} corrida",
            flush=True,
        )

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
                "validation": val_info,
                "best": best_info,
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
