#!/usr/bin/env python3
"""Paso 04 — Generación de predicciones (5 direcciones × {completion, chat}).

Sistemas: 'base' (sin adapter, el control sin entrenar del mismo probe) y
'seed<S>' (el adapter de ese seed). Mode:
 - completion: el prompt publicado (que TERMINA en el stub
   "<TARGET>: [Your prediction here]") se tokeniza crudo — el slot nativo del
   modelo entrenado; el entrenamiento enseñó exactamente esa continuación.
 - chat: el mismo prompt envuelto en la plantilla de chat del modelo (un
   mensaje user), espejando el protocolo del piso sin entrenar para que la
   comparación sea mismo-protocolo.

Sampling: temperature 0.2, top_p 0.9, max_new_tokens 256 (la misma pila del
piso sin entrenar). Semilla por archivo: el seed del sistema (base = 0, el
sorteo del piso). Batch con padding a la IZQUIERDA (requerido para generar en
batch con decoders-only; batch 1 corre ~30x más lento en este modelo híbrido).

PARSEO: CADA salida cruda pasa por P.parse_model_response() (contrato completo
en otomi_protocol.py). Cada archivo de salida guarda tres columnas:
output_raw (lo que escupió el modelo, con la cadena especial decodificada
sin tokens), output_parsed (la oración extraída) y parse_mode (etiqueta de
classify_parse_mode: clean / cot-leak / stub-echo / label-prefix / label-self /
quote-wrapped / multi-line / empty). La columna parse_mode hace visible la
auditoría del parseo (los modos de fallo documentados del estudio).

Salidas: out/predictions/<mode>__<sys>__<src>2<tgt>.tsv. Resumible: los
archivos existentes se saltan. Escribe out/predictions/gen_meta.json con las
versiones exactas de la corrida reportada.

Uso (cwd = proyecto/pipeline/):
  GPU (izta):  export HF_HUB_OFFLINE=1 HF_HOME=/mnt/.../.cache/huggingface
               uv run --frozen --no-sync python 04_generate.py --seeds 0 1 2
  CPU smoke:   uv run --frozen --no-sync python 04_generate.py --systems seed0 \
                   --directions ots2otq --limit 3
"""

import argparse
import importlib.metadata as md
import json
import pathlib
import sys
import time
from contextlib import nullcontext

import otomi_protocol as P
import pandas as pd
import torch
from peft import PeftModel
from tqdm import tqdm

HERE = pathlib.Path(__file__).resolve().parent
ADAPTERS = HERE / "out" / "adapters"
OUT_DIR = HERE / "out" / "predictions"
MODEL = "unsloth/Qwen3.5-0.8B"


def gen_batch(model, tok, prompts, chat, max_new_tokens):
    """Genera para un batch de prompts; devuelve las salidas crudas (solo los
    tokens nuevos, decodeados sin tokens especiales)."""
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
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument(
        "--systems",
        nargs="+",
        default=None,
        help="subconjunto tipo 'base' o 'seed0'; por defecto base + todos los seeds",
    )
    ap.add_argument(
        "--directions",
        nargs="+",
        default=None,
        help="subconjunto tipo ots2otq; por defecto las 5 publicadas",
    )
    ap.add_argument(
        "--limit", type=int, default=0, help="máx. frases por archivo (smoke CPU)"
    )
    ap.add_argument("--modes", nargs="+", default=["completion", "chat"])
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = ap.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    elif device == "cuda":
        device = "cuda:0"
    on_cpu = device == "cpu"
    if on_cpu:
        args.batch_size = min(args.batch_size, 4)

    out_dir = OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    test, support = P.load_sets()

    systems = args.systems or ["base"] + [f"seed{s}" for s in args.seeds]
    dirs = P.DIRECTIONS
    if args.directions:
        dirs = [tuple(d.split("2")) for d in args.directions]
    jobs = [(mode, sysn, d) for mode in args.modes for sysn in systems for d in dirs]

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"  # requerido para generación batch en decoders-only
    # bf16 en CPU funciona para inferencia y cabe en RAM (~1.7 GB vs ~3.5 fp32)
    dtype = torch.bfloat16
    try:  # transformers >= 4.56: 'dtype'; stacks viejos: 'torch_dtype'
        base = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=dtype, device_map=device
        )
    except TypeError:
        base = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=dtype, device_map=device
        )
    base.eval()
    peft_model = None  # lazy: se envuelve al primer adapter necesario
    active = None

    meta = {
        "model": args.model,
        "torch": torch.__version__,
        "transformers": md.version("transformers"),
        "peft": md.version("peft"),
        "cuda": torch.version.cuda,
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "temperature": 0.2,
        "top_p": 0.9,
        "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size,
        "seeds": args.seeds,
        "systems": systems,
        "modes": args.modes,
        "setting": "zero-shot",
        "limit": args.limit or None,
    }
    (out_dir / "gen_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2), flush=True)

    done = sum(
        1
        for mode, sysn, d in jobs
        if (out_dir / f"{mode}__{sysn}__{d[0]}2{d[1]}.tsv").exists()
    )
    print(f"{len(jobs)} archivos, {done} ya hechos", flush=True)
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
            if not (ADAPTERS / sysn).exists():
                sys.exit(
                    f"no existe el adapter {ADAPTERS / sysn}: corre 03_train_lora.py"
                )
            if peft_model is None:
                peft_model = PeftModel.from_pretrained(base, str(ADAPTERS / sysn))
                peft_model.eval()
            elif active != sysn:
                peft_model.load_adapter(str(ADAPTERS / sysn), adapter_name=sysn)
                peft_model.set_adapter(sysn)
            active = sysn
            fwd, off = peft_model, nullcontext()
        # semilla por archivo: 0 para base (el sorteo del piso), S para seed<S>
        seed = 0 if sysn == "base" else int(sysn.removeprefix("seed"))
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        srcs = P.source_column(test, d[0])
        if args.limit:
            srcs = srcs[: args.limit]
        prompts = [P.build_prompt("zero-shot", d, support, s) for s in srcs]
        raws = []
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
                raws.extend(
                    gen_batch(fwd, tok, chunk, mode == "chat", args.max_new_tokens)
                )
                bar.update(len(chunk))
        bar.close()
        # ---- PARSEO EXPLÍCITO de cada salida cruda (ver otomi_protocol) ----
        parsed = [P.parse_model_response(r, d[1]) for r in raws]
        modes = [P.classify_parse_mode(r, d[1]) for r in raws]
        pd.DataFrame(
            {
                "idx": range(len(srcs)),
                "input": srcs,
                "output_raw": raws,
                "output_parsed": parsed,
                "parse_mode": modes,
            }
        ).to_csv(out, sep="\t", index=False)
        done += 1
        rate = (time.time() - t0) / len(srcs)
        left = (len(jobs) - done) * len(srcs) * rate
        print(
            f"{out.name}: {len(raws)} frases en {time.time() - t0:.0f}s "
            f"({rate:.2f}s/frase); {done}/{len(jobs)} archivos, ETA {left / 60:.0f} min",
            flush=True,
        )
    print("GENERACIÓN COMPLETA", flush=True)


if __name__ == "__main__":
    main()
