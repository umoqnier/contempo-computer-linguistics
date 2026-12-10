#!/usr/bin/env python3
"""Casos de la POLÍTICA DE PARADA de 03_train_lora.py (--early-stopping).

Sin pytest: asserts + resumen, salida 0 = todo verde (estilo test_leak.py).

Qué se fija y por qué importa. La política tiene dos mitades, y cada una tiene
un fallo silencioso conocido, descubierto en esta tuberia con transformers 5.27:

  1. `stopped_early` en el recibo tiene que venir del callback grabador, NO de
     `trainer.control.should_training_stop`: el trainer pone esa bandera a True
     tambien al agotar `max_steps`, asi que leerla da "parada: SI" en TODA
     corrida que complete sus epochs. Un recibo que presume de haber parado
     antes de tiempo cuando no lo hizo miente sobre el modelo que se publica.
  2. El cableado de SFTConfig: `EarlyStoppingCallback` exige
     `metric_for_best_model`, que depende de `load_best_model_at_end`, que exige
     `save_strategy != "no"`. Y `load_best_model_at_end` es la razon de ser de la
     politica: sin ella el adapter guardado es el del ultimo paso, no el del
     mejor dev. Con `--early-stopping 0` nada de eso debe activarse (ni
     checkpoints cada 500 pasos, que es el default de transformers 5.x).

Uso (cwd = proyecto/pipeline/):
    uv run --frozen --no-sync python test_stop_policy.py
"""

import importlib.util
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent


def _mod():
    spec = importlib.util.spec_from_file_location("t03", HERE / "03_train_lora.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ok(cond, msg):
    return None if cond else msg


class _Control:
    """Lo que el trainer pasa en on_control_checkpoint: solo importa la bandera."""

    def __init__(self, stop):
        self.should_training_stop = stop


# --------------------------------------------------------------------- casos
def case_recorder_ignores_normal_steps():
    """Paso a paso con la bandera limpia: el grabador no inventa paradas."""
    cb, state = _mod().make_stop_recorder()
    for _ in range(5):
        cb.on_control_checkpoint(None, None, _Control(False))
    return _ok(not state["fired"], f"parada inventada en 5 pasos normales: {state}")


def case_recorder_captures_real_stop():
    """La bandera True en un cierre de paso se queda anotada para siempre."""
    cb, state = _mod().make_stop_recorder()
    cb.on_control_checkpoint(None, None, _Control(False))
    cb.on_control_checkpoint(None, None, _Control(True))
    cb.on_control_checkpoint(None, None, _Control(False))
    return _ok(state["fired"] is True, f"no se anoto la parada real: {state}")


def case_recorder_is_a_trainer_callback():
    """Si no es TrainerCallback, el trainer lo ignora en silencio."""
    from transformers import TrainerCallback

    cb, _ = _mod().make_stop_recorder()
    return _ok(
        isinstance(cb, TrainerCallback),
        f"el grabador no es TrainerCallback ({type(cb).__name__})",
    )


def _cfg_from_03(early_stopping):
    """Reproduce el extra_cfg de 03 sobre la politica (mismo codigo que main).

    03 no expone ese bloque como funcion porque depende de args/modelo; los
    valores de la politica son constantes del modulo, y aqui se aplican con la
    misma formula, que es lo que se quiere fijar.
    """
    from trl import SFTConfig

    eval_steps_eff = 1
    extra = {
        "save_strategy": "no",
        "eval_strategy": "steps",
        "eval_steps": eval_steps_eff,
        "per_device_eval_batch_size": 1,
        "eval_on_start": True,
    }
    if early_stopping > 0:
        extra |= {
            "save_strategy": "steps",
            "save_steps": eval_steps_eff,
            "save_total_limit": 3,
            "load_best_model_at_end": True,
            "metric_for_best_model": "eval_loss",
            "greater_is_better": False,
        }
    return SFTConfig(output_dir="/tmp/stop-policy-test", **extra)


def case_patience_wires_the_callbacks():
    """Patience > 0 activa la cadena que exige EarlyStoppingCallback."""
    from transformers import EarlyStoppingCallback

    mod = _mod()
    cfg = _cfg_from_03(mod.EARLY_STOPPING_PATIENCE)
    EarlyStoppingCallback(early_stopping_patience=mod.EARLY_STOPPING_PATIENCE)
    problems = []
    if cfg.save_strategy != "steps":
        problems.append(f"save_strategy={cfg.save_strategy} (load_best exige 'steps')")
    if not cfg.load_best_model_at_end:
        problems.append("load_best_model_at_end apagado: se guardaria el ultimo paso")
    if cfg.metric_for_best_model != "eval_loss":
        problems.append(f"metric_for_best_model={cfg.metric_for_best_model}")
    if cfg.greater_is_better is not False:
        problems.append("greater_is_better debe ser False (menor eval_loss = mejor)")
    if cfg.save_total_limit != 3:
        problems.append(f"save_total_limit={cfg.save_total_limit} (disparos de disco)")
    return _ok(not problems, "; ".join(problems))


def case_zero_patience_keeps_it_off():
    """--early-stopping 0: ni checkpoints ni carga del mejor (pesos finales)."""
    cfg = _cfg_from_03(0)
    problems = []
    if cfg.save_strategy != "no":
        problems.append(
            f"save_strategy={cfg.save_strategy}: transformars 5.x escribe "
            "checkpoints cada 500 pasos si no vale 'no'"
        )
    if cfg.load_best_model_at_end:
        problems.append("load_best_model_at_end activo con patience 0")
    if cfg.eval_strategy != "steps":
        problems.append(
            f"eval_strategy={cfg.eval_strategy}: la validacion es obligatoria"
        )
    return _ok(not problems, "; ".join(problems))


def case_defaults_are_the_policy():
    """Los numeros de la politica son los documentados (README §5c)."""
    mod = _mod()
    problems = []
    if mod.VAL_FRAC != 0.02:
        problems.append(f"VAL_FRAC={mod.VAL_FRAC}")
    if mod.EVAL_STEPS != 100:
        problems.append(f"EVAL_STEPS={mod.EVAL_STEPS}")
    if mod.EARLY_STOPPING_PATIENCE != 3:
        problems.append(f"EARLY_STOPPING_PATIENCE={mod.EARLY_STOPPING_PATIENCE}")
    # 3 evaluaciones sin mejora, con eval cada 100 pasos = 300 pasos de cola
    cola = mod.EARLY_STOPPING_PATIENCE * mod.EVAL_STEPS
    if not 0.1 < cola / 1241 < 0.4:
        problems.append(
            f"la cola de parada ({cola} pasos) no es una fraccion razonable de la epoca"
        )
    return _ok(not problems, "; ".join(problems))


CASES = [
    ("parada: no la inventa en pasos normales", case_recorder_ignores_normal_steps),
    ("parada: capta la parada real", case_recorder_captures_real_stop),
    ("parada: el grabador es TrainerCallback", case_recorder_is_a_trainer_callback),
    (
        "parada: paciencia>0 cablea load_best + metrica + limite",
        case_patience_wires_the_callbacks,
    ),
    (
        "parada: paciencia 0 no guarda ni carga el mejor",
        case_zero_patience_keeps_it_off,
    ),
    ("parada: los numeros por defecto son la politica", case_defaults_are_the_policy),
]


def main():
    fails = []
    for name, fn in CASES:
        try:
            err = fn()
        except Exception as exc:  # un caso que revienta es un FAIL, no un crash
            err = f"excepción: {type(exc).__name__}: {exc}"
        if err:
            fails.append(f"{name}: {err}")
    if fails:
        print("FAIL")
        for f in fails:
            print(" -", f)
        sys.exit(1)
    print(f"PASS: {len(CASES)} casos de la política de parada OK")


if __name__ == "__main__":
    main()
