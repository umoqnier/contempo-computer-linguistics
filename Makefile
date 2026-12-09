# Fase 5 — corrida canónica en izta (RTX 3090)
#
# Envuelve el comando canónico de proyecto/README.md §5 con resumibilidad:
# cada paso es un target ligado a su artefacto, asi que `make run` re-anuda
# donde murio (04 salta los out/predictions/*.tsv existentes; los seeds ya
# entrenados no se re-entrenan). 03 NO es resumible a mitad de un seed: ese
# seed se re-corre entero (README §5).
#
# Reglas de la maquina que esto aplica por ti:
#   - `uv run --frozen --no-sync` siempre (sin --no-sync, uv revierte torch a
#     la variante CUDA de PyPI y esconde cambios; README §0).
#   - red ACTIVA: HF_HUB_OFFLINE no se exporta (README §1); los kernels de hub
#     de la atencion lineal se cachean la primera vez y dan ~49 min/seed en
#     vez de ~77.
#   - un solo trabajo en la 3090 a la vez (target _lock lo comprueba).
#   - el gate de leak va DENTRO de la cadena: leak_audit sale 1 si el set
#     contiene una cadena del eval, y la corrida no llega a entrenar.
#
# Uso (desde la raiz del repo):
#   make check       validaciones baratas (CPU, segundos) — correr siempre primero
#   make data        01 + 02 + leak_audit (CPU, ~5 s)
#   make smoke       03 --smoke + 04 limitado (GPU, ~1 min)
#   make run         FASE 5 COMPLETA en segundo plano (setsid nohup, sobrevive al ssh)
#   make status      monitor de la corrida
#   make phase5      la cadena completa en PRIMER plano (~3 h con kernels)
#   make tb          tensorboard sobre out/adapters (curvas en vivo; opcional)
#   make sha / best  coleccion post-corrida (README §6)
#
# Variables:
#   SEEDS="0 1 2"          seeds a entrenar (plan: 3; plan B: "0")
#   STEPS=30               tope de pasos por seed (probar tuberia barato)
#   LIMIT=3                max frases por archivo en 04 (probar la cadena entera)
#   HF_HOME=/ruta          hub store de pesos y kernels

PIPE := proyecto/pipeline
OUT := $(PIPE)/out
LOG := $(PIPE)/run.log
UV := uv run --frozen --no-sync
SEEDS ?= 0 1 2
STEPS ?=
LIMIT ?=
HF_HOME ?= /mnt/7ea6676a-0ff8-4bd5-9d9a-b8bbb20671cf/models/.cache/huggingface
export HF_HOME

TRAIN_STAMPS := $(addprefix $(OUT)/adapters/seed,$(addsuffix /train_receipt.json,$(SEEDS)))

.PHONY: help check data smoke train generate score figures phase5 run status tb \
	sha best clean-smoke _gpu _lock _root _data
.SILENT: help

help:
	echo "Fase 5 — objetivos: check data smoke run status phase5 sha best"
	echo "SEEDS='$(SEEDS)'   log: $(LOG)"

# Correr desde la raiz del repo: las rutas de este Makefile son relativas.
_root:
	@test -f $(PIPE)/01_build_pairs.py || { \
		echo "estás en $$(pwd): ejecuta make desde la raiz del repo"; exit 1; }

# ------------------------------------------------------------- validaciones
check: | _root
	cd $(PIPE) && $(UV) python verify_prompts.py
	cd $(PIPE) && $(UV) python check_evaluator.py
	cd $(PIPE) && $(UV) python test_parse.py
	cd $(PIPE) && $(UV) python test_leak.py
	cd $(PIPE) && $(UV) python 05_score.py --check-teacher

# ------------------------------------------------- datos (CPU, deterministas)
# 01 y 02 re-escriben su salida (deterministas con los datos pinneados, ~3 s).
# leak_audit es el gate: sale 1 con cualquier hit -> la corrida para aqui.
data: | _root
	cd $(PIPE) && $(UV) python 01_build_pairs.py
	cd $(PIPE) && $(UV) python 02_build_training_set.py
	cd $(PIPE) && $(UV) python leak_audit.py

_data: data

# ------------------------------------------------------------------ GPU: 03
# Order-only (|): un adapter ya entrenado NO se re-entrena porque 01/02 se
# acaben de regenerar; su mtime no debe invalidar un seed de 49 minutos.
$(OUT)/adapters/seed%/train_receipt.json: | _root _gpu _lock _data
	cd $(PIPE) && $(UV) python 03_train_lora.py --seed $* $(if $(STEPS),--max-steps $(STEPS),)

train: $(TRAIN_STAMPS)

# ------------------------------------------------------------- GPU: 04
# Un solo target y no 40: cada invocacion de 04 recarga el modelo base. 04 ya
# es resumible por si solo (salta los TSV existentes), asi que el stamp .generated
# solo marca que la generacion termino completa.
$(OUT)/.generated: $(TRAIN_STAMPS) | _root _gpu _lock
	cd $(PIPE) && $(UV) python 04_generate.py --seeds $(SEEDS) $(if $(LIMIT),--limit $(LIMIT),)
	@if [ -z "$(LIMIT)" ]; then touch $@; else echo "LIMIT puesto: NO se marca .generated (la corrida real debera re-generar)"; fi

generate: $(OUT)/.generated

# ------------------------------------------------------ scoring y figuras
$(OUT)/scores.tsv: $(OUT)/.generated
	cd $(PIPE) && $(UV) python 05_score.py

score: $(OUT)/scores.tsv

$(OUT)/.figures: $(OUT)/scores.tsv
	cd $(PIPE) && $(UV) python make_figures.py
	touch $@

figures: $(OUT)/.figures

# Curvas de aprendizaje en vivo (README §5a). El registro canónico es el JSON
# (out/adapters/seed*/train_receipt.json -> log_history, commiteable); esto es
# solo para mirar la corrida mientras dura. Los event files son gitignored.
tb: | _root
	cd $(PIPE) && $(UV) tensorboard --logdir out/adapters --bind_all

# ---------------------------------------------------------------- smoke (GPU)
smoke: | _root _gpu
	cd $(PIPE) && $(UV) python 03_train_lora.py --seed 0 --smoke
	cd $(PIPE) && $(UV) python 04_generate.py --systems base seed0 \
		--directions ots2otq --limit 3 --modes completion
	@echo "--- inspecciona $(OUT)/predictions/completion__seed0__ots2otq.tsv:"
	@echo "---   output_raw / output_parsed / parse_mode deben estar pobladas"
	@echo "---   el receipt debe decir 10822656 params entrenables"
	@echo "limpiar despues: make clean-smoke"

# ------------------------------------------------------- la Fase 5 completa
phase5: data train generate score figures
	@$(MAKE) --no-print-directory sha
	@echo "FASE 5 COMPLETA — ver $(OUT)/scores.tsv"

# Segundo plano: sobrevive a cerrar el ssh y a que muera el shell que lo lanzó
# (nohup solo ignora SIGHUP; setsid además lo desacopla de la sesión de control,
# que es lo que hace falta para que siga vivo al cerrarse el shell padre, y le
# desvía stdin a /dev/null). Relanzable: re-anuda.
run: | _root
	@setsid nohup $(MAKE) phase5 > $(LOG) 2>&1 < /dev/null & echo "corrida lanzada; log: $(LOG)  (make status para seguir)"

# ------------------------------------------------------------------ monitoreo
status: | _root
	@if [ -f $(LOG) ]; then \
		tr '\r' '\n' < $(LOG) | grep -aE "guardado en|GENERACIÓN COMPLETA|AUDITORÍA|FIDELIDAD|GATE|Traceback|Error|FASE 5" | tail -8; \
		tr '\r' '\n' < $(LOG) | grep -a "%|" | tail -1; \
		echo "adapters: $$(ls $(OUT)/adapters/seed*/adapter_model.safetensors 2>/dev/null | wc -l) de $(words $(SEEDS))"; \
		echo "preds:    $$(ls $(OUT)/predictions/*.tsv 2>/dev/null | wc -l) de 40"; \
		echo "figuras:  $$(ls $(OUT)/figures/*.png 2>/dev/null | wc -l) de 3"; \
		echo "recibos:  $$(ls $(OUT)/adapters/seed*/train_receipt.json 2>/dev/null | wc -l) de $(words $(SEEDS)) (curvas de aprendizaje)"; \
		pgrep -af "[0]3_train_lora|[0]4_generate|[0]5_score" \
			|| echo "(sin procesos de corrida activos)"; \
	else echo "sin $(LOG): lanza make run"; fi

# ------------------------------------------- coleccion (README §6, tras 05)
sha: $(OUT)/scores.tsv
	cd $(PIPE) && sha256sum out/adapters/seed*/adapter_model.safetensors \
		> out/adapters.sha256
	@echo "checksums -> $(OUT)/adapters.sha256"

# Criterio pre-registrado (PLAN.md §5b): menor WER medio en modo completion.
# (sin heredoc: make pasa cada linea del recipe a un shell distinto)
best: $(OUT)/scores.tsv
	cd $(PIPE) && $(UV) python -c "import pandas as pd; s=pd.read_csv('out/scores.tsv',sep='\t'); c=s[(s['mode']=='completion') & s['system'].str.startswith('seed')]; print(c.groupby('system')['wer_mean'].mean().sort_values())"

# ----------------------------------------------------------------- limpieza
# Solo la basura del smoke (README §4). OJO: borra TODOS los adapters,
# incluido un seed 0 real ya entrenado. Usar entre el smoke y la corrida.
clean-smoke: | _root
	rm -rf $(OUT)/adapters $(OUT)/predictions $(OUT)/.generated $(OUT)/.figures

# ----------------------------------------------------------------- guards
_gpu:
	@$(UV) python -c "import torch,sys; \
sys.exit(0 if torch.cuda.is_available() else 'SIN CUDA: la Fase 5 corre en izta (RTX 3090); en laptop solo --smoke')"
	@if [ ! -d "$(HF_HOME)" ]; then \
		echo "HF_HOME=$(HF_HOME) no existe (pesos base; README §1)"; exit 1; fi

_lock:
	@if pgrep -f "[0]3_train_lora|[0]4_generate" > /dev/null 2>&1; then \
		echo "ya hay entrenamiento/generacion corriendo en la 3090:"; \
		pgrep -af "[0]3_train_lora|[0]4_generate"; exit 1; fi
