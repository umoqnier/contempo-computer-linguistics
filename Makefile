# Fase 5 — corrida canónica en izta (RTX 3090)
#
# Envuelve el comando canónico de proyecto/README.md §5 con resumibilidad:
# cada paso es un target ligado a su artefacto, asi que `make run` re-anuda
# donde murio (04 salta los out/predictions/*.tsv existentes; los seeds ya
# entrenados no se re-entrenan). 03 NO es resumible a mitad de un seed: ese
# seed se re-corre entero (README §5).
#
# La cadena entrena SIEMPRE con validacion (README §5c): 03 parte el set por
# TEXTO FUENTE, entrena con el 98 % y evalua el 2 % restante cada 100 pasos.
# El dev queda en out/dev_seed<S>.tsv y las curvas train/dev en el recibo.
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
#   make status      monitor de la corrida (incluye los puntos de eval en dev)
#   make phase5      la cadena completa en PRIMER plano (~3 h con kernels)
#   make tb          tensorboard sobre out/adapters (curvas en vivo; opcional)
#   make sha / best  coleccion post-corrida (README §6)
#
# Variables:
#   SEEDS="0 1 2"          seeds a entrenar (plan: 3; plan B: "0")
#   STEPS=30               tope de pasos por seed (probar tuberia barato)
#   LIMIT=3                max frases por archivo en 04 (probar la cadena entera)
#   EARLY_STOP=3           politica de parada: evaluaciones sin mejora de eval_loss
#                          antes de parar (por defecto 3 = 24 % de una epoca con
#                          eval cada 100 pasos). Activa guarda el mejor por dev y
#                          carga ese al final. EARLY_STOP=0 la apaga (pesos del
#                          ultimo paso, los 3 epochs completos)
#   HF_HOME=/ruta          hub store de pesos y kernels
#
# Limpieza:
#   make kill          mata la corrida activa (TERM, luego KILL a los rebeldes)
#   make clean-probe   restos de smoke/STEPS/LIMIT (adapters de prueba y TSV truncados)
#   make clean         TODOS los resultados de la fase 5 (pide confirmacion)
#   make clean CONFIRM=1   lo mismo sin preguntar (para scripts)

PIPE := proyecto/pipeline
OUT := $(PIPE)/out
LOG := $(PIPE)/run.log
UV := uv run --frozen --no-sync
SEEDS ?= 0 1 2
STEPS ?=
LIMIT ?=
EARLY_STOP ?= 3
HF_HOME ?= /mnt/7ea6676a-0ff8-4bd5-9d9a-b8bbb20671cf/models/.cache/huggingface
export HF_HOME

TRAIN_STAMPS := $(addprefix $(OUT)/adapters/seed,$(addsuffix /train_receipt.json,$(SEEDS)))

# Procesos de una corrida. El bracket [x] evita que el propio shell del recipe se
# encuentre a si mismo: pgrep/pkill -f ven la linea de comando que los lanzo, y
# esa linea contiene el patron escrito. El ^ de ^[m]ake phase5 es esencial: el
# recipe de `run` lleva "make phase5" en su propia linea, y sin anclar, el guard
# se bloquearia a si mismo.
RUN_RE := ^[m]ake phase5|[0]1_build_pairs|[0]2_build_training_set|[l]eak_audit|[0]3_train_lora|[0]4_generate|[0]5_score|[m]ake_figures
# Trabajo en la 3090: lo que NO puede haber dos veces a la vez.
GPU_RE := [0]3_train_lora|[0]4_generate

.PHONY: help check data smoke train generate score figures phase5 run status tb \
	sha best clean clean-probe kill _gpu _lock _root _data _no_run
.SILENT: help

help:
	echo "Fase 5 (con validación) — objetivos: check data smoke run status phase5 sha best"
	echo "limpieza: kill clean-probe clean [CONFIRM=1]"
	echo "SEEDS='$(SEEDS)'  EARLY_STOP='$(EARLY_STOP)'  log: $(LOG)"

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
	cd $(PIPE) && $(UV) python test_val_split.py
	cd $(PIPE) && $(UV) python test_stop_policy.py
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
	cd $(PIPE) && $(UV) python 03_train_lora.py --seed $* --early-stopping $(EARLY_STOP) $(if $(STEPS),--max-steps $(STEPS),)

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

# Curvas en vivo (README §5a). El registro canónico es el JSON
# (out/adapters/seed*/train_receipt.json -> log_history, con las filas eval_* de
# la validación); esto es solo para mirar la corrida mientras dura. Los event
# files son gitignored.
tb: | _root
	cd $(PIPE) && $(UV) tensorboard --logdir out/adapters --bind_all

# ---------------------------------------------------------------- smoke (GPU)
smoke: | _root _gpu
	cd $(PIPE) && $(UV) python 03_train_lora.py --seed 0 --smoke
	cd $(PIPE) && $(UV) python 04_generate.py --systems base seed0 \
		--directions ots2otq --limit 3 --modes completion
	@echo "--- inspecciona $(OUT)/predictions/completion__seed0__ots2otq.tsv:"
	@echo "---   output_raw / output_parsed / parse_mode deben estar pobladas"
	@echo "---   el receipt debe decir 10822656 params entrenables y traer filas eval_*"
	@echo "---   debe existir $(OUT)/dev_seed0.tsv (el conjunto de validación)"
	@echo "limpiar despues: make clean-probe"

# ------------------------------------------------------- la Fase 5 completa
phase5: data train generate score figures
	@$(MAKE) --no-print-directory sha
	@echo "FASE 5 COMPLETA — ver $(OUT)/scores.tsv y $(OUT)/figures/learning-curves.png"

# Segundo plano: sobrevive a cerrar el ssh y a que muera el shell que lo lanzó
# (nohup solo ignora SIGHUP; setsid además lo desacopla de la sesión de control,
# que es lo que hace falta para que siga vivo al cerrarse el shell padre, y le
# desvía stdin a /dev/null). Relanzable: re-anuda.
run: | _root _no_run
	@setsid nohup $(MAKE) phase5 > $(LOG) 2>&1 < /dev/null & echo "corrida lanzada; log: $(LOG)  (make status para seguir)"

# Dos corridas a la vez en la misma 3090 se matan entre si (y la segunda pisa los
# artefactos de la primera), asi que `run` se niega si ya hay una activa.
_no_run:
	@if pgrep -f "^[m]ake phase5" > /dev/null 2>&1; then \
		echo "ya hay una fase 5 en curso:"; pgrep -af "^[m]ake phase5"; \
		echo "usa make status para verla, make kill para pararla"; exit 1; fi
	@if pgrep -f "$(GPU_RE)" > /dev/null 2>&1; then \
		echo "ya hay trabajo en la 3090 (sin make phase5 padre = corrida suelta):"; \
		pgrep -af "$(GPU_RE)"; echo "usa make kill"; exit 1; fi

# ------------------------------------------------------------------ monitoreo
status: | _root
	@if [ -f $(LOG) ]; then \
		tr '\r' '\n' < $(LOG) | grep -aE "validación:|guardado en|GENERACIÓN COMPLETA|AUDITORÍA|FIDELIDAD|GATE|Traceback|Error|FASE 5" | tail -8; \
		echo "--- ultimos puntos de train/eval:"; \
		tr '\r' '\n' < $(LOG) | grep -aoE "\{'loss'[^}]*\}|\{'eval_loss'[^}]*\}" | tail -3; \
		tr '\r' '\n' < $(LOG) | grep -aoE "parada anticipada[^\"]*" | tail -1; \
		tr '\r' '\n' < $(LOG) | grep -a "%|" | tail -1; \
		echo "adapters:   $$(ls $(OUT)/adapters/seed*/adapter_model.safetensors 2>/dev/null | wc -l) de $(words $(SEEDS))"; \
		echo "recibos:    $$(ls $(OUT)/adapters/seed*/train_receipt.json 2>/dev/null | wc -l) de $(words $(SEEDS)) (curvas train+dev)"; \
		echo "dev:        $$(ls $(OUT)/dev_seed*.tsv 2>/dev/null | wc -l) de $(words $(SEEDS)) (out/dev_seed<S>.tsv)"; \
		echo "preds:      $$(ls $(OUT)/predictions/*.tsv 2>/dev/null | wc -l) de 40"; \
		echo "figuras:    $$(ls $(OUT)/figures/*.png 2>/dev/null | wc -l) de 3"; \
		if pgrep -af "$(RUN_RE)" > /dev/null 2>&1; then pgrep -af "$(RUN_RE)"; \
		else echo "(sin procesos de corrida activos)"; fi; \
		echo "restos parciales: make clean-probe   detener: make kill"; \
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

# --------------------------------------------------------------- limpieza
# kill: para la corrida activa. TERM al arbol (make phase5 -> 03/04) y KILL a los
# rebeldes 3 s despues. `pkill || true` porque pkill sale 1 cuando no encuentra
# nada, que no es un error aqui.
kill: | _root
	@if pgrep -f "$(RUN_RE)" > /dev/null 2>&1; then \
		echo "deteniendo la corrida activa:"; pgrep -af "$(RUN_RE)"; \
		pkill -TERM -f "$(RUN_RE)" 2>/dev/null || true; sleep 3; \
		pkill -KILL -f "$(RUN_RE)" 2>/dev/null || true; \
		echo "corrida detenida. Deja restos parciales: mira con make clean-probe"; \
	else echo "no hay corrida activa"; fi

# clean-probe: borra los restos de las corridas PARCIALES, que son el caso
# peligroso, y solo eso. Tres trampas concretas:
#   - un recibo con "smoke": true o "max_steps": <n> es un adapter de prueba, y
#     como es el stamp de `train`, hace que `make train` NO vuelva a entrenar ese
#     seed: la corrida real generaria desde un adapter de 30 pasos; se detecta
#     leyendo el recibo (el canonico tiene "smoke": false y "max_steps": -1);
#   - un recibo SIN "validation" es de la epoca en que 03 no partia el set (o un
#     adapter a mano con --val-frac 0): no tiene curva de dev, asi que no es
#     comparable con los de esta cadena y no debe acabar en la tabla de 3 seeds;
#   - un seed kill a mitad deja out/adapters/seed<S>/ con solo runs/ (event
#     files), sin adapter ni recibo: es basura que ademas confunde a `status`;
#   - out/dev_seed<S>.tsv del smoke sale de la submuestra de 512 ejemplos (~160
#     lineas), no de las 396 del corte canónico: hay que distinguirlo o se audita
#     un dev que no es el de la corrida;
#   - 04 salta los TSV que EXISTEN (04_generate.py:176), asi que un TSV truncado
#     por el kill cuenta como generado y 05 lo rechaza despues (exige 191 filas):
#     se borra todo TSV con un numero de filas distinto del canonical.
clean-probe: | _root _no_run
	@found=0; \
	for r in $(OUT)/adapters/seed*/train_receipt.json; do \
		[ -e "$$r" ] || continue; \
		if grep -qE '"smoke": true|"max_steps": [0-9]' "$$r"; then \
			echo "  adapter de prueba    $$(dirname "$$r")  (smoke o --max-steps)"; \
			rm -rf "$$(dirname "$$r")"; found=1; \
		elif ! grep -q '"validation": {' "$$r"; then \
			echo "  adapter sin validacion  $$(dirname "$$r")  (entreno sin dev: no tiene curva de overfitting)"; \
			rm -rf "$$(dirname "$$r")"; found=1; \
		fi; \
	done; \
	for d in $(OUT)/adapters/seed*; do \
		[ -d "$$d" ] || continue; \
		if [ ! -f "$$d/train_receipt.json" ] || [ ! -f "$$d/adapter_model.safetensors" ]; then \
			echo "  seed abortado        $$d  (sin adapter y/o recibo)"; \
			rm -rf "$$d"; found=1; \
		fi; \
	done; \
	for d in $(OUT)/dev_seed*.tsv; do \
		[ -e "$$d" ] || continue; \
		if [ "$$(wc -l < "$$d")" -ne 397 ]; then \
			echo "  dev de prueba        $$d  ($$(($$(wc -l < "$$d")-1)) filas, se esperan 396)"; \
			rm -f "$$d"; found=1; \
		fi; \
	done; \
	for t in $(OUT)/predictions/*.tsv; do \
		[ -e "$$t" ] || continue; \
		if [ "$$(wc -l < "$$t")" -ne 192 ]; then \
			echo "  TSV truncado         $$t  ($$(wc -l < "$$t") filas, se esperan 192)"; \
			rm -f "$$t"; found=1; \
		fi; \
	done; \
	if [ -f $(OUT)/.generated ] && [ "$$(ls $(OUT)/predictions/*.tsv 2>/dev/null | wc -l)" -ne 40 ]; then \
		echo "  stamp .generated con <40 TSV"; rm -f $(OUT)/.generated; found=1; \
	fi; \
	if [ "$$found" = 1 ]; then echo "clean-probe: restos parciales borrados"; \
	else echo "clean-probe: no hay restos de corridas parciales"; fi

# clean: TODOS los resultados de la fase 5, para volver a cero. Pide confirmacion
# (es destructivo sobre horas de GPU) salvo CONFIRM=1. NO toca los datos: out/pairs
# y out/leak_audit.tsv estan commiteados y out/train_set.tsv se regenera en ~3 s
# con `make data`.
clean: | _root _no_run
	@echo "clean borrara los resultados de la fase 5:"; \
	ls -d $(OUT)/adapters $(OUT)/dev_seed*.tsv $(OUT)/predictions $(OUT)/scores.tsv \
		$(OUT)/scores_long.tsv $(OUT)/parse_modes.tsv $(OUT)/figures \
		$(OUT)/adapters.sha256 $(LOG) 2>/dev/null | sed 's/^/  /'; \
	if [ "$(CONFIRM)" != "1" ]; then \
		printf '¿borrar todo eso? [y/N] '; read ans; \
		case "$$ans" in y|Y|si|SI|yes) ;; *) echo cancelado; exit 1;; esac; \
	fi; \
	rm -rf $(OUT)/adapters $(OUT)/dev_seed*.tsv $(OUT)/predictions $(OUT)/.generated \
		$(OUT)/.figures $(OUT)/scores.tsv $(OUT)/scores_long.tsv \
		$(OUT)/parse_modes.tsv $(OUT)/adapters.sha256 $(OUT)/figures $(LOG); \
	echo "fase 5 limpia (los datos siguen: make data los regenera)"

# ---------------------------------------------------------------- guards
_gpu:
	@$(UV) python -c "import torch,sys; \
sys.exit(0 if torch.cuda.is_available() else 'SIN CUDA: la Fase 5 corre en izta (RTX 3090); en laptop solo --smoke')"
	@if [ ! -d "$(HF_HOME)" ]; then \
		echo "HF_HOME=$(HF_HOME) no existe (pesos base; README §1)"; exit 1; fi

_lock:
	@if pgrep -f "$(GPU_RE)" > /dev/null 2>&1; then \
		echo "ya hay entrenamiento/generacion corriendo en la 3090:"; \
		pgrep -af "$(GPU_RE)"; exit 1; fi
