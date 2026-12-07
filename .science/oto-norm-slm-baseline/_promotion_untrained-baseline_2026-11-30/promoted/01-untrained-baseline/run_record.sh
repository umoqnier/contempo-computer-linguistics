#!/usr/bin/env bash
# Generation driver for probe 01, run on the izta HOST (simplified 2026-11-24:
# the unsloth container was started from another directory, so /workspace/host
# is missing and docker exec fails; generate.py only needs plain transformers,
# which the repo's uv env provides on izta with the CUDA torch wheel).
# Run from the repo root on izta, in a tmux screen: generation runs in the
# FOREGROUND with a live tqdm progress bar (2026-11-24: a backgrounded, log-only
# run gave no visible progress for many minutes and looked hung — model load +
# first sentences are slow, and tqdm bars only paint on a TTY).
# Prereqs: this checkout current (git pull / rsync from arrakis); TETRA_SSD
# exported (model hub cache at $TETRA_SSD/models/.cache/huggingface/hub).
set -euo pipefail
: "${TETRA_SSD:?export TETRA_SSD (see .science/SETUP.md Data)}"

PROBE=.science/oto-norm-slm-baseline/probes/01-untrained-baseline
MODEL=unsloth/Qwen3.5-0.8B  # unsloth mirror of Qwen/Qwen3.5-0.8B, present in the local hub cache

cd "$PROBE"

# host receipts (gen_meta.json — torch/transformers/cuda/GPU — is written by
# generate.py itself); stale receipts from the aborted container attempt removed
rm -f container_id.txt container_digest.txt container_pip_freeze.txt
nvidia-smi > env_nvidia_smi.txt
uv pip freeze > env_uv_pip_freeze.txt  # uv finds the repo env by walking up from here

# generation (foreground, unbuffered; tee keeps the log receipt;
# resumable: existing predictions/<seed>__<file>.tsv are skipped)
# HF_HUB_OFFLINE=1: the hub cache was downloaded by root inside the unsloth
# container, so online resolution would fail writing its .lock/metadata files
# here. Offline mode reads the cache without writing it. (Alternative, one-off:
# sudo chown -R "$USER" "$TETRA_SSD"/models/.cache/huggingface — the container
# runs as root and is unaffected by ownership; then this flag can go.)
# stdout (meta, per-file rates + ETA) is tee'd to the log; stderr (the tqdm
# bars) stays on the terminal so it renders live
HF_HUB_OFFLINE=1 HF_HOME="$TETRA_SSD/models/.cache/huggingface" \
  uv run --project ../../.. python -u generate.py \
  --model "$MODEL" --seeds 0 1 2 > >(tee generation.log)

# completion: sanity-check all 3 seeds × 10 files × 191 rows, then leave an
# unambiguous sentinel in the log (set -e: a crashed generate.py never gets here)
uv run --project ../../.. python -c '
import sys
import pandas as pd
from pathlib import Path
files = sorted(Path("predictions").glob("*.tsv"))
bad = [f.name for f in files if len(pd.read_csv(f, sep="\t")) != 191]
print("predictions:", len(files), "/30 files; incomplete:", bad or "none")
sys.exit(1 if len(files) != 30 or bad else 0)
'
echo "GENERATION COMPLETE $(date -Is)" | tee -a generation.log

# After it finishes: rsync predictions + receipts back to the laptop probe
# folder (run on arrakis):
#   rsync -av izta:/path/to/repo/$PROBE/predictions/ $PROBE/
#   rsync -av izta:/path/to/repo/$PROBE/{generation.log,gen_meta.json,env_*} $PROBE/
# then locally: uv run --project ../../.. python score_predictions.py && make_figures.py
