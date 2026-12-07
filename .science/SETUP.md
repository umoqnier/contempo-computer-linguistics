# Science setup

## Domain
Computer science / machine learning: experimental AI with cellular and neural
cellular automata over symbolic sequences and Spanish/Otomí text. Final project:
fine-tuning small Qwen3.6 variants for text normalization in Otomí (recipe and
model variants to be agreed inside the study).

## Home branch
`main` (remote `origin` → ssh://git@codeberg.org/umoqnier/ia-experimental-2027-1).
Work stays local: push only when the user asks.

## Environment
Two environments; a probe states which one it runs in.
- **Data-prep / analysis env (repo)**: uv, `pyproject.toml` + `uv.lock` (Python
  3.12); run with `uv run <command>`. Exact restore on a fresh machine:
  `uv sync --frozen`; install nothing outside uv. The same lock is used on the
  laptop (`arrakis`, CPU-only) and the desktop (`izta`, GPU); the CUDA torch
  wheel installs on both but only uses the GPU on `izta`.
  Anchor versions (from `uv.lock`): torch 2.14.1 (CUDA build pinned by the wheel),
  transformers 5.20.2, numpy 2.5.4, altair 6.3.0, elotl 0.1.1.
- **Fine-tuning env (container)**: the `unsloth/unsloth` Docker image (unsloth +
  its own torch/transformers stack). For each fine-tuning probe, record the
  image digest (`docker images unsloth/unsloth --digests`) and the container's
  package versions (`pip freeze` inside it) in the probe folder.
- Reproducibility: every probe records its exact command, seeds and dataset
  checksums; metrics are reported as mean±variance over seeds
  (`torch.use_deterministic_algorithms(True)` only when a probe explicitly asks
  for bitwise reproduction).

## Compute
Three machines over Tailscale (tailnet `tailfe81ec.ts.net`), no scheduler; a
probe states which machine it runs on.
- **Laptop `arrakis` (this checkout)**: 12 cores, 14 GiB RAM, AMD Renoir Vega
  iGPU only — no NVIDIA GPU, no CUDA. All coding, data-prep, analysis and
  figures happen here in the uv env (CPU-only). Long local probes run in the
  background (tmux/nohup) with the exact command recorded in the probe folder.
- **Inference server `radiance`** (friend's machine): llama.cpp-compatible HTTP
  endpoint at `http://radiance.tailfe81ec.ts.net`, already configured in Zed
  (`language_models.llama.cpp.api_url` in settings.json). Inference probes call
  it from the laptop; nothing runs locally on it.
- **Fine-tuning desktop `izta`**: 24 CPU cores, 31 GB RAM, GPU NVIDIA GeForce
  RTX 3090 24 GB (driver 620.73.04, CUDA UMD 13.5). Reached from the laptop
  with `ssh izta` (MagicDNS). Fine-tuning code is written on the laptop,
  committed, then on `izta`: `git pull` + `uv sync --frozen`, then run the
  recorded command (push only when the user asks; heavy files not in git move
  with `rsync` over Tailscale). The unsloth service runs there and its ports
  are exposed over Tailscale: Jupyter `http://izta.tailfe81ec.ts.net:8888`,
  studio `http://izta.tailfe81ec.ts.net:8000`.
- Known caveat: `sudo tailscale login` on the laptop (needed to keep
  `ssh izta` working) currently drops access to `radiance`. After a re-login,
  check `tailscale status` for both peers before running an inference probe;
  if `radiance` is missing or unreachable, restore access first.
- Fine-tuning runs in the unsloth container on `izta` (Docker; the agent's
  sandbox cannot reach the docker socket, so container commands run with user
  authorization):

  ```sh
  docker run -d --name unsloth --gpus all --ipc=host \
    --ulimit memlock=-1 --ulimit stack=67108864 \
    -p 8000:8000 -p 8888:8888 \
    -e JUPYTER_PASSWORD="$JUPYTER_PASSWORD" \
    -v "$PWD":/workspace/host \
    -v "$TETRA_SSD"/models/.cache/huggingface:/workspace/.cache/huggingface \
    -v unsloth-studio:/opt/unsloth-studio \
    unsloth/unsloth
  ```

  `$JUPYTER_PASSWORD` is a secret the user exports in their shell (not recorded
  in the repo). Run it
  from the repo root so the checkout appears at `/workspace/host`. Jupyter on
  :8888, studio on :8000. Model checkpoints go to the HF cache mount (external
  home, see Data).

## Data
`data/` on the laptop; data kept elsewhere: model downloads and fine-tuning
checkpoints live on `izta` in the Hugging Face cache at
`/mnt/7ea6676a-0ff8-4bd5-9d9a-b8bbb20671cf/models/.cache/huggingface`
(`$TETRA_SSD/models/.cache/huggingface`, mounted into the container at
`/workspace/.cache/huggingface`); large/private data may stay external with a
locator recorded in `data/index.md`.
- Run results (metrics, logs, figures) are copied back from `izta`/`radiance`
  to the laptop's probe folder (`rsync`/`scp` over Tailscale); only these
  results are committed, never the checkpoints themselves.
- Publishing a fine-tuned model to the HF Hub (at study end) is optional and
  needs authorization; until then models live only in `izta`'s cache, and
  published models are referenced by Hub revision.
- Every dataset is registered in `data/index.md` with source, date, licence and
  SHA-256.
- `data/MNIST/raw/`: present since course exercises (torchvision layout).
- `data/corpora/`: moved from top-level `corpora/` during setup (Otomi glosas,
  POS-tag CSVs, Borges text).
- Nothing under `data/` is committed (gitignored); each dataset documents how
  to regenerate it instead.
- `data/fstvsicl/` (the normalization sentence sets and the published
  experiment outputs of the EMNLP 2025 FST-vs-ICL study; the exclusion/test
  source named in the next bullet): regenerate with
  `git clone https://github.com/MCL-Lab-mx/fstvsicl data/fstvsicl`, then
  `git -C data/fstvsicl checkout 19913d7fcb256eba3512d3c4240a59f1ee40ff81`
  (pinned commit "naming homologation", 2025-12-08; licence: none stated in
  the source repo). Verify after clone (SHA-256):
  `normalization/sentence_sets/oto_test_set.tsv` =
  `dcba0a242128bfd03b71b5836b0223dd6dd2efc49b8dd5f5e9f5d97ca4399444`,
  `normalization/sentence_sets/oto_support_set.tsv` =
  `bf853295c6efc0e27013e2005499794b17a12e13333d1691377b116a1789b4ff`,
  `normalization/ICL_orthography_normalizer.ipynb` =
  `a15918d4be87cdbfd4494902c51236762cddc9ecd56c9657dc3e49e5deeb9867`,
  `normalization/Evaluation.ipynb` =
  `18eab6f13efb7504888e7ac135e07f6bd8f5845ef7d960688de3755016bf5b3a`.
- elotl (pinned 0.1.1 in `uv.lock`): Otomí corpora fetched through the package;
  training data must exclude the sentences from
  `fstvsicl` `normalization/sentence_sets/oto_test_set.tsv`
  (https://github.com/MCL-Lab-mx/fstvsicl), fetched at a pinned commit SHA (not
  mutable `main`), stored under `data/` with its own checksum — the exclusion
  set is part of the dataset definition.
- Normal probe-fetched data stays local until approved promotion;
  workflow-specific databases and run outputs stay with their workflow.

## Heavy outputs
Gitignore files above 5 MB (in probes and in `data/`). Model checkpoints stay
out of git (they live in the HF cache home on `izta`) with their checksum
recorded in the probe; published models are referenced by Hub revision.

## Plotting and dashboard
Probe figures: Vega-Lite via altair 6.3.0 (rendered to static SVG/PNG with
`vl-convert-python`; `vegafusion` available). Matplotlib only as a dependency
of other packages, not for probe figures. Study dashboard: live HTML pages per
`lab-notebook` (Presentation voices: defaults, no project override).

## Promotion
commit
- Scoped authorized commits: `git add <paths>` then
  `git commit -m "<study>: …" -- <paths>`; independent steps are separate
  commits; an agreed coupled relocation commits as one coherent cycle.
- No publishing hooks installed (`.git/hooks` is empty).
- PR/worktree flow requires separate approval.

## Scientific map
Shared root HTML: `scientific-map.html` at the repo root; no renderer install
needed (existing tools: altair/`vl-convert-python`). Build command: pending
(first build via the `scientific-map` skill, during promotion or on request).
Source home: repo root. Exclusions: none yet; the old CA/NCA course experiments
(`bitacora/`, `notebooks/`) are not studies and are not on the map unless the
user opens one.
