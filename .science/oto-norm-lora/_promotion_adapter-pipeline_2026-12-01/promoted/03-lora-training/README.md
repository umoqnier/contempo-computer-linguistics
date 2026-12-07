# 03: LoRA training and five-direction table

**Thread:** Adapter training

## Asked
The study's main event (agreed across rounds Q9/Q11/Q13): train **one**
mixed-direction LoRA adapter (rank 16 / alpha 32 / LR 2e-4 defaults; the sweep
is a later idea) on the probe-01 decision-B pairs for all five published
directions — identity pairs down-weighted ×0.1 as a deterministic 1-in-10
subsample — trained bare metal on `izta` in the repo uv env (`peft` 0.22 /
`trl` 1.19; unsloth is only the weights source) from the shared-store
`unsloth/Qwen3.5-0.8B` weights (verified present and offline-loadable: no
re-download), for 3 seeds. Then generate the five zero-shot directions with
the published prompt templates (temperature 0.2) in **both completion mode**
(the trained model's native slot: the published prompt ends at the
`TARGET: [Your prediction here]` stub and the model completes it — training
teaches exactly that continuation, targeting the untrained run's stub-echo
failure directly) **and chat mode** (the untrained floor's protocol, so the
floor comparison stays same-protocol), and score with the promoted harness.
Also generate the untrained base on the same prompts in both modes as a
within-probe control for the adapter's delta.

## Plan
**Builds on:** [01-pair-synthesis](../01-pair-synthesis/README.md) (evidence —
`pairs.tsv` is the training pool; identity policy from its reading) and
[02-target-source-audit](../02-target-source-audit/README.md) (evidence —
decision B confirmed; its failure map names accent hypercorrection as the
expected INALI-target limiter); [oto-norm-slm-baseline/01-untrained-baseline](../../oto-norm-slm-baseline/_promotion_untrained-baseline_2026-11-30/promoted/01-untrained-baseline/README.md)
promoted harness — `protocol.py` (prompts, source columns incl.
`mixed_test_inputs()`, cleaning, scoring, Table 3 constants) and the few-shot
floor numbers in its `scores.tsv` (12.25–28.76 WER, chat mode).
ADR-0001 (decision B) governs the pair targets.

**Expectation:** agent prior (STUDY.md) + probe 01-parent: LoRA recovers most
of the gap from the floor (12.25–28.76) toward the FST band (6.08–20.27);
OTS-target directions land near the FST's own level because the teacher tracks
that gold closely (j rate 45.4 vs gold 41.9 per 1k); INALI-target directions
land above the FST, limited by accent hypercorrection (á/í at ~2.3× gold
rate); strict floor beat 5/5 in completion mode; chat mode 1–3 pp worse. All
agent guesses except the named teacher defects.

**Test criterion:** success = every direction's completion-mode WER (mean over
the 3 seeds) is below the untrained few-shot floor for that direction
(25.99 / 12.25 / 24.55 / 28.76 / 27.40). Ambition line, not a criterion:
FST-level (6.08/2.56) on the OTS-target directions; INALI-target
10.78–20.27 with the accent hypercorrection expected as the limiter.

How the probe answers:
1. `build_training_set.py`: from probe 01's `pairs.tsv`, emit
   `train_set.tsv` — one example per (direction, pair): the published
   **zero-shot** template as prompt (exact `protocol.build_prompt` bytes, so
   the training prompt is the eval prompt), " "+target form as completion
   (leading space keeps the prompt/completion boundary on a token boundary —
   without it TRL drops a merged `]` from ~3% of sequences; eval cleaning
   strips it); identity pairs kept iff
   `sha1("<direction>|<source_form>")[:8] % 10 == 0` (deterministic ×0.1
   down-weight, no RNG). Design decision recorded:
   zero-shot templates for training (not few-shot) — the adapter learns the
   rewrite itself, keeps every example short (≤605 tokens), and few-shot
   shots would be training-pool sentences dressed as demonstrations.
2. `train_lora.py --seed S` (GPU, one process per seed): TRL `SFTTrainer` +
   `LoraConfig` r16/α32/dropout 0.05 on all 12 linear families of the hybrid
   Qwen3.5 blocks (full-attention q/k/v/o, linear-attention in_proj_*/
   out_proj, MLP gate/up/down; lm_head frozen), `completion_only_loss=True`,
   `max_length=768`, LR 2e-4 cosine (5 warmup), 3 epochs, bf16, batch 16,
   grad-ckpt; adapter + `train_receipt.json` (incl. loss history) in
   gitignored `adapters/seed<S>/`.
3. `generate_predictions.py` (GPU): 4 systems (base, seed0–2) × 2 modes
   (completion, chat) × 5 directions × 191 sentences, temperature 0.2 /
   top_p 0.9 / 256 new tokens (the floor's sampling stack), prompts from
   `protocol` (incl. `mixed_test_inputs()` for the mixed direction);
   adapters swapped via PEFT without reloading the base.
4. `score.py`: harness cleaning + jiwer WER/CER per file, mean±sd over seeds;
   attaches FST, best-ICL and floor constants; `beats_floor` per direction.
5. `make_figures.py`: wer-by-direction (completion mode vs the three
   references) and mode-gap (completion vs chat).

Base weights: `HF_HOME=/mnt/7ea6676a-0ff8-4bd5-9d9a-b8bbb20671cf/models/.cache/huggingface`
with `HF_HUB_OFFLINE=1` (store blobs are root-owned from the container;
offline reads them without touching `.lock` files — same workaround the
promoted baseline recorded). Adapters (~20 MB, above the 5 MB threshold) stay
with the workflow on `izta` in gitignored `adapters/`; SHA-256 checksums are
committed to the probe folder (`adapters.sha256`) per SETUP's "run outputs stay
with their workflow"; they are regenerable from the committed scripts + seeds.

## Method
Ran 2026-11-30 on `izta` (the GPU desktop; this checkout lives there), repo uv
env (`uv sync --frozen`; torch 2.14.1 CUDA, transformers 5.20.2, peft 0.22.0,
trl 1.19.0), GPU RTX 3090 24 GB, weights read offline from the shared hub
store. Base weights verified in-store (no re-download): the
1,746,942,600-byte `unsloth/Qwen3.5-0.8B` blob resolves via
`try_to_load_from_cache` with `HF_HUB_OFFLINE=1` (the store is root-owned from
the unsloth container; offline mode reads without touching `.lock` files).

```sh
cd .science/oto-norm-lora/probes/03-lora-training
export HF_HUB_OFFLINE=1 HF_HOME=/mnt/7ea6676a-0ff8-4bd5-9d9a-b8bbb20671cf/models/.cache/huggingface
uv run --frozen python build_training_set.py     # -> train_set.tsv: 20,262 examples (19,426 non-identity + 836 kept identity)
# full pipeline, nohup in background (GPU): 3x training + 40-file generation, one log:
nohup sh -c 'for s in 0 1 2; do uv run --frozen python train_lora.py --seed $s || exit 1; done \
  && uv run --frozen python generate_predictions.py --seeds 0 1 2' > run.log 2>&1 &
# job: pipeline pid 3042693 (submitter 3042687), started 2026-11-30T12:56 izta local time
uv run --frozen python score.py                  # after generation completes
uv run --frozen python make_figures.py
```

Smoke-test fixes recorded (each found and fixed inside this probe before the
real run): (1) `save_safetensors` is gone in transformers 5 — removed from
`SFTConfig`; (2) TRL's prompt-completion tokenizer dropped a merged `]` from
~3% of sequences (prompt/completion boundary not on a token boundary) —
completions now carry a leading space, which eval cleaning strips; (3)
batch-1 generation ran 2.1 s/sentence because the hybrid model falls back to
reference torch kernels (`causal_conv1d`/`flash-linear-attention` not
installed) — generation is batched (default 32, left padding), measured
0.21 s/sentence; batch generation's per-file RNG stream differs from
batch-1's, which is why the base rows are regenerated in-probe as the
control. Seeds: training 0/1/2 (`--seed`, `data_seed`); generation per-file
seed = system seed (base = 0). `adapters.sha256` records adapter checksums
(written at collection, once all three adapters exist).

**Timings (from `run.log` / receipts):** pipeline 12:56→~17:00 local
(seed 0 done 14:12, seed 1 15:29, seed 2 16:45 — 3,801 steps each at
~1.2 s/it ≈ 76 min/seed; generation 40 files 16:45→~17:00, 0.16–0.21
s/sentence). Training loss fell 1.02→0.36 within 20 steps and logged 0.0 at
step 3,800 for all seeds (completion-only loss; receipts in
`adapters/seed*/train_receipt.json`). Adapter = 10,822,656 trainable params
(42 MB safetensors) per seed.

### Monitoring (job continues after this session; ssh from the laptop)

The pipeline runs under `nohup` on `izta` (pipeline pid **3042693**, started
2026-11-30T12:56-06:00) — closing the ssh session never kills it. *(The job
completed the same day: adapters + 40 prediction files + `GENERATION COMPLETE`
by ~17:00; collection ran in this session. The monitoring commands below stay
as the record for reruns and future GPU jobs.)* State snapshot at 13:05
local: seed 0 training at step ~284/3,801 (7%, ~1.2 s/it, GPU at 100%);
per-seed wall time ≈ 70 min, so the planned sequence was seed 0 ≈ 14:10,
seeds 1–2 follow, then generation (40 files × 191 sentences at ~0.2
s/sentence ≈ 35 min) — whole-pipeline ETA ≈ **17:15–17:30 local**, met
(~17:00). `adapters/seed0/` exists from Trainer start but holds no
`adapter_model.safetensors` until that seed finishes.

From ssh on `izta`:

```sh
cd ~/devel/master/ia-experimental-2027-1/.science/oto-norm-lora/probes/03-lora-training

# one-glance status: phase + progress line, artifacts so far, process alive
tr '\r' '\n' < run.log | grep -aE "adapter saved|GENERATION COMPLETE|Traceback|files done" | tail -4
tr '\r' '\n' < run.log | grep -a "%|" | tail -1          # live bar: <seed step/3801> or <mode sys dir>
ls adapters/seed*/adapter_model.safetensors 2>/dev/null # one line per finished seed
ls predictions 2>/dev/null | wc -l                      # generation files, out of 40
pgrep -af "train_lora|generate_pred" | grep -v grep     # empty + no COMPLETE line => the job died

# live view (tqdm paints on a TTY):
tail -f run.log
nvidia-smi                                              # ~6 GB / 100% during training
```

Progress markers in `run.log`: `seed<S>: adapter saved to ...` once per seed
(3 total), then one `... (N.NNs/sentence); K/40 files, ETA ...` line per
generation file, then `GENERATION COMPLETE` at the end. A crash shows as a
Python traceback and the process lines going empty.

Resume (only if something died): generation is resumable (existing
`predictions/*.tsv` are skipped — just rerun the generate command from the
block above); training is not resumable mid-seed (rerun the failed seed's
`train_lora.py --seed S`; the two good adapters are untouched). One job at a
time on the single 3090.

Collection (after `GENERATION COMPLETE`, CPU-only, in this probe folder on
`izta`): `sha256sum adapters/seed*/adapter_model.safetensors > adapters.sha256`
then `uv run --frozen python score.py && uv run --frozen python
make_figures.py` with `HF_HUB_OFFLINE=1
HF_HOME=/mnt/7ea6676a-0ff8-4bd5-9d9a-b8bbb20671cf/models/.cache/huggingface`
exported. Adapters stay on `izta` (gitignored); if collection instead happens
in the laptop checkout, rsync `predictions/`, `run.log`,
`adapters/seed*/train_receipt.json`, `gen_meta.json` and `adapters.sha256`
back, and note that branch `experiment/oto-norm-peft` currently exists only
in this `izta` checkout (nothing pushed), so the laptop cannot see probe 03
until the branch is pushed or the study folder is synced.

**Follow-up analysis (same session, after collection):** two receipts for the
discussion's two questions — the train/eval leak and whether the model
overfits:

```sh
cd .science/oto-norm-lora/probes/03-lora-training
uv run --frozen python leak_audit.py      # -> leak_audit.txt (full FST-output collision scan over all 4,723 surviving corpus rows, root cause, per-seed WER with/without the colliding row)
export HF_HUB_OFFLINE=1 HF_HOME=/mnt/7ea6676a-0ff8-4bd5-9d9a-b8bbb20671cf/models/.cache/huggingface
uv run --frozen python overfit_check.py   # -> overfit_check.txt (greedy replay of 150 non-identity training prompts per direction on the seed-0 adapter; test-side exact-match vs gold and vs a local-FST pass over the same eval inputs)
```

## Result
**Headline:** one 20k-example, 76-minute LoRA on a 3090 beats every published
system on all five directions — completion-mode WER 3.5–5.1 (mean of 3 seeds,
sd ≤ 0.6) against the published FST's 6.08–20.27 and GPT-4o's best ICL
6.15–14.30 — so the FST-teacher ceiling feared in probes 01–02 did not bind:
the student outperforms the teacher on the teacher's own task, including the
INALI-target directions where the teacher was known to be weak.
**Outcome:** completed

![Completion-mode WER per direction: untrained control and LoRA (seeds as points, mean bar, ±1 sd across seeds) vs floor/FST/best-ICL reference lines](figures/wer-by-direction.png)

![Completion vs chat mode for the adapter, dashed FST reference](figures/mode-gap.png)

**Update:** expectation (agent prior: recover most of the floor→FST gap; INALI
limited by the teacher's accent hypercorrection; chat 1–3 pp worse) →
observed (completion mode, mean over seeds 0/1/2, WER/CER %):

| direction | LoRA | FST | best ICL | floor | echo-input |
|---|---|---|---|---|---|
| OTS→INALI | **4.46 / 0.88** | 20.27 | 11.35 | 25.99 | 18.90 |
| OTS+OTQ→INALI | **3.51 / 0.67** | 10.78 | 6.15 | 12.25 | 7.74 |
| OTS→OTQ | **5.10 / 1.27** | 20.97 | 11.79 | 24.55 | 18.97 |
| INALI→OTS | **4.67 / 1.11** | 6.08 | 14.30 | 28.76 | 18.90 |
| OTQ→OTS | **4.72 / 1.10** | 6.08 | 14.39 | 27.40 | 18.97 |

(LoRA WER sd across seeds: 0.50 / 0.15 / 0.58 / 0.03 / 0.05; full per-seed
rows in `scores.tsv`. `echo-input` — return the input unchanged, scored by the
same harness — is computed here for interpretation.) Floor beaten 5/5 by
3.5–6.2×; FST beaten 5/5 (worst case 4.67 vs 6.08; on OTS→INALI the FST's
published 20.27 is *worse than doing nothing*, 18.90); best published ICL
beaten 5/5. Chat mode lands within 0.1–0.3 pp of completion for seeds 0/2;
seed 1's INALI→OTS chat run is an outlier (9.02, see Caveats). The trained
base control confirms the protocol split: same prompts in completion mode the
untrained model scores WER 100 — the raw stub is not its native slot either:
it emits its ` Thinking Process:` chain-of-thought or re-echoes
the stub, and harness cleaning yields token-name/stub text, never a sentence;
in chat mode it reproduces the promoted zero-shot floor (42.4–94.8 vs
44.6–100.6). Trained adapters emit the sentence first and only then ramble
into a `user`-turn continuation, which first-line cleaning drops — the
adapter delta is mode-consistent and cleaning-robust.
**Test criterion:** every direction's completion-mode WER below the untrained
few-shot floor — **met, all five**, smallest margin OTS+OTQ→INALI (3.51 vs
12.25, 3.5×). The ambition line (FST-level on OTS-target; INALI 10.78–20.27) is
passed on OTS-target and *beaten* on INALI-target: probe 02's predicted
limiter (accent hypercorrection as the student's ceiling) did not materialize.
**What the figures show:** wer-by-direction: adapter bars sit below all three
reference lines in every direction, with the untrained same-prompts control
far right (completion) and per-seed points tight; mode-gap: completion and
chat bars nearly coincide except the one seed-1 chat outlier.
**Follow-up receipts (`leak_audit.txt`, `overfit_check.txt`):** leak — probe
01's exclusion keys the *raw* corpus text against the paper's cells and never
keys the *synthesized* FST forms; the FST collapses near-duplicate texts onto
identical standardized forms, so a surviving text whose FST output equals an
eval string re-introduces that test row. Full scan (every FST output of all
4,723 surviving rows vs every eval input/gold): exactly one row survives —
`tsunkua.csv:959` (`El otomí de toluca`), whose raw text differs from test
row 140's ORIGIN by one character (`bimáhhu̱` vs `bimáhu̱`), so raw-text
exclusion missed it, while `FST_inali(raw)` equals the row's INALI cell and
`FST_otq(raw)` its OTQ cell — both are eval inputs (INALI→OTS, OTQ→OTS).
Possible because FST_inali is near-identity on ~70% of the corpus (probe 01).
On the leaked rows the seed-0 adapter's outputs match the *local FST's own
output* on only 6–48% of the 191 test sentences (and gold exactly on
48–81%), so this is a source leak, not an oracle; memorization side — greedy
replay of 750 sampled training prompts (150/direction, non-identity) through
the seed-0 adapter reproduces 749/750 trained targets exactly (the one miss
is a 192-token truncation), confirming the completion-only loss of ~3e-4 and
100% token accuracy at the end of training as exact fit of the teacher's
mapping (the pair set is a conflict-free function: 27,082 distinct sources,
each with exactly one target). Sanity check: the local elotl FST scored
through this harness reproduces the published Table 3 row exactly (WER
20.27/10.78/20.97/6.08/6.08), confirming the library page and scorer.
**Caveats:** (1) train/eval leak, 1/191 (cause above, impact measured): on
the two directions where the leaked text's FST form *is* the test input, the
adapter replays its memorized teacher target (`…kjá té bimájju̱…`, all 3
seeds, ≠ human gold), so excluding test row 140 *lowers* WER: INALI→OTS
4.68/4.70/4.63 → 4.65/4.67/4.60, OTQ→OTS 4.75/4.75/4.65 → 4.72/4.72/4.62
(−0.03 pp; the criterion is unaffected — and the leak works against the
adapter, not for it). Where the test input is only *near* a trained source
(OTS→INALI/OTQ, mixed), the adapters emit a compromise (`há té bimáhu̱`),
not a replay. (2) chat seed 1
INALI→OTS: 4/191 outputs carry an off-spec `INALI:` label prefix that the
published cleaning (strips only the target label) cannot remove — the whole
9.02 outlier; a stricter cleaner would score it with the pack. (3) The
model *does* fit the training data exactly (loss ~3e-4, 749/750 greedy
replays exact): it memorizes the teacher's mapping. Whether that is harmful
overfitting is not measurable here — no held-out split was trained — but its
test outputs match the teacher's own on only 6–48% and stay 4–5% WER on
human-form inputs, so train↔eval gap is FST-form vs human-form distribution
shift (probe 01's, now measured as survivable), not demonstrated capacity
overfit; the direct overfit curve (e.g. train on 9/10 texts, test on 1/10)
is an open option. (4) Single base checkpoint, LoRA only, one prompt setting, 3
seeds, temperature-0.2 sampling (one draw per sentence per seed).
**Suggests:** the study's question is answered in the affirmative (pending
discussion); remaining uncertainty is *why* the student beats the teacher —
probe 02's FST-style audit run on the adapter's own predictions (á/í rates
vs gold) would say whether the student drops the FST's hypercorrection or
gains elsewhere; then closure, and the sweep/4B ideas only as optional depth.

## Reading
The answer to the study question is yes —
LoRA fine-tuning of Qwen3.5-0.8B on FST-synthesized pairs does not just clear
the untrained floor, it outranks the published FST and every published ICL
system on all five directions, at the cost of a single 76-minute GPU run and
42 MB of weights. The probes' failure map was about the *teacher*, and it was
right that the teacher is weak on INALI — but imitating a weak teacher with a
distributional learner beat the teacher itself, on the teacher's weakest
directions most (20.27→4.46). Two mechanisms are plausible and this probe
cannot separate them: the adapter may have learned the FST's rewrite rules
and generalized them more consistently than the FST's word-level
pseudo-phoneme round-trip applies them (the round-trip's passthrough failures
and hypercorrections smoothing into statistics), and/or the identity pairs
taught it where *not* to rewrite — leaving Spanish loanwords alone where the
rigid FST still rewrites and pays for it (its OTS→INALI number is worse than
echo). Probe 02's criterion chose the right targets; what it could not see
was that target-style error upper-bounds a rule-copying teacher's accuracy
but not a distribution learner's. The mixed-direction single-adapter design
worked with no per-direction special-casing, and training on raw completion
bytes transfers through the chat wrapper intact (chat lands within 0.3 pp of
completion when sampled clean). The follow-up receipts settled the two open
counts: the 1/191 leak costs the adapter 0.03 pp (it replays the teacher's
wrong target where the test input is its memorized source), and the adapter
fits the teacher's mapping exactly (749/750 greedy replays) while matching
the FST's test outputs on only 6–48% — memorized but smoothed, neither rule
copier nor parrot. Temperature-0.2 sampling moves the numbers at most within
the reported seed sd (≤ 0.6).
small (single sentence; seed sd ≤ 0.6). 

## Revisions
(none)
