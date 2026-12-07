# Search log: FSTs vs ICL (Otomí) — published setup and WER/CER baselines

- Date: 2026-11-24
- Agent: desk-research subagent (session on study branch `main`, no git operations)
- Question: experimental setup, headline WER/CER results, and py-elotl normalizer behavior
  for the EMNLP 2025 Findings paper "FSTs vs ICL: Generalisation in LLMs for an
  under-resourced language" (MCL-Lab-mx/fstvsicl), as background for the Otomí
  text-normalization study (see `.science/SETUP.md`).

## Queries and retrievals (in order)

1. **Web search for the paper** (fetch tool, `html.duckduckgo.com`):
   query `https://html.duckduckgo.com/html/?q=%22FSTs+vs+ICL%22+Otom%C3%AD+aclanthology`
   - Kept: link to ACL Anthology entry `2025.findings-emnlp.867`.
   - Note: `aclanthology.org/search/` renders only boilerplate (JS-powered CSE), so a
     search engine was used instead.
2. **`fetch` https://aclanthology.org/2025.findings-emnlp.867/** — kept: full title, authors,
   venue (Findings of EMNLP 2025, Suzhou, Nov 4–9 2025, pp. 15998–16006), DOI, ISBN,
   full abstract and main conclusion. Kept because it is the canonical metadata + abstract.
3. **`fetch` repo README**
   `https://raw.githubusercontent.com/MCL-Lab-mx/fstvsicl/main/normalization/README.md` —
   kept: ICL prompt structure, output-file naming scheme (`oto_<model>_<setting>_<src>_<tgt>.tsv`),
   evaluation pipeline description (`Evaluation.ipynb` computes WER/CER), pointer to py-elotl
   `orthography.py` as the FST baseline. Minor inconsistency noted: README example filename
   says `llama3.1-70b` while the surrounding text says "llama3.3-70b"; the paper (Table 3,
   App. C) resolves this: both LLaMA 3.1 and 3.3 (70B) were run.
4. **GitHub API tree listings** (`api.github.com`):
   - `repos/MCL-Lab-mx/fstvsicl/contents/normalization` → `Evaluation.ipynb`,
     `ICL_orthography_normalizer.ipynb`, `README.md`, dirs `clean_results/`,
     `colab_eval/`, `colab_outputs/`, `sentence_sets/`.
   - `repos/MCL-Lab-mx/fstvsicl/contents/normalization/sentence_sets` →
     `oto_support_set.tsv` (4,764 B), `oto_test_set.tsv` (122,954 B).
   - Kept: confirms released data files match the paper.
5. **`fetch` py-elotl normalizer source**
   `https://raw.githubusercontent.com/ElotlMX/py-elotl/master/elotl/otomi/orthography.py` —
   kept in full: `Normalizer` class, two-stage word-level FST (`orig-fon.att` →
   `fon-<ort>.att`) via `elotl.utils.fst.attapply.ATTFST`, output orthographies
   OTS/OTQ/INALI/RFE, whitespace tokenization, `overrides` dict, identity-with-warning
   on FST failure, CLI `-ort [inali|otq|ots|rfe]`, default from `elotl/otomi/config`.
6. **PDF of the paper** (curl + pdftotext, since `fetch` returns binary for PDFs and the
   OpenReview PDF is 403 behind login; Semantic Scholar API returned 429 — non-essential):
   `curl -sL https://aclanthology.org/2025.findings-emnlp.867.pdf | pdftotext -layout` →
   saved as `aclanthology-2025.findings-emnlp.867.txt` here. **Kept: this is the primary
   artifact for everything in the answer** — Sec. 2 (norms, FST method, settings, dataset
   sizes, LLMs, prompts), Sec. 3 (findings), Table 1–3, App. B–C (few-shot selection,
   model hyperparameters), App. D (source-vs-gold sanity check). Table 3 numbers were
   re-checked against the raw extraction (lines 225–237).
7. **Released sentence sets** (curl, raw.githubusercontent.com):
   `normalization/sentence_sets/oto_test_set.tsv` → 191 data rows (columns
   index, rank, ORIGIN, OTS, INALI, OTQ, fon, SOURCE; 4,148 whitespace tokens per norm
   column; paper says "191 sentences, i.e., 4200 tokens" — close but not exactly
   reproducible by naive whitespace counting) and `oto_support_set.tsv` → 10 data rows.
   Kept: independently confirms Table 2 sizes in the released data.
8. **py-elotl official docs**:
   - `https://raw.githubusercontent.com/ElotlMX/py-elotl/master/docs/ORTHOGRAPHY.md` —
     kept: documented Otomí normalizations (`inali`, `rfe`, `ots`, `otq`) with bibliographic
     references, default `inali` (vs `sep` for Nahuatl), `normalize()` / `to_phones()`
     worked examples on the `tsunkua` corpus.
   - `README.md` package tree (`otomi/orthography.py`, `utils/fst` "Finite State
     Transducer functions", `utils/fst/att` "Module with static .att files").
   - API listings: `elotl/utils/fst/att/otomi/` contains `orig-fon.att`, `fon-inali.att`,
     `fon-otq.att`, `fon-ots.att`, `fon-rfe.att`.
9. **Anthology BibTeX**: `https://aclanthology.org/2025.findings-emnlp.867.bib` →
   verbatim in `references.bib`.

Secondary leads not used further: OpenReview forum `aWdbMS2pOV`, dblp key
`conf/emnlp/GutierrezEM25` (metadata consistent with Anthology).

## What was kept and why

- `aclanthology-2025.findings-emnlp.867.txt` — full text extraction of the published
  paper (primary source for setup, metrics, Table 3 results, conclusions).
- `references.bib` — official Anthology BibTeX for citation.
- This `query.md` — reproducibility record.

Nothing outside `.science/library/searches/2026-11-24-fstvsicl-oto-baselines/` was
written; no library page created; index.md/log.md untouched; no git operations.

## Gaps / caveats

- The paper does not define WER/CER operationally beyond "error rate between predicted
  normalizations and gold standard", citing James et al. 2024 as motivation for CER;
  tokenization/normalization details of the metric implementations are not given in the
  paper (they live in `Evaluation.ipynb`, not re-verified here beyond the README
  description).
- Model parameter counts: LLaMA 3.1/3.3 stated as 70B (App. C); GPT-3.5 Turbo / GPT-4o
  counts unpublished (App. C). Exact API model version strings are not in the paper.
- Token count: released `oto_test_set.tsv` gives 4,148 whitespace tokens per norm column
  vs the paper's "4200 tokens" (paper's counting method unspecified).
- "FSTs vs ICL" uses the py-elotl normalizer as its rule-based baseline (paper footnote 3
  points to `ElotlMX/py-elotl/tree/master/elotl/otomi`); the paper's FST was implemented
  with the HFST toolkit (§2.1), while the shipped py-elotl code applies the compiled
  `.att` files through its own `ATTFST`/`attapply` runtime — consistent, but the exact
  pipeline version used for the paper's FST row is not pinned in the paper or repo.
