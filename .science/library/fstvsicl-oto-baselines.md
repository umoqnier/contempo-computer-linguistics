# FSTs vs ICL: published Otomí normalization baselines

**Question:** What are the published baselines, setup, and eval protocol for Otomí orthographic normalization in "FSTs vs ICL" (EMNLP 2025 Findings)?
**Updated:** 2026-11-24

## Answer

**Task.** Orthographic normalization across three Otomí standards (paper Table 1): INALI (2014 institutional norm), OTS (State of Mexico, De la Vega 2017), OTQ (Querétaro, Hekking & de Jesús 1989). Gold data: 191 sentences per direction (`oto_test_set.tsv`, ~4,148 whitespace tokens per norm column) designed to be hard (code-switching with Spanish/Nahuatl, ambiguous grapheme mappings); a 10-sentence `oto_support_set.tsv` for few-shot. (DOI: 10.18653/v1/2025.findings-emnlp.867)

**Settings.** Zero-shot: prompt names source/target norms, no examples. Few-shot: exactly 10 demonstrations selected by a linguistic heuristic. Models: GPT-3.5 Turbo, GPT-4o, LLaMA 3.1-70B, LLaMA 3.3-70B, temperature 0.2. Metrics: WER and CER (HuggingFace `evaluate` wer/cer over jiwer defaults, predictions lowercased); the paper gives no operational tokenization definition. **Gold is each direction's target-norm column** of `oto_test_set.tsv`, lowercased — *not* INALI for every direction as the repo's committed `Evaluation.ipynb` hardcodes; this reading reproduces 44/45 Table 3 cells from the published `clean_results/` predictions within ±0.3 pp (max Δ 0.10, verified by probe 01's harness gate, 2026-11-24). Directions run: OTS→INALI, OTS+OTQ→INALI (primary), plus OTS→OTQ, INALI→OTS, OTQ→OTS; OTQ→INALI deliberately omitted (too similar to INALI).

**Published results (Table 3, WER / CER, %):**

| | OTS→INALI | OTS+OTQ→INALI | OTS→OTQ | INALI→OTS | OTQ→OTS |
|---|---|---|---|---|---|
| LLaMA 3.3 zero | 30.62 / 9.09 | 25.65 / 7.44 | 30.11 / 8.70 | 32.67 / 9.76 | 29.85 / 8.33 |
| LLaMA 3.3 few | 15.53 / 3.74 | 8.49 / 2.10 | 15.24 / 3.79 | 15.50 / 3.75 | 15.14 / 3.63 |
| LLaMA 3.1 zero | 29.82 / 8.85 | 20.40 / 5.29 | 24.49 / 6.03 | 28.91 / 7.79 | 25.65 / 6.35 |
| LLaMA 3.1 few | 14.56 / 3.51 | 8.65 / 2.16 | 14.39 / 3.35 | 14.49 / 3.37 | 14.39 / 3.35 |
| GPT-4o zero | 31.58 / 10.17 | 23.36 / 7.11 | 31.68 / 10.71 | 28.42 / 7.87 | 27.82 / 7.69 |
| GPT-4o few | 11.35 / 2.68 | 6.15 / 1.36 | 11.79 / 2.68 | 14.30 / 3.42 | 15.50 / 3.73 |
| GPT-3.5 zero | 24.86 / 6.48 | 13.93 / 3.28 | 25.22 / 6.44 | 24.71 / 6.07 | 25.31 / 6.29 |
| GPT-3.5 few | 14.34 / 3.45 | 7.06 / 1.61 | 14.85 / 3.65 | 16.25 / 3.77 | 16.30 / 3.78 |
| FST (py-elotl) | 20.27 / 5.31 | 10.78 / 3.37 | 20.97 / 5.69 | 6.08 / 2.56 | 6.08 / 2.56 |

The FST's identical INALI→OTS and OTQ→OTS cells are real, not a typo: the two published prediction files (`oto_fst_inali_ots.tsv`, `oto_fst_otq_ots.tsv`) have byte-identical Result columns — py-elotl's word-level FST maps every supported input through pseudo-phonemes to the same OTS output — and both directions are scored against the same OTS gold column, so the numbers come out identical (checked 2026-11-24).

**Paper conclusion.** The FST beats all LLMs zero-shot. With 10 examples, ICL LLMs surpass the FST when the target is INALI (best: GPT-4o few-shot, 6.15/1.36 at OTS+OTQ→INALI). When the target is *not* INALI (especially OTS), the FST stays best (6.08/2.56) and ICL never consistently beats it. LLMs handle code-switched sentences better than the FST. Newest models are worst zero-shot.

**py-elotl normalizer.** `elotl/otomi/orthography.py` (pinned 0.1.1 in this repo's `uv.lock`): `Normalizer(ort)` with targets `inali` (default), `ots`, `otq`, `rfe`; methods `.normalize(text)`, `.to_phones(text)`. Input-agnostic word-level FST chain: any supported orthography → pseudo-phonemes (`orig-fon.att`) → target (`fon-{ort}.att`), rules authored with HFST; whitespace token-by-word; `overrides` dict for exceptions; on failure returns the word unchanged with a warning. RFE (Lastra's phonetic alphabet) is a fourth norm beyond the paper's three.

## Evidence

- [searches/2026-11-24-fstvsicl-oto-baselines](searches/2026-11-24-fstvsicl-oto-baselines/query.md): ACL Anthology PDF extraction (primary artifact; `aclanthology-2025.findings-emnlp.867.pdf`, with `-raw.txt`/`.txt` text extractions and Appendix C for the two INALI-target prompt templates), repo README, py-elotl docs; kept paper + repos, dropped nothing.
- Paper DOI `10.18653/v1/2025.findings-emnlp.867` (Findings of EMNLP 2025, pp. 15998–16006): all Table 3 numbers above.
- Data: `MCL-Lab-mx/fstvsicl` @ `19913d7fcb256eba3512d3c4240a59f1ee40ff81` (2025-12-08), present locally at `data/fstvsicl/` — sentence sets, raw and cleaned per-sentence outputs (`clean_results/`, `colab_eval/oto_eval_per_sentence.tsv` with per-sentence WER/CER), prompt templates in `ICL_orthography_normalizer.ipynb`, eval code in `Evaluation.ipynb`.
- `ElotlMX/py-elotl` (`docs/ORTHOGRAPHY.md`): normalizer interface and FST chain.

## Gaps

- Exact API model versions (e.g. `gpt-4o-2024-xx`) not published.
- Operational WER/CER tokenization not stated in the paper beyond what the harness gate pins down (target-norm gold, lowercased, jiwer defaults); a probe needing per-sentence token counts should still read `Evaluation.ipynb`.
- FST results' reproducibility at elotl 0.1.1 vs the version used in the paper (not stated) is unverified; a local rerun settles it.
