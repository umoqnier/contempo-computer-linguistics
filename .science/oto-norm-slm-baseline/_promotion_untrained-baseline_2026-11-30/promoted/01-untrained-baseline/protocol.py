"""Shared protocol port for probe 01 (untrained baseline).

Everything here mirrors the published fstvsicl protocol at commit
19913d7fcb256eba3512d3c4240a59f1ee40ff81 (data/fstvsicl, gitignored):
 - prompt construction: normalization/ICL_orthography_normalizer.ipynb
   (cells format_few_shot_examples, build_full_prompt, run_experiment);
 - templates for the 3 directions the notebook ran (OTS->INALI? no: OTQ->OTS,
   INALI->OTS, OTS->OTQ) come from that notebook; templates for the two
   INALI-target directions exist only in Appendix C of the EMNLP 2025 paper
   (DOI 10.18653/v1/2025.findings-emnlp.867), copied verbatim there;
 - scoring: normalization/Evaluation.ipynb (HuggingFace `evaluate` wer/cer,
   gold = oto_test_set.tsv INALI column lowercased, predictions lowercased).
   evaluate.wer/cer wrap jiwer; we call jiwer directly so scoring runs
   offline, with the default jiwer transforms the evaluate modules use.

Published Table 3 numbers are embedded in TABLE3 (see library page
fstvsicl-oto-baselines).
"""

from pathlib import Path

import pandas as pd

REPO = (
    Path(__file__).resolve().parents[5]
)  # repo root (depth fixed at the 2026-11-30 promotion move; was parents[4] in probes/)
DATA = REPO / "data" / "fstvsicl" / "normalization"
SENT = DATA / "sentence_sets"
CLEAN = DATA / "clean_results"

DIRECTIONS = [
    ("ots", "inali"),
    ("ots+otq", "inali"),
    ("ots", "otq"),
    ("inali", "ots"),
    ("otq", "ots"),
]
SETTINGS = ["zero-shot", "few-shot"]

NORM_NAMES = {
    "ots": "OTS standard (State of Mexico Otomi)",
    "otq": "OTQ standard (Queretaro Otomi)",
    "inali": "INALI standard",
    "ots+otq": "OTS standard (State of Mexico Otomi) or OTQ standard (Queretaro Otomi)",
}

NOTE = (
    "Note that some loanwords retain their original orthography, and "
    "certain linguistic phenomena may affect the transformations."
)

# ---------------------------------------------------------------- templates
# Zero-shot. Notebook strings verbatim for the three directions it ran.
ZERO_SHOT = {
    ("ots", "otq"): (
        "Predict the OTQ orthographic standardization (Queretaro Otomi) for "
        "the following Otomi sentence written in the OTS standard (State of "
        "Mexico Otomi) (please return only the normalized sentences, no "
        f"explanations). {NOTE}\n\n"
    ),
    ("inali", "ots"): (
        "Predict the OTS orthographic standardization (State of Mexico Otomi) "
        "for the following Otomi sentence written in the INALI standard "
        "(please return only the normalized sentences, no explanations). "
        f"{NOTE}\n\n"
    ),
    ("otq", "ots"): (
        "Predict the OTS orthographic standardization (State of Mexico Otomi) "
        "for the following Otomi sentence written in the OTQ standard "
        "(Queretaro Otomi) (please return only the normalized sentences, no "
        f"explanations). {NOTE}\n\n"
    ),
    # Appendix C (verbatim; note the lowercase opening, kept as printed)
    ("ots", "inali"): (
        "Predict the INALI orthographic standardization for the following "
        "Otomi sentence written in the OTS standard (State of Mexico Otomi) "
        "( please return only the normalized sentences, no explanations). "
        f"{NOTE}\n\n"
    ),
    ("ots+otq", "inali"): (
        "predict the INALI orthographic standardization for the following "
        "sentence. The sentence originates from either the OTS (State of "
        "Mexico Otomi) or OTQ (Queretaro Otomi) standards, but its source is "
        "unspecified. Return only the standardized sentence without any "
        "explanation.\n\n"
    ),
}

FEW_TASK = (
    "Task:\n\nUsing these examples as a guide, predict the {tgt_label} "
    "orthographic standardization for the following sentence. Return "
    "only the standardized sentence without any explanation.\n\n"
)

# Few-shot header (the part before "Examples:\n\n{examples}"), verbatim.
FEW_HEADER = {
    ("ots", "otq"): (
        "Below are examples of orthographic conversions of strings from the "
        "OTS standard (State of Mexico Otomi) to the OTQ standard (Queretaro "
        f"Otomi) for the Otomi language. {NOTE}\n\nExamples:\n\n"
    ),
    ("inali", "ots"): (
        "Below are examples of orthographic conversions of strings from the "
        "INALI standard to the OTS standard (State of Mexico Otomi) for the "
        f"Otomi language. {NOTE}\n\nExamples:\n\n"
    ),
    ("otq", "ots"): (
        "Below are examples of orthographic conversions of strings from the "
        "OTQ standard (Queretaro Otomi) to the OTS standard (State of Mexico "
        f"Otomi) for the Otomi language. {NOTE}\n\nExamples:\n\n"
    ),
    ("ots", "inali"): (
        "Below are examples of orthographic conversions of strings from the "
        "OTS standard (State of Mexico Otomi) to the INALI standard for the "
        f"Otomi language. {NOTE}\n\nExamples:\n\n"
    ),
    ("ots+otq", "inali"): (
        "Below are examples of orthographic conversions of strings from the "
        "OTS standard (State of Mexico Otomi) and the OTQ standard (Otomi of "
        "Queretaro) to the INALI standard for the Otomi language. "
        f"{NOTE}\n\nExamples:\n\n"
    ),
}

FEW_TASK_TEXT = {
    ("ots", "otq"): "OTQ",
    ("inali", "ots"): "OTS",
    ("otq", "ots"): "OTS",
    ("ots", "inali"): "INALI",
    ("ots+otq", "inali"): "INALI",
}

# Task block for the mixed setting is different (Appendix C verbatim).
MIXED_FEW_TASK = (
    "Task:\n\nUsing these examples as a guide, predict the INALI orthographic "
    "standardization for the following sentence. The sentence originates from "
    "either the OTS or OTQ standards, but its source is unspecified. Return "
    "only the standardized sentence without any explanation.\n\n"
)


# ---------------------------------------------------------------- prompts
def load_sets():
    test = pd.read_csv(SENT / "oto_test_set.tsv", sep="\t")
    support = pd.read_csv(SENT / "oto_support_set.tsv", sep="\t")
    return test, support


def mixed_test_inputs():
    """The OTS-or-OTQ source column the paper used for OTS+OTQ->INALI,
    recovered row-by-row from the published output file (its input column)."""
    f = CLEAN / "oto_gpt-4o_few-shot_OTS+OTQ_INALI.tsv"
    return pd.read_csv(f, sep="\t").iloc[:, 0].astype(str).tolist()


def source_column(test, src):
    if src == "ots+otq":
        return mixed_test_inputs()
    return test[src.upper()].astype(str).tolist()


def few_examples(support, src, tgt, n=10):
    """Replicates format_few_shot_examples; for the mixed source, each shot
    shows an OTS: line and an OTQ: line before the INALI: target (Appendix C)."""
    out = []
    for i in range(n):
        if src == "ots+otq":
            out.append(
                f"{i + 1}. OTS: {support.iloc[i]['OTS']}\n"
                f"OTQ: {support.iloc[i]['OTQ']}\n"
                f"INALI: {support.iloc[i]['INALI']}\n\n"
            )
        else:
            out.append(
                f"{i + 1}. {src.upper()}: {support.iloc[i][src.upper()]}\n"
                f"{tgt.upper()}: {support.iloc[i][tgt.upper()]}\n\n"
            )
    return "".join(out)


def instruction(setting, src_tgt, support):
    src, tgt = src_tgt
    if setting == "zero-shot":
        return ZERO_SHOT[src_tgt]
    header = FEW_HEADER[src_tgt] + few_examples(support, src, tgt)
    if src_tgt == ("ots+otq", "inali"):
        return header + MIXED_FEW_TASK
    return header + FEW_TASK.format(tgt_label=FEW_TASK_TEXT[src_tgt])


def build_prompt(setting, src_tgt, support, sentence):
    """Replicates build_full_prompt: instruction + test line + target stub.
    The mixed setting labels its test line 'Sentence:' (Appendix C)."""
    src, tgt = src_tgt
    instr = instruction(setting, src_tgt, support)
    label = "Sentence" if src == "ots+otq" else src.upper()
    return f"{instr}{label}: {sentence}\n\n{tgt.upper()}: [Your prediction here]"


# ---------------------------------------------------------------- scoring
def clean_prediction(text, tgt):
    """Deterministic cleaning of a raw completion (replaces the published
    manual cleaning; recorded under Method): first non-empty line, drop a
    leading '<TARGET>:' label and a leading '<label>: [Your prediction' stub,
    strip wrapping quotes."""
    for line in str(text).splitlines():
        line = line.strip()
        if not line:
            continue
        low = line.lower()
        if low.startswith(tgt + ":"):
            line = line[len(tgt) + 1 :].strip()
        if line.lower().startswith("[your prediction"):
            line = ""
        if len(line) >= 2 and line[0] in "\"'“”" and line[-1] in "\"'“”":
            line = line[1:-1].strip()
        return line
    return ""


def score(preds, gold):
    """Aggregate WER/CER %, list-to-list, as the published harness
    (evaluate wer/cer -> jiwer). Empty predictions become single spaces so
    jiwer aligns every hypothesis to its reference."""
    import jiwer

    hyp = [(p if p and p.strip() else " ") for p in preds]
    wer = jiwer.wer(gold, hyp) * 100
    cer = jiwer.cer(gold, hyp) * 100
    return wer, cer


def gold_column(test, d):
    """Gold sentences for a direction, lowercased (as the published harness).
    Probe 01's harness gate showed Table 3 scores each direction against the
    TARGET norm's column (target=INALI cells are identical under either
    reading; OTS-target cells match Table 3 only against OTS/OTQ gold)."""
    return test[d[1].upper()].astype(str).str.lower().tolist()


def gold_inali(test):
    return test["INALI"].astype(str).str.lower().tolist()


# Published Table 3 (WER / CER %), DOI 10.18653/v1/2025.findings-emnlp.867.
# Key: (system, setting, (src, tgt)). 'fst' has no ICL setting.
TABLE3 = {
    ("fst", None, ("ots", "inali")): (20.27, 5.31),
    ("fst", None, ("ots+otq", "inali")): (10.78, 3.37),
    ("fst", None, ("ots", "otq")): (20.97, 5.69),
    ("fst", None, ("inali", "ots")): (6.08, 2.56),
    ("fst", None, ("otq", "ots")): (6.08, 2.56),
}
for _m, _z, _f in [
    (
        "llama3.3-70b",
        [(30.62, 9.09), (25.65, 7.44), (30.11, 8.70), (32.67, 9.76), (29.85, 8.33)],
        [(15.53, 3.74), (8.49, 2.10), (15.24, 3.79), (15.50, 3.75), (15.14, 3.63)],
    ),
    (
        "llama3.1-70b",
        [(29.82, 8.85), (20.40, 5.29), (24.49, 6.03), (28.91, 7.79), (25.65, 6.35)],
        [(14.56, 3.51), (8.65, 2.16), (14.39, 3.35), (14.49, 3.37), (14.39, 3.35)],
    ),
    (
        "gpt-4o",
        [(31.58, 10.17), (23.36, 7.11), (31.68, 10.71), (28.42, 7.87), (27.82, 7.69)],
        [(11.35, 2.68), (6.15, 1.36), (11.79, 2.68), (14.30, 3.42), (15.50, 3.73)],
    ),
    (
        "gpt-3.5-turbo",
        [(24.86, 6.48), (13.93, 3.28), (25.22, 6.44), (24.71, 6.07), (25.31, 6.29)],
        [(14.34, 3.45), (7.06, 1.61), (14.85, 3.65), (16.25, 3.77), (16.30, 3.78)],
    ),
]:
    for _d, (_w, _c) in zip(DIRECTIONS, _z):
        TABLE3[(_m, "zero-shot", _d)] = (_w, _c)
    for _d, (_w, _c) in zip(DIRECTIONS, _f):
        TABLE3[(_m, "few-shot", _d)] = (_w, _c)


_CLEAN_LOWER = {p.name.lower(): p for p in CLEAN.glob("*.tsv")}


def clean_file_for(system, setting, src_tgt):
    """Map a Table 3 cell to its published clean_results file. The repo's
    naming is inconsistent (FST files mix upper/lower case; llama files use
    both 'llama3.3-70b' and 'llama-3.3-70b'), so candidates are matched
    case-insensitively; there is NO published clean file for the FST on the
    mixed direction."""
    src, tgt = src_tgt
    names = []
    if system == "fst":
        names = [f"oto_fst_{src}_{tgt}.tsv", f"oto_fst_{src.upper()}_{tgt.upper()}.tsv"]
    else:
        for name in (system, system.replace("llama", "llama-")):
            names.append(f"oto_{name}_{setting}_{src.upper()}_{tgt.upper()}.tsv")
            names.append(f"oto_{name}_{setting}_{src}_{tgt}.tsv")
    for n in names:
        p = _CLEAN_LOWER.get(n.lower())
        if p is not None:
            return p
    return None
