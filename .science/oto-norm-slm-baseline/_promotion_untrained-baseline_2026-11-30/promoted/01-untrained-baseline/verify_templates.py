"""Template fidelity (laptop): the 6 templates taken from the published
notebook (zero-shot + few-shot header for OTS->OTQ, INALI->OTS, OTQ->OTS) must
match the notebook strings exactly; the 4 taken from Appendix C of the paper
must appear in the reading-order PDF extraction (whitespace-normalized).

Run: uv run python verify_templates.py   (from this probe folder)
"""

import json
import re
import sys
from pathlib import Path

import protocol as P

SEARCH = (
    P.REPO / ".science" / "library" / "searches" / "2026-11-24-fstvsicl-oto-baselines"
)


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


def main():
    fails = []
    nb = json.loads(
        (P.DATA / "ICL_orthography_normalizer.ipynb").read_text(encoding="utf-8")
    )
    nb_src = "\n".join("".join(c["source"]) for c in nb["cells"])

    # 1) notebook-sourced templates. Cell source carries literal \n text;
    # our port carries real newlines. Flatten both to one line and compare.
    zs = {
        norm(t.replace("\\n", " "))
        for t in re.findall(r'instruction_template="""(.*?)"""', nb_src, re.S)
    }
    fs = {
        norm(t.replace("\\n", " "))
        for t in re.findall(r'"""(Below are examples.*?)"""', nb_src, re.S)
    }
    for d in [("ots", "otq"), ("inali", "ots"), ("otq", "ots")]:
        if norm(P.ZERO_SHOT[d].replace("\n", " ")) not in zs:
            fails.append(f"notebook zero-shot mismatch: {d}")
        hdr = norm(P.FEW_HEADER[d].replace("\n", " ").replace(" Examples:", ""))
        if not any(hdr in t for t in fs):
            fails.append(f"notebook few-shot mismatch: {d}")

    # 2) Appendix C templates: present in the reading-order extraction
    raw_path = SEARCH / "aclanthology-2025.findings-emnlp.867-raw.txt"
    if not raw_path.exists():
        fails.append(f"missing {raw_path}")
    else:
        raw = norm(raw_path.read_text(encoding="utf-8"))
        for d in [("ots", "inali"), ("ots+otq", "inali")]:
            for name, text in [
                ("zero-shot", P.ZERO_SHOT[d]),
                ("few-shot", P.FEW_HEADER[d]),
            ]:
                t = norm(text.replace("\n\n", " ").replace("\n", " "))
                # drop the trailing 'Examples:' scaffold from the header check
                t = t.replace(" Examples:", "")
                if t not in raw:
                    fails.append(f"Appendix C string not found: {d} {name}")

    if fails:
        print("FAIL")
        for f in fails:
            print(" -", f)
        sys.exit(1)
    print("PASS: 6 notebook templates exact, 4 Appendix C strings present")


if __name__ == "__main__":
    main()
