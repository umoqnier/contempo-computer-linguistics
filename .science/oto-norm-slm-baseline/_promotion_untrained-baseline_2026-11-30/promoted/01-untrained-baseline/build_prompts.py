"""Build the 10 prompt files (laptop): setting x direction, 191 rows each.
Columns: idx, input, prompt. For OTS+OTQ->INALI the input column is the
published mixed source (recovered from the clean_results file, protocol).

Run: uv run python build_prompts.py   (from this probe folder) -> prompts/
"""

from pathlib import Path

import pandas as pd
import protocol as P


def main():
    test, support = P.load_sets()
    out = Path("prompts")
    out.mkdir(exist_ok=True)
    for setting in P.SETTINGS:
        for d in P.DIRECTIONS:
            srcs = P.source_column(test, d[0])
            assert len(srcs) == len(test)
            rows = [
                {
                    "idx": i,
                    "input": srcs[i],
                    "prompt": P.build_prompt(setting, d, support, srcs[i]),
                }
                for i in range(len(test))
            ]
            f = out / f"{setting}__{d[0]}2{d[1]}.tsv"
            pd.DataFrame(rows).to_csv(f, sep="\t", index=False)
            print(
                f"{f}: {len(rows)} prompts, "
                f"max {max(len(r['prompt']) for r in rows)} chars"
            )


if __name__ == "__main__":
    main()
