#!/usr/bin/env python3
"""Build dashboard.html for the study from NOTEBOOK.md, STUDY.md and the probe
folders. Run from anywhere: uv run python .science/oto-norm-slm-baseline/dashboard.py
Never edit dashboard.html by hand; regenerate it whenever a result is recorded."""

import html
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def md_inline(text):
    text = html.escape(text, quote=False)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(r"\[inference\]", '<span class="inf">[inference]</span>', text)
    return text


def md_to_html(md):
    out, in_ul, in_table = [], False, False
    for line in md.splitlines():
        s = line.strip()
        if not s:
            in_ul = in_table = False
            continue
        m = re.match(r"^(#{1,4})\s+(.*)$", s)
        if m:
            in_ul = in_table = False
            h = len(m.group(1)) + 1  # shift: page title becomes h2
            out.append(f"<h{h}>{md_inline(m.group(2))}</h{h}>")
            continue
        if s.startswith("|"):
            if re.match(r"^\|[\s:|-]+\|$", s):
                continue
            if not in_table:
                out.append("<table>")
                in_table = True
                cls = "th"
            else:
                cls = "td"
            cells = [md_inline(c.strip()) for c in s.strip("|").split("|")]
            row = "".join(f"<{cls}>{c}</{cls}>" for c in cells)
            out.append(f"<tr>{row}</tr>")
            continue
        if in_table:
            out.append("</table>")
            in_table = False
        m = re.match(r"^(\s*)-\s+(.*)$", line)
        if m:
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            out.append(f"<li>{md_inline(m.group(2))}</li>")
            continue
        if in_ul:
            out.append("</ul>")
            in_ul = False
        out.append(f"<p>{md_inline(s)}</p>")
    if in_ul:
        out.append("</ul>")
    if in_table:
        out.append("</table>")
    return "\n".join(out)


def sections(path):
    """Split a markdown file into {heading: body}, plus ('_title_', first line)."""
    text = path.read_text(encoding="utf-8")
    secs, title, cur, body = {}, "", "_title_", []
    for line in text.splitlines():
        m = re.match(r"^##\s+(.*)$", line)
        if m:
            secs[cur] = "\n".join(body)
            cur, body = m.group(1).strip(), []
        elif cur == "_title_" and line.startswith("# "):
            title = line[2:].strip()
        else:
            body.append(line)
    secs[cur] = "\n".join(body)
    secs["_title_"] = title
    return secs


def main():
    nb = ROOT / "NOTEBOOK.md"
    study = ROOT / "STUDY.md"
    nb_secs, st_secs = sections(nb), sections(study)
    drift = nb_secs.get("Drift log", "")

    qm = re.search(r"^\*\*Question:\*\*\s*(.*)$", nb.read_text(encoding="utf-8"), re.M)
    question = "**Question:** " + (qm.group(1).strip() if qm else "(missing)")
    start_dir = "\n".join(
        f"### {h}\n{st_secs[h]}"
        for h in ["Starting hypothesis", "System", "What an answer looks like"]
        if h in st_secs
    )
    figs = list(ROOT.glob("probes/*/figures/*"))
    figs += ROOT.glob(
        "_promotion_*/promoted/*/figures/*"
    )  # rolled-over batches (see promote)
    figs += ROOT.glob(
        "_promotion_*/retained/*/figures/*"
    )  # retained evidence keeps its figures on the dashboard
    probe_figs = sorted(f for f in figs if f.suffix in (".png", ".svg"))
    figs_html = (
        "\n".join(
            f'<figure><img src="{f.relative_to(ROOT)}" alt="{f.stem}"><figcaption>{f.stem}</figcaption></figure>'
            for f in probe_figs
        )
        or '<p class="muted">No probe figures yet.</p>'
    )

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(nb_secs["_title_"])}</title>
<style>
 body {{ font-family: system-ui, sans-serif; margin: 2rem auto; max-width: 60rem; padding: 0 1rem;
        line-height: 1.5; color: #1c1c1c; background: #fafafa; }}
 h1 {{ border-bottom: 2px solid #444; padding-bottom: .3rem; }}
 h2 {{ margin-top: 2.2rem; border-bottom: 1px solid #bbb; padding-bottom: .2rem; }}
 .cols {{ display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; }}
 .cols > div {{ background: #fff; border: 1px solid #ddd; border-radius: 8px; padding: .2rem 1rem; }}
 table {{ border-collapse: collapse; margin: .6rem 0; }}
 th, td {{ border: 1px solid #bbb; padding: .25rem .5rem; text-align: left; font-size: .92rem; }}
 th {{ background: #eee; }}
 code {{ background: #eee; padding: 0 .25rem; border-radius: 3px; }}
 a {{ color: #0b5fa8; }}
 .inf {{ color: #a05a00; font-style: italic; }}
 .muted {{ color: #777; }}
 figure {{ margin: 1rem 0; }} figure img {{ max-width: 100%; }}
</style>
</head>
<body>
<h1>{html.escape(nb_secs["_title_"])}</h1>
<div class="cols">
  <div><h2>Question &amp; current direction</h2>{md_inline(question)}
    <h3>Current direction</h3>{md_to_html(nb_secs.get("Current direction", ""))}</div>
  <div><h2>Starting direction (STUDY.md, frozen)</h2>{md_to_html(start_dir)}</div>
</div>
<h2>Drift log</h2>{md_to_html(drift)}
<h2>Map</h2>{md_to_html(nb_secs.get("Map", ""))}
<h2>Probe figures</h2>{figs_html}
<h2>What could come next</h2>{md_to_html(nb_secs.get("Ideas", ""))}
<h2>Dead ends</h2>{md_to_html(nb_secs.get("Dead ends", ""))}
<p class="muted">Built by <code>dashboard.py</code> from <code>NOTEBOOK.md</code> and
<code>STUDY.md</code>. Regenerate; do not edit.</p>
</body>
</html>
"""
    (ROOT / "dashboard.html").write_text(page, encoding="utf-8")
    print(f"wrote {ROOT / 'dashboard.html'}")


if __name__ == "__main__":
    main()
