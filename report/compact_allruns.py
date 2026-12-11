"""
Compact the run list (tab_allruns.tex, written by phase2_tables.py) to one row per run name,
with the seeds side by side.

    python report/compact_allruns.py                  # report/tab_allruns.tex -> report/tab_allruns_compact.tex
    python report/compact_allruns.py <in.tex> <out.tex>

Rows of the input: Set & Workload & Run & Seed & Score & Chats ok & Chat TO & Agent TO & Status.
A stopped or failed attempt is counted in the Note column and its cells are left out.
"""
import sys
from collections import OrderedDict
from pathlib import Path

HERE = Path(__file__).resolve().parent
if len(sys.argv) == 3:
    src, dst = sys.argv[1], sys.argv[2]
elif len(sys.argv) == 1:
    src, dst = HERE / "tab_allruns.tex", HERE / "tab_allruns_compact.tex"
else:
    sys.exit(__doc__)
groups, order = OrderedDict(), []
for line in open(src).read().split("\n"):
    line = line.strip()
    if line == r"\midrule":
        order.append(None)
        continue
    if not line.endswith(r"\\") or line.count("&") != 8 or line.lower().startswith("set "):
        continue
    c = [x.strip() for x in line[:-2].split("&")]
    key = (c[0], c[1], c[2])
    if key not in groups:
        groups[key] = {"ok": [], "bad": []}
        order.append(key)
    if c[8] == "complete":
        groups[key]["ok"].append((int(c[3]), c[4], c[5], c[6], c[7]))
    else:
        groups[key]["bad"].append((int(c[3]), c[8]))

out = [r"\begin{longtable}{@{}llllllll@{}}",
       r"\toprule",
       r"Workload & Run & Seeds & Score & Chats ok & Chat TO & Agent TO & Note \\",
       r"\midrule", r"\endhead"]
last_set, first = None, True
for key in order:
    if key is None:
        continue
    g = groups[key]
    rows = sorted(g["ok"])
    if key[0] != last_set:
        if last_set is not None:
            out.append(r"\midrule")
        out.append(r"\multicolumn{8}{@{}l}{\emph{Set} \code{%s}} \\" % key[0])
    last_set = key[0]
    note = []
    for kind in ("stopped", "failed"):
        s = sorted(seed for seed, k in g["bad"] if k == kind)
        if s:
            note.append("%s: s%s" % (kind, ", s".join(map(str, s))))
    if rows:
        seeds = ", ".join(str(r[0]) for r in rows)
        score = " / ".join(r[1] for r in rows)
        chats = " / ".join(r[2] for r in rows)
        cto = " / ".join(r[3] for r in rows)
        ato = " / ".join(r[4] for r in rows)
    else:
        seeds, score, chats, cto, ato = "--", "--", "--", "--", "--"
    out.append(" & ".join([key[1], key[2], seeds, score, chats, cto, ato, ", ".join(note)]) + r" \\")
out += [r"\bottomrule", r"\end{longtable}"]
open(dst, "w").write("\n".join(out) + "\n")
print("runs:", sum(len(g["ok"]) + len(g["bad"]) for g in groups.values()), "rows:", len(groups))
