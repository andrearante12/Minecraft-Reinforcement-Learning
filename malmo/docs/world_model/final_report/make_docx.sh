#!/usr/bin/env bash
# Build main.docx from main.tex.
#
#   bash malmo/docs/world_model/final_report/make_docx.sh
#
# Needs pandoc. If it is not on PATH, `pip install --user pypandoc_binary`
# ships one and this script will find it.
#
# The LaTeX cannot be handed to pandoc as-is: IEEEtran's author blocks and
# figure*/table* mean nothing to it, Word cannot embed PDF figures, and
# pandoc drops \cite when the bibliography is a plain thebibliography. So
# this rasterises the figures, rewrites those constructs, and resolves the
# citations to numbers first.
set -euo pipefail
cd "$(dirname "$0")"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/figures"

PANDOC="$(command -v pandoc || true)"
[ -z "$PANDOC" ] && PANDOC="$HOME/.local/lib/python3.13/site-packages/pypandoc/files/pandoc"
[ -x "$PANDOC" ] || { echo "pandoc not found" >&2; exit 1; }

for f in figures/*.pdf; do
    b="$(basename "${f%.pdf}")"
    pdftoppm -png -r 300 -singlefile "$f" "$WORK/figures/$b"
done

python3 - "$WORK" <<'PY'
import os, re, sys
work = sys.argv[1]
s = open("main.tex").read()

s = s.replace("\\documentclass[conference]{IEEEtran}", "\\documentclass{article}")
s = s.replace("\\IEEEoverridecommandlockouts", "")
s = s.replace("\\title{Learning to Hunt in Minecraft with a\\\\Latent World Model}",
              "\\title{Learning to Hunt in Minecraft with a Latent World Model}")
s = re.sub(r"\\author\{.*?\n\}", """\\\\author{
Andre Arante \\\\\\\\ \\\\textit{Dept. of Electrical and Computer Engineering, The George Washington University} \\\\\\\\ andre.arante@gwmail.gwu.edu
\\\\\\\\[4pt]
Kennedy Obi \\\\\\\\ \\\\textit{Dept. of Electrical and Computer Engineering, The George Washington University} \\\\\\\\ kennedy.obi@gwmail.gwu.edu
}""", s, flags=re.S)
s = s.replace("figure*", "figure").replace("table*", "table")
s = s.replace("\\best{", "\\textbf{").replace("\\unit{", "\\,\\textrm{")
s = s.replace("\\graphicspath{{figures/}{../figures/}}", "")
s = re.sub(r"\\includegraphics\[[^]]*\]\{([A-Za-z0-9_]+)\.pdf\}",
           lambda m: "\\includegraphics[width=\\textwidth]{%s/figures/%s.png}"
                     % (work, m.group(1)), s)

# \cite -> [n], and give the bibliography visible numbers
keys = re.findall(r"\\bibitem\{([^}]+)\}", s)
num = {k: i + 1 for i, k in enumerate(keys)}
s = re.sub(r"\\cite\{([^}]+)\}",
           lambda m: "[" + ", ".join(str(num[k.strip()]) for k in m.group(1).split(",")
                                     if k.strip() in num) + "]", s)
for k, i in num.items():
    s = s.replace("\\bibitem{%s}" % k, "\\item[[%d]] " % i)
s = s.replace("\\begin{thebibliography}{00}", "\\section*{References}\n\\begin{description}")
s = s.replace("\\end{thebibliography}", "\\end{description}")

open(os.path.join(work, "docx_src.tex"), "w").write(s)
PY

"$PANDOC" -f latex -t docx -o main.docx "$WORK/docx_src.tex"
echo "wrote main.docx"
