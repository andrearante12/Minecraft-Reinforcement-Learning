#!/usr/bin/env bash
# Rebuild the report's diagrams into ../figures/.
#
# These replace the milestone slide versions, which were about 2.4:1 and had
# to be scaled to roughly 0.4x to fit a two-column page, leaving their labels
# unreadable in print. Each of these is drawn at close to the width it will
# occupy, so the type renders near 1:1.
set -euo pipefail
cd "$(dirname "$0")"
for f in fig_*.tex; do
    pdflatex -interaction=nonstopmode -halt-on-error "$f" >/dev/null
    cp "${f%.tex}.pdf" ../figures/
    echo "built ${f%.tex}.pdf"
done
rm -f ./*.aux ./*.log
