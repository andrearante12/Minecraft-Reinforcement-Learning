# Final report

IEEE conference-format paper for the world-model hunting project.

| File | What it is |
|---|---|
| `main.tex` | The paper source (IEEEtran, `conference` option). |
| `main.pdf` | The built paper, 9 pages. |
| `make_figures.py` | Builds the three result figures from the committed episode logs. |
| `figures/` | Output of `make_figures.py` (regenerate; do not hand-edit). |

The architecture diagrams come from `../figures/` (the milestone-2 TikZ set).

## Build

```
cd malmo/docs/world_model/final_report
python3 make_figures.py          # only needed if the logs change
latexmk -pdf main.tex
```

`make_figures.py` needs `matplotlib` and `numpy` only, and runs under the
system Python. It also prints the per-run summary table (episodes, kills,
kill episodes, reward by thirds, pit deaths) that every number in the paper
is taken from, so the text can be checked against the logs.

## Where the numbers come from

| Section of the paper | Source |
|---|---|
| Warm-up and benchmark results, two seeds | `../results/m4_original_dreamer/README.md` §4, and the episode CSVs it points to |
| Repairs and their effects (round 3) | `../milestone2_report.md` §3 |
| Offline scorecard, exploration data (round 4) | `../results/m3_world_model/README.md` |
| DreamerV1 baseline and arm B (round 5) | `../results/m4_original_dreamer/README.md` |
| Data reuse and compute | `World Models in Minecraft.pptx`, slide 10 |

Every result figure is generated from the CSVs under `../results/`, so the
paper and the logs cannot drift apart.
