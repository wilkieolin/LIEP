# LIEP — reproduction code and data for *Lock-in EP: An In-Situ Training Algorithm for Oscillatory Hardware*

This repository holds the code and the per-run results behind every data figure and table of the paper (revision 2),
and the Lean 4 project that machine-checks the key statements of Supplementary Proof A. From the shipped results it
rebuilds **Fig 7** (gradient fidelity and training from scratch), **Fig 8** (recovery from analog weight damage),
**Fig 9** (drift), the tables they feed, and the synapse-cost table. It can also re-run any of the runs behind them.
The model code is [PhasorNetworks.jl](https://github.com/wilkieolin/PhasorNetworks.jl), pinned as a submodule at
`903cf06`; every run in the paper used that library source (see *Library version* below).

## Quick start

```bash
git clone --recursive https://github.com/wilkieolin/LIEP.git && cd LIEP
make image            # Docker image: Julia 1.12.7 + pinned environment + FashionMNIST + figure toolchain (~20 min)
make docker-figures   # tier 1: rebuild every summary, the figure data and Figs 7-9 (CPU, a few minutes)
```

The figures land next to their LaTeX captions (`*.tex`; the numbers in them are macros from `figures/data/*_macros.tex`):

| Paper | File |
|---|---|
| Fig 7 | `experiments/regen/figures/fig6_basin.pdf` |
| Fig 8 | `experiments/epinit/figures/fig7_recovery.pdf` |
| Fig 9 | `experiments/slow/figures/fig8_response.pdf` |

The file names follow the development tree's numbering, which predates the revision. The last step compares every
regenerated table with the shipped one. It should report that all of them reproduce, and 0 Type 3 fonts in the PDFs.

## Three tiers

| Tier | What | Hardware | Time |
|---|---|---|---|
| 1 `make figures` | Per-run CSVs → summaries → figure tables → Figs 7–9 and the tables; compares with the shipped versions | CPU | minutes |
| 2 `make smoke` | One cheap run per family: the Fig 7a grid, the logistic-regression controls, one damage cell | 1 NVIDIA GPU | ~1 h |
| 3 `scripts/run_jobs.sh jobs/<file>` | Every run behind a figure or table, as recorded | NVIDIA GPUs | see below |

Each job file in `jobs/` lists the exact commands, one per line. A re-run overwrites its shipped CSV in place.
`git diff --stat experiments` then shows what moved, and `make figures` redraws from the new numbers. GPU training is
not bitwise deterministic, so expect seed-level agreement, not identical digits.

| Job file | Paper | Runs | Recorded compute |
|---|---|---|---|
| `fig6a.txt` | Fig 7a | 1 (grid over ε, ω_p; κ) | ~20 min |
| `fig6b_1_train.txt`, then `fig6b_2_probe.txt` | Fig 7b | 33 training + 30 probe | ~22 h + probes (CPU) |
| `fig6c.txt` | Fig 7c | 24 training + 2 logistic regression | ~8 h |
| `fig6c_appendix.txt` | Tables 3, 5 | 51 | ~41 h |
| `tuning.txt` (optional) | Table 5 | 78 held-out runs that chose the learning rates | ~32 h |
| `fig7_epinit.txt` | Fig 8, Fig 9c | 401 (32 cells × 5 draws × 2 EP arms, the slower-probe line, the drift repair) | 16.4 Aurora node-hours |
| `fig7_1_pretrain.txt`, then `fig7_2_damage.txt` | Fig 8 BP control | 1 + 256 (32 cells × 8 draws; the backprop arm is the control) | ~59 h |
| `fig8_slow.txt` | Fig 9a–b | 708 (five grids) | about 24 Aurora node-hours |
| `fig8_rdrift.txt` | — | 72 (Fig 9c from the backprop start; superseded by `fig7_epinit.txt`) | 1.7 Aurora node-hours |
| `table_impairments.txt` | Table 1, Supplementary Table B.2 | 774 | 208 Aurora node-hours |

Times for the first group were recorded on NVIDIA GB10 and GH200 GPUs with 2–3 runs sharing a GPU. The Aurora
groups ran one run per Intel PVC tile (12 tiles per node) through the library's oneAPI backend. Their job files
here use the CUDA backend, with the same arguments and settings. The runs are independent, so `-P` sets how many run
at once:

```bash
D="docker run --rm --gpus all --user $(id -u):$(id -g) -e HOME=/tmp -v $PWD:/opt/liep -w /opt/liep liep"
$D scripts/run_jobs.sh -P 3 jobs/fig7_epinit.txt
$D scripts/run_jobs.sh -g "gaussian_24" jobs/fig7_epinit.txt
```

The `-g` filter picks lines matching a pattern; `-n` takes the first N lines. The Aurora-group runs write per-run
folders under `experiments/<card>/results/train/`. The card's scorer turns those folders into the shipped
`results/runs/` and `acc.csv`: `experiments/epinit/score.py`, `experiments/slow/slow_score*.py` or
`experiments/nt/grid_score.py`.

**Checked before release:**
- **2026-11-17** (image built on an NVIDIA GB10, arm64): Fig 7 (then numbered 6) renders pixel-identical. The
  logistic-regression control gives all 9 values identical, the Fig 7a grid's 10,640 cosines agree within 4e-5, and
  one damage cell (Gaussian 7×, draw 1, GPU) reproduces every arm's accuracy.
- **2026-12-10** (revision 2, on the development hosts, not yet in a fresh image):
  - tier 1 regenerates all 43 summary and figure tables identically;
  - Figs 7, 8 and 9 render pixel-identical to the paper's at 100 dpi;
  - the Lean project's sources are those that built with 0 errors.

  A from-scratch check of the image, the Lean build and tier 2 is pending.

## What each figure and table rests on

| Paper | Results (under `experiments/`) | Scripts |
|---|---|---|
| Fig 7a fidelity vs ω_p | `regen/results/grid_ext` | `regen/grid_ext.jl` |
| Fig 7b training at each ω_p, hidden-layer gain | `regen/results/train`, `regen/results/probe`, `base/results/probe` | `regen/train_fm.jl`, `regen/probe_points.jl`, `base/run.jl probe` |
| Fig 7c networks from scratch, probes | `fig6c/results/{relu,bp,ep}/test` | `fig6c/train_relu.jl`, `optim/train_optim.jl`, `close/train_close.jl` |
| Fig 7c linear controls | `base/results/lr` | `base/run.jl lr` |
| Fig 8 recovery (centered-EP start; LIEP, centered EP, slower probe) | `epinit/results/acc.csv`, `epinit/results/runs` | `nt/train_nt.jl` (start network `epinit/init/`), `epinit/score.py` |
| Fig 8 BP control | `regen/results/recovery` (arm `bp`) | `regen/recovery.jl` |
| Fig 8 text: heavy damage slows the settle | `kdmg/results` | `kdmg/kdmg.jl`, `kdmg/recover_w.jl` |
| Fig 9a drift tolerance, model | `slow/results` (`fm_sweep`, `fm_floor`, `fm_scores`, `fpink_*`, `filter_theory.csv`) | `slow/fm_sweep.jl`, `slow/fm_floor.jl`, `slow/fpink_check.jl`, `slow/filter_theory.py` |
| Fig 9b training under drift | `slow/results/grid3`, `slow/results/grid4` | `nt/train_nt.jl`, `slow/slow_score*.py` |
| Fig 9c repair under drift | `epinit/results/acc.csv` (part C) | `nt/train_nt.jl` |
| Table 1 stationary impairments | `nt/results/grid` (`acc.csv`, `scores_*.csv`) | `nt/train_nt.jl`, `nt/grid_score.py` |
| Table 2 synapse cost | `cost/results/cost.csv` (reads `rdr/results/summary.csv`) | `cost/compute.py` |
| Table 3 ablation | `regen`, `close`, `epopt`, `fig6c` results | as Fig 7b–c |
| Table 4 probe settings | the settings in `provenance.csv` | — |
| Table 5 tuning | `fig6c/results/*/val`, `optim/results/val`, `fig6c/results/final.csv` | as Fig 7c; `tuning.txt` |
| Supplementary Table B.2, Fig B.1 accuracy | `nt/results`, `cl/results` | `nt/train_nt.jl`, `cl/run.jl` |
| Supplementary Fig B.1 cosine similarity | `gf/results`, `rdr/results`, `cl/results` (`summary.csv`, `fid/`) | `common/fidelity.jl`, `gf/train_ref.jl`, `cl/run.jl` |
| Supplementary Proof A, Lean check | `lean/results` | `lean/` (see `lean/README.md`) |

Shared code: `experiments/common/liep_lib.jl` (the paper's network, input encoding, settle and device models),
`experiments/base/base_lib.jl`, `experiments/common/provenance.jl`. Summaries: `*/aggregate.py`, `*/summarize.py`,
`cost/compute.py`. Figure pipeline: `*/figures/export.py` (tables and macros) and `*/figures/src/*.py` (Plotly
renderers; the palette and geometry are in `regen/figures/src/liepfig.py`). `regen/figures/fig7_recovery.pdf` is the
first submission's recovery figure, kept because its backprop arm is Fig 8's control.

`experiments/provenance.csv` has one row per run: script, arguments, configuration, library commit, host and time.
`RELEASE.toml` gives each copied file's source and sha256 in the development tree it was exported from. The only
changes from that tree are the flattened include paths and the Lean package path, marked `rewritten = true`.

## Library version

Every run used PhasorNetworks.jl source `903cf06`. The Aurora runs cite `15148b1`, a local commit on that system whose
tree is identical to `d13ed63`. That commit is the registered oneAPI 2.9.3 pin, merged into the library's main as PR
#73, and it differs from `903cf06` only in `envs/oneapi/Manifest.toml`.

## Lean

`lean/` is the Lean 4 / Mathlib project that checks the statements of Supplementary Proof A, one declaration per
labeled statement. `lean/CROSSREF.md` maps the labels to declarations, and `lean/results/theorems.csv` gives each
statement's status: proved as written, proved with an added hypothesis, or not formalized. See `lean/README.md` to
build it.

## Setup without Docker

- **Julia 1.12.7:** `git submodule update --init`, then
  `julia --project=. -e 'using Pkg; Pkg.instantiate()'`. FashionMNIST downloads on first use.
- **Python 3.12:** `pip install -r requirements.txt`. kaleido needs a Chrome or Chromium; point `BROWSER_PATH` at it.
  The renderers use Liberation Sans, since TrueType keeps Type 3 fonts out of the PDFs.

## Apptainer (HPC)

```bash
make sif                                                         # docker save + apptainer build
apptainer run --nv --bind $PWD:/opt/liep liep.sif scripts/run_jobs.sh -P 3 jobs/fig7_epinit.txt
```

The entry point keeps a writable Julia depot in `~/.julia-liep` in front of the image's read-only one. Set
`JULIA_USER_DEPOT` to put it elsewhere.

## License

MIT, the same terms as PhasorNetworks.jl (UChicago Argonne, LLC); see `LICENSE`.
