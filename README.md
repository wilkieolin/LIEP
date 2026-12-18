# LIEP — reproduction code and data for *Lock-in EP: An In-Situ Training Algorithm for Oscillatory Hardware*

This repository holds the code and the per-run results behind every data figure and table of the paper (revision 2),
and the Lean 4 project that machine-checks the key statements of Supplementary Proof A. From the shipped results it
rebuilds **Fig 7** (gradient fidelity and training from scratch), **Fig 8** (recovery from analog weight damage),
**Fig 9** (drift), the tables they feed, and the synapse-cost table. It can also re-run any of the runs behind them.
The model code is [PhasorNetworks.jl](https://github.com/wilkieolin/PhasorNetworks.jl), pinned as a submodule at
`903cf06`; every run in the paper used that library source (see *Library version* below).

**Version.** This release matches the revision-2 manuscript in its journal format, as it stood on 2026-12-15.
Supplementary items carry that version's numbers (Table S4, Fig S5; earlier releases called them Table B.2 and
Fig B.1). `NUMBERS.csv` lists, for every number the paper states that is a simulation result, the value in this
repository, the file that holds it and the command that rebuilds or re-runs it.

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
Afterwards `git status` shows no modified summary or data table; a re-rendered PDF or SVG can differ in its bytes.

Table 1, Supplementary Table S4 and the plotted values of Supplementary Fig S5 are not drawn by that pipeline. Print
them from the shipped results with `make tables` (`python3 scripts/tables.py`; `--csv` gives one row per number).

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
| `table_impairments.txt` | Table 1, Supplementary Table S4, Fig S5b, d, h | 774 | 208 Aurora node-hours |
| `figS5_2_fidelity.txt` (optional first: `figS5_1_trained_state.txt`) | Supplementary Fig S5a, c, e, g | 194 (+ 1) | CPU, not timed |
| `figS5f_stuart_landau.txt` | Supplementary Fig S5f | 410 (tuning, training, fidelity, in that order) | CPU, not timed |
| `fig8_settle.txt` | Fig 8 text (damage slows the settle) | 1 (CPU) + 13 (GPU) | not timed |
| `fig9a_model.txt` | Fig 9a | 6 (CPU) | not timed |
| `text_three_factor.txt` | Three-factor rule, text | 1 (CPU) | not timed |

The last six job files were added in the third release (2026-12-17) for runs that had a shipped script and no job
file. Their commands are built from each run's recorded arguments and have **not been run in this public form**; what
was checked is that every script and input they name is in the repository and that the arguments equal
`experiments/provenance.csv`. `jobs/COVERAGE.csv` maps each of those recorded runs to its job file. 48 recorded runs
of the Stuart-Landau card (`cl/results/tune_v1_linear_cost`) are listed there as not re-runnable: they used an earlier
cost function that was discarded before every other run, and the shipped code no longer has it.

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

- **2026-12-17** (third release, in a fresh clone on a development host, CPU only):
  - tier 1 (without the renderers) regenerates all 43 summary and figure tables identically and leaves the clone unmodified;
  - every file listed in `RELEASE.toml` is tracked, and every input a job-file line names is in the clone or is
    written by an earlier job line;
  - `scripts/tables.py` gives the same Table 1, Table S4 and Fig S5 values as an independent recomputation.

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
| Fig 8 text: heavy damage slows the settle | `kdmg/results` (`summary.csv`) | `kdmg/kdmg.jl`, `kdmg/recover_w.jl`; `fig8_settle.txt` |
| Fig 9a drift tolerance, model | `slow/results` (`fm_sweep`, `fm_floor`, `fm_scores`, `fpink_*`, `filter_theory.csv`) | `slow/fm_sweep.jl`, `slow/fm_floor.jl`, `slow/fpink_check.jl`, `slow/filter_theory.py`; networks in `slow/jlse/runs/grid/train/`; `fig9a_model.txt` |
| Fig 9b training under drift | `slow/results/grid3`, `slow/results/grid4` | `nt/train_nt.jl`, `slow/slow_score*.py` |
| Fig 9c repair under drift | `epinit/results/acc.csv` (part C) | `nt/train_nt.jl` |
| Table 1 stationary impairments | `nt/results/grid` (`acc.csv`, `scores_*.csv`) | `nt/train_nt.jl`, `nt/grid_score.py`; print with `scripts/tables.py` |
| Table 1 settings (tuned amplitude, rate, measurement time) | `nt/results/tune_aurora` (trials), `nt/results/rerun8` | `nt/tune/tune.py` (Optuna driver), `nt/tune/rerun_list.py`, `nt/tune/grid_list.py` (the run lists) |
| Table 2 synapse cost | `cost/results/cost.csv` (reads `rdr/results/summary.csv`) | `cost/compute.py` |
| Table 3 ablation | `regen`, `close`, `epopt`, `fig6c` results | as Fig 7b–c |
| Table 4 probe settings | the settings in `provenance.csv` | — |
| Table 5 tuning | `fig6c/results/*/val`, `optim/results/val`, `fig6c/results/final.csv` | as Fig 7c; `tuning.txt` |
| Supplementary Table S4; Fig S5b, d, h accuracy | `nt/results/grid/acc.csv`, `nt/results/rerun8` | `nt/train_nt.jl`; print with `scripts/tables.py` |
| Supplementary Fig S5a, c, e, g cosine similarity | `gf/results/summary.csv`, `rdr/results/summary.csv` (per run: `fid/`) | `common/fidelity.jl`, `gf/train_ref.jl`; `figS5_2_fidelity.txt`; print with `scripts/tables.py` |
| Supplementary Fig S5f Stuart-Landau units | `cl/results/table_sweep.csv` (per run: `train/`, `fid/`) | `cl/run.jl`, `cl/aggregate.py`; `figS5f_stuart_landau.txt`; print with `scripts/tables.py` |
| Supplementary Tables S1–S3, Figs S1–S4 | no simulation results (analytic tables, published device values, schematics) | — |
| Supplementary Proof A, Lean check | `lean/results` | `lean/` (see `lean/README.md`) |

Results the paper states only in its text:

| Statement | Results (under `experiments/`) | Scripts |
|---|---|---|
| Three-factor rule equals the lock-in estimate | `regen/results/table2.csv` | `regen/table2.jl`; `text_three_factor.txt` |
| LIEP and centered EP with plain SGD | `regen/results/train_summary.csv` (opt `sgd`), `regen/results/stage2_choice.csv` | `regen/train_fm.jl`, `regen/aggregate.py` |
| Homeostatic loop: gain choice, rescaling factor | `fig6c/results/tune.csv`, `fig6c/results/traj.csv` | `close/train_close.jl`, `fig6c/summarize.py` |
| Tuned measurement times | `nt/results/rerun8` | `nt/train_nt.jl`; `scripts/tables.py` |
| Readout offset series, 12-bit readout (Supplementary Note B) | `nt/results/grid/acc.csv` (`offout*`, `adc12`), `rdr/results/summary.csv` | `nt/train_nt.jl`, `common/fidelity.jl` |
| Flicker at each estimator's tuned settings | `slow/figures/data/fig8_train.dat` | `slow/figures/export.py` |

`NUMBERS.csv` has one row per stated number with its file and command.

Shared code: `experiments/common/liep_lib.jl` (the paper's network, input encoding, settle and device models),
`experiments/base/base_lib.jl`, `experiments/common/provenance.jl`. Summaries: `*/aggregate.py`, `*/summarize.py`,
`cost/compute.py`. Figure pipeline: `*/figures/export.py` (tables and macros) and `*/figures/src/*.py` (Plotly
renderers; the palette and geometry are in `regen/figures/src/liepfig.py`). `regen/figures/fig7_recovery.pdf` is the
first submission's recovery figure, kept because its backprop arm is Fig 8's control.

`experiments/provenance.csv` has one row per run: script, arguments, configuration, library commit, host and time.
`RELEASE.toml` gives each copied file's source and sha256 in the development tree it was exported from. The only
changes from that tree are the flattened include paths, the Lean package path and the removal of development-tree
file references from `lean/CROSSREF.md`, marked `rewritten = true`. `experiments/common/liep_lib.jl` is the version
every shipped number was produced and checked with (`source_commit` in its entry); the development tree has since
added options to it that are off by default.

Shipped inputs: the backprop-pretrained and EP-trained start networks (`regen/results/recovery/pretrain.jls`,
`epinit/init/`), the network Fig 7a scores (`regen/results/ckpt/`), the two networks Fig 9a measures
(`slow/jlse/runs/grid/train/`), the trained state of the fidelity runs (`common/trained/`), each about 0.9 MB, and
`cl/data/digits.txt`, scikit-learn's copy of the UCI Optical Recognition of Handwritten Digits test set (E. Alpaydin
and C. Kaynak, 1998; 1,797 images of 8×8 pixels), which the Stuart-Landau runs read. FashionMNIST is downloaded.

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
