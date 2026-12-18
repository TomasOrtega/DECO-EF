# DECO-EF

Code for the experiments in

> Tomas Ortega and Hamid Jafarkhani.
> **Decentralized Parameter-Free Online Learning with Compressed Gossip.**
> arXiv:2605.27831, 2026. <https://arxiv.org/abs/2605.27831>

DECO-EF runs parameter-free coin-betting learners (EXP and KT potentials) on
the agents of a network and mixes their states by compressed gossip. This
repository contains the simulator, the experiment runners and settings, tests,
and the figures and tables reported in the paper.

## Layout

| Path | Contents |
| --- | --- |
| `deco_experiments/` | Python package: LIBSVM and synthetic streams, graphs and gossip matrices, compressors, coin-betting potentials, and the online runner for DECO-EF and the baselines (DOGD, DC-DOGD, online CHOCO-SGD, uncompressed and centralized EXP). It also provides the `deco-exp` command. |
| `scripts/` | Experiment runners and the figure and table builders. |
| `configs/` | JSON settings for each experiment group. `smoke.yaml` is a tiny example for the generic `deco-exp launch` command. |
| `tests/` | Unit and regression tests. |
| `figures/`, `tables/` | Reference outputs as reported in the paper. The builders overwrite them. |
| `data/`, `results/` | Created locally and ignored by Git. |

## Installation

Install [uv](https://docs.astral.sh/uv/). Then, from the repository root:

```sh
uv sync --python 3.11 --extra analysis --extra dev
uv run --extra analysis --extra dev pytest -q
```

`uv.lock` pins every dependency for Python 3.11. On Linux, `pyproject.toml`
takes PyTorch from the CUDA 12.4 wheel index (`pytorch-cu124`); on other
platforms it uses PyPI. All simulations run on the CPU in float64, and the CUDA
wheel also runs on machines without a GPU. To avoid the CUDA download, set that
index URL to `https://download.pytorch.org/whl/cpu` and run `uv lock`. This
changes `uv.lock` and therefore the run fingerprints described below.

## Data

The real-data experiments use four LIBSVM regression datasets:

```sh
uv run deco-exp download-libsvm cadata cpusmall space_ga abalone --cache-dir data/libsvm
```

The runner reads `data/libsvm/<name>` and records each file's SHA-256 hash.

## Running the experiments

Run every command from the repository root. Each group writes JSON summaries
and NPZ per-round traces to its own folder under `results/`. The runners are
single-threaded; the diagnostic runner can use several worker processes.

**Synthetic compressors and clipping, and the certified schedule** (`results/synthetic_suite/`):

```sh
uv run --extra analysis python scripts/run_synthetic_experiments.py --group synthetic
uv run --extra analysis python scripts/run_synthetic_experiments.py --group certified
```

**Random-k** (`results/randomk/`). Run this after the synthetic group: it
replays the same streams and uses that group's identity runs as its stability
reference. It tries k = 8, then k = 12, and keeps the first candidate whose
runs pass the stability check in `configs/randomk.json`.

```sh
uv run --extra analysis python scripts/run_randomk.py
```

**Real data** (`results/real_data/`). For each dataset, this runs ten row
permutations, the full 41-point learning-rate grid for the gradient methods,
post-hoc rate selection, and the paired sign-flip tests with Holm correction
(`paired_statistics.json`). Use `--dataset NAME` to run one dataset,
`--comparators-only` to fit only the comparators, and `--statistics-only` to
recompute the tests. The optional second command holds the selected rates
fixed on ten new permutations (seeds 10,000 to 10,009). It writes exact
Wilcoxon signed-rank tests to `fixed_rate_order_check.json`.

```sh
uv run --extra analysis python scripts/run_real_data.py
uv run --extra analysis python scripts/check_real_selected_rates.py
```

**Compression and topology diagnostic** (`results/compression_diagnostic/`).
This group has 100 seeds with seven runs each. Use `--seed N` to run one seed
and `--report-only` to rebuild the summary from the saved runs.

```sh
uv run --extra analysis python scripts/run_compression_diagnostic.py --workers 4
```

**Figures and tables.** This step needs all four groups. With
`--tables-only`, it skips the plots and does not need the diagnostic.
`make_compression_diagnostic_assets.py` builds Fig. 3 alone.

```sh
uv run --extra analysis python scripts/make_paper_assets.py
uv run --extra analysis python scripts/make_compression_diagnostic_assets.py
```

### Paper figures and tables

Numbers follow the current version of the paper.

| Paper item | Runner | Output |
| --- | --- | --- |
| Fig. 2: learning-rate sensitivity on real data | `run_real_data.py` | `figures/real_regret.pdf` (full range: `figures/real_regret_full.pdf`) |
| Fig. 3: compression and topology diagnostic | `run_compression_diagnostic.py` | `figures/compression_diagnostic.pdf` |
| Fig. 4: certified schedule comparison | `run_synthetic_experiments.py --group certified` | `figures/certified_regret.pdf` |
| Table V: final real-data network regret | `run_real_data.py` | `tables/real_table.tex` |
| Table VI: schedule comparison | `run_synthetic_experiments.py --group certified` | `tables/certified_table.tex` |
| Table VII: compressors and clipping | `run_synthetic_experiments.py --group synthetic`, then `run_randomk.py` | `tables/compressor_table.tex` |

`make_paper_assets.py` builds every output listed above. It also writes
`figures/real_time_regret.pdf`, which shows per-round regret over time at the
selected rates. Its summary report, `results/real_data/paper_report.json`,
holds the clipping counts and largest clipping corrections for the synthetic
and real-data runs.
The synthetic group also runs Random-4 (k = d/4). Table VII uses the Random-k
runs from `run_randomk.py` instead.

## Notes

**Resuming.** Results are saved run by run (per seed for the real-data rate
sweep). On a rerun, a runner skips each saved result whose fingerprint matches
the current inputs. The fingerprint is a SHA-256 hash over the package sources,
the runner scripts, the configuration, `uv.lock`, and, for real data, the
dataset files. Any change to these inputs invalidates the saved runs.
`--no-resume` recomputes all runs.
The figure builders verify the recorded hashes before plotting, so keep the
sources unchanged between running and plotting.

**Communication cost.** All costs are modeled payload bits, not measured
network traffic. Each agent broadcasts one message per gossip substep. A
message costs `32 + b*d` bits for b-bit quantization (one 32-bit scale),
`32*d` bits uncompressed, `k*(32 + ceil(log2 d))` bits for Top-k and Random-k,
and `32 + d` bits for scaled sign. Packet headers are excluded. Totals count
broadcasts, not deliveries; to count per-link deliveries, multiply by the
degree: 2 on the ring, 4 on the 4-by-5 toroidal grid, and N - 1 on the
complete graph. All arithmetic is float64, and no packets are sent.

**Real-data protocol.** Each feature row with norm above 1 is scaled to unit
norm. Targets are unchanged, and no intercept is added. Twenty agents on a ring
receive the rows in round-robin order; only the final incomplete round is
dropped. A linear program (SciPy HiGHS) fits one fixed least-absolute-deviation
comparator per stream for evaluation only. The learners never see it. DOGD
exchanges exact messages without projection. DC-DOGD and online CHOCO-SGD
project onto a ball of radius 1e12. The gradient methods use
`eta_t = eta0 / sqrt(t + 1)`.

**Implementation details.**

- EXP uses the exponential potential from Theorem 9 in the supplement of
  Orabona and Pál (NeurIPS 2016): `F_t(x) = eps * exp(x^2/(2t) - H_t/2)`,
  where `H_t` is the t-th harmonic number. Its betting fraction is
  `tanh(x/t)`. Its identifier is `exponential`. The `shifted_exp` identifier
  keeps an older shifted variant that no paper result uses.
- DECO-EF transmits only `C(state - tracker)`, as in Algorithm 1 of the paper.
  Earlier versions of this code also added the compression residual to that
  difference, so the residual was counted twice. `tests/test_regressions.py`
  covers this case.
- Scaled sign encodes `sign(0) = +1`.
- Disagreement and clipping are measured on the predictions that incur each
  round's loss.
- Exponential predictions are never capped at the largest finite float.
  An overflow is recorded as a nonfinite run, never as a finite score.
- DC-DOGD follows Algorithm 1 of Tu et al. (NeurIPS 2022). Online CHOCO-SGD
  follows Algorithm 2 of Koloskova et al. (ICML 2019), with online subgradients
  and projection.

## Citation

If you use this code, please cite:

```bibtex
@misc{ortega2026decentralized,
  title         = {Decentralized Parameter-Free Online Learning with Compressed Gossip},
  author        = {Ortega, Tomas and Jafarkhani, Hamid},
  year          = {2026},
  eprint        = {2605.27831},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  doi           = {10.48550/arXiv.2605.27831},
  url           = {https://arxiv.org/abs/2605.27831}
}
```

`CITATION.cff` has the same information in Citation File Format.
