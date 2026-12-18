# DECO-EF

Code for the experiments in

> Tomas Ortega and Hamid Jafarkhani.
> **Decentralized Parameter-Free Online Learning with Compressed Gossip.**
> [arXiv:2605.27831](https://arxiv.org/abs/2605.27831), 2026.

DECO-EF runs a coin-betting learner on each agent of a network, and the agents
share their states by compressed gossip with error feedback. The package
`deco_experiments/` simulates DECO-EF and the baselines (DOGD, DC-DOGD, and
online CHOCO-SGD). `scripts/` runs the experiments and draws the figures and
tables. Reference outputs are in `figures/` and `tables/`.

## Setup

Install [uv](https://docs.astral.sh/uv/), then run from the repository root:

```sh
uv sync --python 3.11 --extra analysis --extra dev
uv run pytest -q
uv run deco-exp download-libsvm cadata cpusmall space_ga abalone --cache-dir data/libsvm
```

## Reproduce the results

```sh
uv run python scripts/run_synthetic_experiments.py
uv run python scripts/run_randomk.py
uv run python scripts/run_real_data.py
uv run python scripts/check_real_selected_rates.py
uv run python scripts/run_compression_diagnostic.py --workers 4
uv run python scripts/make_paper_assets.py
uv run python scripts/make_compression_diagnostic_assets.py
```

Results go to `results/`, and the last two commands rewrite `figures/` and
`tables/`. Runs resume from saved results unless the code or settings changed;
pass `--no-resume` to start over. Communication costs are modeled payload bits.

## Citation

```bibtex
@misc{ortega2026decentralized,
  title         = {Decentralized Parameter-Free Online Learning with Compressed Gossip},
  author        = {Ortega, Tomas and Jafarkhani, Hamid},
  year          = {2026},
  eprint        = {2605.27831},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  doi           = {10.48550/arXiv.2605.27831}
}
```

## License

MIT
