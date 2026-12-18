from pathlib import Path

from deco_experiments import Launcher as TopLevelLauncher
from deco_experiments import RunSpec as TopLevelRunSpec
from deco_experiments.data import parse_libsvm as package_parse_libsvm
from deco_experiments.sweeps import count_runs as package_count_runs

from deco_experiments.core.config import RunSpec
from deco_experiments.data.libsvm import parse_libsvm
from deco_experiments.io.plotting import plot_from_results
from deco_experiments.launch.launcher import Launcher
from deco_experiments.math.graphs import make_graph
from deco_experiments.runners.comparators import absolute_loss
from deco_experiments.runners.online import run_smoke
from deco_experiments.sweeps.definitions import count_runs


def test_new_package_layout_exports_canonical_implementations() -> None:
    assert RunSpec is TopLevelRunSpec
    assert Launcher is TopLevelLauncher
    assert callable(run_smoke)
    assert callable(absolute_loss)
    assert callable(make_graph)
    assert callable(plot_from_results)
    assert parse_libsvm is package_parse_libsvm
    assert count_runs is package_count_runs


def test_flat_shell_modules_are_not_reintroduced() -> None:
    package_root = Path(__file__).resolve().parents[1] / "deco_experiments"
    shell_module_names = {
        "algorithms.py",
        "comparators.py",
        "compressors.py",
        "config.py",
        "diagnostics.py",
        "graphs.py",
        "launcher.py",
        "manifest.py",
        "metrics.py",
        "plotting.py",
        "potentials.py",
        "results.py",
        "seed.py",
        "text_models.py",
    }
    assert shell_module_names.isdisjoint({path.name for path in package_root.glob("*.py")})
