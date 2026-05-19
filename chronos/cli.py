"""Command-line interface for Chronos.

Exposed as the ``chronos`` console script via :file:`setup.py`. Use it to run
any of the bundled experiments without invoking ``python experiments/...``
manually.

Examples::

    chronos quickstart
    chronos cartpole --algorithms bang_bang pid --seeds 5
    chronos abr      --algorithm hyb --datasets oboe puffer
    chronos schedule --algorithm sjf --seeds 3
    chronos ablation --datasets oboe puffer --seeds 3
    chronos test                                       # run pytest suite
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import List, Optional

try:
    import typer
except ImportError:  # pragma: no cover
    sys.stderr.write(
        "The 'typer' package is required for the chronos CLI. "
        "Install it with: pip install typer\n"
    )
    raise

app = typer.Typer(
    add_completion=False,
    help="Chronos: Causal Inference Framework for Control Algorithm Improvement.",
)


# ---------------------------------------------------------------------- #
def _repo_root() -> Path:
    """Project root (the directory containing the ``experiments`` folder)."""
    return Path(__file__).resolve().parent.parent


def _run_python(rel_script: str, args: List[str]) -> None:
    """Invoke a bundled script as a subprocess and surface its exit code."""
    cmd = [sys.executable, str(_repo_root() / rel_script), *args]
    typer.echo(f"$ {' '.join(cmd)}\n")
    rc = subprocess.call(cmd)
    raise typer.Exit(code=rc)


# ---------------------------------------------------------------------- #
@app.command()
def quickstart() -> None:
    """Run the 1-minute CartPole demo (``examples/quickstart.py``)."""
    _run_python("examples/quickstart.py", [])


@app.command()
def cartpole(
    algorithms: List[str] = typer.Option(
        ["bang_bang", "pid", "lqr"],
        "--algorithms", "-a",
        help="Algorithms to evaluate (registered names).",
    ),
    seeds: int = typer.Option(5, help="Number of random seeds per algorithm."),
    episodes: int = typer.Option(20, help="Episodes per seed."),
) -> None:
    """CartPole experiments (paper §5 / §6)."""
    args = ["--algorithms", *algorithms, "--seeds", str(seeds), "--episodes", str(episodes)]
    _run_python("experiments/run_cartpole.py", args)


@app.command()
def abr(
    algorithm: str = typer.Option("hyb", help="ABR algorithm."),
    datasets: List[str] = typer.Option(
        ["oboe", "fcc", "3g", "puffer"], "--datasets", "-d",
    ),
    seeds: int = typer.Option(5, help="Number of random seeds."),
) -> None:
    """Adaptive bitrate experiments (paper §5)."""
    args = ["--algorithm", algorithm, "--datasets", *datasets, "--seeds", str(seeds)]
    _run_python("experiments/run_abr.py", args)


@app.command()
def schedule(
    algorithm: str = typer.Option("sjf", help="Scheduling policy."),
    seeds: int = typer.Option(5, help="Number of random seeds."),
) -> None:
    """Spark TPC-H scheduling experiments (paper §5)."""
    args = ["--algorithm", algorithm, "--seeds", str(seeds)]
    _run_python("experiments/run_scheduling.py", args)


@app.command()
def ablation(
    datasets: List[str] = typer.Option(["oboe", "puffer"], "--datasets", "-d"),
    seeds: int = typer.Option(3, help="Number of random seeds per cell."),
    llm: str = typer.Option(
        "mock", help="LLM back-end: mock | anthropic | openai | auto.",
    ),
) -> None:
    """Reproduce Table 5 (HYB ablation across -Sem, -Str, -Beh, -Val)."""
    args = ["--datasets", *datasets, "--seeds", str(seeds), "--llm", llm]
    _run_python("experiments/run_ablation.py", args)


@app.command()
def test() -> None:
    """Run the pytest suite."""
    rc = subprocess.call([sys.executable, "-m", "pytest", str(_repo_root() / "tests"), "-v"])
    raise typer.Exit(code=rc)


@app.command()
def version() -> None:
    """Print the Chronos version string."""
    from chronos import __version__
    typer.echo(__version__)


# ---------------------------------------------------------------------- #
if __name__ == "__main__":
    app()
