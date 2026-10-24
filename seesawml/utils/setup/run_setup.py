import os
import platform
import shlex
from pathlib import Path

from rich import box
from rich.console import Console
from rich.table import Table
from rich.text import Text

console = Console()

EXPORTED = {
    "ANALYSIS_ML_OUTPUT_DIR": "Output",
    "ANALYSIS_ML_CONFIG_DIR": "Configuration",
    "ANALYSIS_ML_DATA_DIR": "Data",
    "ANALYSIS_ML_RESULTS_DIR": "Results",
    "ANALYSIS_ML_MODELS_DIR": "Saved models",
    "ANALYSIS_ML_LOGS_DIR": "Logs",
    "ANALYSIS_ML_NTUPLES_DIR": "Ntuples",
    "ANALYSIS_ML_USE_TMP": "Use /tmp for file staging",
    "ANALYSIS_ML_PYTHON": "Python version",
    "ANALYSIS_ML_TORCH": "PyTorch installation",
    "ANALYSIS_COLUMNAR_DEV": "Columnar analysis utils",
    "ANALYSIS_PLUGIN_DIRS": "Local plugins",
}

OPTIONAL = {
    "ANALYSIS_ML_DATA_DIR",
    "ANALYSIS_ML_NTUPLES_DIR",
    "ANALYSIS_ML_USE_TMP",
    "ANALYSIS_ML_PYTHON",
    "ANALYSIS_ML_TORCH",
    "ANALYSIS_COLUMNAR_DEV",
    "ANALYSIS_PLUGIN_DIRS",
}

CREATED = {
    "ANALYSIS_ML_CONFIG_DIR",
    "ANALYSIS_ML_DATA_DIR",
    "ANALYSIS_ML_RESULTS_DIR",
    "ANALYSIS_ML_MODELS_DIR",
    "ANALYSIS_ML_LOGS_DIR",
}

FORWARDED = {
    "PYTORCH_CUDA_ALLOC_CONF": "CUDA caching allocator options",
}


def forwarded_exports() -> list[str]:
    """`export NAME=value` lines for every `FORWARDED` variable set in this shell."""
    lines = []
    for name in sorted(FORWARDED):
        value = os.environ.get(name)
        if value:
            lines.append(f"export {name}={shlex.quote(value)}")

    return lines


def plugin_dirs() -> list[str]:
    """The local plugin projects of `ANALYSIS_PLUGIN_DIRS`, which a batch job installs next to SeeSawML."""
    return os.environ.get("ANALYSIS_PLUGIN_DIRS", "").split()


def print_motd() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    motd_file = repo_root / "docker" / "motd.txt"

    if motd_file.exists():
        motd = motd_file.read_text().rstrip()
        console.print(Text(motd))

    console.print()
    console.print("[bold]Documentation:[/bold] https://seesawml.docs.cern.ch/")
    console.print("[bold]Repository:[/bold] https://gitlab.cern.ch/ijs-f9-ljubljana/SeeSawML")
    console.print()


def check_exported_paths() -> None:
    table = Table(
        title="",
        box=box.SIMPLE_HEAVY,
        show_edge=False,
        header_style="bold cyan",
    )

    table.add_column("Variable", style="bold")
    table.add_column("Description")
    table.add_column("Path / Status")

    for variable, desc in EXPORTED.items():
        value = os.environ.get(variable)

        if variable in OPTIONAL:
            opt = True
        else:
            opt = False

        if value is None:
            table.add_row(variable, desc, "[red]Not set[/red]" if not opt else "[yellow]Not set (optional)[/yellow]")
        else:
            table.add_row(variable, desc, f"[green]{value}[/green]")

    for variable, desc in sorted(FORWARDED.items()):
        value = os.environ.get(variable)
        if value:
            table.add_row(variable, desc, f"[green]{value}[/green]")

    console.print(table)


def create_exported_dirs() -> None:
    for variable in CREATED:
        path = os.environ.get(variable)
        if path:
            Path(path).mkdir(parents=True, exist_ok=True)


def check_python() -> None:
    console.print(
        f"[bold]Python[/bold]  {platform.python_version()}",
        style="cyan",
    )


def check_pytorch() -> None:
    console.print("[bold]PyTorch[/bold]", style="cyan")

    try:
        import torch
    except ImportError:
        console.print("  [red]Not installed[/red]")
        return None

    console.print(f"  Version: [green]{torch.__version__}[/green]")

    if torch.cuda.is_available():
        console.print(f"  CUDA:    [green]{torch.version.cuda}[/green]")
        console.print(f"  GPU:     [green]{torch.cuda.get_device_name()}[/green]")
    else:
        console.print("  CUDA:    [yellow]Not available[/yellow]")


def main() -> None:
    console.print()
    print_motd()
    check_exported_paths()
    create_exported_dirs()
    console.print()
    check_python()
    check_pytorch()
    console.print()


if __name__ == "__main__":
    main()
