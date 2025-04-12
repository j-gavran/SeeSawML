import os
from typing import Callable

EXPORTED = {
    "ANALYSIS_DIR": "main analysis directory",
    "ANALYSIS_ML_NTUPLES_DIR": "Ntuples directory",
    "ANALYSIS_ML_CONFIG_DIR": "configuration from",
    "ANALYSIS_ML_DATA_DIR": "data from",
    "ANALYSIS_ML_RESULTS_DIR": "results directory",
    "ANALYSIS_ML_MODELS_DIR": "saved models directory",
    "ANALYSIS_ML_LOGS_DIR": "logs directory",
}


def ignore_failed(func: Callable) -> Callable:
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception:
            pass

    return wrapper


@ignore_failed
def print_motd() -> None:
    current_file_path = os.path.abspath(__file__)
    motd_file = os.path.join(os.path.dirname(current_file_path), "motd.txt")

    with open(motd_file, "r") as f:
        motd = f.read()

    print(motd)


@ignore_failed
def check_exported_paths() -> None:
    for variable, desc in EXPORTED.items():
        value = os.environ.get(variable, None)
        if value is None:
            print(f"{variable} is not set!")
        else:
            print(f"Using {desc}: {value}")


def main() -> None:
    print()
    print_motd()
    print("Exported paths:")
    check_exported_paths()


if __name__ == "__main__":
    main()
