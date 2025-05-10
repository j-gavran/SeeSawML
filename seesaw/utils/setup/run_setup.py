import os
import socket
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


@ignore_failed
def create_exported_dirs() -> None:
    for variable, desc in EXPORTED.items():
        path = os.environ.get(variable)
        if path:
            try:
                os.makedirs(path, exist_ok=True)
            except Exception as e:
                print(f"{desc}: {path} does not exist yet and failed to create it: {e}")


def is_lxplus():
    hostname = socket.gethostname()
    return "lxplus" in hostname


@ignore_failed
def check_pytorch() -> None:
    print("Checking PyTorch installation...")

    try:
        import torch
    except ImportError:
        print("Failed to import PyTorch!")
        raise ImportError

    print(f"Using PyTorch: {torch.__version__}")

    if torch.cuda.is_available():
        print(f"Found GPU: {torch.cuda.get_device_name()}")
    else:
        print("No GPU detected.")


@ignore_failed
def check_python() -> None:
    import platform

    print(f"Using Python: {platform.python_version()}")


def main() -> None:
    print()
    print_motd()
    check_exported_paths()
    create_exported_dirs()
    check_python()

    if is_lxplus():
        print("Running on lxplus...")
        print("To submit jobs with condor, use `condor_ml_sub <condor_args> -c <command> -a <command_args>`")
    else:
        check_pytorch()


if __name__ == "__main__":
    main()
