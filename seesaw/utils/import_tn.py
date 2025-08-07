import os
import sys
from pathlib import Path


def import_from_source_file(module_name: str, file_path: str) -> object:
    """Import a source file as a module: https://python-forum.io/thread-41005.html.

    Parameters
    ----------
    module_name : str
        The qualified name of the module to be imported.
    file_path : str
        The path to the file containing the module's code.

    Note
    ----
    If a module with that name already exists in sys.modules, nothing is done and the existing module is returned. This
    function does not attempt to import the parent module nor to insert it in sys.modules.

    """
    try:
        return sys.modules[module_name]
    except KeyError:
        pass

    # from a recipe in importlib.machinery's documentation
    import importlib.util

    if Path(file_path).is_dir():
        file_path = str(Path(file_path) / "__init__.py")

    spec = importlib.util.spec_from_file_location(module_name, file_path)

    if spec is None:
        raise ImportError("Cannot get module spec from file location", file_path)

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)  # type: ignore

    return module


def import_tnanalysis() -> object:
    analysis_name, analysis_dir = os.environ["ANALYSIS_REPOSITORY_NAME"], os.environ["ANALYSIS_DIR"]

    tnanalysis = import_from_source_file(
        module_name="tnanalysis",
        file_path=f"{analysis_dir}/{analysis_name}/modules/TNAnalysis/python/tnanalysis",
    )

    return tnanalysis
