import logging
import os
import re
from typing import Any

import hydra
import lightning as L
import torch
from f9columnar.hdf5_dataloader import FullWeightedBatchType, WeightedBatchType
from f9columnar.utils.hdf5_dataloader_helpers import get_hdf5_columns
from f9columnar.utils.helpers import load_pickle
from lightning.pytorch import seed_everything
from omegaconf import DictConfig, open_dict
from torch.utils.data import DataLoader

from seesawml.models.calibration import Calibrator, get_calibration_wrapper
from seesawml.models.nn_modules import BaseLightningModule
from seesawml.signal.training.sig_bkg_trainer import get_signal_data_module, load_sig_bkg_model
from seesawml.utils.batches import FlatBatchHandler, JaggedBatchHandler
from seesawml.utils.helpers import get_hash_key, setup_analysis_dirs
from seesawml.utils.loggers import get_batch_progress, setup_logger

_flat_handler = FlatBatchHandler()
_jagged_handler = JaggedBatchHandler()

_FOCAL_METHODS = {"focal", "focal_temperature"}

_DEFAULT_FOCAL_GAMMA: float = 2.0


def _get_flat_batch(
    batch: WeightedBatchType,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    unpacked = _flat_handler.unpack(batch)

    X, y = unpacked.X.to(device), unpacked.y.to(device)
    mc_weights = unpacked.w.to(device) if unpacked.w is not None else None

    return X, y, mc_weights


def _get_jagged_batch(
    batch: FullWeightedBatchType, device: torch.device
) -> tuple[
    torch.Tensor,
    list[torch.Tensor],
    dict[str, Any],
    torch.Tensor,
    torch.Tensor | None,
]:
    _, reports = batch

    events = _jagged_handler.unpack(batch, "events")
    if events.y is None:
        raise RuntimeError("'events' dataset must provide y for calibration!")

    if reports["is_varlen"]:
        varlen = _jagged_handler.prepare_varlen_inputs(batch)
        X_events = varlen.X_events.to(device)
        Xs = [x.to(device) for x in varlen.Xs]
        type_tensors: list[torch.Tensor | None] | None = (
            [t.to(device) if t is not None else None for t in varlen.type_tensors]
            if varlen.type_tensors is not None
            else None
        )
        model_kwargs: dict[str, list[torch.Tensor | None] | torch.Tensor | int | None] = {
            "type_tensors": type_tensors,
            "culens": varlen.culens.to(device),
            "culens_perm": varlen.culens_perm.to(device),
            "max_len": varlen.max_len,
        }
    else:
        padded = _jagged_handler.prepare_padded_inputs(batch)
        X_events = padded.X_events.to(device)
        Xs = [x.to(device) for x in padded.Xs]
        type_tensors = (
            [t.to(device) if t is not None else None for t in padded.type_tensors]
            if padded.type_tensors is not None
            else None
        )
        model_kwargs = {"type_tensors": type_tensors}

    y = events.y.to(device)
    mc_weights = events.w.to(device) if events.w is not None else None

    return X_events, Xs, model_kwargs, y, mc_weights


def _get_class_weights(dataset_conf: DictConfig) -> dict[int, float]:
    classes = dataset_conf.get("classes", None)
    if classes is None:
        raise ValueError("No classes defined in the dataset configuration for class weights.")

    class_weights_dir = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "class_weights")

    class_weights_file_name = get_hash_key(dataset_conf, to_hash=True)

    logging.info("Loading class weights.")
    try:
        class_weights = load_pickle(os.path.join(class_weights_dir, f"{class_weights_file_name}.p"))
    except FileNotFoundError:
        logging.exception(
            f"Class weights file not found in {class_weights_dir}. Please run calculate_class_weights first."
        )
        raise FileNotFoundError("Could not load class weights.")

    return class_weights["calib"]


def _combine_weights(
    mc_weights: torch.Tensor | None,
    class_weights_t: torch.Tensor | None,
    use_mc_weights: bool,
) -> torch.Tensor | None:
    """Combine MC weights and class weights into a single per-sample weight tensor.

    MC weights use ``abs(w)`` to match the training loss convention
    (negative weights from subtracted backgrounds still contribute positively).
    """
    mc_w = torch.abs(mc_weights) if use_mc_weights and mc_weights is not None else None
    if mc_w is not None and class_weights_t is not None:
        return mc_w * class_weights_t
    return mc_w if mc_w is not None else class_weights_t


def _fit_calibrator_iterative(
    train_dl: DataLoader,
    logits_model: torch.nn.Module,
    calibrator: Calibrator,
    events_only: bool,
    device: torch.device,
    class_weights: dict[int, float] | None = None,
    use_mc_weights: bool = False,
) -> tuple[dict[str, torch.Tensor], tuple[float, float]]:
    params_lst = []

    progress = get_batch_progress()
    progress.start()
    bar = progress.add_task("Processing batches", total=None)

    for dl_batch in train_dl:
        if events_only:
            X, y, mc_weights = _get_flat_batch(dl_batch, device)
            with torch.no_grad():
                logits = logits_model(X)
        else:
            X_events, Xs, model_kwargs, y, mc_weights = _get_jagged_batch(dl_batch, device)
            with torch.no_grad():
                logits = logits_model(X_events, Xs, **model_kwargs)

        class_weights_t: torch.Tensor | None = None
        if class_weights is not None:
            class_weights_t = torch.zeros_like(y, dtype=logits.dtype)
            for class_label, class_weight in class_weights.items():
                class_weights_t[y == class_label] = class_weight

        combined = _combine_weights(mc_weights, class_weights_t, use_mc_weights)

        perm = torch.randperm(logits.size(0), device=device)
        logits, y = logits[perm], y[perm]
        if combined is not None:
            combined = combined[perm]

        calibrator.fit(logits, y, combined)
        params_lst.append((calibrator.params(), calibrator.ece_score()))

        progress.update(bar, advance=1)

    progress.stop()

    return _parse_params_lst(params_lst)


def _parse_params_lst(
    params_lst: list[tuple[dict[str, torch.Tensor], tuple[float, float]]],
) -> tuple[dict[str, torch.Tensor], tuple[float, float]]:
    acc_params: dict[str, list[torch.Tensor]] = {}
    acc_ece: dict[str, list[float]] = {"before": [], "after": []}

    for params, ece in params_lst:
        for k, v in params.items():
            if k not in acc_params:
                acc_params[k] = []
            acc_params[k].append(v)

        acc_ece["before"].append(ece[0])
        acc_ece["after"].append(ece[1])

    stacked_params: dict[str, torch.Tensor] = {}
    for k, v_lst in acc_params.items():
        stacked_params[k] = torch.stack(v_lst, dim=0)

    final_params: dict[str, torch.Tensor] = {}
    for k, v in stacked_params.items():
        final_params[k] = torch.mean(v, dim=0)

    ece_before_tensor = torch.tensor(acc_ece["before"])
    ece_after_tensor = torch.tensor(acc_ece["after"])

    mean_ece_before = torch.mean(ece_before_tensor).item()
    mean_ece_after = torch.mean(ece_after_tensor).item()

    return final_params, (mean_ece_before, mean_ece_after)


def _fit_calibrator_all(
    train_dl: DataLoader,
    logits_model: torch.nn.Module,
    calibrator: Calibrator,
    events_only: bool,
    device: torch.device,
    class_weights: dict[int, float] | None = None,
    use_mc_weights: bool = False,
) -> tuple[dict[str, torch.Tensor], tuple[float, float]]:
    logits_all: list[torch.Tensor] = []
    y_all: list[torch.Tensor] = []
    weights_all: list[torch.Tensor] = []

    progress = get_batch_progress()
    progress.start()
    bar = progress.add_task("Processing batches", total=None)

    for dl_batch in train_dl:
        if events_only:
            X, y, mc_weights = _get_flat_batch(dl_batch, device)
            with torch.no_grad():
                logits = logits_model(X)
        else:
            X, Xs, model_kwargs, y, mc_weights = _get_jagged_batch(dl_batch, device)
            with torch.no_grad():
                logits = logits_model(X, Xs, **model_kwargs)

        logits_all.append(logits)
        y_all.append(y)

        class_weights_t: torch.Tensor | None = None
        if class_weights is not None:
            class_weights_t = torch.zeros_like(y, dtype=logits.dtype)
            for class_label, class_weight in class_weights.items():
                class_weights_t[y == class_label] = class_weight

        combined = _combine_weights(mc_weights, class_weights_t, use_mc_weights)
        if combined is not None:
            weights_all.append(combined)

        progress.update(bar, advance=1)

    progress.stop()

    logits_all_tensor = torch.cat(logits_all, dim=0)
    y_all_tensor = torch.cat(y_all, dim=0)

    combined_all: torch.Tensor | None = None
    if weights_all:
        combined_all = torch.cat(weights_all, dim=0)

    perm = torch.randperm(logits_all_tensor.size(0), device=device)
    logits_all_tensor, y_all_tensor = logits_all_tensor[perm], y_all_tensor[perm]

    if combined_all is not None:
        combined_all = combined_all[perm]

    calibrator.fit(logits_all_tensor, y_all_tensor, combined_all)

    return calibrator.params(), calibrator.ece_score()


def _resolve_focal_gamma(calib_config: DictConfig, model_config: DictConfig) -> float:
    """Resolve the focal-loss ``gamma`` to use for focal calibration.

    Priority: ``calibration_config.gamma`` (explicit user override) →
    ``training_config.loss.loss_params.gamma`` (value used during training) →
    :data:`_DEFAULT_FOCAL_GAMMA` (matches the wrapper class default). Resolving
    from the training config is the common case and means the user does not
    have to restate gamma in the calibration block.
    """
    calib_gamma = calib_config.get("gamma", None)
    if calib_gamma is not None:
        return float(calib_gamma)

    loss_cfg = model_config.training_config.get("loss", None)
    if loss_cfg is None or isinstance(loss_cfg, str):
        return _DEFAULT_FOCAL_GAMMA

    loss_params = loss_cfg.get("loss_params", None) or {}
    loss_gamma = loss_params.get("gamma", None) if hasattr(loss_params, "get") else None
    if loss_gamma is not None:
        return float(loss_gamma)

    return _DEFAULT_FOCAL_GAMMA


def fit_calibrator(
    dm: L.LightningDataModule,
    module: BaseLightningModule,
    calib_config: DictConfig,
    dataset_config: DictConfig,
    events_only: bool = True,
    device: torch.device = torch.device("cpu"),
    is_multiclass: bool = True,
    gamma: float | None = None,
) -> dict[str, torch.Tensor]:
    calib_params_cfg = dict(calib_config.get("calibration_params", {}) or {})
    # ``gamma`` is passed as a first-class kwarg to Calibrator; strip it from the
    # nested calibration_params block in case the user put it there too.
    calib_params_cfg.pop("gamma", None)

    calibrator_kwargs: dict[str, Any] = dict(calib_params_cfg)
    if calib_config.method in _FOCAL_METHODS:
        if gamma is None:
            raise ValueError(f"fit_calibrator requires a non-null gamma for method '{calib_config.method}'.")
        calibrator_kwargs["gamma"] = gamma

    calibrator = Calibrator(calib_config.method, is_binary=not is_multiclass, **calibrator_kwargs)

    logits_model = module.model.eval()
    train_dl = dm.train_dataloader()

    if dataset_config.get("use_class_weights", False):
        class_weights = _get_class_weights(dataset_config)
    else:
        class_weights = None

    use_mc_weights = dataset_config.get("use_mc_weights", False)
    if use_mc_weights:
        logging.info("Calibration will use MC weights (matching training loss weighting).")

    if calib_config.get("fit_all", False):
        params = _fit_calibrator_all(
            train_dl,
            logits_model,
            calibrator,
            events_only,
            device,
            class_weights,
            use_mc_weights,
        )
    else:
        params = _fit_calibrator_iterative(
            train_dl,
            logits_model,
            calibrator,
            events_only,
            device,
            class_weights,
            use_mc_weights,
        )

    calib_params, ece_score = params

    logging.info(f"Calibration ECE before: {ece_score[0]:.6f}, after: {ece_score[1]:.6f}")

    for k, v in calib_params.items():
        logging.info(f"Calibrator parameter {k}: {v}")

    return calib_params


def calibrate_model(config: DictConfig) -> None:
    setup_analysis_dirs(config)

    dataset_config, model_config = config.dataset_config, config.model_config

    if model_config.get("calibration_config", None) is None:
        raise ValueError("Provide a calibration_config in the model configuration for calibration!")

    calib_config = model_config.calibration_config

    logging.info(f"Using {calib_config.method} calibration method.")

    if dataset_config.dataloader_kwargs.batch_size is not None:
        logging.info("Setting batch size to None for calibration data loader.")
        with open_dict(dataset_config):
            dataset_config.dataloader_kwargs.batch_size = None

    model_name = model_config.name
    if model_name != "sigBkgClassifier":
        raise NotImplementedError(f"Model {model_name} not implemented!")

    columns_dct = get_hdf5_columns(dataset_config.files, resolve_path=True)
    events_only = not any(
        c in dataset_config.features and dataset_name != "events"
        for dataset_name, columns in columns_dct.items()
        for c in columns
    )

    classes = dataset_config.get("classes", None)
    if classes is not None and len(classes) > 2:
        logging.info("[yellow]Detected multiclass classification problem.")
        is_multiclass = True
    else:
        logging.info("[yellow]Detected binary classification problem.")
        is_multiclass = False

    stage_split_piles = dataset_config.stage_split_piles
    if "calib" not in stage_split_piles:
        raise ValueError("No 'calib' split found in dataset configuration for calibration!")

    load_checkpoint = model_config.load_checkpoint
    if load_checkpoint is None:
        raise ValueError("No checkpoint specified for loading the pre-trained model!")

    if "_calib.ckpt" in load_checkpoint:
        raise ValueError("The specified checkpoint is already a calibrated model!")

    model_save_file = os.path.join(model_config.training_config.model_save_path, load_checkpoint)

    if not model_save_file.endswith(".ckpt"):
        raise ValueError(f"Checkpoint {load_checkpoint} does not have a valid .ckpt extension!")

    if not os.path.exists(model_save_file):
        raise FileNotFoundError(f"Checkpoint file {model_save_file} not found!")

    match = re.match(r"^(.*?)_(epoch|last)", os.path.basename(load_checkpoint))
    if match:
        run_name = match.group(1)
    else:
        raise ValueError(f"Could not extract run name from checkpoint filename: {load_checkpoint}")

    dm = get_signal_data_module(
        dataset_conf=dataset_config,
        dataset_name=dataset_config.name,
        model_conf=model_config,
        run_name=run_name,
        events_only=events_only,
        is_calibration=True,
    )

    pretrained_module, _ = load_sig_bkg_model(config, events_only=events_only, disable_compile=True)

    accelerator = config.experiment_config.accelerator

    if accelerator == "gpu":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(accelerator)

    set_temperature = calib_config.get("set_temperature", None)

    # Resolve focal-loss gamma exactly once — needed by both the "fit" path
    # (fit_calibrator → Calibrator) and the "set_temperature shortcut" path
    # (we construct calib_params by hand and still need gamma for the wrapper).
    focal_gamma: float | None = None
    if calib_config.method in _FOCAL_METHODS:
        focal_gamma = _resolve_focal_gamma(calib_config, model_config)
        logging.info(f"Focal calibration: using gamma = {focal_gamma}")

    if set_temperature is None:
        calib_params = fit_calibrator(
            dm,
            pretrained_module,
            calib_config,
            config.dataset_config,
            events_only=events_only,
            device=device,
            is_multiclass=is_multiclass,
            gamma=focal_gamma,
        )
    else:
        if calib_config.method not in ("temperature", "focal_temperature"):
            raise ValueError(
                "Temperature setting (set_temperature) can only be used with the 'temperature' or "
                f"'focal_temperature' calibration methods, got '{calib_config.method}'."
            )

        logging.info(f"Setting temperature to {set_temperature}.")
        calib_params = {"temperature": torch.tensor(float(set_temperature), device=device)}
        if calib_config.method == "focal_temperature":
            assert focal_gamma is not None
            calib_params["gamma"] = torch.tensor(focal_gamma, dtype=torch.float32, device=device)

    calib_wrapper = get_calibration_wrapper(calib_config.method, events_only)
    calib_model = calib_wrapper(pretrained_module.model, **calib_params)

    hyper_params = torch.load(model_save_file, map_location="cpu", weights_only=False)["hyper_parameters"]

    calib_model_saved_file = model_save_file.replace(".ckpt", "_calib.ckpt")

    logging.info(f"Saving calibrated model to {calib_model_saved_file}")
    torch.save(
        {
            "state_dict": calib_model.state_dict(),
            "hyper_parameters": hyper_params,
        },
        calib_model_saved_file,
    )


@hydra.main(
    config_path=os.path.join(os.environ["ANALYSIS_ML_CONFIG_DIR"], "signal"),
    config_name="training_config",
    version_base=None,
)
def main(config: DictConfig) -> None:
    setup_logger(config.min_logging_level)

    seed_everything(config.experiment_config.seed, workers=True)

    calibrate_model(config)


if __name__ == "__main__":
    main()
