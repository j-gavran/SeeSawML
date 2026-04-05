import logging
import os

import hydra
import torch
from f9columnar.hdf5_dataloader import get_hdf5_dataloader
from f9columnar.utils.hdf5_dataloader_helpers import get_hdf5_metadata
from f9columnar.utils.helpers import dump_pickle
from omegaconf import DictConfig

from seesawml.signal.utils import get_classifier_labels
from seesawml.utils.helpers import get_hash_key, setup_analysis_dirs
from seesawml.utils.loggers import get_batch_progress, setup_logger


def calculate_weights(
    config: DictConfig,
    labels: dict[str, int],
    stage: str,
    dataset_kwargs: dict,
    dataloader_kwargs: dict,
    norm: bool = False,
    ess: bool = False,
    max_class_weight_ratio: float | None = None,
) -> dict[int, float]:
    inverse_labels = {v: k for k, v in labels.items()}

    step_size = dataloader_kwargs.pop("step_size", None)

    hdf5_dataloader, _, _ = get_hdf5_dataloader(
        name="classWeights",
        files=config.dataset_config.files,
        column_names=config.dataset_config.features,
        step_size=step_size,
        stage_split_piles=config.dataset_config.stage_split_piles,
        stage=stage,
        dataset_kwargs=dataset_kwargs,
        dataloader_kwargs=dataloader_kwargs,
    )

    progress = get_batch_progress()
    progress.start()
    bar = progress.add_task("Processing batches", total=None)

    counts = {label: 0 for label in labels.values()}
    if ess:
        sum_w = {label: 0.0 for label in labels.values()}
        sum_w2 = {label: 0.0 for label in labels.values()}

    for batch in hdf5_dataloader:
        ds_batch, _ = batch

        y = ds_batch["events"].y

        if y is None:
            raise RuntimeError("No labels found in the batch, cannot calculate class weights!")

        if ess:
            w = ds_batch["events"].w
            if w is None:
                raise RuntimeError("No weights found in the batch, cannot calculate effective sample size!")

        for label in labels.values():
            mask = y == label
            counts[label] += mask.sum().item()

            if ess:
                w_label = torch.abs(w[mask])
                sum_w[label] += w_label.sum().item()
                sum_w2[label] += (w_label**2).sum().item()

        progress.update(bar, advance=1)

    progress.stop()

    if ess:
        ess_counts = {}
        for label in labels.values():
            if sum_w2[label] > 0:
                ess_counts[label] = sum_w[label] ** 2 / sum_w2[label]
            else:
                ess_counts[label] = 0.0

    effective_counts = ess_counts if ess else counts
    total = sum(effective_counts.values())

    logging.info("Calculating class weights...")
    if ess:
        logging.info("Using effective sample size (ESS) for class weights.")

    logging.info("Counts per class:")
    for label in counts:
        raw = counts[label]
        eff = effective_counts[label]

        if ess:
            logging.info(f"  {inverse_labels[label]}: {raw} raw, {eff:.1f} ESS, {eff / total:.2%} of total ESS")
        else:
            logging.info(f"  {inverse_labels[label]}: {raw}, {raw / total:.2%} of total events")

    num_classes = len(effective_counts)
    logging.info(f"Total number of classes: {num_classes}.")

    if norm:
        inv_weights = {
            label: 1 / effective_counts[label] if effective_counts[label] > 0 else 0.0 for label in effective_counts
        }
        weight_sum = sum(inv_weights[label] * effective_counts[label] for label in effective_counts)
        class_weights = {label: (inv_weights[label] / weight_sum) for label in effective_counts}

        total_weight = sum(class_weights[label] * effective_counts[label] for label in effective_counts)
        if not abs(total_weight - 1.0) < 1e-6:
            logging.warning(f"Normalized class weights do not sum to 1.0, got {total_weight:.6f} instead.")
    else:
        class_weights = {
            label: total / (effective_counts[label] * num_classes) if effective_counts[label] > 0 else 0.0
            for label in effective_counts
        }

    if max_class_weight_ratio is not None:
        min_weight = min(class_weights.values())
        max_allowed = min_weight * max_class_weight_ratio
        for label in class_weights:
            if class_weights[label] > max_allowed:
                logging.info(
                    f"  Clipping {inverse_labels[label]} class weight from {class_weights[label]:.3f} to {max_allowed:.3f}"
                    f" (max ratio: {max_class_weight_ratio}x)"
                )
                class_weights[label] = max_allowed

    logging.info("Class weights:")
    for label, weight in class_weights.items():
        if norm:
            logging.info(f"  {inverse_labels[label]}: {weight:.3e}")
        else:
            logging.info(f"  {inverse_labels[label]}: {weight:.3f}")

    return class_weights


@hydra.main(
    config_path=os.path.join(os.environ["ANALYSIS_ML_CONFIG_DIR"], "signal"),
    config_name="training_config",
    version_base=None,
)
def main(config: DictConfig) -> None:
    setup_logger(config.min_logging_level)
    setup_analysis_dirs(config, verbose=False)

    classes = config.dataset_config.get("classes", None)

    if classes is None:
        raise ValueError("No classes defined in the dataset configuration.")

    metadata = get_hdf5_metadata(config.dataset_config.files, resolve_path=True)
    start_labels = metadata.get("labels", None)

    if start_labels is None:
        raise ValueError("No labels found in the metadata of the provided files!")

    dataset_kwargs = {}
    dataset_kwargs["max_label"] = max(start_labels.values())

    labels, remap_labels, _ = get_classifier_labels(classes, start_labels)

    dataset_kwargs["remap_labels"] = remap_labels

    dataloader_kwargs = dict(config.dataset_config.dataloader_kwargs)

    if dataloader_kwargs.get("batch_size", None) is not None:
        logging.warning("Batch size is set, consider setting it to null.")

    norm = config.dataset_config.get("norm_class_weights", False)
    if norm:
        logging.info("Normalizing class weights to sum to 1.")

    ess = config.dataset_config.get("use_ess", False)
    if ess:
        logging.info("Using effective sample size (ESS) for class weight calculation.")

    max_class_weight_ratio = config.dataset_config.get("max_class_weight_ratio", None)
    if max_class_weight_ratio is not None:
        logging.info(f"Clipping class weight ratio to max {max_class_weight_ratio}x.")

    stage_class_weights = {}
    for stage, stage_piles in config.dataset_config.stage_split_piles.items():
        if stage_piles == 0:
            logging.info(f"[yellow]Skipping {stage} dataset as no piles are assigned.[/yellow]")
            continue

        logging.info(f"[green]Starting dataloader for {stage} dataset...[/green]")
        class_weights = calculate_weights(
            config,
            labels,
            stage=stage,
            dataset_kwargs=dataset_kwargs,
            dataloader_kwargs=dataloader_kwargs,
            norm=norm,
            ess=ess,
            max_class_weight_ratio=max_class_weight_ratio,
        )
        stage_class_weights[stage] = class_weights

    class_weights_dir = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "class_weights")
    os.makedirs(class_weights_dir, exist_ok=True)

    class_weights_file_name = get_hash_key(config.dataset_config, to_hash=True)

    class_weights_file_path = os.path.join(class_weights_dir, f"{class_weights_file_name}.p")
    logging.info(f"Saving class weights to {class_weights_file_path}.")
    dump_pickle(class_weights_file_path, stage_class_weights)


if __name__ == "__main__":
    main()
