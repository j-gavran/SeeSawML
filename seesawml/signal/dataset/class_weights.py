import logging
import os
from dataclasses import dataclass
from typing import Any

import hydra
from f9columnar.hdf5_dataloader import get_hdf5_dataloader
from f9columnar.utils.hdf5_dataloader_helpers import get_hdf5_metadata
from f9columnar.utils.helpers import dump_pickle
from omegaconf import DictConfig

from seesawml.signal.utils import get_classifier_labels
from seesawml.utils.helpers import get_hash_key, setup_analysis_dirs
from seesawml.utils.loggers import get_batch_progress, setup_logger


@dataclass
class ClassWeightsMC:
    sum_w: dict[int, float]
    sum_w2: dict[int, float]
    total_w: float
    counts: dict[int, int]
    inverse_labels: dict[int, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "sum_w": self.sum_w,
            "sum_w2": self.sum_w2,
            "total_w": self.total_w,
            "counts": self.counts,
            "inverse_labels": self.inverse_labels,
        }


def calculate_weights(
    config: DictConfig,
    labels: dict[str, int],
    stage: str,
    dataset_kwargs: dict[str, Any],
    dataloader_kwargs: dict[str, Any],
    norm: bool = False,
    max_class_weight_ratio: float | None = None,
) -> tuple[dict[int, float], ClassWeightsMC]:
    inverse_labels = {v: k for k, v in labels.items()}

    local_dataloader_kwargs = dict(dataloader_kwargs)
    step_size = local_dataloader_kwargs.pop("step_size", None)

    hdf5_dataloader, _, _ = get_hdf5_dataloader(
        name="classWeights",
        files=config.dataset_config.files,
        column_names=config.dataset_config.features,
        step_size=step_size,
        stage_split_piles=config.dataset_config.stage_split_piles,
        stage=stage,
        dataset_kwargs=dataset_kwargs,
        dataloader_kwargs=local_dataloader_kwargs,
    )

    progress = get_batch_progress()
    progress.start()
    bar = progress.add_task("Processing batches", total=None)

    counts = {label: 0 for label in labels.values()}
    sum_w = {label: 0.0 for label in labels.values()}
    sum_w2 = {label: 0.0 for label in labels.values()}

    for batch in hdf5_dataloader:
        ds_batch, _ = batch

        y = ds_batch["events"].y
        if y is None:
            raise RuntimeError("No labels found in the batch, cannot calculate class weights!")

        w = ds_batch["events"].w
        if w is None:
            raise RuntimeError("No weights found in the batch, cannot calculate class weights!")

        for label in labels.values():
            mask = y == label
            counts[label] += mask.sum().item()

            w_label = w[mask]
            sum_w[label] += w_label.sum().item()
            sum_w2[label] += (w_label**2).sum().item()

        progress.update(bar, advance=1)

    progress.stop()

    total = sum(counts.values())

    logging.info("Calculating class weights...")

    logging.info("Counts per class:")
    for label in counts:
        raw = counts[label]
        logging.info(f"  {inverse_labels[label]}: {raw}, {raw / total:.2%} of total events")

    num_classes = len(counts)
    logging.info(f"Total number of classes: {num_classes}.")

    if norm:
        inv_weights = {label: 1 / counts[label] if counts[label] > 0 else 0.0 for label in counts}
        weight_sum = sum(inv_weights[label] * counts[label] for label in counts)
        class_weights = {label: (inv_weights[label] / weight_sum) for label in counts}

        total_weight = sum(class_weights[label] * counts[label] for label in counts)
        if not abs(total_weight - 1.0) < 1e-6:
            logging.warning(f"Normalized class weights do not sum to 1.0, got {total_weight:.6f} instead.")
    else:
        class_weights = {label: total / (counts[label] * num_classes) if counts[label] > 0 else 0.0 for label in counts}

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

    logging.info("MC sum of weights:")
    for label, weight in sum_w.items():
        logging.info(f"  {inverse_labels[label]}: {weight:.3f} ({counts[label]} events)")

    total_w = sum(w for label, w in sum_w.items() if inverse_labels[label] != "data")
    logging.info(f"Total MC weight: {total_w:.3f} ({total} events)")

    mc_weights = ClassWeightsMC(
        sum_w=sum_w,
        sum_w2=sum_w2,
        total_w=total_w,
        counts=counts,
        inverse_labels=inverse_labels,
    )

    return class_weights, mc_weights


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

    max_class_weight_ratio = config.dataset_config.get("max_class_weight_ratio", None)
    if max_class_weight_ratio is not None:
        logging.info(f"Clipping class weight ratio to max {max_class_weight_ratio}x.")

    stage_class_weights = {}
    stage_mc_weights = {}
    for stage, stage_piles in config.dataset_config.stage_split_piles.items():
        if stage_piles == 0:
            logging.info(f"[yellow]Skipping {stage} dataset as no piles are assigned.[/yellow]")
            continue

        logging.info(f"[green]Starting dataloader for {stage} dataset...[/green]")
        class_weights, mc_weights = calculate_weights(
            config,
            labels,
            stage=stage,
            dataset_kwargs=dataset_kwargs,
            dataloader_kwargs=dataloader_kwargs,
            norm=norm,
            max_class_weight_ratio=max_class_weight_ratio,
        )
        stage_class_weights[stage] = class_weights
        stage_mc_weights[stage] = mc_weights.to_dict()

    weights_file_name = get_hash_key(config.dataset_config, to_hash=True)

    class_weights_dir = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "class_weights")
    os.makedirs(class_weights_dir, exist_ok=True)
    class_weights_file_path = os.path.join(class_weights_dir, f"{weights_file_name}.p")

    logging.info(f"Saving class weights to {class_weights_file_path}.")
    dump_pickle(class_weights_file_path, stage_class_weights)

    mc_weights_dir = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "mc_class_weights")
    os.makedirs(mc_weights_dir, exist_ok=True)
    mc_weights_file_path = os.path.join(mc_weights_dir, f"{weights_file_name}.p")

    logging.info(f"Saving MC class weights to {mc_weights_file_path}.")
    dump_pickle(mc_weights_file_path, stage_mc_weights)


if __name__ == "__main__":
    main()
