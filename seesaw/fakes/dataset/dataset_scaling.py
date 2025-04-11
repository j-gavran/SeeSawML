import copy
import logging
import os
from typing import Any

import hydra
import numpy as np
from omegaconf import DictConfig, open_dict
from torch import multiprocessing
from torch.utils.data import DataLoader
from tqdm import tqdm

from seesaw.dataset_utils.dataset_scaling import FeatureScalingClosure, scale_dataset
from seesaw.dataset_utils.dual_dataset import IteratorReturnType
from seesaw.dataset_utils.scalers import CategoricalFeatureScaler, NumericalFeatureScaler
from seesaw.fakes.dataset.hdf5_dataloader import FakesSeesawHdf5IterableDataset
from seesaw.utils.helpers import setup_analysis_dirs
from seesaw.utils.loggers import setup_logger


def X_collate_fn(batch: IteratorReturnType) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    return batch[0][0].numpy(), batch[0][1].numpy(), batch[0][2].numpy(), batch[1]


def scale_fakes_seesaw_dataset(
    dataset_config: DictConfig,
    dataloader_config: DictConfig,
    numer_feature_scaler: NumericalFeatureScaler | None = None,
    categ_feature_scaler: CategoricalFeatureScaler | None = None,
    feature_closure: FeatureScalingClosure | None = None,
) -> None:
    if dataset_config.num_workers == -1:
        num_workers = multiprocessing.cpu_count()
    else:
        num_workers = dataset_config.num_workers

    dataset_kwargs: dict[Any, Any] = {
        "use_data": True,
        "use_mc": True,
        "use_loose": True,
        "use_tight": True,
    }

    dataset_kwargs = dict(dataset_config.dataset_kwargs) | dataset_kwargs

    column_names, categ_columns = dataset_config.column_names, dataset_config.get("categ_columns", [])

    numer_columns = []
    for column_name in column_names:
        if column_name.endswith("_type") or column_name == "weights":
            continue
        elif column_name in categ_columns:
            continue
        else:
            numer_columns.append(column_name)

    hdf5_dataset = FakesSeesawHdf5IterableDataset(
        "seesawDatasetScaling",
        files=dataset_config.files,
        num_workers=num_workers,
        batch_size=np.inf if dataloader_config.batch_size is None else dataloader_config.batch_size,  # type: ignore
        split_n_piles=None,
        column_names=column_names,
        column_names_rescale=dataset_config.column_names_rescale,
        categ_columns=categ_columns,
        dataset_kwargs=dataset_kwargs,
    )

    dataloader_config = copy.deepcopy(dataloader_config)
    with open_dict(dataloader_config):
        dataloader_config.batch_size = None

    hdf5_dataloader = DataLoader(  # type: ignore
        hdf5_dataset,
        num_workers=num_workers,
        collate_fn=X_collate_fn,  # type: ignore
        **dataloader_config,
    )

    p_bar, total = tqdm(desc="Feature scaling", leave=False), 0
    w_p_data, w_m_data, w_p_mc, w_m_mc = 0, 0, 0, 0
    break_fit = False

    for batch in hdf5_dataloader:
        X, y, w, reports = batch

        numer_column_idx, categ_column_idx = reports["numer_column_idx"], reports["categ_column_idx"]
        data_label, mc_label = reports["data_label"], reports["mc_label"]

        if numer_column_idx is not None:
            X_numer = X[:, numer_column_idx]
        else:
            X_numer = None

        if categ_column_idx is not None:
            X_categ = X[:, categ_column_idx]
        else:
            X_categ = None

        w_p_data += len(w[(y == data_label) & (w > 0)])
        w_m_data += len(w[(y == data_label) & (w < 0)])

        w_p_mc += len(w[(y == mc_label) & (w > 0)])
        w_m_mc += len(w[(y == mc_label) & (w < 0)])

        if numer_feature_scaler is not None and X_numer is not None:
            numer_fit_result = numer_feature_scaler.fit(X_numer)

            if numer_fit_result is None:
                break_fit = True

        if categ_feature_scaler is not None and X_categ is not None:
            categ_fit_result = categ_feature_scaler.fit(X_categ)

            if categ_fit_result is None:
                break_fit = True

        if break_fit:
            break

        if feature_closure is not None and X_numer is not None:
            closure_result = feature_closure.fill(X_numer, w, numer_columns)

            if closure_result is None:
                break

        n = X.shape[0]
        total += n
        p_bar.update(n)

    p_bar.close()

    batch_column_names = np.array(reports["column_names"])
    batch_categ_columns = batch_column_names[categ_column_idx]

    if numer_feature_scaler is not None:
        numer_feature_scaler.save(numer_columns)

    if categ_feature_scaler is not None:
        categ_feature_scaler.save(categ_columns)

    if feature_closure is not None:
        feature_closure.plot()

        if categ_feature_scaler is not None:
            categ_feature_scaler.load(categ_columns)

            categ_info = "\n" + 13 * "=" + " categories info " + 13 * "=" + "\n"
            for column_idx, categ_dct in enumerate(categ_feature_scaler.categories):

                categ_info += f"Column {column_idx}, {batch_categ_columns[column_idx]}:\n"
                for k, v in categ_dct.items():
                    categ_info += f"{int(k)}: {int(v)}\n"

            categ_info += 44 * "="
            logging.info(categ_info)

        weights_info = "\n" + 15 * "=" + " weights info " + 15 * "=" + "\n"
        weights_info += f"Total number of events: {total}\n"
        weights_info += f"# positive weights (data): {w_p_data}\n"
        weights_info += f"# negative weights (data): {w_m_data}\n"
        weights_info += f"Negative weight ratio (data): {w_m_data / (w_p_data + w_m_data):.4f}\n"
        weights_info += f"# positive weights (MC): {w_p_mc}\n"
        weights_info += f"# negative weights (MC): {w_m_mc}\n"
        weights_info += f"Negative weight ratio (MC): {w_m_mc / (w_p_mc + w_m_mc):.4f}\n"
        weights_info += 44 * "="
        logging.info(weights_info)

        logging.info("[green]Done with feature scaling closure!")
    else:
        logging.info("[green]Done with feature scaling!")


@hydra.main(
    config_path=os.path.join(os.environ["ANALYSIS_ML_CONFIG_DIR"], "fakes"),
    config_name="training_config",
    version_base=None,
)
def main(config: DictConfig) -> None:
    setup_logger(config.min_logging_level)
    setup_analysis_dirs(config, verbose=False)

    scale_dataset(config, scale_fakes_seesaw_dataset)


if __name__ == "__main__":
    main()
