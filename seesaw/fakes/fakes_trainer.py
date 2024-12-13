import time

import hydra
from f9ml.utils.loggers import setup_logger
from omegaconf import DictConfig

from seesaw.fakes.data_modules import SeesawHdf5DataModule
from seesaw.fakes.nn_modules import DenNumClassifier, RatioClassifier


@hydra.main(config_path="config/", config_name="ml_config", version_base=None)
def fake_trainer(config: DictConfig) -> None:
    setup_logger(config["min_logging_level"])

    train_num, train_den, train_ratio = config["train_num"], config["train_den"], config["train_ratio"]

    experiment_conf = config.experiment_config
    if experiment_conf["run_name"] is None:
        experiment_conf["run_name"] = time.asctime(time.localtime())

    if experiment_conf["experiment_name"] is None:
        t = time.localtime()
        experiment_name = f"fakes_{t.tm_mday:02d}{t.tm_mon:02d}{(t.tm_year % 100):02d}"

    dataset_conf = config["dataset_config"]
    num_den_conf = config["num_den_config"]
    ratio_conf = config["ratio_config"]


if __name__ == "__main__":
    fake_trainer()
