import logging

import numpy as np
import torch
import torch.nn as nn
from omegaconf import DictConfig

from seesaw.fakes.models.utils import build_network


class SharedNetwork(nn.Module):
    def __init__(self, model_conf: DictConfig, output_dim: int):
        super().__init__()
        self.shared_network, _ = build_network({}, model_conf, output_dim=output_dim)  # type: ignore

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.shared_network(x)


class TaskNetwork(nn.Module):
    def __init__(self, model_conf: DictConfig, n_tasks: int):
        super().__init__()
        self.task_networks = nn.ModuleDict()

        for i in range(n_tasks):
            task_model, _ = build_network({}, model_conf, output_dim=1)  # type: ignore
            self.task_networks[f"task_{i}"] = task_model

    def forward(self, x: torch.Tensor, task_idx: int) -> torch.Tensor:
        return self.task_networks[f"task_{task_idx}"](x)


class HardSharingNetwork(nn.Module):
    def __init__(self, shared_network_conf: DictConfig, task_network_conf: DictConfig, n_tasks: int):
        """Hard parameter sharing network for multi-task learning. Implements a shared embedding like network followed
        by task specific heads.

        See: https://avivnavon.github.io/blog/parameter-sharing-in-deep-learning/.

        Parameters
        ----------
        shared_network_conf : DictConfig
            Configuration for the shared network.
        task_network_conf : DictConfig
            Configuration for the task network.
        n_tasks : int
            Number of tasks. Should be the same as number of waymark datasets m.
        """
        super().__init__()
        shared_model_name = shared_network_conf["model"]
        task_model_name = task_network_conf["model"]

        if shared_model_name not in ["MLP", "ResNet"]:
            raise ValueError(f"Model {shared_model_name} not supported!")

        if task_model_name not in ["MLP", "ResNet"]:
            raise ValueError(f"Model {task_model_name} not supported!")

        if task_model_name == "MLP":
            shared_output_dim = task_network_conf["layers_dim"][0]
        else:
            shared_output_dim = task_network_conf["input_dim"]

        self.shared_model = SharedNetwork(shared_network_conf, shared_output_dim)
        self.task_model = TaskNetwork(task_network_conf, n_tasks)

    def forward(self, x: torch.Tensor, task_idx: int) -> tuple[torch.Tensor, int]:
        shared_output = self.shared_model(x)
        task_output = self.task_model(shared_output, task_idx)

        return task_output, task_idx


class WaymarkBuilder:
    def __init__(self, m: int) -> None:
        """Waymark dataset builder for telescoping density-ratio estimation.

        See: https://arxiv.org/abs/2006.12204.

        Parameters
        ----------
        m : int
            Number of waymarks to generate.
        """
        self.m = m

    def split_to_sub_xs(self, x: np.ndarray) -> list[np.ndarray]:
        d = x.shape[0]

        if d % self.m != 0:
            logging.warning("Using uneven split!")

        sub_x_ranges = np.array_split(np.arange(d), self.m)

        sub_xs = []
        for sub_x_range in sub_x_ranges:
            sub_x = x[sub_x_range]
            sub_xs.append(sub_x)

        return sub_xs

    def get_waymark_splits(self) -> tuple[list[list[int]], list[list[int]]]:
        k_ms: list[list[int]] = []
        k_0s: list[list[int]] = []

        for k in range(0, self.m + 1, 1):
            k_ms.append([])
            k_0s.append([])

            for k_m in range(0, k, 1):
                k_ms[-1].append(k_m)

            for k_0 in range(k, self.m, 1):
                k_0s[-1].append(k_0)

        return k_ms, k_0s

    @staticmethod
    def make_waymarks(
        sub_xms: list[np.ndarray],
        sub_x0s: list[np.ndarray],
        k_ms: list[list[int]],
        k_0s: list[list[int]],
        shuffle: bool = True,
    ) -> list[np.ndarray]:
        if not all([len(sub_xms), len(sub_x0s), len(k_ms), len(k_0s)]):
            raise ValueError("Wrong dimensions found for waymark construction!")

        waymarks = []

        for k_m_idx, k_0_idx in zip(k_ms, k_0s):
            waymark_m = []
            for k_m in k_m_idx:
                waymark_m.append(sub_xms[k_m])

            waymark_0 = []
            for k_0 in k_0_idx:
                waymark_0.append(sub_x0s[k_0])

            waymark = np.concatenate(waymark_m + waymark_0)

            if shuffle:
                np.random.shuffle(waymark)

            waymarks.append(waymark)

        return waymarks

    def __call__(self, x_m: np.ndarray, x_0: np.ndarray) -> list[np.ndarray]:
        sub_xms = self.split_to_sub_xs(x_m)
        sub_x0s = self.split_to_sub_xs(x_0)

        k_ms, k_0s = self.get_waymark_splits()

        waymarks = self.make_waymarks(sub_xms, sub_x0s, k_ms, k_0s)

        return waymarks
