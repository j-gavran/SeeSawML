import logging
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from omegaconf import DictConfig

from seesaw.fakes.models.utils import build_network


class SharedNetwork(nn.Module):
    def __init__(self, model_conf: DictConfig, output_dim: int, n_tasks: int):
        super().__init__()
        self.shared_network, _ = build_network({}, model_conf, output_dim=output_dim * n_tasks)  # type: ignore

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
        self.n_tasks = n_tasks

        if shared_model_name not in ["MLP", "ResNet"]:
            raise ValueError(f"Model {shared_model_name} not supported!")

        if task_model_name not in ["MLP", "ResNet"]:
            raise ValueError(f"Model {task_model_name} not supported!")

        if task_model_name == "MLP":
            shared_output_dim = task_network_conf["layers_dim"][0]
        else:
            shared_output_dim = task_network_conf["input_dim"]

        self.shared_model, _ = build_network({}, shared_network_conf, output_dim=shared_output_dim * n_tasks)  # type: ignore

        self.task_model = nn.ModuleList()

        for _ in range(n_tasks):
            task_model, _ = build_network({}, task_network_conf, output_dim=1)  # type: ignore
            self.task_model.append(task_model)

    def forward(self, x: torch.Tensor, task_idx: int) -> torch.Tensor:
        shared_output = self.shared_model(x)
        chunks = torch.chunk(shared_output, self.n_tasks, dim=1)

        task_chunk = chunks[task_idx]
        task_network = self.task_model[task_idx]
        task_output = task_network(task_chunk)

        return task_output


WaymarkDatasetType = tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]


class LinearCombninationWaymarkBuilder:
    def __init__(self, m: int, p: float = 1.0, symmetrised: bool = False, renormalize: bool = False) -> None:
        if m % 2 != 0:
            raise ValueError("m should be an even number!")

        self.m = m
        self.renormalize = renormalize
        self.alpha_0, self.alpha_m = self._get_linear_coeff(m, p, symmetrised)

    @staticmethod
    def _get_linear_coeff(m: int, p: float, symmetrised: bool) -> tuple[np.ndarray, np.ndarray]:
        k = np.arange(0, m + 1)

        if symmetrised:
            k_1 = k[k <= m // 2]
            k_2 = k[k > m // 2]

            alpha_1 = (k_1 / m) ** p
            alpha_2 = 1 - ((m - k_2) / m) ** p

            alpha = np.concatenate([alpha_1, alpha_2])
        else:
            alpha = (k / m) ** p

        return np.sqrt(1 - alpha**2), alpha

    def make_waymarks(
        self, x_0: torch.Tensor, x_m: torch.Tensor, renormalize: bool = False, has_weights: bool = True
    ) -> list[torch.Tensor]:
        dim_0, dim_m = len(x_0), len(x_m)
        diff_dim = abs(dim_0 - dim_m)

        if diff_dim != 0:
            if dim_0 > dim_m:
                sampling_idx = torch.randint(0, dim_m, (diff_dim,))
                sampled = x_m[sampling_idx]
                x_m = torch.cat([x_m, sampled])

            if dim_0 < dim_m:
                sampling_idx = torch.randint(0, dim_0, (diff_dim,))
                sampled = x_0[sampling_idx]
                x_0 = torch.cat([x_0, sampled])

        waymarks = []
        for k in range(self.m + 1):
            waymark = self.alpha_0[k] * x_0 + self.alpha_m[k] * x_m

            if renormalize:
                if has_weights:
                    mu, std = torch.mean(waymark[:, :-1], dim=0), torch.std(waymark[:, :-1], dim=0)
                    waymark[:, :-1] = (waymark[:, :-1] - mu) / std
                else:
                    mu, std = torch.mean(waymark, dim=0), torch.std(waymark, dim=0)
                    waymark = (waymark - mu) / std

            waymarks.append(waymark)

        return waymarks

    def make_waymark_dataset(self, x_waymarks: list[torch.Tensor]) -> WaymarkDatasetType:
        Xs, ys, ws = [], [], []

        for i in range(self.m):
            x_0, x_m = x_waymarks[i], x_waymarks[i + 1]
            x_0, x_m = x_0[:, :-1], x_m[:, :-1]
            w_0, w_m = x_0[:, -1], x_m[:, -1]
            y_0, y_m = torch.ones_like(w_0), torch.zeros_like(w_m)

            Xs.append(torch.cat([x_0, x_m]))
            ys.append(torch.cat([y_0, y_m]))
            ws.append(torch.cat([w_0, w_m]))

        return Xs, ys, ws

    def from_weighted_batch(self, X: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> WaymarkDatasetType:
        X_w = torch.cat([X, w.reshape(-1, 1)], dim=1)

        x_m_label_mask = y == 0
        x_0_label_mask = y == 1

        x_m, x_0 = X_w[x_m_label_mask], X_w[x_0_label_mask]

        x_waymarks = self.make_waymarks(x_0, x_m, renormalize=self.renormalize, has_weights=True)

        waymark_dataset = self.make_waymark_dataset(x_waymarks)

        return waymark_dataset


class DimensionMixingWaymarkBuilder:
    def __init__(self, m: int) -> None:
        """Waymark dataset builder for telescoping density-ratio estimation.

        See: https://arxiv.org/abs/2006.12204.

        Parameters
        ----------
        m : int
            Number of waymarks to generate.
        """
        self.m = m

        self.k_ms, self.k_0s = self.get_waymark_splits()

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

    def make_dim_mixing_waymarks(self, x_0, x_m, w_0, w_m) -> WaymarkDatasetType:
        waymarks, ys, ws = [], [], []

        for k in range(self.m + 1):
            k_0, k_m = self.k_0s[k], self.k_ms[k]

            waymark_0 = x_0[:, k_0]
            waymark_m = x_m[:, k_m]

            if waymark_0.shape[1] == 0:
                waymarks.append(waymark_m)
                ys.append(torch.zeros_like(waymark_m))
                ws.append(w_m)

            elif waymark_m.shape[1] == 0:
                waymarks.append(waymark_0)
                ys.append(torch.ones_like(waymark_0))
                ws.append(w_0)

            else:
                len_0, len_m = len(waymark_0), len(waymark_m)
                diff_dim = abs(len_0 - len_m)

                if diff_dim != 0:
                    zero_w_padding = torch.zeros(diff_dim, device=w_0.device)

                    if len_0 > len_m:
                        zero_padding = torch.zeros(diff_dim, waymark_m.shape[1], device=waymark_0.device)
                        waymark_m = torch.cat([waymark_m, zero_padding])
                        w_m = torch.cat([w_m, zero_w_padding])
                    else:
                        zero_padding = torch.zeros(diff_dim, waymark_0.shape[1], device=waymark_0.device)
                        waymark_0 = torch.cat([waymark_0, zero_padding])
                        w_0 = torch.cat([w_0, zero_w_padding])

                    waymarks.append(torch.cat([waymark_0, waymark_m], dim=1))
                    ys.append(torch.cat([torch.ones_like(waymark_0), torch.zeros_like(waymark_m)]))
                    ws.append(torch.cat([w_0, w_m]))
                else:
                    waymarks.append(torch.cat([waymark_0, waymark_m]))
                    ys.append(torch.cat([torch.ones_like(waymark_0), torch.zeros_like(waymark_m)]))
                    ws.append(torch.cat([w_0, w_m]))

        return waymarks, ys, ws

    def from_weighted_batch(self, X: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> WaymarkDatasetType:
        if self.m != X.shape[1]:
            raise RuntimeError(f"Number of waymarks {self.m} does not match with number of features {X.shape[1]}!")

        x_m_label_mask = y == 0
        x_0_label_mask = y == 1

        x_m, x_0 = X[x_m_label_mask], X[x_0_label_mask]
        w_m, w_0 = w[x_m_label_mask], w[x_0_label_mask]

        waymarks, ys, ws = self.make_dim_mixing_waymarks(x_0, x_m, w_0, w_m)

        return waymarks, ys, ws
