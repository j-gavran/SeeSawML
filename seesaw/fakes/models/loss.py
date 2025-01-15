import torch

VALID_LOSSES = [
    "bce",
    "logistic",
    "lsif",
    "kliep",
    "square",
    "exp",
    "savage",
    "bregman",
]


class DensityRatioLoss:
    def __init__(self, name: str, switch_y: bool = False) -> None:
        """Collection of losses for density ratio estimation.

        Parameters
        ----------
        name : str
            Name of the loss function and its corresponding density ratio estimator.
        switch_y : bool, optional
            If True, the loss function is switched when y_target is 1, by default False.

        Note
        ----
        Setting "bce" is the same as using "logistic" but implemented with BCEWithLogitsLoss.

        References
        ----------
        [1] - Loss functions for classification: https://en.wikipedia.org/wiki/Loss_functions_for_classification
        [2] - Linking losses for density ratio and class-probability estimation: https://proceedings.mlr.press/v48/menon16.html
        [3] - Binary Losses for Density Ratio Estimation: https://arxiv.org/abs/2407.01371

        """
        if name not in VALID_LOSSES:
            raise ValueError(f"Loss function {name} not supported!")

        self.name = name
        self.switch_y = switch_y

    def loss(self, y_model: torch.Tensor, y_target: torch.Tensor, w: torch.Tensor | None = None) -> torch.Tensor:
        if self.name == "lsif" or self.name == "kliep":
            y_model = torch.sigmoid(y_model)
            y_model = torch.clamp(y_model, 1e-7, 1 - 1e-7)

        if self.name == "bce":
            loss = torch.nn.BCEWithLogitsLoss(reduction="none")(y_model, y_target)
            return torch.mean(w * loss)

        elif self.name == "lsif":
            loss1 = y_model
            loss0 = 0.5 * y_model**2

        elif self.name == "kliep":
            loss1 = torch.log(y_model)
            loss0 = y_model

        elif self.name == "logistic":
            loss1 = torch.log(1 + torch.exp(-y_model))
            loss0 = torch.log(1 + torch.exp(y_model))

        elif self.name == "square":
            loss1 = (1 - y_model) ** 2
            loss0 = (1 + y_model) ** 2

        elif self.name == "exp":
            loss1 = torch.exp(-y_model)
            loss0 = torch.exp(y_model)

        elif self.name == "savage":
            loss1 = 1 / (1 + torch.exp(y_model)) ** 2
            loss0 = 1 / (1 + torch.exp(-y_model)) ** 2

        elif self.name == "bregman":
            loss1 = -y_model
            loss0 = 0.5 * y_model * (torch.log(2 * y_model) - 1)

        else:
            raise ValueError(f"Loss function {self.name} not supported!")

        if self.switch_y:
            loss = (1 - y_target) * loss1 + y_target * loss0
        else:
            loss = y_target * loss1 + (1 - y_target) * loss0

        return torch.mean(w * loss)

    def __call__(self, y_model: torch.Tensor, y_target: torch.Tensor, w: torch.Tensor | None = None) -> torch.Tensor:
        return self.loss(y_model, y_target, w)


class DensityRatio:
    def __init__(self, name: str) -> None:
        if name not in VALID_LOSSES:
            raise ValueError(f"Loss function {name} not supported!")

        self.name = name

    @staticmethod
    def _ratio_link(psi_inv: torch.Tensor) -> torch.Tensor:
        return psi_inv / (1 - psi_inv)

    def ratio(self, y_model: torch.Tensor) -> torch.Tensor:
        if self.name == "lsif" or self.name == "kliep":
            y_model = torch.sigmoid(y_model)
            y_model = torch.clamp(y_model, 1e-7, 1 - 1e-7)

        if self.name == "logistic" or self.name == "bce":
            r = torch.exp(y_model)

        elif self.name == "lsif" or self.name == "kliep":
            r = self._ratio_link(y_model)

        elif self.name == "square":
            link = 2 * y_model - 1
            r = self._ratio_link(link)

        elif self.name == "exp":
            link = 1 / (1 + torch.exp(-2 * y_model))
            r = self._ratio_link(link)

        elif self.name == "savage":
            link = torch.exp(y_model) / (1 + torch.exp(y_model))
            r = self._ratio_link(link)

        elif self.name == "bregman":
            r = 0.5 * torch.log(2 * y_model)

        else:
            raise ValueError(f"Loss function {self.name} not supported!")

        return r

    def __call__(self, y_model: torch.Tensor) -> torch.Tensor:
        return self.ratio(y_model)
