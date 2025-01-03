import torch.nn as nn


class GeGLU(nn.Module):
    def __init__(self):
        """Gated Linear Unit with GELU activation, https://arxiv.org/abs/2002.05202."""
        super().__init__()
        self.gelu = nn.GELU()

    def forward(self, x):
        x, gates = x.chunk(2, dim=-1)
        return x * self.gelu(gates)


def get_activation(activation: str | None, **kwargs) -> nn.Module:
    """Helper function to get activation functions."""
    if activation is None or activation.lower() == "none":
        return nn.Identity()
    elif activation == "GeGLU":
        return GeGLU()
    else:
        return getattr(nn, activation)(**kwargs)
