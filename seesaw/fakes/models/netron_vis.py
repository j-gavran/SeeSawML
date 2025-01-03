import os

import netron
import torch


def visualize_model(
    model: torch.nn.Module,
    forward_sample: torch.Tensor,
    model_name: str = "model",
    input_names: str | None = None,
) -> None:
    """Netron viewer for neural networks."""
    os.makedirs("cache", exist_ok=True)
    onnx_path = f"cache/{model_name}.onnx"

    torch.onnx.export(model, forward_sample, onnx_path, input_names=input_names)

    netron.start(onnx_path)


if __name__ == "__main__":
    import torch

    from seesaw.fakes.models.mlp import MLP
    from seesaw.fakes.models.res_net import ResNet

    vis_model = "mlp"

    if vis_model == "mlp":
        mlp = MLP(
            layers_dim=[20, 128, 128, 128, 1],
            act_out=None,
            use_batchnorm=True,
            dropout=0.5,
        )
        x = torch.randn(1024, 20)

        print(mlp)

        visualize_model(mlp, x)

    if vis_model == "resmlp":
        res_net = ResNet(
            input_dim=2,
            output_dim=10,
            res_layers=[[20, 20, 20, 20], [20, 20, 20, 20]],
            act="ReLU",
            act_out="Sigmoid",
            use_batchnorm=False,
            dropout=0.1,
        )
        x = torch.randn(1024, 2)

        print(res_net)

        visualize_model(res_net, x)
