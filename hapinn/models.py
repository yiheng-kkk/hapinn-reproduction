from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn

from hapinn.embedding import HybridFeatureEmbedding


ACTIVATIONS = {
    "tanh": nn.Tanh,
    "relu": nn.ReLU,
    "gelu": nn.GELU,
}


class MLP(nn.Module):
    """Shared MLP block used for the solution network and optional field nets."""

    def __init__(
        self,
        input_dim: int,
        width: int,
        depth: int,
        output_dim: int = 1,
        activation: str = "tanh",
        embedding: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if activation not in ACTIVATIONS:
            raise KeyError(f"Unsupported activation '{activation}'.")

        self.embedding = embedding
        hidden_input_dim = embedding.output_dim if embedding is not None else input_dim
        self.activation = ACTIVATIONS[activation]()

        hidden_layers = []
        previous_dim = hidden_input_dim
        for _ in range(depth):
            hidden_layers.append(nn.Linear(previous_dim, width))
            previous_dim = width
        self.hidden_layers = nn.ModuleList(hidden_layers)
        self.output_layer = nn.Linear(previous_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.embedding(x) if self.embedding is not None else x
        for layer in self.hidden_layers:
            features = self.activation(layer(features))
        return self.output_layer(features)


class PINNSystem(nn.Module):
    """Container holding the solution network plus optional inverse-problem fields."""

    def __init__(
        self,
        solution_net: nn.Module,
        solution_transform: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        field_nets: dict[str, nn.Module] | None = None,
    ) -> None:
        super().__init__()
        self.solution_net = solution_net
        self.solution_transform = solution_transform
        self.field_nets = nn.ModuleDict(field_nets or {})

    def raw_solution(self, coords: torch.Tensor) -> torch.Tensor:
        return self.solution_net(coords)

    def solution(self, coords: torch.Tensor) -> torch.Tensor:
        raw = self.raw_solution(coords)
        if self.solution_transform is None:
            return raw
        return self.solution_transform(coords, raw)

    def field(self, name: str, coords: torch.Tensor) -> torch.Tensor:
        return self.field_nets[name](coords)


def build_system(problem, model_config: dict) -> PINNSystem:
    """Construct the trainable system from the model section of the YAML config."""
    use_embedding = model_config.get("use_feature_embedding", False)
    embedding = None
    if use_embedding:
        embedding = HybridFeatureEmbedding(
            input_dim=problem.input_dim,
            fourier_dim=model_config.get("fourier_dim", 8),
            taylor_order=model_config.get("taylor_order", 3),
        )

    solution_net = MLP(
        input_dim=problem.input_dim,
        width=model_config["width"],
        depth=model_config["depth"],
        activation=model_config.get("activation", "tanh"),
        embedding=embedding,
    )

    field_nets = {}
    # parameter_nets is how inverse problems register extra unknown fields such
    # as source terms or reaction rates alongside the main solution network.
    for field_spec in model_config.get("parameter_nets", []):
        field_embedding = None
        if use_embedding:
            field_embedding = HybridFeatureEmbedding(
                input_dim=problem.input_dim,
                fourier_dim=model_config.get("fourier_dim", 8),
                taylor_order=model_config.get("taylor_order", 3),
            )
        field_nets[field_spec["name"]] = MLP(
            input_dim=problem.input_dim,
            width=field_spec.get("width", model_config["width"]),
            depth=field_spec.get("depth", model_config["depth"]),
            activation=field_spec.get("activation", model_config.get("activation", "tanh")),
            embedding=field_embedding,
        )

    return PINNSystem(
        solution_net=solution_net,
        solution_transform=problem.solution_transform,
        field_nets=field_nets,
    )
