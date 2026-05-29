"""Configuration loading for GridFed-X."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict

import yaml

_DEFAULT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "config.yaml",
)


@dataclass
class Config:
    dataset: Dict[str, Any] = field(default_factory=dict)
    federated: Dict[str, Any] = field(default_factory=dict)
    model: Dict[str, Any] = field(default_factory=dict)
    explainability: Dict[str, Any] = field(default_factory=dict)
    output: Dict[str, Any] = field(default_factory=dict)

    @property
    def scaled_class_counts(self) -> Dict[str, int]:
        mult = float(self.dataset.get("size_multiplier", 1.0))
        return {c: int(round(n * mult)) for c, n in self.dataset["class_counts"].items()}


def load_config(path: str | None = None) -> Config:
    path = path or _DEFAULT_PATH
    with open(path, "r") as fh:
        raw = yaml.safe_load(fh)
    return Config(
        dataset=raw.get("dataset", {}),
        federated=raw.get("federated", {}),
        model=raw.get("model", {}),
        explainability=raw.get("explainability", {}),
        output=raw.get("output", {}),
    )
