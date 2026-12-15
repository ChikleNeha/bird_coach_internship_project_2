"""ModelRegistry: artifacts/models/v{n}/ with model.pt, config.json, metrics.json, calibration.json."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from birdcoach.models.network import MiniBirdbrain


@dataclass
class LoadedModel:
    model: MiniBirdbrain
    config: dict[str, Any]
    calibration: dict[str, Any]
    metrics: dict[str, Any]
    version: str
    extras: dict[str, Any] = field(default_factory=dict)


class ModelRegistry:
    def __init__(self, root: Path) -> None:
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    def versions(self) -> list[int]:
        return sorted(int(p.name[1:]) for p in self.root.glob("v*") if p.name[1:].isdigit())

    def next_version(self) -> int:
        v = self.versions()
        return (v[-1] + 1) if v else 1

    def save(self, model: MiniBirdbrain, config: dict[str, Any], metrics: dict[str, Any], calibration: dict[str, Any],
             extras: dict[str, Any] | None = None) -> str:
        v = f"v{self.next_version()}"
        d = self.root / v
        d.mkdir(parents=True)
        torch.save(model.state_dict(), d / "model.pt")
        (d / "config.json").write_text(json.dumps(config, indent=2))
        (d / "metrics.json").write_text(json.dumps(metrics, indent=2))
        (d / "calibration.json").write_text(json.dumps(calibration, indent=2))
        if extras:
            (d / "extras.json").write_text(json.dumps(extras))
        return v

    def promote(self, version: str) -> None:
        (self.root / "promoted.json").write_text(json.dumps({"version": version}))

    def promoted(self) -> str | None:
        p = self.root / "promoted.json"
        if p.exists():
            return str(json.loads(p.read_text())["version"])
        v = self.versions()
        return f"v{v[-1]}" if v else None

    def load(self, version: str | None = None) -> LoadedModel:
        version = version or self.promoted()
        if version is None:
            raise FileNotFoundError("no trained model in registry; run `make train`")
        d = self.root / version
        cfg = json.loads((d / "config.json").read_text())
        model = MiniBirdbrain(cfg["n_lex"], cfg["n_skill"], cfg["hidden"], cfg["rnn"], use_behaviour=cfg["use_behaviour"])
        model.load_state_dict(torch.load(d / "model.pt", map_location="cpu"))
        model.eval()
        cal = json.loads((d / "calibration.json").read_text())
        model.temperature.fill_(cal["temperature"])
        extras = json.loads((d / "extras.json").read_text()) if (d / "extras.json").exists() else {}
        return LoadedModel(model, cfg, cal, json.loads((d / "metrics.json").read_text()), version, extras)
