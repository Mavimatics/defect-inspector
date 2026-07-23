"""Reproducibility and lightweight experiment tracking utilities.

No MLflow/W&B dependency is introduced here on purpose — the project is
meant to be cloned and run in five minutes. `ExperimentLogger` appends one
JSON-lines record per run to experiments/runs.jsonl, which is enough to
compare architectures/hyperparameters in a pandas DataFrame (see
notebooks/02_model_development.ipynb). Swapping in MLflow later is a
one-file change (log_run below is the only integration point).
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ExperimentLogger:
    def __init__(self, path: Path = Path("experiments/runs.jsonl")):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log_run(self, record: dict[str, Any]) -> None:
        record = {**record, "logged_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        with open(self.path, "a") as f:
            f.write(json.dumps(record) + "\n")
