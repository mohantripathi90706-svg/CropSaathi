"""Small helper functions used across the project."""
import json
import random

import numpy as np

from configs.config import LABELS_PATH, SEED


def set_seed(seed: int = SEED) -> None:
    """Fix all random seeds so results can be repeated."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_labels(path=LABELS_PATH) -> list:
    """Return class names as a list; the list index is the class id."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    # dict case: {"0": "name", ...} or {"name": 0, ...}
    first_value = next(iter(data.values()))
    if isinstance(first_value, int):
        return [k for k, _ in sorted(data.items(), key=lambda kv: kv[1])]
    return [v for _, v in sorted(data.items(), key=lambda kv: int(kv[0]))]