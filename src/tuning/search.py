from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(slots=True)
class TrialConfig:
    trial_id: int
    lr: float
    batch_size: int
    weight_decay: float
    optimizer: str
    augment_policy: str


def parse_float_list(text: str) -> list[float]:
    values = [x.strip() for x in text.split(",") if x.strip()]
    return [float(v) for v in values]


def parse_int_list(text: str) -> list[int]:
    values = [x.strip() for x in text.split(",") if x.strip()]
    return [int(v) for v in values]


def parse_str_list(text: str) -> list[str]:
    return [x.strip() for x in text.split(",") if x.strip()]


def build_trial_pool(
    lr_values: list[float],
    batch_sizes: list[int],
    weight_decays: list[float],
    optimizers: list[str],
    augment_policies: list[str],
) -> list[dict[str, Any]]:
    pool: list[dict[str, Any]] = []
    for lr, batch, wd, opt, aug in itertools.product(
        sorted(set(lr_values)),
        sorted(set(batch_sizes)),
        sorted(set(weight_decays)),
        sorted(set(optimizers)),
        sorted(set(augment_policies)),
    ):
        pool.append(
            {
                "lr": float(lr),
                "batch_size": int(batch),
                "weight_decay": float(wd),
                "optimizer": str(opt),
                "augment_policy": str(aug),
            }
        )
    return pool


def choose_trials(
    pool: list[dict[str, Any]],
    search_mode: str,
    max_trials: int | None,
    seed: int,
) -> list[TrialConfig]:
    if not pool:
        return []

    mode = search_mode.lower()
    rng = np.random.default_rng(seed)

    if mode == "grid":
        chosen = pool
    elif mode == "random":
        k = len(pool) if max_trials is None else min(max_trials, len(pool))
        idx = rng.choice(len(pool), size=k, replace=False)
        chosen = [pool[int(i)] for i in idx]
    else:
        raise ValueError(f"Unsupported search_mode: {search_mode}")

    return [
        TrialConfig(
            trial_id=i + 1,
            lr=float(cfg["lr"]),
            batch_size=int(cfg["batch_size"]),
            weight_decay=float(cfg["weight_decay"]),
            optimizer=str(cfg["optimizer"]),
            augment_policy=str(cfg["augment_policy"]),
        )
        for i, cfg in enumerate(chosen)
    ]


def best_epoch_row(history: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not history:
        return None

    def _score(row: dict[str, Any]) -> float:
        try:
            return float(row.get("val_auc", float("-inf")))
        except Exception:
            return float("-inf")

    return max(history, key=_score)
