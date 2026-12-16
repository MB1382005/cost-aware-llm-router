"""Baseline and Proposed Cost-Aware LLM Routers."""

from typing import Dict, List, Tuple

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor


class AlwaysLargeRouter:
    """Baseline 1: Always routes every query to the strongest/highest-quality LLM."""

    def __init__(self, models: List[str]):
        self.models = list(models)
        self.large_idx = 0
        self.large_model = self.models[0]

    def fit(self, quality_train: np.ndarray, cost_train: np.ndarray):
        # Pick the model with highest average training quality (tie-break by cost)
        mean_q = quality_train.mean(axis=0)
        self.large_idx = int(np.argmax(mean_q))
        self.large_model = self.models[self.large_idx]
        return self

    def select(self, n_samples: int) -> np.ndarray:
        return np.full(n_samples, self.large_idx, dtype=np.int64)


class UniformRandomRouter:
    """Baseline 2: Uniformly selects a random candidate LLM per query."""

    def __init__(self, models: List[str], seed: int = 42):
        self.models = list(models)
        self.seed = seed

    def select(self, n_samples: int, seed: int = None) -> np.ndarray:
        rng = np.random.default_rng(self.seed if seed is None else seed)
        return rng.integers(0, len(self.models), size=n_samples, dtype=np.int64)


class ConstantCostPredictiveRouter:
    """
    Baseline 3: Predicts per-model quality q_hat(x) from prompt embeddings,
    but assumes a CONSTANT per-model average cost c_bar_m (ignoring query-specific cost).
    Selection rule: argmax_m [ lambda * q_hat_m(x) - c_bar_m ].
    """

    def __init__(self, models: List[str], alpha: float = 10.0):
        self.models = list(models)
        self.alpha = alpha
        self.quality_model = Ridge(alpha=alpha)
        self.mean_costs = np.zeros(len(models), dtype=np.float64)

    def fit(self, X_emb: np.ndarray, quality_train: np.ndarray, cost_train: np.ndarray):
        self.quality_model.fit(X_emb, quality_train)
        self.mean_costs = cost_train.mean(axis=0).astype(np.float64)
        return self

    def predict_quality_and_cost(self, X_emb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        q_hat = np.clip(self.quality_model.predict(X_emb), 0.0, 1.0)
        c_const = np.tile(self.mean_costs, (len(X_emb), 1))
        return q_hat, c_const

    def select(
        self,
        X_emb: np.ndarray,
        lam: float,
        router_overhead_usd: float = 0.0,
    ) -> np.ndarray:
        q_hat, c_const = self.predict_quality_and_cost(X_emb)
        utility = lam * q_hat - (c_const + router_overhead_usd)
        return np.argmax(utility, axis=1)


class QuerySpecificCostRouter:
    """
    Proposed Approach: Lightweight Cost-Aware Query Router (inspired by CARROT & RouterBench).
    Uses prompt embeddings + 12 structural complexity features to predict BOTH:
      1) per-model expected quality q_hat_m(x) via a lightweight MLP regressor
      2) per-model query-specific log-cost log1p(c_m(x) * 1e4) via a Ridge/MLP regressor
    Selection rule: argmax_m [ lambda * q_hat_m(x) - (c_hat_m(x) + c_router) ].
    """

    def __init__(
        self,
        models: List[str],
        hidden_layers: Tuple[int, ...] = (128, 64),
        seed: int = 42,
        cost_alpha: float = 5.0,
    ):
        self.models = list(models)
        self.hidden_layers = hidden_layers
        self.seed = seed
        self.cost_alpha = cost_alpha
        self.quality_model = MLPRegressor(
            hidden_layer_sizes=hidden_layers,
            activation="relu",
            alpha=1e-3,
            batch_size=256,
            learning_rate_init=1e-3,
            max_iter=40,
            early_stopping=True,
            n_iter_no_change=5,
            random_state=seed,
        )
        self.cost_model = Ridge(alpha=cost_alpha)
        self.cost_scale = 1e4

    def fit(
        self,
        X_full: np.ndarray,
        quality_train: np.ndarray,
        cost_train: np.ndarray,
    ):
        self.quality_model.fit(X_full, quality_train)
        log_cost = np.log1p(np.clip(cost_train, 0.0, None) * self.cost_scale)
        self.cost_model.fit(X_full, log_cost)
        return self

    def predict_quality_and_cost(
        self, X_full: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        q_hat = np.clip(self.quality_model.predict(X_full), 0.0, 1.0)
        log_c_hat = np.clip(self.cost_model.predict(X_full), 0.0, 20.0)
        c_hat = np.expm1(log_c_hat) / self.cost_scale
        return q_hat, np.clip(c_hat, 0.0, None)

    def select(
        self,
        X_full: np.ndarray,
        lam: float,
        router_overhead_usd: float = 0.0,
    ) -> np.ndarray:
        q_hat, c_hat = self.predict_quality_and_cost(X_full)
        utility = lam * q_hat - (c_hat + router_overhead_usd)
        return np.argmax(utility, axis=1)


def evaluate_selections(
    chosen_idx: np.ndarray,
    quality_true: np.ndarray,
    cost_true: np.ndarray,
    router_overhead_per_query_usd: float = 0.0,
) -> Dict[str, float]:
    """Compute genuine accuracy, inference cost, router overhead, and total cost."""
    n = len(chosen_idx)
    rows = np.arange(n)
    q_achieved = quality_true[rows, chosen_idx]
    c_inference = cost_true[rows, chosen_idx]

    mean_quality = float(q_achieved.mean())
    total_inference_cost = float(c_inference.sum())
    total_router_cost = float(router_overhead_per_query_usd * n)
    total_cost = total_inference_cost + total_router_cost

    return {
        "accuracy": mean_quality,
        "total_inference_cost_usd": total_inference_cost,
        "total_router_overhead_usd": total_router_cost,
        "total_cost_usd": total_cost,
        "avg_cost_per_query_usd": total_cost / max(n, 1),
        "avg_cost_per_1k_queries_usd": (total_cost / max(n, 1)) * 1000.0,
    }


def oracle_curve(
    quality_true: np.ndarray,
    cost_true: np.ndarray,
    lambda_grid: List[float],
) -> List[Dict[str, float]]:
    """Compute hindsight Oracle upper bound across lambda values."""
    points = []
    for lam in lambda_grid:
        chosen = np.argmax(lam * quality_true - cost_true, axis=1)
        m = evaluate_selections(chosen, quality_true, cost_true, 0.0)
        m["lambda"] = lam
        points.append(m)
    return points


def compute_aiq(curve_points: List[Dict[str, float]], max_cost: float) -> float:
    """
    Compute Average Improvement in Quality (AIQ): normalized area under the
    non-decreasing cost-quality envelope up to max_cost (as in RouterBench).
    """
    if not curve_points or max_cost <= 0:
        return 0.0
    pts = sorted(curve_points, key=lambda p: p["total_cost_usd"])
    costs = [0.0]
    quals = [0.0]
    best_q = 0.0
    for p in pts:
        c = min(p["total_cost_usd"], max_cost)
        best_q = max(best_q, p["accuracy"])
        costs.append(c)
        quals.append(best_q)
    if costs[-1] < max_cost:
        costs.append(max_cost)
        quals.append(best_q)
    area = float(np.trapezoid(quals, costs))
    return area / max_cost
