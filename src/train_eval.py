"""Train, benchmark, measure cloud scalability, generate plots, and upload artifacts to S3."""

import argparse
import json
import logging
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List

import joblib
import matplotlib
import numpy as np
import pandas as pd
import psutil

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import (
    ARTIFACTS_DIR,
    AWS_REGION,
    EC2_HOURLY_COST_USD,
    EC2_INSTANCE_TYPE,
    LAMBDA_GRID,
    PROCESSED_DIR,
    RANDOM_SEEDS,
    S3_ARTIFACTS_PREFIX,
    S3_BUCKET,
    S3_PROCESSED_PREFIX,
    TARGET_ACCURACY_RETENTION,
)
from src.features import QueryEmbedder
from src.routers import (
    AlwaysLargeRouter,
    ConstantCostPredictiveRouter,
    QuerySpecificCostRouter,
    UniformRandomRouter,
    compute_aiq,
    evaluate_selections,
    oracle_curve,
)
from src.s3_utils import ensure_local_from_s3, upload_directory


def setup_logging(log_file: Path) -> logging.Logger:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("cs489_train_eval")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def select_best_lambda_on_val(
    val_curve: List[Dict[str, float]],
    target_accuracy: float,
) -> float:
    """Pick lowest-cost lambda on validation achieving >= target_accuracy (or max accuracy)."""
    feasible = [p for p in val_curve if p["accuracy"] >= target_accuracy]
    if feasible:
        best = min(feasible, key=lambda p: p["total_cost_usd"])
    else:
        best = max(val_curve, key=lambda p: p["accuracy"])
    return float(best["lambda"])


def benchmark_single_query_latency(
    router,
    X_sample: np.ndarray,
    lam: float,
    n_runs: int = 200,
) -> Dict[str, float]:
    """Measure per-query routing decision latency (ms) and cloud compute cost per query."""
    latencies_ms = []
    n_avail = len(X_sample)
    for i in range(n_runs):
        x_one = X_sample[i % n_avail : (i % n_avail) + 1]
        t0 = time.perf_counter()
        router.select(x_one, lam=lam)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    overhead_usd = (mean_ms / 1000.0 / 3600.0) * EC2_HOURLY_COST_USD
    return {
        "mean_ms": round(mean_ms, 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "router_compute_overhead_usd_per_query": overhead_usd,
    }


def benchmark_cloud_scalability(
    router: QuerySpecificCostRouter,
    X_test: np.ndarray,
    lam: float,
    worker_counts: List[int] = None,
) -> List[Dict[str, float]]:
    """Measure batch throughput (queries/sec) across 1, 2, and 4 workers on EC2."""
    if worker_counts is None:
        worker_counts = [1, 2, 4]

    # Split test matrix into 64 mini-batches to simulate concurrent cloud requests
    batches = np.array_split(X_test, min(64, max(4, len(X_test) // 50)))
    results = []
    for workers in worker_counts:
        t0 = time.perf_counter()
        if workers == 1:
            for b in batches:
                router.select(b, lam=lam)
        else:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                list(ex.map(lambda b: router.select(b, lam=lam), batches))
        elapsed = time.perf_counter() - t0
        throughput = len(X_test) / max(elapsed, 1e-6)
        results.append({
            "workers": int(workers),
            "total_queries": int(len(X_test)),
            "elapsed_sec": round(elapsed, 4),
            "throughput_qps": round(throughput, 1),
        })
    return results


def plot_cost_quality_curves(
    out_path: Path,
    always_large_pt: Dict[str, float],
    random_pt: Dict[str, float],
    const_curve: List[Dict[str, float]],
    proposed_curve: List[Dict[str, float]],
    oracle_pts: List[Dict[str, float]],
):
    """Generate Fig. 2A: Cost vs. Accuracy Pareto curves on held-out test prompts."""
    plt.figure(figsize=(7.5, 4.8), dpi=220)

    def _xy(pts):
        s = sorted(pts, key=lambda p: p["avg_cost_per_1k_queries_usd"])
        return (
            [p["avg_cost_per_1k_queries_usd"] for p in s],
            [p["accuracy"] * 100.0 for p in s],
        )

    ox, oy = _xy(oracle_pts)
    cx, cy = _xy(const_curve)
    px, py = _xy(proposed_curve)

    plt.plot(ox, oy, "--", color="#64748b", linewidth=1.8, label="Oracle (Upper Bound)")
    plt.plot(cx, cy, "-o", color="#f59e0b", markersize=4, linewidth=2.0, label="Baseline: Constant-Cost Router")
    plt.plot(px, py, "-s", color="#2563eb", markersize=4.5, linewidth=2.3, label="Proposed: Query-Specific-Cost Router")

    plt.scatter(
        [always_large_pt["avg_cost_per_1k_queries_usd"]],
        [always_large_pt["accuracy"] * 100.0],
        color="#dc2626",
        marker="*",
        s=180,
        zorder=6,
        label="Baseline: Always-Large LLM",
    )
    plt.scatter(
        [random_pt["avg_cost_per_1k_queries_usd"]],
        [random_pt["accuracy"] * 100.0],
        color="#10b981",
        marker="^",
        s=100,
        zorder=6,
        label="Baseline: Uniform Random",
    )

    plt.xlabel("Total Cost per 1,000 Queries (USD, incl. Router Overhead)", fontsize=10)
    plt.ylabel("Answer Accuracy / Quality (%)", fontsize=10)
    plt.title("Cost–Quality Trade-off on RouterBench Test Set (AWS EC2)", fontsize=11, fontweight="bold")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="lower right", fontsize=8.5, frameon=True)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def plot_baseline_vs_proposed_bars(out_path: Path, comp_df: pd.DataFrame):
    """Generate Fig. 2B: Side-by-side comparison of Accuracy and Cost per 1K Queries."""
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), dpi=220)
    labels = comp_df["Approach"].tolist()
    colors = ["#dc2626", "#10b981", "#f59e0b", "#2563eb"]

    acc_vals = comp_df["Accuracy (%)"].tolist()
    cost_vals = comp_df["Cost / 1K Queries ($)"].tolist()

    bars1 = axes[0].bar(labels, acc_vals, color=colors[: len(labels)], width=0.55)
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_title("Answer Accuracy Comparison", fontweight="bold")
    axes[0].set_ylim(0, max(acc_vals) * 1.18)
    axes[0].tick_params(axis="x", rotation=18, labelsize=8.5)
    axes[0].grid(axis="y", linestyle=":", alpha=0.5)
    for b, v in zip(bars1, acc_vals):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", fontsize=8.5)

    bars2 = axes[1].bar(labels, cost_vals, color=colors[: len(labels)], width=0.55)
    axes[1].set_ylabel("Cost per 1,000 Queries (USD)")
    axes[1].set_title("Inference + Router Cost Comparison", fontweight="bold")
    axes[1].set_ylim(0, max(cost_vals) * 1.2)
    axes[1].tick_params(axis="x", rotation=18, labelsize=8.5)
    axes[1].grid(axis="y", linestyle=":", alpha=0.5)
    for b, v in zip(bars2, cost_vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v + max(cost_vals) * 0.02, f"${v:.2f}", ha="center", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def plot_cloud_scalability(out_path: Path, scale_results: List[Dict[str, float]]):
    """Generate Fig. 3: Cloud Scalability (1 vs 2 vs 4 workers on AWS EC2)."""
    workers = [str(r["workers"]) for r in scale_results]
    qps = [r["throughput_qps"] for r in scale_results]
    times = [r["elapsed_sec"] for r in scale_results]

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6), dpi=220)

    bars1 = axes[0].bar(workers, qps, color="#2563eb", width=0.5)
    axes[0].set_xlabel("Concurrent Workers on EC2")
    axes[0].set_ylabel("Throughput (Queries / sec)")
    axes[0].set_title("Routing Throughput vs. Workers", fontweight="bold")
    axes[0].grid(axis="y", linestyle=":", alpha=0.5)
    for b, v in zip(bars1, qps):
        axes[0].text(b.get_x() + b.get_width() / 2, v * 1.02, f"{v:,.0f}", ha="center", fontsize=8.5)

    bars2 = axes[1].bar(workers, times, color="#0ea5e9", width=0.5)
    axes[1].set_xlabel("Concurrent Workers on EC2")
    axes[1].set_ylabel("Batch Execution Time (sec)")
    axes[1].set_title("Batch Latency vs. Workers", fontweight="bold")
    axes[1].grid(axis="y", linestyle=":", alpha=0.5)
    for b, v in zip(bars2, times):
        axes[1].text(b.get_x() + b.get_width() / 2, v * 1.02, f"{v:.3f}s", ha="center", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def run_training_and_evaluation(
    use_s3: bool = True,
    bucket: str = S3_BUCKET,
    region: str = AWS_REGION,
    seeds: List[int] = None,
) -> dict:
    """Run full multi-seed training, evaluation, latency & cloud scalability benchmarks."""
    if seeds is None:
        seeds = RANDOM_SEEDS

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = ARTIFACTS_DIR / "execution.log"
    logger = setup_logging(log_path)

    t_start = time.perf_counter()
    logger.info("=== CS489 Phase 2 Cloud Training & Evaluation Started ===")
    logger.info(
        "Environment: OS=%s | Python=%s | CPUs=%d | RAM=%.2f GB | Instance=%s | Region=%s",
        platform.platform(),
        platform.python_version(),
        psutil.cpu_count(logical=True),
        psutil.virtual_memory().total / (1024**3),
        EC2_INSTANCE_TYPE,
        region,
    )

    # Ensure processed files are available locally (pull from S3 if needed)
    feat_path = ensure_local_from_s3(
        f"{S3_PROCESSED_PREFIX}/features_and_targets.npz",
        PROCESSED_DIR / "features_and_targets.npz",
        bucket=bucket,
        region=region,
        use_s3=use_s3,
    )
    emb_state_path = ensure_local_from_s3(
        f"{S3_PROCESSED_PREFIX}/embedder_state.joblib",
        PROCESSED_DIR / "embedder_state.joblib",
        bucket=bucket,
        region=region,
        use_s3=use_s3,
    )
    summary_path = ensure_local_from_s3(
        f"{S3_PROCESSED_PREFIX}/dataset_summary.json",
        PROCESSED_DIR / "dataset_summary.json",
        bucket=bucket,
        region=region,
        use_s3=use_s3,
    )
    if feat_path is None or emb_state_path is None:
        raise FileNotFoundError(
            "Processed dataset not found locally or in S3. Run `python -m src.preprocess` first."
        )

    data = np.load(feat_path, allow_pickle=False)
    embeddings = data["embeddings"]
    structural = data["structural"]
    quality = data["quality"]
    cost = data["cost"]
    splits = data["split"]
    models = data["models"].tolist()

    X_full = np.hstack([embeddings, structural])
    tr = splits == "train"
    va = splits == "val"
    te = splits == "test"

    logger.info(
        "Loaded processed dataset: train=%d, val=%d, test=%d | models=%d | emb_dim=%d | full_dim=%d",
        int(tr.sum()), int(va.sum()), int(te.sum()), len(models), embeddings.shape[1], X_full.shape[1]
    )

    # 1. Baseline 1: Always-Large
    always_large = AlwaysLargeRouter(models).fit(quality[tr], cost[tr])
    al_val = evaluate_selections(always_large.select(int(va.sum())), quality[va], cost[va])
    al_test = evaluate_selections(always_large.select(int(te.sum())), quality[te], cost[te])
    target_val_acc = al_val["accuracy"] * TARGET_ACCURACY_RETENTION
    logger.info(
        "Baseline 1 (Always-Large = %s): Test Acc=%.4f | Test Total Cost=$%.4f ($%.3f / 1K)",
        always_large.large_model, al_test["accuracy"], al_test["total_cost_usd"], al_test["avg_cost_per_1k_queries_usd"]
    )

    # 2. Baseline 2: Uniform Random (averaged across seeds)
    rand_runs = []
    for s in seeds:
        rr = UniformRandomRouter(models, seed=s)
        rand_runs.append(evaluate_selections(rr.select(int(te.sum()), seed=s), quality[te], cost[te]))
    random_test = {
        k: float(np.mean([r[k] for r in rand_runs])) for k in rand_runs[0].keys()
    }
    logger.info(
        "Baseline 2 (Uniform Random, %d seeds): Test Acc=%.4f | Test Total Cost=$%.4f ($%.3f / 1K)",
        len(seeds), random_test["accuracy"], random_test["total_cost_usd"], random_test["avg_cost_per_1k_queries_usd"]
    )

    # 3. Baseline 3: Constant-Cost Predictive Router
    t_cc = time.perf_counter()
    const_router = ConstantCostPredictiveRouter(models, alpha=10.0).fit(
        embeddings[tr], quality[tr], cost[tr]
    )
    cc_train_sec = round(time.perf_counter() - t_cc, 3)
    cc_latency = benchmark_single_query_latency(const_router, embeddings[te], lam=0.05)
    cc_overhead = cc_latency["router_compute_overhead_usd_per_query"]

    cc_val_curve = []
    cc_test_curve = []
    for lam in LAMBDA_GRID:
        vc = evaluate_selections(
            const_router.select(embeddings[va], lam=lam, router_overhead_usd=cc_overhead),
            quality[va], cost[va], cc_overhead,
        )
        vc["lambda"] = lam
        cc_val_curve.append(vc)

        tc = evaluate_selections(
            const_router.select(embeddings[te], lam=lam, router_overhead_usd=cc_overhead),
            quality[te], cost[te], cc_overhead,
        )
        tc["lambda"] = lam
        cc_test_curve.append(tc)

    best_lam_cc = select_best_lambda_on_val(cc_val_curve, target_val_acc)
    cc_test_op = next(p for p in cc_test_curve if p["lambda"] == best_lam_cc)
    cc_aiq = compute_aiq(cc_test_curve, al_test["total_cost_usd"])
    logger.info(
        "Baseline 3 (Constant-Cost Router): train=%.2fs | best_lam=%.4f | Test Acc=%.4f | Cost/1K=$%.3f | AIQ=%.4f | Latency=%.3fms",
        cc_train_sec, best_lam_cc, cc_test_op["accuracy"], cc_test_op["avg_cost_per_1k_queries_usd"], cc_aiq, cc_latency["mean_ms"]
    )

    # 4. Proposed Approach: Query-Specific-Cost Router (multi-seed)
    prop_seed_metrics = []
    prop_routers = []
    prop_train_times = []
    prop_val_curves = []
    prop_test_curves = []
    prop_latencies = []

    for s in seeds:
        t_p = time.perf_counter()
        pr = QuerySpecificCostRouter(models, hidden_layers=(128, 64), seed=s).fit(
            X_full[tr], quality[tr], cost[tr]
        )
        prop_train_times.append(time.perf_counter() - t_p)
        lat = benchmark_single_query_latency(pr, X_full[te], lam=0.05)
        ovh = lat["router_compute_overhead_usd_per_query"]

        v_curve = []
        t_curve = []
        for lam in LAMBDA_GRID:
            vm = evaluate_selections(
                pr.select(X_full[va], lam=lam, router_overhead_usd=ovh),
                quality[va], cost[va], ovh,
            )
            vm["lambda"] = lam
            v_curve.append(vm)

            tm = evaluate_selections(
                pr.select(X_full[te], lam=lam, router_overhead_usd=ovh),
                quality[te], cost[te], ovh,
            )
            tm["lambda"] = lam
            t_curve.append(tm)

        b_lam = select_best_lambda_on_val(v_curve, target_val_acc)
        t_op = next(p for p in t_curve if p["lambda"] == b_lam)
        t_op_aiq = compute_aiq(t_curve, al_test["total_cost_usd"])

        prop_seed_metrics.append({
            "seed": s,
            "best_lambda": b_lam,
            "aiq": t_op_aiq,
            **t_op,
            "latency_ms": lat["mean_ms"],
        })
        prop_routers.append((pr, b_lam, lat, t_curve))
        prop_val_curves.append(v_curve)
        prop_test_curves.append(t_curve)
        prop_latencies.append(lat)
        logger.info(
            "Proposed Router [seed=%d]: train=%.2fs | best_lam=%.4f | Test Acc=%.4f | Cost/1K=$%.3f | AIQ=%.4f | Latency=%.3fms",
            s, prop_train_times[-1], b_lam, t_op["accuracy"], t_op["avg_cost_per_1k_queries_usd"], t_op_aiq, lat["mean_ms"]
        )

    # Aggregate proposed metrics across seeds
    best_prop_router, best_prop_lam, best_prop_lat, primary_prop_curve = prop_routers[0]
    prop_test_agg = {
        "accuracy": float(np.mean([m["accuracy"] for m in prop_seed_metrics])),
        "accuracy_std": float(np.std([m["accuracy"] for m in prop_seed_metrics])),
        "total_cost_usd": float(np.mean([m["total_cost_usd"] for m in prop_seed_metrics])),
        "avg_cost_per_1k_queries_usd": float(np.mean([m["avg_cost_per_1k_queries_usd"] for m in prop_seed_metrics])),
        "aiq": float(np.mean([m["aiq"] for m in prop_seed_metrics])),
        "latency_mean_ms": float(np.mean([l["mean_ms"] for l in prop_latencies])),
        "latency_p95_ms": float(np.mean([l["p95_ms"] for l in prop_latencies])),
        "train_time_sec": round(float(np.mean(prop_train_times)), 3),
    }

    # Oracle upper bound
    oracle_pts = oracle_curve(quality[te], cost[te], LAMBDA_GRID)
    oracle_aiq = compute_aiq(oracle_pts, al_test["total_cost_usd"])

    # Cloud Scalability Benchmark on EC2 (1 vs 2 vs 4 workers)
    scalability = benchmark_cloud_scalability(
        best_prop_router, X_full[te], lam=best_prop_lam, worker_counts=[1, 2, 4]
    )
    logger.info("Cloud Scalability Benchmark (EC2): %s", scalability)

    # Cost savings vs Always-Large
    def _savings_pct(cost_val: float) -> float:
        return (1.0 - cost_val / max(al_test["avg_cost_per_1k_queries_usd"], 1e-9)) * 100.0

    comp_rows = [
        {
            "Approach": "Always-Large",
            "Accuracy (%)": round(al_test["accuracy"] * 100.0, 2),
            "Cost / 1K Queries ($)": round(al_test["avg_cost_per_1k_queries_usd"], 4),
            "Cost Savings (%)": 0.0,
            "AIQ": round(al_test["accuracy"], 4),
            "Latency (ms)": 0.0,
            "Train Time (s)": 0.0,
        },
        {
            "Approach": "Uniform Random",
            "Accuracy (%)": round(random_test["accuracy"] * 100.0, 2),
            "Cost / 1K Queries ($)": round(random_test["avg_cost_per_1k_queries_usd"], 4),
            "Cost Savings (%)": round(_savings_pct(random_test["avg_cost_per_1k_queries_usd"]), 2),
            "AIQ": round(random_test["accuracy"], 4),
            "Latency (ms)": 0.01,
            "Train Time (s)": 0.0,
        },
        {
            "Approach": "Constant-Cost Router",
            "Accuracy (%)": round(cc_test_op["accuracy"] * 100.0, 2),
            "Cost / 1K Queries ($)": round(cc_test_op["avg_cost_per_1k_queries_usd"], 4),
            "Cost Savings (%)": round(_savings_pct(cc_test_op["avg_cost_per_1k_queries_usd"]), 2),
            "AIQ": round(cc_aiq, 4),
            "Latency (ms)": round(cc_latency["mean_ms"], 3),
            "Train Time (s)": cc_train_sec,
        },
        {
            "Approach": "Proposed (Query-Cost)",
            "Accuracy (%)": round(prop_test_agg["accuracy"] * 100.0, 2),
            "Cost / 1K Queries ($)": round(prop_test_agg["avg_cost_per_1k_queries_usd"], 4),
            "Cost Savings (%)": round(_savings_pct(prop_test_agg["avg_cost_per_1k_queries_usd"]), 2),
            "AIQ": round(prop_test_agg["aiq"], 4),
            "Latency (ms)": round(prop_test_agg["latency_mean_ms"], 3),
            "Train Time (s)": prop_test_agg["train_time_sec"],
        },
    ]
    comp_df = pd.DataFrame(comp_rows)
    comp_csv = ARTIFACTS_DIR / "comparison_table.csv"
    comp_df.to_csv(comp_csv, index=False)

    # Generate figures
    plot_cost_quality_curves(
        ARTIFACTS_DIR / "fig_cost_quality_curve.png",
        al_test,
        random_test,
        cc_test_curve,
        primary_prop_curve,
        oracle_pts,
    )
    plot_baseline_vs_proposed_bars(ARTIFACTS_DIR / "fig_baseline_vs_proposed.png", comp_df)
    plot_cloud_scalability(ARTIFACTS_DIR / "fig_cloud_scalability.png", scalability)

    # Save deployable bundle for the Streamlit Live Demo
    embedder_state = joblib.load(emb_state_path)
    bundle = {
        "models": models,
        "always_large_model": always_large.large_model,
        "always_large_idx": always_large.large_idx,
        "always_large_avg_cost": float(cost[tr, always_large.large_idx].mean()),
        "embedder_state": embedder_state,
        "constant_cost_router": const_router,
        "proposed_router": best_prop_router,
        "default_lambda_cc": best_lam_cc,
        "default_lambda_proposed": best_prop_lam,
        "ec2_instance_type": EC2_INSTANCE_TYPE,
        "ec2_hourly_cost_usd": EC2_HOURLY_COST_USD,
        "aws_region": region,
        "s3_bucket": bucket,
    }
    bundle_path = ARTIFACTS_DIR / "router_bundle.joblib"
    joblib.dump(bundle, bundle_path)

    total_elapsed = round(time.perf_counter() - t_start, 2)
    est_run_cost_usd = round((total_elapsed / 3600.0) * EC2_HOURLY_COST_USD, 6)

    results_summary = {
        "project_title": "Cost-Aware Query Routing Across Large Language Models for Cloud Inference Services",
        "aws_environment": {
            "region": region,
            "s3_bucket": bucket,
            "ec2_instance_type": EC2_INSTANCE_TYPE,
            "ec2_hourly_cost_usd": EC2_HOURLY_COST_USD,
            "python_version": platform.python_version(),
            "os": platform.platform(),
            "cpu_count": psutil.cpu_count(logical=True),
            "ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        },
        "seeds": seeds,
        "target_accuracy_retention": TARGET_ACCURACY_RETENTION,
        "always_large_model": always_large.large_model,
        "oracle_aiq": round(oracle_aiq, 4),
        "comparison_table": comp_rows,
        "proposed_seed_runs": prop_seed_metrics,
        "latency_constant_cost": cc_latency,
        "latency_proposed": best_prop_lat,
        "cloud_scalability": scalability,
        "total_experiment_time_sec": total_elapsed,
        "estimated_ec2_compute_cost_usd": est_run_cost_usd,
    }
    if summary_path and summary_path.exists():
        results_summary["dataset_summary"] = json.loads(summary_path.read_text(encoding="utf-8"))

    results_json = ARTIFACTS_DIR / "results_summary.json"
    results_json.write_text(json.dumps(results_summary, indent=2), encoding="utf-8")

    logger.info("=== Comparison Table ===\n%s", comp_df.to_string(index=False))
    logger.info("Total experiment time: %.2fs | Est. EC2 compute cost: $%.6f", total_elapsed, est_run_cost_usd)

    if use_s3:
        upload_directory(ARTIFACTS_DIR, S3_ARTIFACTS_PREFIX, bucket=bucket, region=region)
        logger.info("Uploaded all artifacts and logs to s3://%s/%s/", bucket, S3_ARTIFACTS_PREFIX)

    return results_summary


def main():
    parser = argparse.ArgumentParser(description="Train & evaluate Cost-Aware LLM Routers on AWS EC2.")
    parser.add_argument("--no-s3", action="store_true", help="Run locally without S3 upload/download.")
    parser.add_argument("--bucket", type=str, default=S3_BUCKET)
    parser.add_argument("--region", type=str, default=AWS_REGION)
    args = parser.parse_args()

    run_training_and_evaluation(
        use_s3=not args.no_s3,
        bucket=args.bucket,
        region=args.region,
    )


if __name__ == "__main__":
    main()
