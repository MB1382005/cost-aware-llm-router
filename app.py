"""CS489 Phase 2 Live Cloud Prototype: Cost-Aware Query Router across LLMs."""

import json
import socket
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.config import ARTIFACTS_DIR, AWS_REGION, S3_ARTIFACTS_PREFIX, S3_BUCKET
from src.features import QueryEmbedder, normalize_prompt
from src.s3_utils import ensure_local_from_s3

st.set_page_config(
    page_title="CS489 — Cost-Aware LLM Query Router (AWS)",
    page_icon="☁️",
    layout="wide",
)

SAMPLE_PROMPTS = {
    "Simple Factual Question": "What is the capital city of Egypt and which river flows through it?",
    "Python Coding Task": (
        "Write a Python function `longest_palindromic_substring(s: str) -> str` "
        "that runs in O(n^2) time and O(1) extra space, with unit tests."
    ),
    "Multi-Step Math Problem": (
        "A cloud server costs $0.10175 per hour and handles 420 routing queries per second. "
        "If an application processes 2.5 million queries per day, calculate the monthly compute "
        "cost and the per-query routing overhead in USD."
    ),
    "Multiple-Choice Reasoning (MMLU style)": (
        "Which AWS service provides object storage with 11 nines of durability and supports "
        "server-side encryption (SSE-S3)?\n"
        "(A) Amazon EBS\n(B) Amazon S3\n(C) Amazon EC2\n(D) Amazon VPC"
    ),
}


@st.cache_resource
def load_bundle():
    bundle_local = ensure_local_from_s3(
        f"{S3_ARTIFACTS_PREFIX}/router_bundle.joblib",
        ARTIFACTS_DIR / "router_bundle.joblib",
        bucket=S3_BUCKET,
        region=AWS_REGION,
        use_s3=True,
    )
    if bundle_local is None or not bundle_local.exists():
        return None, None
    bundle = joblib.load(bundle_local)
    embedder = QueryEmbedder.from_serializable_state(bundle["embedder_state"])
    return bundle, embedder


@st.cache_data
def load_results_summary():
    p = ensure_local_from_s3(
        f"{S3_ARTIFACTS_PREFIX}/results_summary.json",
        ARTIFACTS_DIR / "results_summary.json",
        bucket=S3_BUCKET,
        region=AWS_REGION,
        use_s3=True,
    )
    if p and p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


def main():
    st.title("☁️ Cost-Aware Query Routing Across LLMs")
    st.caption(
        f"CS489 Cloud Computing — Phase 2 Live Prototype | "
        f"Host: `{socket.gethostname()}` | AWS Region: `{AWS_REGION}` | S3 Bucket: `s3://{S3_BUCKET}`"
    )

    bundle, embedder = load_bundle()
    if bundle is None:
        st.error(
            "Trained router bundle not found locally or in S3. "
            "Run `python -m src.preprocess` and `python -m src.train_eval` on EC2 first."
        )
        st.stop()

    tab_demo, tab_results = st.tabs(["🚀 Live Query Router", "📊 Cloud Experiment Results"])

    with tab_demo:
        col_left, col_right = st.columns([1.2, 1.0], gap="large")

        with col_left:
            st.subheader("1. Enter a User Query")
            preset = st.selectbox("Or load a sample query:", ["Custom"] + list(SAMPLE_PROMPTS.keys()))
            default_text = SAMPLE_PROMPTS.get(preset, "")
            prompt_text = st.text_area(
                "Prompt to route:",
                value=default_text,
                height=160,
                placeholder="Type any question, coding task, or math problem...",
            )

            router_choice = st.radio(
                "Routing Strategy:",
                ["Proposed: Query-Specific-Cost Router", "Baseline: Constant-Cost Predictive Router"],
                horizontal=True,
            )

            default_lam = (
                bundle["default_lambda_proposed"]
                if "Proposed" in router_choice
                else bundle["default_lambda_cc"]
            )
            lam = st.slider(
                "Quality-vs-Cost Trade-off (λ) — higher λ prioritizes accuracy, lower λ prioritizes cost savings",
                min_value=0.0005,
                max_value=0.50,
                value=float(min(max(default_lam, 0.0005), 0.50)),
                step=0.0025,
                format="%.4f",
            )

            run_btn = st.button("⚡ Route Query on AWS", type="primary", use_container_width=True)

        with col_right:
            st.subheader("2. Live Routing Decision")
            if run_btn and prompt_text.strip():
                clean_q = normalize_prompt(prompt_text)

                t0 = time.perf_counter()
                emb, struct = embedder.transform([clean_q])
                X_full = np.hstack([emb, struct])
                if "Proposed" in router_choice:
                    q_hat, c_hat = bundle["proposed_router"].predict_quality_and_cost(X_full)
                else:
                    q_hat, c_hat = bundle["constant_cost_router"].predict_quality_and_cost(emb)
                latency_ms = (time.perf_counter() - t0) * 1000.0

                router_overhead_usd = (latency_ms / 1000.0 / 3600.0) * bundle["ec2_hourly_cost_usd"]
                utility = lam * q_hat[0] - (c_hat[0] + router_overhead_usd)
                chosen_idx = int(np.argmax(utility))
                models = bundle["models"]
                chosen_model = models[chosen_idx]
                large_idx = bundle["always_large_idx"]
                large_cost = float(c_hat[0, large_idx]) if float(c_hat[0, large_idx]) > 0 else bundle["always_large_avg_cost"]
                chosen_cost = float(c_hat[0, chosen_idx]) + router_overhead_usd
                savings_pct = (1.0 - chosen_cost / max(large_cost, 1e-9)) * 100.0

                st.success(f"**Selected LLM:** `{chosen_model}`")

                m1, m2, m3 = st.columns(3)
                m1.metric("Predicted Quality", f"{q_hat[0, chosen_idx]*100:.1f}%")
                m2.metric("Est. Cost / 1K Queries", f"${chosen_cost*1000:.3f}")
                m3.metric("Savings vs. Always-Large", f"{savings_pct:.1f}%")

                m4, m5 = st.columns(2)
                m4.metric("Live Routing Latency", f"{latency_ms:.2f} ms")
                m5.metric("EC2 Router Overhead / 1K", f"${router_overhead_usd*1000:.6f}")

                df_models = pd.DataFrame({
                    "Candidate LLM": models,
                    "Predicted Quality (%)": np.round(q_hat[0] * 100.0, 2),
                    "Predicted Cost / 1K ($)": np.round(c_hat[0] * 1000.0, 4),
                    "Utility Score": np.round(utility, 5),
                }).sort_values("Utility Score", ascending=False)
                st.dataframe(df_models, use_container_width=True, hide_index=True)
            else:
                st.info("Enter a prompt on the left and click **Route Query on AWS** to inspect live routing.")

    with tab_results:
        st.subheader("Genuine Cloud Benchmark Results (RouterBench Test Set)")
        summary = load_results_summary()
        if summary:
            env = summary.get("aws_environment", {})
            st.markdown(
                f"**Execution Environment:** `{env.get('ec2_instance_type')}` "
                f"({env.get('cpu_count')} vCPU, {env.get('ram_gb')} GB RAM) in `{env.get('region')}` | "
                f"Seeds: `{summary.get('seeds')}` | "
                f"Oracle AIQ: `{summary.get('oracle_aiq')}`"
            )
            st.dataframe(pd.DataFrame(summary["comparison_table"]), use_container_width=True, hide_index=True)

            c1, c2 = st.columns(2)
            for col, fname, cap in [
                (c1, "fig_cost_quality_curve.png", "Cost–Quality Trade-off Curve"),
                (c2, "fig_baseline_vs_proposed.png", "Baseline vs. Proposed Comparison"),
            ]:
                img_path = ensure_local_from_s3(
                    f"{S3_ARTIFACTS_PREFIX}/{fname}",
                    ARTIFACTS_DIR / fname,
                    bucket=S3_BUCKET,
                    region=AWS_REGION,
                    use_s3=True,
                )
                if img_path and img_path.exists():
                    col.image(str(img_path), caption=cap, use_container_width=True)

            scale_img = ensure_local_from_s3(
                f"{S3_ARTIFACTS_PREFIX}/fig_cloud_scalability.png",
                ARTIFACTS_DIR / "fig_cloud_scalability.png",
                bucket=S3_BUCKET,
                region=AWS_REGION,
                use_s3=True,
            )
            if scale_img and scale_img.exists():
                st.image(str(scale_img), caption="AWS EC2 Scalability (1 vs. 2 vs. 4 Workers)", width=760)
        else:
            st.warning("No experiment summary found yet. Run `python -m src.train_eval` on EC2.")


if __name__ == "__main__":
    main()
