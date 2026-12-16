"""CS489 Phase 2 Live Cloud Prototype: Cost-Aware LLM Query Routing Control Plane."""

import json
import platform
import socket
import time
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import psutil
import streamlit as st

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import ARTIFACTS_DIR, AWS_REGION, S3_ARTIFACTS_PREFIX, S3_BUCKET
from src.features import (
    QueryEmbedder,
    STRUCTURAL_FEATURE_NAMES,
    extract_structural_features,
    normalize_prompt,
)
from src.s3_utils import ensure_local_from_s3, get_s3_client


def log_routing_event_to_s3(event: dict) -> str:
    """Persist a live routing decision JSON record to Amazon S3 (live_logs/)."""
    ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    key = f"live_logs/route_{ts}_{int(time.time() * 1000) % 10000}.json"
    client = get_s3_client(region=AWS_REGION)
    client.put_object(
        Bucket=S3_BUCKET,
        Key=key,
        Body=json.dumps(event, indent=2).encode("utf-8"),
        ContentType="application/json",
    )
    return f"s3://{S3_BUCKET}/{key}"

st.set_page_config(
    page_title="CloudRoute AI — Cost-Aware LLM Router (AWS)",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom Modern Cloud Control-Plane Styling ---
st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at top right, #0f172a 0%, #090d16 55%, #060910 100%);
        color: #e2e8f0;
    }
    section[data-testid="stSidebar"] {
        background: #0b1120;
        border-right: 1px solid rgba(148, 163, 184, 0.14);
    }
    .hero-card {
        background: linear-gradient(135deg, rgba(30, 58, 138, 0.45) 0%, rgba(15, 23, 42, 0.85) 60%, rgba(6, 78, 59, 0.35) 100%);
        border: 1px solid rgba(96, 165, 250, 0.28);
        border-radius: 16px;
        padding: 22px 26px;
        margin-bottom: 18px;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #f8fafc;
        margin: 0 0 6px 0;
    }
    .hero-sub {
        color: #94a3b8;
        font-size: 0.95rem;
        margin: 0 0 12px 0;
    }
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
    }
    .pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 11px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(30, 41, 59, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.25);
        color: #cbd5e1;
    }
    .pill-live {
        background: rgba(16, 185, 129, 0.16);
        border-color: rgba(16, 185, 129, 0.45);
        color: #34d399;
    }
    .pill-aws {
        background: rgba(245, 158, 11, 0.15);
        border-color: rgba(245, 158, 11, 0.45);
        color: #fbbf24;
    }
    .pipeline-bar {
        display: grid;
        grid-template-columns: repeat(5, 1fr);
        gap: 8px;
        margin: 12px 0 20px 0;
    }
    .pipe-step {
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid rgba(99, 102, 241, 0.28);
        border-radius: 10px;
        padding: 10px 12px;
        text-align: center;
    }
    .pipe-num {
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #60a5fa;
        font-weight: 700;
    }
    .pipe-label {
        font-size: 0.84rem;
        font-weight: 600;
        color: #f1f5f9;
        margin-top: 2px;
    }
    .winner-box {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.18), rgba(37, 99, 235, 0.18));
        border: 1px solid rgba(52, 211, 153, 0.55);
        border-radius: 14px;
        padding: 18px 20px;
        margin-bottom: 14px;
    }
    .winner-tag {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.09em;
        color: #34d399;
    }
    .winner-model {
        font-size: 1.45rem;
        font-weight: 800;
        color: #ffffff;
        margin: 4px 0 2px 0;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }
    .compare-card {
        background: rgba(15, 23, 42, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 12px;
        padding: 14px 16px;
        height: 100%;
    }
    .kpi-card {
        background: rgba(15, 23, 42, 0.82);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 12px;
        padding: 12px 14px;
    }
    .kpi-label {
        font-size: 0.75rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .kpi-val {
        font-size: 1.35rem;
        font-weight: 800;
        color: #f8fafc;
        margin-top: 2px;
    }
    .kpi-delta {
        font-size: 0.78rem;
        color: #34d399;
        margin-top: 2px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

SAMPLE_PROMPTS = {
    "Simple QA": (
        "What is the capital city of Egypt, and which river runs through it?"
    ),
    "Python Coding": (
        "Write a Python function `longest_palindromic_substring(s: str) -> str` "
        "in O(n^2) time and O(1) extra space, including edge-case unit tests."
    ),
    "Math Reasoning": (
        "An AWS m7i-flex.large instance costs $0.10175/hour and routes 150,000 queries/sec. "
        "If an enterprise processes 4.2 million LLM queries/month and saves $2.61 per 1,000 "
        "queries, compute the net monthly savings after subtracting 24/7 EC2 hosting cost."
    ),
    "Cloud MCQ (MMLU)": (
        "Which AWS mechanism grants an EC2 instance temporary credentials to access "
        "Amazon S3 without storing static access keys in application code?\n"
        "(A) Security Group\n(B) IAM Instance Profile Role\n"
        "(C) Elastic IP\n(D) VPC Internet Gateway"
    ),
}


def classify_model_tier(model_name: str, cost_per_1k: float) -> str:
    low = model_name.lower()
    if "gpt-4" in low or "claude-v2" in low or cost_per_1k >= 1.5:
        return "Flagship"
    if cost_per_1k <= 0.25 or "7b" in low or "instant" in low or "3.5" in low:
        return "Economy"
    return "Mid-Tier"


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


def plot_live_model_scatter(df_models: pd.DataFrame, chosen_model: str, large_model: str):
    """Render a dark-themed Quality vs. Cost scatter chart of all 11 candidate LLMs."""
    fig, ax = plt.subplots(figsize=(6.8, 3.9), dpi=180)
    fig.patch.set_facecolor("#0b1120")
    ax.set_facecolor("#0f172a")

    for _, row in df_models.iterrows():
        name = row["Candidate LLM"]
        x = row["Pred. Cost / 1K ($)"]
        y = row["Pred. Quality (%)"]
        short = name.split("/")[-1]

        if name == chosen_model:
            ax.scatter([x], [y], s=190, color="#10b981", edgecolors="#ffffff", linewidth=1.6, zorder=6)
            ax.annotate(
                f"★ {short}",
                (x, y),
                textcoords="offset points",
                xytext=(8, 6),
                color="#34d399",
                fontsize=8.5,
                fontweight="bold",
            )
        elif name == large_model:
            ax.scatter([x], [y], s=130, color="#ef4444", marker="D", edgecolors="#ffffff", linewidth=1.0, zorder=5)
            ax.annotate(
                short,
                (x, y),
                textcoords="offset points",
                xytext=(-6, -13),
                color="#fca5a5",
                fontsize=7.8,
            )
        else:
            ax.scatter([x], [y], s=65, color="#60a5fa", alpha=0.82, zorder=4)
            ax.annotate(
                short,
                (x, y),
                textcoords="offset points",
                xytext=(5, 4),
                color="#cbd5e1",
                fontsize=7.0,
                alpha=0.88,
            )

    ax.set_xlabel("Predicted Cost per 1,000 Queries (USD)", color="#cbd5e1", fontsize=9)
    ax.set_ylabel("Predicted Answer Quality (%)", color="#cbd5e1", fontsize=9)
    ax.set_title("Candidate LLM Pool: Quality vs. Query-Specific Cost", color="#f8fafc", fontsize=10, fontweight="bold")
    ax.tick_params(colors="#94a3b8", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(True, linestyle=":", color="#334155", alpha=0.7)
    plt.tight_layout()
    return fig


def main():
    bundle, embedder = load_bundle()
    summary = load_results_summary()

    # --- Hero Header ---
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-title">⚡ CloudRoute AI — Cost-Aware LLM Query Router</div>
            <div class="hero-sub">
                CS489 Cloud Computing (Phase 2) • Dynamic Multi-LLM Inference Routing with Query-Specific Cost Prediction
            </div>
            <div class="pill-row">
                <span class="pill pill-live">● LIVE ON AWS EC2</span>
                <span class="pill pill-aws">Region: {AWS_REGION}</span>
                <span class="pill">Instance: {bundle['ec2_instance_type'] if bundle else 'm7i-flex.large'}</span>
                <span class="pill">Storage: s3://{S3_BUCKET}</span>
                <span class="pill">Host: {socket.gethostname()}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if bundle is None:
        st.error(
            "Trained router bundle not found locally or in S3. "
            "Run `python -m src.preprocess` and `python -m src.train_eval` on EC2 first."
        )
        st.stop()

    # --- Sidebar Control Panel ---
    with st.sidebar:
        st.markdown("### 🎛️ Routing Policy Controls")
        policy_mode = st.selectbox(
            "Preset Optimization Mode",
            ["Balanced (95% Accuracy Target)", "Maximum Cost Savings", "Maximum Quality", "Custom λ"],
        )
        if policy_mode == "Balanced (95% Accuracy Target)":
            lam = float(bundle["default_lambda_proposed"])
        elif policy_mode == "Maximum Cost Savings":
            lam = 0.0050
        elif policy_mode == "Maximum Quality":
            lam = 0.2500
        else:
            lam = st.slider(
                "Trade-off Parameter (λ)",
                min_value=0.0005,
                max_value=0.5000,
                value=float(bundle["default_lambda_proposed"]),
                step=0.0025,
                format="%.4f",
            )
        st.caption(f"Active utility rule: `argmax [ {lam:.4f} · q̂(x) − (ĉ(x) + c_router) ]`")

        st.divider()
        st.markdown("### 💼 Cloud Scale Simulator")
        monthly_k_queries = st.slider(
            "Monthly Traffic (in thousands of queries)",
            min_value=10,
            max_value=1000,
            value=100,
            step=10,
            help="Estimate monthly cloud LLM spending at your traffic volume.",
        )

        st.divider()
        st.markdown("### 👥 Project Team (CS489)")
        st.markdown(
            "- **Mohamed Bahaa** (`247319`)\n"
            "- **Gerges William** (`248271`)\n"
            "- **Nourhan Diaa** (`243667`)\n"
            "- **Mariam Hassan** (`246557`)"
        )

    # --- Main Navigation Tabs ---
    tab_live, tab_bench, tab_cloud = st.tabs([
        "⚡ Live Query Router",
        "📊 AWS Benchmark & Scalability",
        "☁️ Cloud Architecture & Telemetry",
    ])

    # ==================== TAB 1: LIVE QUERY ROUTER ====================
    with tab_live:
        st.markdown(
            """
            <div class="pipeline-bar">
                <div class="pipe-step"><div class="pipe-num">Stage 1</div><div class="pipe-label">User Query</div></div>
                <div class="pipe-step"><div class="pipe-num">Stage 2</div><div class="pipe-label">MiniLM + 12 Features</div></div>
                <div class="pipe-step"><div class="pipe-num">Stage 3</div><div class="pipe-label">Quality MLP & Cost Ridge</div></div>
                <div class="pipe-step"><div class="pipe-num">Stage 4</div><div class="pipe-label">Utility Optimizer</div></div>
                <div class="pipe-step"><div class="pipe-num">Stage 5</div><div class="pipe-label">Optimal LLM Dispatch</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if "active_prompt" not in st.session_state:
            st.session_state["active_prompt"] = SAMPLE_PROMPTS["Simple QA"]

        st.markdown("**Quick Test Queries:**")
        qcols = st.columns(len(SAMPLE_PROMPTS))
        for col, (label, text) in zip(qcols, SAMPLE_PROMPTS.items()):
            if col.button(label, use_container_width=True):
                st.session_state["active_prompt"] = text

        prompt_text = st.text_area(
            "Enter any prompt to route live across 11 candidate LLMs on AWS EC2:",
            key="active_prompt",
            height=115,
        )

        route_clicked = st.button("⚡ Route Prompt Live on AWS EC2", type="primary", use_container_width=True)

        if route_clicked or prompt_text.strip():
            clean_q = normalize_prompt(prompt_text)
            if not clean_q:
                st.warning("Please enter a prompt to route.")
            else:
                # Live inference on AWS EC2
                t0 = time.perf_counter()
                emb, struct = embedder.transform([clean_q])
                X_full = np.hstack([emb, struct])
                q_prop, c_prop = bundle["proposed_router"].predict_quality_and_cost(X_full)
                prop_latency_ms = (time.perf_counter() - t0) * 1000.0

                t1 = time.perf_counter()
                q_cc, c_cc = bundle["constant_cost_router"].predict_quality_and_cost(emb)
                cc_latency_ms = (time.perf_counter() - t1) * 1000.0

                router_ovh_usd = (prop_latency_ms / 1000.0 / 3600.0) * bundle["ec2_hourly_cost_usd"]
                models = bundle["models"]
                large_idx = bundle["always_large_idx"]
                large_model = bundle["always_large_model"]

                # Proposed decision
                util_prop = lam * q_prop[0] - (c_prop[0] + router_ovh_usd)
                idx_prop = int(np.argmax(util_prop))
                chosen_prop = models[idx_prop]
                cost_prop_1k = (float(c_prop[0, idx_prop]) + router_ovh_usd) * 1000.0
                qual_prop = float(q_prop[0, idx_prop]) * 100.0

                # Constant-Cost Baseline decision
                util_cc = lam * q_cc[0] - c_cc[0]
                idx_cc = int(np.argmax(util_cc))
                chosen_cc = models[idx_cc]
                cost_cc_1k = float(c_prop[0, idx_cc]) * 1000.0
                qual_cc = float(q_cc[0, idx_cc]) * 100.0

                # Always-Large reference
                large_cost_1k = (
                    float(c_prop[0, large_idx]) * 1000.0
                    if float(c_prop[0, large_idx]) > 0
                    else bundle["always_large_avg_cost"] * 1000.0
                )
                large_qual = float(q_prop[0, large_idx]) * 100.0
                savings_pct = (1.0 - cost_prop_1k / max(large_cost_1k, 1e-9)) * 100.0
                tier = classify_model_tier(chosen_prop, cost_prop_1k)

                # Monthly cloud savings projection
                monthly_large = large_cost_1k * monthly_k_queries
                monthly_prop = cost_prop_1k * monthly_k_queries
                monthly_saved = max(monthly_large - monthly_prop, 0.0)

                # Persist live routing event to Amazon S3 when user explicitly clicks Route
                if route_clicked:
                    try:
                        s3_log_uri = log_routing_event_to_s3({
                            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                            "host": socket.gethostname(),
                            "region": AWS_REGION,
                            "instance_type": bundle["ec2_instance_type"],
                            "lambda": round(float(lam), 5),
                            "prompt_preview": clean_q[:160],
                            "proposed_model": chosen_prop,
                            "proposed_pred_quality_pct": round(qual_prop, 2),
                            "proposed_cost_per_1k_usd": round(cost_prop_1k, 4),
                            "baseline_constant_cost_model": chosen_cc,
                            "baseline_always_large_model": large_model,
                            "savings_vs_always_large_pct": round(savings_pct, 2),
                            "live_latency_ms": round(prop_latency_ms, 3),
                        })
                        st.session_state["last_s3_log_uri"] = s3_log_uri
                    except Exception as exc:
                        st.session_state["last_s3_log_uri"] = f"S3 log warning: {exc}"

                if st.session_state.get("last_s3_log_uri"):
                    st.caption(f"☁️ Live Telemetry Persisted: `{st.session_state['last_s3_log_uri']}`")

                # --- Winner Banner + KPI Strip ---
                st.markdown(
                    f"""
                    <div class="winner-box">
                        <div class="winner-tag">Optimal Model Dispatched by Proposed Router • {tier} Tier</div>
                        <div class="winner-model">{chosen_prop}</div>
                        <div style="color:#cbd5e1;font-size:0.88rem;">
                            Saves <b>{savings_pct:.1f}%</b> vs. Always-Large (<code>{large_model}</code>) while preserving
                            <b>{(qual_prop / max(large_qual, 1e-6)) * 100:.1f}%</b> of flagship predicted quality.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                k1, k2, k3, k4 = st.columns(4)
                k1.markdown(
                    f'<div class="kpi-card"><div class="kpi-label">Predicted Quality</div>'
                    f'<div class="kpi-val">{qual_prop:.1f}%</div>'
                    f'<div class="kpi-delta">Flagship ref: {large_qual:.1f}%</div></div>',
                    unsafe_allow_html=True,
                )
                k2.markdown(
                    f'<div class="kpi-card"><div class="kpi-label">Query Cost / 1K</div>'
                    f'<div class="kpi-val">${cost_prop_1k:.3f}</div>'
                    f'<div class="kpi-delta">↓ {savings_pct:.1f}% vs. ${large_cost_1k:.3f}</div></div>',
                    unsafe_allow_html=True,
                )
                k3.markdown(
                    f'<div class="kpi-card"><div class="kpi-label">Live EC2 Latency</div>'
                    f'<div class="kpi-val">{prop_latency_ms:.1f} ms</div>'
                    f'<div class="kpi-delta">Overhead: ${router_ovh_usd*1000:.6f} / 1K</div></div>',
                    unsafe_allow_html=True,
                )
                k4.markdown(
                    f'<div class="kpi-card"><div class="kpi-label">Est. Monthly Savings ({monthly_k_queries}K req)</div>'
                    f'<div class="kpi-val">${monthly_saved:,.2f}</div>'
                    f'<div class="kpi-delta">${monthly_prop:,.2f}/mo vs. ${monthly_large:,.2f}/mo</div></div>',
                    unsafe_allow_html=True,
                )

                st.write("")

                # --- Side-by-side 3-way Strategy Comparison ---
                c_prop_col, c_cc_col, c_al_col = st.columns(3)
                with c_prop_col:
                    st.markdown(
                        f"""
                        <div class="compare-card" style="border-color:rgba(52,211,153,0.5);">
                            <div style="color:#34d399;font-size:0.78rem;font-weight:700;">PROPOSED: QUERY-SPECIFIC-COST</div>
                            <div style="font-size:1.05rem;font-weight:700;color:#fff;margin:4px 0;">{chosen_prop}</div>
                            <div style="color:#cbd5e1;font-size:0.85rem;">
                                Quality: <b>{qual_prop:.1f}%</b><br>
                                Cost / 1K: <b>${cost_prop_1k:.3f}</b><br>
                                Decision Latency: <b>{prop_latency_ms:.1f} ms</b>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with c_cc_col:
                    st.markdown(
                        f"""
                        <div class="compare-card" style="border-color:rgba(251,191,36,0.45);">
                            <div style="color:#fbbf24;font-size:0.78rem;font-weight:700;">BASELINE: CONSTANT-COST ROUTER</div>
                            <div style="font-size:1.05rem;font-weight:700;color:#fff;margin:4px 0;">{chosen_cc}</div>
                            <div style="color:#cbd5e1;font-size:0.85rem;">
                                Quality: <b>{qual_cc:.1f}%</b><br>
                                Cost / 1K: <b>${cost_cc_1k:.3f}</b><br>
                                Decision Latency: <b>{cc_latency_ms:.2f} ms</b>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with c_al_col:
                    st.markdown(
                        f"""
                        <div class="compare-card" style="border-color:rgba(239,68,68,0.45);">
                            <div style="color:#f87171;font-size:0.78rem;font-weight:700;">BASELINE: ALWAYS-LARGE LLM</div>
                            <div style="font-size:1.05rem;font-weight:700;color:#fff;margin:4px 0;">{large_model}</div>
                            <div style="color:#cbd5e1;font-size:0.85rem;">
                                Quality: <b>{large_qual:.1f}%</b><br>
                                Cost / 1K: <b>${large_cost_1k:.3f}</b><br>
                                Savings: <b>0.0% (No Routing)</b>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                st.write("")

                # --- Scatter Chart + Candidate Table ---
                df_models = pd.DataFrame({
                    "Candidate LLM": models,
                    "Tier": [classify_model_tier(m, float(c_prop[0, i]) * 1000.0) for i, m in enumerate(models)],
                    "Pred. Quality (%)": np.round(q_prop[0] * 100.0, 2),
                    "Pred. Cost / 1K ($)": np.round(c_prop[0] * 1000.0, 4),
                    "Utility Score": np.round(util_prop, 5),
                }).sort_values("Utility Score", ascending=False)

                vis_left, vis_right = st.columns([1.15, 1.0], gap="medium")
                with vis_left:
                    fig = plot_live_model_scatter(df_models, chosen_prop, large_model)
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)
                with vis_right:
                    st.markdown("**All 11 Candidate LLMs Ranked by Utility**")
                    st.dataframe(df_models, use_container_width=True, hide_index=True, height=345)

                # --- Query Complexity X-Ray ---
                with st.expander("🔍 Query Complexity X-Ray (12 Structural Features Fed into Cost Predictor)"):
                    raw_struct = extract_structural_features([clean_q])[0]
                    xray_df = pd.DataFrame({
                        "Feature": STRUCTURAL_FEATURE_NAMES,
                        "Extracted Value": np.round(raw_struct, 4),
                    })
                    st.dataframe(xray_df.T, use_container_width=True)

    # ==================== TAB 2: AWS BENCHMARK & SCALABILITY ====================
    with tab_bench:
        st.subheader("Genuine Cloud Evaluation Results (RouterBench — 36,481 Unique Prompts)")
        if summary:
            env = summary.get("aws_environment", {})
            ds = summary.get("dataset_summary", {})
            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Unique Prompts", f"{ds.get('final_unique_prompts', 36481):,}")
            b2.metric("Inference Records", f"{ds.get('total_inference_records', 401291):,}")
            b3.metric("Oracle AIQ", f"{summary.get('oracle_aiq', 0):.4f}")
            b4.metric("EC2 Experiment Cost", f"${summary.get('estimated_ec2_compute_cost_usd', 0):.6f}")

            st.caption(
                f"Executed on AWS `{env.get('ec2_instance_type')}` ({env.get('cpu_count')} vCPU, "
                f"{env.get('ram_gb')} GB RAM) in `{env.get('region')}` | "
                f"Prompt-Level Split: `70% Train / 15% Val / 15% Test` | Seeds: `{summary.get('seeds')}`"
            )

            st.dataframe(pd.DataFrame(summary["comparison_table"]), use_container_width=True, hide_index=True)

            g1, g2 = st.columns(2)
            for col, fname, cap in [
                (g1, "fig_cost_quality_curve.png", "Cost–Quality Trade-off Curve (Test Set)"),
                (g2, "fig_baseline_vs_proposed.png", "Baseline vs. Proposed Accuracy & Cost"),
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
                st.image(str(scale_img), caption="AWS EC2 Scalability Benchmark (1 vs. 2 vs. 4 Workers)", width=780)
        else:
            st.warning("No experiment summary found yet. Run `python -m src.train_eval` on EC2.")

    # ==================== TAB 3: CLOUD ARCHITECTURE & TELEMETRY ====================
    with tab_cloud:
        st.subheader("Live AWS Cloud Infrastructure & Execution Telemetry")
        t1, t2, t3, t4 = st.columns(4)
        t1.metric("EC2 CPU Usage", f"{psutil.cpu_percent(interval=0.2):.1f}%")
        vm = psutil.virtual_memory()
        t2.metric("EC2 RAM Used", f"{vm.used / (1024**3):.2f} / {vm.total / (1024**3):.2f} GB")
        t3.metric("AWS Region", AWS_REGION)
        t4.metric("Auth Method", "IAM Role (Keyless)")

        st.markdown(
            f"""
            | AWS Service | Resource / Configuration | Security & Role |
            | :--- | :--- | :--- |
            | **Amazon S3** | `s3://{S3_BUCKET}` (`raw/`, `processed/`, `artifacts/`) | SSE-S3 encryption, Block All Public Access |
            | **Amazon EC2** | `{bundle['ec2_instance_type']}` (2 vCPU, 8 GiB RAM, Ubuntu 24.04) | Hosts preprocessing, training, evaluation & live UI |
            | **Amazon EBS** | `20 GiB gp3 SSD` root volume | Stores local cache & virtual environment |
            | **AWS IAM** | `cs489-ec2-s3-role` (EC2 Instance Profile) | Zero hardcoded AWS credentials in codebase |
            | **Amazon VPC & SG** | `vpc-0786916a826222cab` / `sg-063ddaaa7b2dcd913` | Port `22` restricted; Port `8501` open for demo |
            | **CloudWatch & Billing** | AWS Free Tier Credits (`$100`) | Live telemetry & cost tracking |
            """
        )

        log_path = ensure_local_from_s3(
            f"{S3_ARTIFACTS_PREFIX}/execution.log",
            ARTIFACTS_DIR / "execution.log",
            bucket=S3_BUCKET,
            region=AWS_REGION,
            use_s3=True,
        )
        if log_path and log_path.exists():
            st.markdown("**Cloud Execution Log (`artifacts/execution.log` from AWS EC2):**")
            st.code(log_path.read_text(encoding="utf-8"), language="text")


if __name__ == "__main__":
    main()
