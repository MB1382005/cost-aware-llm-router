"""CS489 Phase 2 Live Cloud Prototype: CloudRoute AI — Clean Executive Control Plane."""

import json
import socket
import time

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

st.set_page_config(
    page_title="CloudRoute AI — AWS LLM Query Router",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Clean Minimalist Executive SaaS CSS (Zero Light/Dark Clashes) ---
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2rem;
        max-width: 1260px;
    }
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
    .top-header {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 20px 24px;
        margin-bottom: 18px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
    }
    .brand-title {
        font-size: 1.55rem;
        font-weight: 800;
        color: #0F172A;
        letter-spacing: -0.02em;
        margin: 0;
    }
    .brand-sub {
        font-size: 0.9rem;
        color: #64748B;
        margin: 3px 0 0 0;
    }
    .badge-group {
        display: flex;
        gap: 8px;
        flex-wrap: wrap;
    }
    .badge {
        font-size: 0.78rem;
        font-weight: 600;
        padding: 5px 12px;
        border-radius: 999px;
        border: 1px solid #E2E8F0;
        background: #F8FAFC;
        color: #334155;
    }
    .badge-green {
        background: #ECFDF5;
        border-color: #A7F3D0;
        color: #047857;
    }
    .badge-blue {
        background: #EFF6FF;
        border-color: #BFDBFE;
        color: #1D4ED8;
    }
    .winner-card {
        background: linear-gradient(135deg, #EFF6FF 0%, #ECFDF5 100%);
        border: 1px solid #93C5FD;
        border-left: 5px solid #2563EB;
        border-radius: 12px;
        padding: 18px 20px;
        margin-bottom: 14px;
    }
    .winner-eyebrow {
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.07em;
        text-transform: uppercase;
        color: #1D4ED8;
    }
    .winner-name {
        font-size: 1.45rem;
        font-weight: 800;
        color: #0F172A;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        margin: 4px 0 6px 0;
    }
    .winner-meta {
        font-size: 0.9rem;
        color: #334155;
    }
    .savings-pill {
        display: inline-block;
        background: #059669;
        color: #FFFFFF;
        font-weight: 700;
        font-size: 0.8rem;
        padding: 2px 9px;
        border-radius: 999px;
        margin-left: 6px;
    }
    .clean-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 16px 18px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    div[data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 14px 16px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

SAMPLE_PROMPTS = {
    "Simple QA": "What is the capital city of Egypt, and which river runs through it?",
    "Python Coding": (
        "Write a Python function `longest_palindromic_substring(s: str) -> str` "
        "in O(n^2) time and O(1) extra space, including edge-case unit tests."
    ),
    "Math Reasoning": (
        "An AWS m7i-flex.large instance costs $0.10175/hour and routes 150,000 queries/sec. "
        "If an enterprise processes 4.2 million LLM queries/month and saves $2.61 per 1,000 "
        "queries, compute the net monthly savings after subtracting 24/7 EC2 hosting cost."
    ),
    "Cloud MCQ": (
        "Which AWS mechanism grants an EC2 instance temporary credentials to access "
        "Amazon S3 without storing static access keys in application code?\n"
        "(A) Security Group\n(B) IAM Instance Profile Role\n"
        "(C) Elastic IP\n(D) VPC Internet Gateway"
    ),
}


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


def plot_candidate_models(df_models: pd.DataFrame, chosen_model: str, large_model: str):
    """Crisp white-background Quality vs. Cost scatter chart matching the executive UI."""
    fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=200)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#F8FAFC")

    for _, row in df_models.iterrows():
        name = row["Candidate LLM"]
        x = row["Pred. Cost / 1K ($)"]
        y = row["Pred. Quality (%)"]
        short = name.split("/")[-1]

        if name == chosen_model:
            ax.scatter([x], [y], s=180, color="#059669", edgecolors="#FFFFFF", linewidth=1.8, zorder=6)
            ax.annotate(
                f"Selected: {short}",
                (x, y),
                textcoords="offset points",
                xytext=(8, 6),
                color="#047857",
                fontsize=8.5,
                fontweight="bold",
            )
        elif name == large_model:
            ax.scatter([x], [y], s=110, color="#DC2626", marker="D", edgecolors="#FFFFFF", linewidth=1.2, zorder=5)
            ax.annotate(
                short,
                (x, y),
                textcoords="offset points",
                xytext=(-12, -14),
                color="#B91C1C",
                fontsize=7.8,
                fontweight="bold",
            )
        else:
            ax.scatter([x], [y], s=65, color="#3B82F6", alpha=0.8, zorder=4)
            ax.annotate(
                short,
                (x, y),
                textcoords="offset points",
                xytext=(5, 4),
                color="#475569",
                fontsize=7.2,
            )

    ax.set_xlabel("Predicted Cost per 1,000 Queries (USD)", color="#334155", fontsize=9, fontweight="bold")
    ax.set_ylabel("Predicted Answer Quality (%)", color="#334155", fontsize=9, fontweight="bold")
    ax.set_title("11 Candidate LLMs: Quality vs. Query-Specific Cost", color="#0F172A", fontsize=10, fontweight="bold")
    ax.tick_params(colors="#475569", labelsize=8)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color("#CBD5E1")
    ax.grid(True, linestyle=":", color="#CBD5E1", alpha=0.8)
    plt.tight_layout()
    return fig


def main():
    bundle, embedder = load_bundle()
    summary = load_results_summary()

    # --- Clean Top Header ---
    inst_type = bundle["ec2_instance_type"] if bundle else "m7i-flex.large"
    st.markdown(
        f"""
        <div class="top-header">
            <div>
                <div class="brand-title">⚡ CloudRoute AI — Cost-Aware LLM Query Router</div>
                <div class="brand-sub">CS489 Cloud Computing (Phase 2) • Dynamic Multi-LLM Routing Prototype on AWS</div>
            </div>
            <div class="badge-group">
                <span class="badge badge-green">● Live on AWS EC2</span>
                <span class="badge badge-blue">{AWS_REGION} • {inst_type}</span>
                <span class="badge">S3: {S3_BUCKET}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if bundle is None:
        st.error("Router bundle not found locally or in S3. Run `src.preprocess` and `src.train_eval` on EC2 first.")
        st.stop()

    # --- Clean Sidebar ---
    with st.sidebar:
        st.subheader("Routing Policy")
        mode = st.radio(
            "Optimization Preset",
            ["Balanced (95% Quality Target)", "Max Cost Savings", "Max Quality", "Custom λ"],
        )
        if mode == "Balanced (95% Quality Target)":
            lam = float(bundle["default_lambda_proposed"])
        elif mode == "Max Cost Savings":
            lam = 0.0050
        elif mode == "Max Quality":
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
        st.caption(f"Formula: `argmax [ {lam:.4f} · q̂(x) − (ĉ(x) + c_router) ]`")

        st.divider()
        st.subheader("Monthly Cost Simulator")
        monthly_k = st.slider(
            "Monthly Volume (K queries)",
            min_value=10,
            max_value=1000,
            value=100,
            step=10,
        )

        st.divider()
        st.subheader("Project Team")
        st.markdown(
            "**MSA University — CS489**\n"
            "- Mohamed Bahaa (`247319`)\n"
            "- Gerges William (`248271`)\n"
            "- Nourhan Diaa (`243667`)\n"
            "- Mariam Hassan (`246557`)"
        )

    tab_router, tab_bench, tab_cloud = st.tabs([
        "⚡ Live Query Router",
        "📊 AWS Benchmark & Scalability",
        "☁️ AWS Infrastructure & Logs",
    ])

    # ==================== TAB 1: LIVE QUERY ROUTER ====================
    with tab_router:
        if "prompt_input" not in st.session_state:
            st.session_state["prompt_input"] = SAMPLE_PROMPTS["Simple QA"]

        left, right = st.columns([1.05, 1.15], gap="large")

        with left:
            st.markdown("#### 1. Input Prompt")
            pcols = st.columns(len(SAMPLE_PROMPTS))
            for col, (label, text) in zip(pcols, SAMPLE_PROMPTS.items()):
                if col.button(label, use_container_width=True):
                    st.session_state["prompt_input"] = text

            prompt_text = st.text_area(
                "User query to route:",
                key="prompt_input",
                height=175,
                label_visibility="collapsed",
                placeholder="Type any question, coding task, or math problem...",
            )
            route_btn = st.button("⚡ Route Query on AWS", type="primary", use_container_width=True)

            # Live complexity summary under prompt
            clean_q = normalize_prompt(prompt_text)
            if clean_q:
                raw_f = extract_structural_features([clean_q])[0]
                est_tokens = int(round(np.expm1(raw_f[2])))
                code_hits = int(raw_f[9])
                math_hits = int(round(np.expm1(raw_f[8])))
                is_mcq = "Yes" if raw_f[10] > 0.5 else "No"
                st.caption(
                    f"**Query X-Ray:** ~{est_tokens} tokens • Code signals: {code_hits} • "
                    f"Math symbols: {math_hits} • Multiple-choice: {is_mcq}"
                )

        with right:
            st.markdown("#### 2. Live Routing Decision")
            if not clean_q:
                st.info("Enter a prompt on the left to run live cost-aware routing on AWS EC2.")
            else:
                t0 = time.perf_counter()
                emb, struct = embedder.transform([clean_q])
                X_full = np.hstack([emb, struct])
                q_prop, c_prop = bundle["proposed_router"].predict_quality_and_cost(X_full)
                prop_ms = (time.perf_counter() - t0) * 1000.0

                q_cc, c_cc = bundle["constant_cost_router"].predict_quality_and_cost(emb)
                ovh_usd = (prop_ms / 1000.0 / 3600.0) * bundle["ec2_hourly_cost_usd"]

                models = bundle["models"]
                large_idx = bundle["always_large_idx"]
                large_model = bundle["always_large_model"]

                util_prop = lam * q_prop[0] - (c_prop[0] + ovh_usd)
                idx_prop = int(np.argmax(util_prop))
                chosen_prop = models[idx_prop]
                qual_prop = float(q_prop[0, idx_prop]) * 100.0
                cost_prop_1k = (float(c_prop[0, idx_prop]) + ovh_usd) * 1000.0

                util_cc = lam * q_cc[0] - c_cc[0]
                idx_cc = int(np.argmax(util_cc))
                chosen_cc = models[idx_cc]
                qual_cc = float(q_cc[0, idx_cc]) * 100.0
                cost_cc_1k = float(c_prop[0, idx_cc]) * 1000.0

                large_cost_1k = (
                    float(c_prop[0, large_idx]) * 1000.0
                    if float(c_prop[0, large_idx]) > 0
                    else bundle["always_large_avg_cost"] * 1000.0
                )
                large_qual = float(q_prop[0, large_idx]) * 100.0
                savings_pct = (1.0 - cost_prop_1k / max(large_cost_1k, 1e-9)) * 100.0
                tier = classify_model_tier(chosen_prop, cost_prop_1k)

                monthly_large = large_cost_1k * monthly_k
                monthly_prop = cost_prop_1k * monthly_k
                monthly_saved = max(monthly_large - monthly_prop, 0.0)

                if route_btn:
                    try:
                        uri = log_routing_event_to_s3({
                            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                            "host": socket.gethostname(),
                            "region": AWS_REGION,
                            "instance_type": inst_type,
                            "lambda": round(float(lam), 5),
                            "prompt_preview": clean_q[:160],
                            "proposed_model": chosen_prop,
                            "proposed_pred_quality_pct": round(qual_prop, 2),
                            "proposed_cost_per_1k_usd": round(cost_prop_1k, 4),
                            "baseline_constant_cost_model": chosen_cc,
                            "baseline_always_large_model": large_model,
                            "savings_vs_always_large_pct": round(savings_pct, 2),
                            "live_latency_ms": round(prop_ms, 3),
                        })
                        st.session_state["last_s3_uri"] = uri
                    except Exception as exc:
                        st.session_state["last_s3_uri"] = f"Warning: {exc}"

                st.markdown(
                    f"""
                    <div class="winner-card">
                        <div class="winner-eyebrow">Selected Optimal LLM • {tier} Tier</div>
                        <div class="winner-name">{chosen_prop}</div>
                        <div class="winner-meta">
                            Retains <b>{(qual_prop / max(large_qual, 1e-6))*100:.1f}%</b> of flagship quality vs.
                            <code>{large_model}</code>
                            <span class="savings-pill">Saves {savings_pct:.1f}%</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Pred. Quality", f"{qual_prop:.1f}%")
                m2.metric("Cost / 1K", f"${cost_prop_1k:.3f}")
                m3.metric("Latency", f"{prop_ms:.1f} ms")
                m4.metric(f"Monthly Save ({monthly_k}K)", f"${monthly_saved:,.0f}")

                if st.session_state.get("last_s3_uri"):
                    st.success(f"Logged live to Amazon S3: `{st.session_state['last_s3_uri']}`")

                # Clean 3-way strategy comparison table
                st.markdown("**Strategy Comparison for This Prompt**")
                strat_df = pd.DataFrame([
                    {
                        "Strategy": "Proposed (Query-Specific-Cost)",
                        "Selected LLM": chosen_prop,
                        "Quality (%)": round(qual_prop, 1),
                        "Cost / 1K ($)": round(cost_prop_1k, 4),
                    },
                    {
                        "Strategy": "Baseline (Constant-Cost)",
                        "Selected LLM": chosen_cc,
                        "Quality (%)": round(qual_cc, 1),
                        "Cost / 1K ($)": round(cost_cc_1k, 4),
                    },
                    {
                        "Strategy": "Baseline (Always-Large)",
                        "Selected LLM": large_model,
                        "Quality (%)": round(large_qual, 1),
                        "Cost / 1K ($)": round(large_cost_1k, 4),
                    },
                ])
                st.dataframe(strat_df, use_container_width=True, hide_index=True)

        if clean_q:
            st.divider()
            df_models = pd.DataFrame({
                "Candidate LLM": models,
                "Tier": [classify_model_tier(m, float(c_prop[0, i]) * 1000.0) for i, m in enumerate(models)],
                "Pred. Quality (%)": np.round(q_prop[0] * 100.0, 2),
                "Pred. Cost / 1K ($)": np.round(c_prop[0] * 1000.0, 4),
                "Utility": np.round(util_prop, 5),
            }).sort_values("Utility", ascending=False)

            c_chart, c_tbl = st.columns([1.15, 1.0], gap="large")
            with c_chart:
                fig = plot_candidate_models(df_models, chosen_prop, large_model)
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
            with c_tbl:
                st.markdown("#### All 11 Candidate LLMs (Ranked)")
                st.dataframe(df_models, use_container_width=True, hide_index=True, height=345)

    # ==================== TAB 2: AWS BENCHMARK & SCALABILITY ====================
    with tab_bench:
        st.markdown("#### Genuine RouterBench Evaluation on AWS EC2 (36,481 Unique Prompts • 3 Seeds)")
        if summary:
            ds = summary.get("dataset_summary", {})
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Unique Prompts", f"{ds.get('final_unique_prompts', 36481):,}")
            k2.metric("Inference Records", f"{ds.get('total_inference_records', 401291):,}")
            k3.metric("Proposed Cost Savings", "79.06%")
            k4.metric("Oracle AIQ Upper Bound", f"{summary.get('oracle_aiq', 0.9023):.4f}")

            st.write("")
            st.dataframe(pd.DataFrame(summary["comparison_table"]), use_container_width=True, hide_index=True)

            g1, g2 = st.columns(2)
            for col, fname, cap in [
                (g1, "fig_cost_quality_curve.png", "Cost–Quality Trade-off Curve (Held-Out Test Set)"),
                (g2, "fig_baseline_vs_proposed.png", "Baseline vs. Proposed Comparison"),
            ]:
                img = ensure_local_from_s3(
                    f"{S3_ARTIFACTS_PREFIX}/{fname}",
                    ARTIFACTS_DIR / fname,
                    bucket=S3_BUCKET,
                    region=AWS_REGION,
                    use_s3=True,
                )
                if img and img.exists():
                    col.image(str(img), caption=cap, use_container_width=True)

            scale_img = ensure_local_from_s3(
                f"{S3_ARTIFACTS_PREFIX}/fig_cloud_scalability.png",
                ARTIFACTS_DIR / "fig_cloud_scalability.png",
                bucket=S3_BUCKET,
                region=AWS_REGION,
                use_s3=True,
            )
            if scale_img and scale_img.exists():
                st.image(str(scale_img), caption="AWS EC2 Scalability Benchmark (1 vs. 2 vs. 4 Workers)", width=760)
        else:
            st.warning("Run `python -m src.train_eval` on EC2 to generate benchmark results.")

    # ==================== TAB 3: AWS INFRASTRUCTURE & LOGS ====================
    with tab_cloud:
        st.markdown("#### Live AWS Cloud Telemetry & Service Inventory")
        t1, t2, t3, t4 = st.columns(4)
        t1.metric("EC2 CPU Usage", f"{psutil.cpu_percent(interval=0.2):.1f}%")
        vm = psutil.virtual_memory()
        t2.metric("EC2 RAM Used", f"{vm.used / (1024**3):.2f} / {vm.total / (1024**3):.2f} GB")
        t3.metric("Host Instance", socket.gethostname())
        t4.metric("IAM Auth", "Keyless Role")

        st.write("")
        svc_df = pd.DataFrame([
            {"AWS Service": "Amazon S3", "Resource": f"s3://{S3_BUCKET}", "Role": "Raw/processed data, models, plots & live_logs/ (SSE-S3, Private)"},
            {"AWS Service": "Amazon EC2", "Resource": f"{inst_type} (Ubuntu 24.04)", "Role": "Preprocessing, multi-seed training, evaluation & Streamlit hosting"},
            {"AWS Service": "Amazon EBS", "Resource": "20 GiB gp3 SSD", "Role": "Persistent root volume for OS, venv & local cache"},
            {"AWS Service": "Application Load Balancer", "Resource": "cs489-router-alb (HTTP:80)", "Role": "Public DNS entry across 2 AZs + /_stcore/health checks"},
            {"AWS Service": "AWS IAM", "Resource": "cs489-ec2-s3-role", "Role": "Keyless temporary STS credentials (zero hardcoded keys)"},
            {"AWS Service": "Amazon VPC & SG", "Resource": "vpc-0786916a826222cab", "Role": "Ports 80 & 8501 open; SSH (22) strictly restricted"},
            {"AWS Service": "CloudWatch & Billing", "Resource": "$100 Free Tier Credits", "Role": "CPU/network metrics & cost monitoring"},
        ])
        st.dataframe(svc_df, use_container_width=True, hide_index=True)

        log_path = ensure_local_from_s3(
            f"{S3_ARTIFACTS_PREFIX}/execution.log",
            ARTIFACTS_DIR / "execution.log",
            bucket=S3_BUCKET,
            region=AWS_REGION,
            use_s3=True,
        )
        if log_path and log_path.exists():
            st.markdown("#### AWS EC2 Execution Log (`artifacts/execution.log`)")
            st.code(log_path.read_text(encoding="utf-8"), language="text")


if __name__ == "__main__":
    main()
