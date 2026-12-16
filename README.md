# Cost-Aware Query Routing Across Large Language Models for Cloud Inference Services

**CS489 — Cloud Computing (Phase 2 Project)** | MSA University — Faculty of Computer Science  
**Team Members:** Mohamed Bahaa (247319), Gerges William (248271), Nourhan Diaa (243667), Mariam Hassan (246557)

## Overview

Sending every user query to the largest, most expensive LLM wastes cloud inference budget on simple prompts that smaller models answer accurately. This project implements and deploys a **lightweight Cost-Aware Query Router** on **Amazon Web Services (AWS)** using the **RouterBench** benchmark (`withmartian/routerbench`).

The system compares three baselines against our proposed **Query-Specific-Cost Predictive Router**:
1. **Always-Large (Baseline 1):** Routes every query to the strongest candidate LLM.
2. **Uniform Random (Baseline 2):** Uniformly samples among candidate LLMs.
3. **Constant-Cost Predictive Router (Baseline 3):** Predicts per-model quality from prompt embeddings, assuming a fixed average cost per model.
4. **Query-Specific-Cost Predictive Router (Proposed):** Combines prompt embeddings (`all-MiniLM-L6-v2`) and 12 structural query-complexity features to predict **both** expected quality and **query-specific inference cost**, explicitly factoring in the router's own EC2 compute overhead.

## AWS Cloud Architecture

| AWS Service | Role | Configuration |
| :--- | :--- | :--- |
| **Amazon S3** | Raw dataset (`raw/`), processed splits (`processed/`), models, plots & logs (`artifacts/`) | `s3://cs489-llm-router-247319`, `eu-north-1`, Standard, SSE-S3, Block Public Access |
| **Amazon EC2** | Data preprocessing, multi-seed training/evaluation, scalability benchmark & live demo | `m7i-flex.large` (2 vCPU, 8 GiB RAM, 20 GiB `gp3` EBS), Ubuntu 24.04 LTS |
| **AWS IAM** | Keyless EC2-to-S3 authentication via Instance Profile | `cs489-ec2-s3-role` attached to EC2 |
| **Amazon VPC & Security Group** | Network isolation and port access control | SSH (`22`) restricted to developer IP; Demo (`8501`) open for live evaluation |
| **CloudWatch & AWS Billing** | Resource telemetry & credit/cost tracking | Default EC2 metrics + AWS Free Tier Credits dashboard |

## Quick Start on AWS EC2 (Ubuntu 24.04)

```bash
git clone <YOUR_GITHUB_REPO_URL>
cd cs489-cost-aware-llm-router
bash scripts/setup_ec2.sh
bash scripts/run_all_ec2.sh
```

Launch the live web prototype on port `8501`:

```bash
source .venv/bin/activate
nohup streamlit run app.py --server.port 8501 --server.address 0.0.0.0 > artifacts/streamlit.log 2>&1 &
```

Open `http://<EC2_PUBLIC_IP>:8501` in your browser.

## Local Unit Tests (No AWS Credentials Required)

```bash
pytest -q
```
