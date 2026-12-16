#!/usr/bin/env bash
set -euo pipefail

source .venv/bin/activate

export AWS_REGION="${AWS_REGION:-eu-north-1}"
export S3_BUCKET="${S3_BUCKET:-cs489-llm-router-247319}"
export EC2_INSTANCE_TYPE="${EC2_INSTANCE_TYPE:-m7i-flex.large}"
export EC2_HOURLY_COST_USD="${EC2_HOURLY_COST_USD:-0.10175}"

echo "=== Step 1: Preprocessing RouterBench & Uploading to S3 ==="
python -m src.preprocess --embedder minilm --bucket "$S3_BUCKET" --region "$AWS_REGION"

echo "=== Step 2: Training, Multi-Seed Evaluation, Scalability & Uploading Artifacts to S3 ==="
python -m src.train_eval --bucket "$S3_BUCKET" --region "$AWS_REGION"

echo "=== Step 3: All cloud experiments complete! Launch live demo with: ==="
echo "nohup streamlit run app.py --server.port 8501 --server.address 0.0.0.0 > artifacts/streamlit.log 2>&1 &"
