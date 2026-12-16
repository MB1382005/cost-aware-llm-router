"""Centralized configuration for the CS489 Cost-Aware LLM Router project."""

import os
from pathlib import Path

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

# AWS Configuration (credentials come from EC2 IAM Instance Profile, never hardcoded)
AWS_REGION = os.getenv("AWS_REGION", "eu-north-1")
S3_BUCKET = os.getenv("S3_BUCKET", "cs489-llm-router-247319")
S3_RAW_PREFIX = "raw"
S3_PROCESSED_PREFIX = "processed"
S3_ARTIFACTS_PREFIX = "artifacts"

# Cloud compute pricing (AWS eu-north-1 On-Demand m7i-flex.large: 2 vCPU, 8 GiB RAM)
EC2_INSTANCE_TYPE = os.getenv("EC2_INSTANCE_TYPE", "m7i-flex.large")
EC2_HOURLY_COST_USD = float(os.getenv("EC2_HOURLY_COST_USD", "0.10175"))

# Dataset & Experiment settings
HF_DATASET_REPO = "withmartian/routerbench"
HF_DATASET_FILE = "routerbench_0shot.pkl"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

RANDOM_SEEDS = [42, 123, 2026]
DEFAULT_SEED = 42

# Lambda grid for cost-quality trade-off: score = lambda * quality - cost
LAMBDA_GRID = [
    0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.003, 0.005, 0.0075,
    0.01, 0.015, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.25, 0.5, 1.0, 2.0,
]

# Accuracy retention target relative to Always-Large baseline (95%)
TARGET_ACCURACY_RETENTION = 0.95
