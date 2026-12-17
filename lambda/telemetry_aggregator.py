"""CS489 Bonus C2: AWS Lambda Telemetry Aggregator for Cost-Aware LLM Routing.

Triggered on new JSON events in s3://cs489-llm-router-247319/live_logs/ (or on-demand).
Aggregates live routing decisions, computes average cost savings & latency, logs structured
metrics to Amazon CloudWatch Logs, and persists a summary to S3 artifacts/.
"""

import json
import logging
import os
from collections import Counter
from datetime import datetime, timezone

import boto3

logger = logging.getLogger()
logger.setLevel(logging.INFO)

S3_BUCKET = os.environ.get("S3_BUCKET", "cs489-llm-router-247319")
LIVE_LOGS_PREFIX = os.environ.get("LIVE_LOGS_PREFIX", "live_logs/")
SUMMARY_KEY = os.environ.get("SUMMARY_KEY", "artifacts/live_telemetry_summary.json")

s3 = boto3.client("s3")


def lambda_handler(event, context):
    logger.info("Lambda triggered with event: %s", json.dumps(event))

    paginator = s3.get_paginator("list_objects_v2")
    records = []
    for page in paginator.paginate(Bucket=S3_BUCKET, Prefix=LIVE_LOGS_PREFIX):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if not key.endswith(".json"):
                continue
            body = s3.get_object(Bucket=S3_BUCKET, Key=key)["Body"].read().decode("utf-8")
            try:
                records.append(json.loads(body))
            except json.JSONDecodeError:
                logger.warning("Skipping invalid JSON object: %s", key)

    n = len(records)
    if n == 0:
        summary = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "bucket": S3_BUCKET,
            "total_live_queries": 0,
            "message": "No live_logs JSON events found yet.",
        }
    else:
        model_counts = Counter(r.get("proposed_model", "unknown") for r in records)
        avg_savings = sum(float(r.get("savings_vs_always_large_pct", 0.0)) for r in records) / n
        avg_latency = sum(float(r.get("live_latency_ms", 0.0)) for r in records) / n
        avg_cost_1k = sum(float(r.get("proposed_cost_per_1k_usd", 0.0)) for r in records) / n
        summary = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "bucket": S3_BUCKET,
            "total_live_queries": n,
            "avg_savings_vs_always_large_pct": round(avg_savings, 2),
            "avg_cost_per_1k_queries_usd": round(avg_cost_1k, 4),
            "avg_live_latency_ms": round(avg_latency, 3),
            "model_dispatch_counts": dict(model_counts),
        }

    s3.put_object(
        Bucket=S3_BUCKET,
        Key=SUMMARY_KEY,
        Body=json.dumps(summary, indent=2).encode("utf-8"),
        ContentType="application/json",
    )
    logger.info("Persisted telemetry summary to s3://%s/%s: %s", S3_BUCKET, SUMMARY_KEY, json.dumps(summary))

    return {
        "statusCode": 200,
        "body": json.dumps(summary),
    }
