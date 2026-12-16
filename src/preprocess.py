"""Download RouterBench, clean & split by prompt, compute features, and upload to S3."""

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path
from typing import List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    AWS_REGION,
    DEFAULT_SEED,
    EMBEDDING_MODEL_NAME,
    HF_DATASET_FILE,
    HF_DATASET_REPO,
    PROCESSED_DIR,
    RAW_DIR,
    S3_BUCKET,
    S3_PROCESSED_PREFIX,
    S3_RAW_PREFIX,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)
from src.features import QueryEmbedder, STRUCTURAL_FEATURE_NAMES, normalize_prompt
from src.s3_utils import upload_directory, upload_file

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def detect_model_columns(df: pd.DataFrame) -> List[str]:
    """Identify candidate LLM names that have both quality and |total_cost columns."""
    models: List[str] = []
    for col in df.columns:
        if col.endswith("|total_cost"):
            model_name = col[: -len("|total_cost")]
            if model_name in df.columns:
                models.append(model_name)
    if not models:
        raise ValueError(
            "Could not detect '<model>' and '<model>|total_cost' columns in dataset."
        )
    return sorted(models)


def clean_routerbench_dataframe(
    df: pd.DataFrame,
    max_samples: int = 0,
    seed: int = DEFAULT_SEED,
) -> Tuple[pd.DataFrame, List[str], dict]:
    """Clean prompts, drop NaNs/duplicates, and keep quality + cost columns."""
    initial_rows = len(df)
    models = detect_model_columns(df)
    logger.info("Detected %d candidate LLMs: %s", len(models), models)

    prompt_col = "prompt" if "prompt" in df.columns else df.columns[0]
    eval_col = "eval_name" if "eval_name" in df.columns else None

    clean_df = pd.DataFrame()
    clean_df["prompt_text"] = df[prompt_col].apply(normalize_prompt)
    clean_df["eval_name"] = (
        df[eval_col].astype(str) if eval_col is not None else "unknown"
    )
    clean_df["prompt_hash"] = clean_df["prompt_text"].apply(
        lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest()
    )

    for m in models:
        clean_df[f"q__{m}"] = pd.to_numeric(df[m], errors="coerce")
        clean_df[f"c__{m}"] = pd.to_numeric(df[f"{m}|total_cost"], errors="coerce")

    # Drop empty prompts
    before_empty = len(clean_df)
    clean_df = clean_df[clean_df["prompt_text"].str.len() > 0].copy()
    dropped_empty = before_empty - len(clean_df)

    # Drop rows with missing quality or negative/missing cost
    metric_cols = [f"q__{m}" for m in models] + [f"c__{m}" for m in models]
    before_na = len(clean_df)
    clean_df = clean_df.dropna(subset=metric_cols).copy()
    for m in models:
        clean_df[f"q__{m}"] = clean_df[f"q__{m}"].clip(0.0, 1.0)
        clean_df[f"c__{m}"] = clean_df[f"c__{m}"].clip(lower=0.0)
    dropped_na = before_na - len(clean_df)

    # Deduplicate by exact prompt text to prevent train/test leakage
    before_dedup = len(clean_df)
    clean_df = clean_df.drop_duplicates(subset=["prompt_hash"]).reset_index(drop=True)
    dropped_dups = before_dedup - len(clean_df)

    # Optional stratified subsampling for quick smoke tests
    if max_samples and 0 < max_samples < len(clean_df):
        clean_df = (
            clean_df.sample(n=max_samples, random_state=seed)
            .reset_index(drop=True)
        )

    stats = {
        "initial_rows": int(initial_rows),
        "dropped_empty_prompts": int(dropped_empty),
        "dropped_missing_values": int(dropped_na),
        "dropped_duplicate_prompts": int(dropped_dups),
        "final_unique_prompts": int(len(clean_df)),
        "total_inference_records": int(len(clean_df) * len(models)),
        "num_candidate_models": int(len(models)),
        "candidate_models": models,
        "num_eval_tasks": int(clean_df["eval_name"].nunique()),
        "eval_task_counts": {
            k: int(v) for k, v in clean_df["eval_name"].value_counts().head(15).items()
        },
    }
    return clean_df, models, stats


def prompt_level_split(
    df: pd.DataFrame,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Create stratified 70/15/15 split by unique prompt (zero prompt leakage)."""
    assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-6

    # Group rare eval_name categories (<5 samples) so stratification never fails
    counts = df["eval_name"].value_counts()
    strat_labels = df["eval_name"].where(df["eval_name"].map(counts) >= 5, "other")
    use_strat = strat_labels.nunique() > 1 and strat_labels.value_counts().min() >= 3

    idx = np.arange(len(df))
    idx_train, idx_temp = train_test_split(
        idx,
        test_size=(val_ratio + test_ratio),
        random_state=seed,
        stratify=strat_labels if use_strat else None,
    )

    temp_strat = strat_labels.iloc[idx_temp]
    use_temp_strat = temp_strat.nunique() > 1 and temp_strat.value_counts().min() >= 2
    rel_test = test_ratio / (val_ratio + test_ratio)
    idx_val, idx_test = train_test_split(
        idx_temp,
        test_size=rel_test,
        random_state=seed,
        stratify=temp_strat if use_temp_strat else None,
    )

    split = np.full(len(df), "train", dtype=object)
    split[idx_val] = "val"
    split[idx_test] = "test"
    df = df.copy()
    df["split"] = split

    # Strict leakage check
    train_hashes = set(df.loc[df["split"] == "train", "prompt_hash"])
    val_hashes = set(df.loc[df["split"] == "val", "prompt_hash"])
    test_hashes = set(df.loc[df["split"] == "test", "prompt_hash"])
    assert len(train_hashes & val_hashes) == 0, "Prompt leakage between train and val!"
    assert len(train_hashes & test_hashes) == 0, "Prompt leakage between train and test!"
    assert len(val_hashes & test_hashes) == 0, "Prompt leakage between val and test!"

    return df


def run_preprocessing(
    raw_file: Path = None,
    embedder_backend: str = "minilm",
    max_samples: int = 0,
    upload_s3: bool = True,
    bucket: str = S3_BUCKET,
    region: str = AWS_REGION,
    seed: int = DEFAULT_SEED,
) -> dict:
    """End-to-end preprocessing pipeline: download -> S3 raw -> clean -> split -> embed -> S3 processed."""
    t0 = time.perf_counter()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    if raw_file is None:
        from huggingface_hub import hf_hub_download

        logger.info("Downloading %s from HuggingFace (%s)...", HF_DATASET_FILE, HF_DATASET_REPO)
        downloaded = hf_hub_download(
            repo_id=HF_DATASET_REPO,
            filename=HF_DATASET_FILE,
            repo_type="dataset",
            local_dir=str(RAW_DIR),
        )
        raw_file = Path(downloaded)
    else:
        raw_file = Path(raw_file)

    raw_size_mb = raw_file.stat().st_size / (1024 * 1024)
    logger.info("Raw dataset ready: %s (%.2f MB)", raw_file, raw_size_mb)

    s3_raw_uri = None
    if upload_s3:
        s3_raw_uri = upload_file(
            raw_file,
            f"{S3_RAW_PREFIX}/{raw_file.name}",
            bucket=bucket,
            region=region,
        )

    logger.info("Loading pickle dataframe...")
    raw_df = pd.read_pickle(raw_file)
    clean_df, models, stats = clean_routerbench_dataframe(
        raw_df, max_samples=max_samples, seed=seed
    )
    clean_df = prompt_level_split(clean_df, seed=seed)

    # Fit embedder strictly on train prompts to prevent feature leakage
    train_mask = clean_df["split"] == "train"
    val_mask = clean_df["split"] == "val"
    test_mask = clean_df["split"] == "test"

    embedder = QueryEmbedder(
        backend=embedder_backend,
        model_name=EMBEDDING_MODEL_NAME,
    )
    logger.info(
        "Encoding %d train, %d val, %d test prompts with backend='%s'...",
        int(train_mask.sum()),
        int(val_mask.sum()),
        int(test_mask.sum()),
        embedder_backend,
    )

    emb_train, struct_train = embedder.fit_transform(
        clean_df.loc[train_mask, "prompt_text"].tolist()
    )
    emb_val, struct_val = embedder.transform(
        clean_df.loc[val_mask, "prompt_text"].tolist()
    )
    emb_test, struct_test = embedder.transform(
        clean_df.loc[test_mask, "prompt_text"].tolist()
    )

    # Assemble full aligned matrices in original clean_df order
    n = len(clean_df)
    emb_all = np.zeros((n, emb_train.shape[1]), dtype=np.float32)
    struct_all = np.zeros((n, struct_train.shape[1]), dtype=np.float32)
    emb_all[train_mask.values] = emb_train
    emb_all[val_mask.values] = emb_val
    emb_all[test_mask.values] = emb_test
    struct_all[train_mask.values] = struct_train
    struct_all[val_mask.values] = struct_val
    struct_all[test_mask.values] = struct_test

    quality_mat = clean_df[[f"q__{m}" for m in models]].to_numpy(dtype=np.float32)
    cost_mat = clean_df[[f"c__{m}" for m in models]].to_numpy(dtype=np.float32)

    # Save processed datasets
    parquet_path = PROCESSED_DIR / "routerbench_processed.parquet"
    clean_df.to_parquet(parquet_path, index=False)

    features_path = PROCESSED_DIR / "features_and_targets.npz"
    np.savez_compressed(
        features_path,
        embeddings=emb_all,
        structural=struct_all,
        quality=quality_mat,
        cost=cost_mat,
        split=clean_df["split"].to_numpy(dtype=str),
        models=np.asarray(models, dtype=str),
    )

    embedder_path = PROCESSED_DIR / "embedder_state.joblib"
    joblib.dump(embedder.get_serializable_state(), embedder_path)

    elapsed_sec = round(time.perf_counter() - t0, 2)
    summary = {
        **stats,
        "raw_file_name": raw_file.name,
        "raw_size_mb": round(raw_size_mb, 2),
        "processed_parquet_mb": round(parquet_path.stat().st_size / (1024 * 1024), 2),
        "features_npz_mb": round(features_path.stat().st_size / (1024 * 1024), 2),
        "embedder_backend": embedder_backend,
        "embedding_model": EMBEDDING_MODEL_NAME if embedder_backend == "minilm" else "tfidf+svd",
        "embedding_dim": int(emb_all.shape[1]),
        "structural_features": STRUCTURAL_FEATURE_NAMES,
        "total_feature_dim": int(emb_all.shape[1] + struct_all.shape[1]),
        "split_counts": {
            "train": int(train_mask.sum()),
            "val": int(val_mask.sum()),
            "test": int(test_mask.sum()),
        },
        "split_ratios": f"{int(TRAIN_RATIO*100)} / {int(VAL_RATIO*100)} / {int(TEST_RATIO*100)} %",
        "seed": seed,
        "s3_raw_uri": s3_raw_uri or f"s3://{bucket}/{S3_RAW_PREFIX}/{raw_file.name}",
        "s3_processed_prefix": f"s3://{bucket}/{S3_PROCESSED_PREFIX}/",
        "preprocessing_time_sec": elapsed_sec,
    }

    summary_path = PROCESSED_DIR / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if upload_s3:
        upload_directory(
            PROCESSED_DIR,
            S3_PROCESSED_PREFIX,
            bucket=bucket,
            region=region,
        )

    logger.info("Preprocessing finished in %.2fs. Summary saved to %s", elapsed_sec, summary_path)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Preprocess RouterBench and upload to AWS S3.")
    parser.add_argument("--raw-file", type=str, default=None, help="Optional local .pkl path.")
    parser.add_argument(
        "--embedder",
        choices=["minilm", "tfidf"],
        default="minilm",
        help="Prompt embedding backend (default: minilm).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Optional sample cap (0 = use full dataset).",
    )
    parser.add_argument("--no-s3", action="store_true", help="Skip S3 uploads (for local tests).")
    parser.add_argument("--bucket", type=str, default=S3_BUCKET)
    parser.add_argument("--region", type=str, default=AWS_REGION)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    summary = run_preprocessing(
        raw_file=Path(args.raw_file) if args.raw_file else None,
        embedder_backend=args.embedder,
        max_samples=args.max_samples,
        upload_s3=not args.no_s3,
        bucket=args.bucket,
        region=args.region,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
