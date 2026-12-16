"""Fast unit tests for preprocessing, leakage prevention, and routers (offline)."""

import numpy as np
import pandas as pd

from src.features import QueryEmbedder, extract_structural_features, normalize_prompt
from src.preprocess import clean_routerbench_dataframe, prompt_level_split
from src.routers import (
    AlwaysLargeRouter,
    ConstantCostPredictiveRouter,
    QuerySpecificCostRouter,
    UniformRandomRouter,
    compute_aiq,
    evaluate_selections,
    oracle_curve,
)


def _make_synthetic_routerbench(n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    prompts = []
    evals = []
    for i in range(n):
        if i % 3 == 0:
            prompts.append(f"What is {i} + {i * 2}? Show steps.")
            evals.append("gsm8k")
        elif i % 3 == 1:
            prompts.append(f"Write a Python def func_{i}(x): return x * 2")
            evals.append("mbpp")
        else:
            prompts.append(f"Question {i}: Choose (A) Paris (B) Cairo (C) Rome")
            evals.append("mmlu")

    df = pd.DataFrame({"prompt": prompts, "eval_name": evals})
    # Duplicate one prompt to test deduplication
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)

    df["small_llm"] = rng.uniform(0.45, 0.85, len(df))
    df["small_llm|total_cost"] = rng.uniform(0.0001, 0.0005, len(df))

    df["mid_llm"] = rng.uniform(0.60, 0.92, len(df))
    df["mid_llm|total_cost"] = rng.uniform(0.0008, 0.0020, len(df))

    df["large_llm"] = rng.uniform(0.80, 0.99, len(df))
    df["large_llm|total_cost"] = rng.uniform(0.0050, 0.0150, len(df))
    return df


def test_normalize_and_structural_features():
    assert normalize_prompt(["Hello ", " world"]) == "Hello\nworld"
    feats = extract_structural_features(["def add(a, b): return a + b", "What is 2+2?"])
    assert feats.shape == (2, 12)
    assert np.isfinite(feats).all()


def test_clean_and_prompt_level_split_zero_leakage():
    raw = _make_synthetic_routerbench(120)
    clean, models, stats = clean_routerbench_dataframe(raw)
    assert models == ["large_llm", "mid_llm", "small_llm"]
    assert stats["dropped_duplicate_prompts"] == 1
    assert len(clean) == 120

    split_df = prompt_level_split(clean, seed=42)
    tr = set(split_df.loc[split_df["split"] == "train", "prompt_hash"])
    va = set(split_df.loc[split_df["split"] == "val", "prompt_hash"])
    te = set(split_df.loc[split_df["split"] == "test", "prompt_hash"])
    assert len(tr & va) == 0
    assert len(tr & te) == 0
    assert len(va & te) == 0


def test_routers_end_to_end():
    raw = _make_synthetic_routerbench(150)
    clean, models, _ = clean_routerbench_dataframe(raw)
    split_df = prompt_level_split(clean, seed=42)

    tr_mask = split_df["split"] == "train"
    te_mask = split_df["split"] == "test"

    embedder = QueryEmbedder(backend="tfidf", svd_dim=16)
    emb_tr, st_tr = embedder.fit_transform(split_df.loc[tr_mask, "prompt_text"].tolist())
    emb_te, st_te = embedder.transform(split_df.loc[te_mask, "prompt_text"].tolist())

    q_tr = split_df.loc[tr_mask, [f"q__{m}" for m in models]].to_numpy(dtype=np.float32)
    c_tr = split_df.loc[tr_mask, [f"c__{m}" for m in models]].to_numpy(dtype=np.float32)
    q_te = split_df.loc[te_mask, [f"q__{m}" for m in models]].to_numpy(dtype=np.float32)
    c_te = split_df.loc[te_mask, [f"c__{m}" for m in models]].to_numpy(dtype=np.float32)

    al = AlwaysLargeRouter(models).fit(q_tr, c_tr)
    al_m = evaluate_selections(al.select(len(q_te)), q_te, c_te)
    assert al.large_model == "large_llm"

    rr = UniformRandomRouter(models, seed=42)
    rr_m = evaluate_selections(rr.select(len(q_te)), q_te, c_te)
    assert 0.0 <= rr_m["accuracy"] <= 1.0

    cc = ConstantCostPredictiveRouter(models).fit(emb_tr, q_tr, c_tr)
    cc_sel = cc.select(emb_te, lam=0.05)
    assert cc_sel.shape == (len(q_te),)

    prop = QuerySpecificCostRouter(models, hidden_layers=(32, 16), seed=42).fit(
        np.hstack([emb_tr, st_tr]), q_tr, c_tr
    )
    prop_sel = prop.select(np.hstack([emb_te, st_te]), lam=0.05, router_overhead_usd=1e-7)
    prop_m = evaluate_selections(prop_sel, q_te, c_te, router_overhead_per_query_usd=1e-7)
    assert prop_m["total_cost_usd"] > 0

    o_pts = oracle_curve(q_te, c_te, [0.001, 0.01, 0.1, 1.0])
    aiq = compute_aiq(o_pts, al_m["total_cost_usd"])
    assert 0.0 < aiq <= 1.0
