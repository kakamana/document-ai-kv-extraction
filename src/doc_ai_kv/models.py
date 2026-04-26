"""Per-field LogisticRegression candidate scorer.

For each field, we train an LR on `(candidate_features, is_correct)` over all
candidates produced by the regex layer. At inference, we pick `argmax_c P=1`.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from . import FIELDS
from .features import (
    candidate_features,
    candidates,
    canonical_date,
    canonical_invoice_no,
    canonical_total,
    canonical_vendor,
)

MODEL_DIR = Path(__file__).resolve().parents[2] / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def _norm_field(field: str, value: str | float):
    if value is None:
        return None
    if field == "date":
        return canonical_date(str(value))
    if field == "total":
        return canonical_total(str(value)) if not isinstance(value, float) else round(value, 2)
    if field == "invoice_no":
        return canonical_invoice_no(str(value))
    if field == "vendor":
        return canonical_vendor(str(value))
    return value


def build_training_table(df: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """For each field, build a matrix of candidate features + is_correct labels."""
    out: dict[str, list] = {f: [] for f in FIELDS}
    for _, row in df.iterrows():
        gold = json.loads(row["fields_json"])
        cands = candidates(row["raw_text"])
        for f in FIELDS:
            gold_norm = _norm_field(f, gold.get(f))
            for c in cands[f]:
                feats = candidate_features(c)
                pred_norm = _norm_field(f, c.value)
                label = int(pred_norm is not None and gold_norm is not None and pred_norm == gold_norm)
                out[f].append((feats, label))
    return {f: (np.vstack([t[0] for t in rows]), np.array([t[1] for t in rows])) for f, rows in out.items() if rows}


def train_field_classifiers(df: pd.DataFrame) -> dict[str, LogisticRegression]:
    table = build_training_table(df)
    models: dict[str, LogisticRegression] = {}
    for f, (X, y) in table.items():
        if y.sum() == 0 or y.sum() == len(y):
            # Degenerate — train still but marker only.
            continue
        clf = LogisticRegression(max_iter=2000, class_weight="balanced", solver="liblinear")
        clf.fit(X, y)
        models[f] = clf
    return models


def save(obj, name: str) -> Path:
    path = MODEL_DIR / name
    joblib.dump(obj, path)
    return path


def load(name: str):
    return joblib.load(MODEL_DIR / name)
