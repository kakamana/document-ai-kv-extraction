"""Inference: produce per-field extraction with confidence."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import FIELDS
from .features import (
    candidate_features,
    candidates,
    canonical_date,
    canonical_invoice_no,
    canonical_total,
    canonical_vendor,
)
from . import models as M

CANONICALISERS = {
    "date": canonical_date,
    "total": canonical_total,
    "invoice_no": canonical_invoice_no,
    "vendor": canonical_vendor,
}


@lru_cache(maxsize=1)
def _load_models():
    return M.load("doc_ai_lr.pkl")


def extract(raw_text: str, layout_boxes: list | None = None) -> dict:
    """Return a dict of per-field {value, confidence} plus an overall confidence."""
    cls = _load_models()
    cands = candidates(raw_text)
    out: dict = {"fields": {}, "confidence": {}}

    for f in FIELDS:
        candidates_f = cands[f]
        if not candidates_f:
            out["fields"][f] = None
            out["confidence"][f] = 0.0
            continue

        if f in cls:
            X = np.vstack([candidate_features(c) for c in candidates_f])
            scores = cls[f].predict_proba(X)[:, 1]
            best_idx = int(np.argmax(scores))
            value = candidates_f[best_idx].value
            confidence = float(scores[best_idx])
        else:
            # Fallback: take first candidate, low confidence.
            value = candidates_f[0].value
            confidence = 0.5

        canon = CANONICALISERS[f](value) if value is not None else None
        out["fields"][f] = canon if canon is not None else value
        out["confidence"][f] = confidence

    out["overall_confidence"] = float(np.mean(list(out["confidence"].values())))
    return out
