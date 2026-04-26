"""Regex-based candidate extraction + per-candidate feature engineering."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime

import numpy as np

INV_RE = re.compile(r"(?:invoice|inv|doc)(?:\s*number|\s*no|\s*id)?[\s\.\#:]*([A-Z]{0,4}-?\d{4,})", re.IGNORECASE)
DATE_RES = [
    re.compile(r"(\d{4}-\d{2}-\d{2})"),
    re.compile(r"(\d{2}/\d{2}/\d{4})"),
    re.compile(r"([A-Za-z]{3}\s+\d{1,2},\s+\d{4})"),
]
TOTAL_RE = re.compile(
    r"(?:total|amount\s+due|grand\s+total|net\s+total|total\s+due)[\s:]*"
    r"(?:USD|AED|EUR|\$|€|£)?\s*([0-9][0-9,]*\.\d{2})\s*(USD|AED|EUR)?",
    re.IGNORECASE,
)
DATE_STYLES = ["%Y-%m-%d", "%d/%m/%Y", "%b %d, %Y"]


@dataclass
class Candidate:
    field: str
    value: str
    line_idx: int
    keyword_distance: int  # chars between keyword and the candidate
    has_digits: bool
    length: int
    regex_id: int  # which regex flavour matched


def _line_for_offset(text: str, offset: int) -> int:
    return text[:offset].count("\n")


def _candidates_invoice_no(text: str) -> list[Candidate]:
    out: list[Candidate] = []
    for m in INV_RE.finditer(text):
        v = m.group(1)
        out.append(Candidate("invoice_no", v, _line_for_offset(text, m.start()),
                             m.start(1) - m.start(), True, len(v), 0))
    return out


def _candidates_date(text: str) -> list[Candidate]:
    out: list[Candidate] = []
    for rid, rx in enumerate(DATE_RES):
        for m in rx.finditer(text):
            v = m.group(1)
            out.append(Candidate("date", v, _line_for_offset(text, m.start()),
                                 0, any(c.isdigit() for c in v), len(v), rid))
    return out


def _candidates_total(text: str) -> list[Candidate]:
    out: list[Candidate] = []
    for m in TOTAL_RE.finditer(text):
        v = m.group(1)
        out.append(Candidate("total", v, _line_for_offset(text, m.start()),
                             m.start(1) - m.start(), True, len(v), 0))
    return out


def _candidates_vendor(text: str) -> list[Candidate]:
    """Vendor heuristic — first non-empty line that does not look like a label."""
    out: list[Candidate] = []
    skip_starters = ("invoice", "inv ", "inv:", "doc", "vendor", "bill", "date", "==", "--", "lots", "two-column")
    label_keywords = ("invoice", "inv", "doc", "vendor", "bill from", "date", "total", "amount", "items", "line items")
    for li, line in enumerate(text.split("\n")[:6]):
        s = line.strip()
        if not s:
            continue
        sl = s.lower()
        if any(sl.startswith(k) for k in skip_starters):
            continue
        if any(k in sl for k in label_keywords):
            # Only skip if the keyword appears *before* potential vendor content,
            # such as "Bill from: <vendor>".
            if ":" in s:
                # value is whatever comes after ":"
                val = s.split(":", 1)[1].strip()
                if val and not any(k in val.lower() for k in ("invoice", "doc", "date", "total")):
                    out.append(Candidate("vendor", val, li, 0, any(c.isdigit() for c in val), len(val), 1))
                continue
        out.append(Candidate("vendor", s, li, 0, any(c.isdigit() for c in s), len(s), 0))
    return out


def candidates(text: str) -> dict[str, list[Candidate]]:
    return {
        "invoice_no": _candidates_invoice_no(text),
        "date": _candidates_date(text),
        "total": _candidates_total(text),
        "vendor": _candidates_vendor(text),
    }


def candidate_features(c: Candidate) -> np.ndarray:
    return np.array([
        c.line_idx,
        c.keyword_distance,
        int(c.has_digits),
        c.length,
        c.regex_id,
    ], dtype=np.float32)


# Canonicalisation -------------------------------------------------------------

def canonical_date(s: str) -> str | None:
    s = s.strip()
    for fmt in DATE_STYLES:
        try:
            return datetime.strptime(s, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def canonical_total(s: str) -> float | None:
    try:
        return round(float(s.replace(",", "").replace(" ", "")), 2)
    except ValueError:
        return None


def canonical_invoice_no(s: str) -> str:
    return s.strip().upper().replace(" ", "")


def canonical_vendor(s: str) -> str:
    return s.strip()
