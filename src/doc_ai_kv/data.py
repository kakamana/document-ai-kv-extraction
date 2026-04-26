"""Synthetic invoice generator.

Produces >= 10,000 invoice records:
    invoice_id, raw_text, layout_boxes (json), fields_json (json)

Saved to data/processed/invoices.parquet.

Usage:
    python -m doc_ai_kv.data
    python -m doc_ai_kv.data --n 12000 --seed 7
"""
from __future__ import annotations

import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from . import CURRENCIES

DATA = Path(__file__).resolve().parents[2] / "data"
PROCESSED = DATA / "processed"

VENDOR_FIRST = ["Acme", "Sahara", "Oasis", "Bluewave", "Falcon", "Cedar", "Atlas",
                "Nimbus", "Pioneer", "Crescent", "Riverbend", "Northstar"]
VENDOR_TYPE = ["Widgets", "Logistics", "Trading", "Services", "Holdings", "Industries",
               "Solutions", "Partners", "Group", "Consulting"]
VENDOR_SUFFIX = ["LLC", "FZ-LLC", "Ltd", "Inc", "Pte Ltd", "Co", "GmbH"]

INV_LABELS = ["Invoice #", "Inv No", "Doc #", "Invoice Number", "INV ID"]
TOTAL_LABELS = ["Total", "Amount Due", "Grand Total", "Total Due", "Net Total"]
DATE_LABELS = ["Date", "Issue Date", "Invoice Date", "Dated"]

ITEM_DESCRIPTIONS = ["Widget A", "Widget B", "Service hour", "Maintenance kit",
                     "Cable assembly", "Software license", "Filter cartridge",
                     "Power adapter", "Storage rack", "Sensor module"]


def _build_vendor_pool(rng: np.random.Generator, n_vendors: int = 200) -> list[str]:
    pool = []
    while len(pool) < n_vendors:
        v = f"{rng.choice(VENDOR_FIRST)} {rng.choice(VENDOR_TYPE)} {rng.choice(VENDOR_SUFFIX)}"
        if v not in pool:
            pool.append(v)
    return pool


def _format_date(d: date, style_idx: int) -> str:
    if style_idx == 0:
        return d.strftime("%Y-%m-%d")
    if style_idx == 1:
        return d.strftime("%d/%m/%Y")
    return d.strftime("%b %d, %Y")


def _format_currency(amount: float, code: str, style_idx: int) -> str:
    if style_idx == 0:
        return f"{code} {amount:,.2f}"
    if style_idx == 1:
        sym = {"USD": "$", "AED": "AED", "EUR": "EUR"}[code]
        return f"{sym} {amount:,.2f}"
    return f"{amount:,.2f} {code}"


def _make_line_items(rng: np.random.Generator, k: int) -> list[dict]:
    items = []
    for _ in range(k):
        desc = str(rng.choice(ITEM_DESCRIPTIONS))
        qty = int(rng.integers(1, 10))
        unit = float(round(rng.uniform(5, 250), 2))
        line_total = round(qty * unit, 2)
        items.append({"description": desc, "qty": qty, "unit_price": unit, "line_total": line_total})
    return items


def _layout_boxes_for_text(raw_text: str, x_origin: int = 40) -> list[list]:
    """Build axis-aligned per-token boxes assuming a fixed-width font.

    Each character is 7 px wide; lines are 18 px tall; left margin 40 px.
    """
    boxes: list[list] = []
    char_w, line_h = 7, 18
    for li, line in enumerate(raw_text.split("\n")):
        x = x_origin
        for tok in line.split():
            x0, y0 = x, 40 + li * line_h
            x1, y1 = x + len(tok) * char_w, y0 + line_h - 2
            boxes.append([tok, x0, y0, x1, y1])
            x = x1 + char_w  # space
    return boxes


def _render_template(
    template_idx: int,
    rng: np.random.Generator,
    inv_no: str,
    issue_date: str,
    vendor: str,
    line_items: list[dict],
    total: float,
    currency_code: str,
    inv_label: str,
    total_label: str,
    date_label: str,
    cur_style: int,
) -> str:
    items_block = "\n".join(
        f"  {it['description']:<20} qty={it['qty']:<3} unit={it['unit_price']:>8.2f}  line={it['line_total']:>10.2f}"
        for it in line_items
    )
    total_str = _format_currency(total, currency_code, cur_style)

    if template_idx == 0:
        return (
            f"{vendor}\n"
            f"{inv_label}: {inv_no}    {date_label}: {issue_date}\n"
            f"--------------------------------------------------\n"
            f"{items_block}\n"
            f"--------------------------------------------------\n"
            f"{total_label}: {total_str}\n"
        )
    if template_idx == 1:
        return (
            f"{inv_label}: {inv_no}\n"
            f"{date_label}: {issue_date}\n\n"
            f"Bill from: {vendor}\n\n"
            f"Line items:\n{items_block}\n\n"
            f"{total_label}: {total_str}\n"
        )
    if template_idx == 2:
        return (
            f"VENDOR | {vendor}\n"
            f"DOC | {inv_no} | {issue_date}\n"
            f"{items_block}\n"
            f"=============================\n"
            f"{total_label}  {total_str}\n"
        )
    if template_idx == 3:
        return (
            f"{vendor}\n"
            f"Two-column invoice\n"
            f"  {inv_label}: {inv_no}\n"
            f"  {date_label}: {issue_date}\n\n"
            f"Items\n{items_block}\n\n"
            f"  {total_label}: {total_str}\n"
        )
    if template_idx == 4:
        return (
            f"== INVOICE ==\n"
            f"Vendor: {vendor}\n"
            f"{inv_label}: {inv_no}\n"
            f"{date_label}: {issue_date}\n"
            f"Lots of items below:\n{items_block}\n"
            f"{total_label}: {total_str}\n"
        )
    return (
        f"{vendor}\n"
        f"{items_block}\n"
        f"\n"
        f"{inv_label}: {inv_no}\n"
        f"{date_label}: {issue_date}\n"
        f"{total_label}: {total_str}\n"
    )


def _generate_one(rng: np.random.Generator, vendors: list[str], i: int) -> dict:
    template_idx = int(rng.integers(0, 6))
    vendor = str(rng.choice(vendors))
    inv_no = f"INV-{rng.integers(1_000_000, 9_999_999)}"
    days_back = int(rng.integers(0, 365))
    d = date(2024, 1, 1) - timedelta(days=days_back)
    date_style = int(rng.integers(0, 3))
    issue_date_str = _format_date(d, date_style)
    iso_date = d.strftime("%Y-%m-%d")

    n_items = int(rng.integers(1, 8))
    items = _make_line_items(rng, n_items)
    total = round(sum(it["line_total"] for it in items), 2)
    currency = str(rng.choice(CURRENCIES))

    inv_label = str(rng.choice(INV_LABELS))
    total_label = str(rng.choice(TOTAL_LABELS))
    date_label = str(rng.choice(DATE_LABELS))
    cur_style = int(rng.integers(0, 3))

    raw_text = _render_template(
        template_idx, rng, inv_no, issue_date_str, vendor, items, total,
        currency, inv_label, total_label, date_label, cur_style,
    )
    layout = _layout_boxes_for_text(raw_text)

    fields = {
        "invoice_no": inv_no,
        "date": iso_date,
        "vendor": vendor,
        "total": total,
        "currency": currency,
        "line_items": items,
    }
    return {
        "invoice_id": f"D{i:07d}",
        "vendor": vendor,
        "template_idx": template_idx,
        "raw_text": raw_text,
        "layout_boxes": json.dumps(layout),
        "fields_json": json.dumps(fields),
    }


def make_dataset(n: int = 10_000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    vendors = _build_vendor_pool(rng)
    rows = [_generate_one(rng, vendors, i) for i in range(n)]
    df = pd.DataFrame(rows)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROCESSED / "invoices.parquet", index=False)
    # also a small sample as JSONL for quick poke-around
    df.head(50).to_json(PROCESSED / "invoices_sample.jsonl", orient="records", lines=True)
    return df


def _cli() -> None:
    p = argparse.ArgumentParser(description="Generate synthetic invoice dataset")
    p.add_argument("--n", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    df = make_dataset(n=args.n, seed=args.seed)
    print(f"wrote {len(df):,} invoices -> {PROCESSED / 'invoices.parquet'}")
    print(df[["invoice_id", "vendor", "template_idx"]].head().to_string(index=False))


if __name__ == "__main__":
    _cli()
