# Data Card — #32 Document AI KV Extraction (synthetic)

## Dataset composition

| Layer | Source | Count | Purpose |
|-------|--------|-------|---------|
| Synthetic invoices | `src/doc_ai_kv/data.py::make_dataset` | >= 10,000 | Templated invoice text + layout + field labels |

## Schema

```
invoice_id: str
raw_text: str
layout_boxes: list[(token, x0, y0, x1, y1)]
fields_json:
  invoice_no: str
  date: YYYY-MM-DD
  vendor: str
  total: float
  currency: USD | AED | EUR
  line_items: list[{description, qty, unit_price, line_total}]
```

Storage: `data/processed/invoices.parquet` (one row per invoice, JSON-encoded `layout_boxes` and `fields_json` columns).

## Templates
6 hand-tuned templates capture variation in:
- Header position (top vs side)
- Date format (3 styles)
- Currency placement
- Line-items table density (1-12 items)
- Label phrasing for invoice number

## Vendors
200 synthetic vendors (e.g. `Acme Widgets LLC`, `Sahara Logistics FZ-LLC`). Each invoice samples a vendor uniformly.

## Known biases
- Templates are hand-tuned; real-world variation is wider.
- All names / amounts are obviously fake.
- No multilingual content beyond English + AED currency tag.

## PII
**None.** All entities are synthetic.

## Splits
- Train 80% / val 10% / test 10%, **vendor-stratified** (held-out vendors).

## Reproducing
```bash
python -m doc_ai_kv.data
```
Deterministic seed = 42.

## Licensing
MIT (this repo). Reference benchmarks (SROIE, CORD, FUNSD) are not redistributed here.
