# Feasibility Study — Document AI KV Extraction

## 1. Data feasibility

### Primary: synthetic invoice generator (this repo)
- **Source:** `src/doc_ai_kv/data.py::make_dataset` produces >= 10,000 invoice records (raw_text + layout_boxes + fields_json).
- **Templates:** 6 invoice layouts (header-top, header-side, minimal, two-column, line-items-large, footer-totals).
- **Vendor pool:** 200 fake vendors with consistent naming patterns.
- **License:** MIT (this repo).

### Reference (NOT used directly)
- **SROIE** (https://rrc.cvc.uab.es/?ch=13) — public receipt benchmark.
- **CORD** (https://github.com/clovaai/cord) — receipt KV.
- **FUNSD** (https://guillaumejaume.github.io/FUNSD/) — form understanding.

These are referenced in `docs/03_methodology.md` as benchmarks for the production LayoutLMv3 / Donut path.

## 2. Technical feasibility
- **Notebook:** regex extractor + sklearn LogisticRegression token-level field classifier on bag-of-tokens around candidate spans.
- **Production:** LayoutLMv3 (token classification on text + layout + image patches) + Donut (image-to-JSON encoder-decoder).
- **Compute:** notebook flow runs in < 3 minutes on a single CPU for 10k docs.
- **Serving:** FastAPI + sklearn pickle (~1 MB).

## 3. Economic feasibility
| Line item | Monthly cost |
|-----------|--------------|
| 1x small container | ~$8 |
| Storage | ~$1 |
| **Total** | **~$9 / mo** |

Value per invoice automated: 2-3 minutes saved at AP-clerk loaded cost (~$0.50-1.00 saved). At 10k invoices/mo that's $5-10k/mo.

## 4. Operational feasibility
- **Retraining:** monthly synthetic regen + per-vendor template additions.
- **Monitoring:** per-field F1 on a sliding holdout; flag drift if >5pt drop.
- **Human-in-the-loop:** every extraction returns per-field confidence; below threshold -> route to manual review.

## 5. Ethical / legal feasibility
- **No PII.** All vendor names, addresses, amounts are obviously synthetic.
- **Auditability.** Per-field confidence + source-span supports audit trails.

## 6. Recommendation
**Go.** Pure-Python pipeline, reproducible synthetic data, clean upgrade path to LayoutLMv3 when GPUs become available.
