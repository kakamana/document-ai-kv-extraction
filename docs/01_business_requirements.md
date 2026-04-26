# Business Requirements — Document AI KV Extraction

## 1. Problem Statement
Accounts-payable teams receive thousands of invoices per month in mixed formats (PDF scans, vendor portals, emailed attachments). Extracting the structured fields — invoice number, date, vendor name, total, line items — is the bottleneck before payment automation can run. Manual extraction costs ~3 minutes per invoice and is the leading source of mis-keyed amounts.

The target system is a **field-level extractor** that, given the invoice's raw text (and optional layout boxes), returns a structured JSON with per-field confidences plus a target field-F1 budget for downstream auto-pay routing.

## 2. Stakeholders
| Role | Interest | Success criterion |
|------|----------|-------------------|
| AP team lead | Reduce keying time | -70% manual touches per invoice |
| Finance controller | Catch wrong totals | total-field F1 >= 0.95 |
| Vendor onboarding | Capture vendor name reliably | vendor F1 >= 0.85 with auto-clustering of unseen vendors |
| Audit | Field-level traceability | per-field confidence + source-span returned |

## 3. Engineering Objectives
1. Generate a synthetic dataset of **>= 10,000 invoices** spanning multiple templates with field-level labels.
2. Achieve **macro field F1 >= 0.85** with the regex + sklearn LR notebook fallback.
3. Document the production LayoutLMv3 + Donut path with target F1 >= 0.95.
4. Serve `POST /extract` with **p95 < 250 ms**.
5. Each response includes a per-field confidence and the project field-F1 target.

## 4. KPIs
| KPI | Definition | Target | Baseline |
|-----|-----------|--------|----------|
| Macro field F1 | mean F1 across the 4 scalar fields | >= 0.85 | 0.67 |
| Total-field F1 | F1 specifically for `total` | >= 0.90 | 0.71 |
| Line-item recall | recall on per-line `(description, qty, unit_price, line_total)` tuples | >= 0.80 | 0.55 |
| p95 latency | single-document inference, CPU | < 250 ms | n/a |

## 5. Scope
**In scope:** synthetic invoice text + optional axis-aligned layout boxes; 4 scalar fields + line items; regex + sklearn LR fallback; FastAPI inference; Next.js review UI.
**Out of scope:** OCR from raw scans, multi-language invoices, signature/stamp detection, embedded tables in PDFs.

## 6. Constraints & Assumptions
- Dataiku-compatibility for notebooks (no PyTorch / GPU in the notebook flow).
- Production model can use LayoutLMv3 / Donut; documented but not run in notebooks.
- All synthetic invoice numbers, vendor names, amounts are obviously fake (e.g. `Acme Widgets LLC`, `INV-1234567`).

## 7. Risks
| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Template overfit | High | Medium | Vary template + per-vendor styling; held-out vendor split |
| Date format ambiguity | Medium | Medium | Explicit per-region date regex + ISO normalisation post-extraction |
| Currency confusion (USD/AED/EUR) | Medium | High | Currency code regex; reject if currency missing on `total` |

## 8. Timeline
- Week 1 — Synthetic generator + EDA
- Week 2 — Regex extractor + LR classifier + per-field F1
- Week 3 — API + UI
- Week 4 — Model card + content
