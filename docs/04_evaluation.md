# Evaluation Plan — Document AI KV Extraction

## 1. Held-out test set
Held-out vendor split: 80% train vendors / 20% test vendors. Within vendors, also a 10% temporal-style holdout to test template-drift.

## 2. Primary scorecard
| Field | Precision | Recall | F1 |
|-------|-----------|--------|----|
| invoice_no | – | – | – |
| date | – | – | – |
| vendor | – | – | – |
| total | – | – | – |
| **macro** | – | – | – |

## 3. Line-item evaluation
Per-line tuple `(description, qty, unit_price, line_total)`. Match if all 4 fields agree after canonicalisation. Report **line-tuple recall** and per-field micro-F1.

## 4. Slice analysis
- by template id (1..6)
- by currency (USD / AED / EUR)
- by # line items (1-3 / 4-6 / 7+)

## 5. Robustness
- Inject typos at 1% / 5% / 10% rates -> measure F1 decay
- Re-format dates at random -> measure date-F1 stability
- Drop the explicit "Invoice #" label -> measure invoice_no-F1 decay

## 6. Calibration
- Reliability diagram on the per-field LR confidence.
- ECE per field.

## 7. Deployment readiness checklist
- [ ] Macro field F1 >= 0.85 on held-out vendors
- [ ] Per-field calibration within ECE <= 0.10
- [ ] /extract returns fields + per-field confidence + field_f1_target
- [ ] Vendor-split slice analysis recorded
