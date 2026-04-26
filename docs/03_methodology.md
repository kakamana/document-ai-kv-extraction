# Methodology — Document AI KV Extraction

> **Production model = LayoutLMv3 (token classification on text + layout + image patches) + Donut (image-to-JSON).**
> **Notebook demo = regex extractor + sklearn LogisticRegression field classifier** as a Dataiku-compatible (CPU-only) stand-in.

---

## 1. Synthetic data generation

Each invoice is built from one of 6 templates. The generator emits:

- `invoice_id`: synthetic string `INV-<7 digits>`
- `raw_text`: a multi-line string laid out per the template (newline-separated)
- `layout_boxes`: a list of `(token, x0, y0, x1, y1)` tuples — synthetic, axis-aligned
- `fields_json`: ground-truth dictionary
  ```
  {
    "invoice_no": str,
    "date": "YYYY-MM-DD",
    "vendor": str,
    "total": float,
    "currency": "USD" | "AED" | "EUR",
    "line_items": [{"description", "qty", "unit_price", "line_total"}]
  }
  ```

Per-vendor variation: vendor name, line-item count, total currency. Per-template variation: header layout, label phrasing ("Invoice #", "Inv No", "Doc #"), date format (`YYYY-MM-DD`, `DD/MM/YYYY`, `MMM DD, YYYY`).

## 2. Notebook model — regex + LR

### 2.1 Regex candidates per field
For each field, a small regex shortlist proposes candidate spans:

- `invoice_no`: `(?:invoice|inv|doc)[\s\.\#:]*([A-Z0-9-]{4,})`
- `date`: `(\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4}|[A-Za-z]{3}\s+\d{1,2},\s+\d{4})`
- `total`: `(?:total|amount due|grand total)[\s:]*[\$€£AED]*\s*([0-9,.]+)`
- `vendor`: heuristic — the first non-empty line that is not a label.

### 2.2 Sklearn LR field classifier
The regex shortlists are noisy. We train a per-field `LogisticRegression` over a small bag-of-features:
- length of candidate
- has digits
- distance (chars) to the field-keyword
- regex confidence (which regex matched)
- token position (relative line index)

For each field we select $\arg\max_c P(\text{is\_field}=1 \mid c)$ across candidates.

### 2.3 Field-level F1
$$ F1_k = \frac{2 \cdot P_k \cdot R_k}{P_k + R_k}, \quad P_k = \frac{TP_k}{TP_k + FP_k}, \quad R_k = \frac{TP_k}{TP_k + FN_k} $$

A predicted value counts as TP iff it equals the gold field after canonical normalisation (e.g. dates parsed to ISO, totals rounded to 2dp).

## 3. Production model — LayoutLMv3 / Donut

### LayoutLMv3
Token classification with text + 2D position + image patches. Per-token tag $y_t \in \{O, B\text{-INVNO}, I\text{-INVNO}, B\text{-DATE}, \dots\}$ in BIO scheme. Loss:
$$ \mathcal{L} = -\sum_t \log P(y_t \mid h_t) $$
where $h_t$ is the joint text-layout-vision embedding.

### Donut
Encoder-decoder Swin -> BART-style decoder. Input = image; output = JSON string. Trained with cross-entropy over the JSON tokens. Score on field-level F1 by parsing the predicted JSON.

The notebook demo cannot run these stacks in Dataiku without GPU; the regex + LR fallback provides the same evaluation interface.

## 4. References
- Huang et al., *LayoutLMv3: Pre-training for Document AI*, ACM MM 2022.
- Kim et al., *OCR-free Document Understanding Transformer (Donut)*, ECCV 2022.
- Jaume et al., *FUNSD: A Dataset for Form Understanding in Noisy Scanned Documents*, ICDAR-OST 2019.
- Park et al., *CORD: A Consolidated Receipt Dataset for Post-OCR Parsing*, NeurIPS-W 2019.
