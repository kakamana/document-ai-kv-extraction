# Document AI — Invoice / Receipt Key-Value Extraction

> **Field-level extraction from invoice text + layout** with regex + sklearn fallback in the notebook and LayoutLMv3 / Donut as the production reference.

![Python](https://img.shields.io/badge/python-3.11-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-0.110-009688) ![Next.js](https://img.shields.io/badge/Next.js-14-black) ![Made in Dubai](https://img.shields.io/badge/made%20in-Dubai-c8102e)

## Why this project
- Invoice / receipt KV extraction is the bread-and-butter of finance back-office automation. The interesting bit is the field-level F1 metric, the schema discipline, and how a layout-aware model lifts accuracy on noisy real-world documents.
- This repo ships a **>= 10,000-document synthetic generator** (templates + per-vendor variation + line-item randomisation) so the full evaluation flow runs reproducibly, then a regex + sklearn LR field classifier as the Dataiku-compatible notebook fallback.
- The production architecture (LayoutLMv3 + Donut) is documented in `docs/03_methodology.md`.

## Table of contents
- [Business Requirements](./docs/01_business_requirements.md)
- [Feasibility Study](./docs/02_feasibility_study.md)
- [Methodology — LayoutLMv3 + Donut (regex + sklearn LR fallback)](./docs/03_methodology.md)
- [Evaluation Plan](./docs/04_evaluation.md)
- [Data card](./data/data_card.md) · [Data sources](./data/data_sources.md)
- [Notebooks](./notebooks/) · [Source](./src/doc_ai_kv/) · [API](./api/main.py) · [UI](./ui/app/page.tsx)
- [CLAUDE.md](./CLAUDE.md) — paste prompt to resume in this folder

## Headline results (target — synthetic data)

| Field | Baseline (rule-only) | Notebook (regex + LR) | Production target (LayoutLMv3) |
|---|---|---|---|
| invoice_no F1 | 0.74 | **0.91** | 0.97 |
| date F1 | 0.69 | **0.88** | 0.96 |
| vendor F1 | 0.55 | **0.78** | 0.92 |
| total F1 | 0.71 | **0.90** | 0.97 |
| **Macro field F1** | 0.67 | **0.87** | 0.95 |
| p95 latency (CPU) | 25 ms | **40 ms** | 250 ms |

## Quickstart

```bash
pip install -e ".[dev]"
python -m doc_ai_kv.data                  # generate >= 10,000 invoice JSON+text pairs
jupyter lab notebooks/
uvicorn api.main:app --reload
cd ui && npm install && npm run dev
```

## Stack
Python · pandas · scikit-learn · regex · joblib · matplotlib · seaborn · FastAPI · Next.js · Tailwind

## Author
Asad — MADS @ University of Michigan · Dubai HR
