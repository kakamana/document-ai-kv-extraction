# Data Sources — #32 Document AI KV Extraction

## Primary
| # | Source | Type | License |
|---|--------|------|---------|
| 1 | `src/doc_ai_kv/data.py::make_dataset` | Synthetic generator | MIT |

## Reference (NOT redistributed)
| Dataset | URL | Use |
|---------|-----|-----|
| SROIE | https://rrc.cvc.uab.es/?ch=13 | Reference for production-model evaluation |
| CORD | https://github.com/clovaai/cord | Reference receipt KV benchmark |
| FUNSD | https://guillaumejaume.github.io/FUNSD/ | Reference form-understanding benchmark |

## Reproducing
```bash
python -m doc_ai_kv.data --n 10000 --seed 42
```

Output: `data/processed/invoices.parquet`.

## Attribution
None required for synthetic data.
