"""FastAPI for invoice/receipt KV extraction."""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from doc_ai_kv import FIELDS

app = FastAPI(title="Document AI KV Extraction (synthetic)", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

FIELD_F1_TARGET = 0.85


class ExtractRequest(BaseModel):
    text: str = Field(..., description="Raw invoice text (OCR or vendor-portal export)")
    layout_boxes_optional: list | None = Field(
        default=None,
        description="Optional list of [token, x0, y0, x1, y1] tuples (LayoutLMv3-ready)",
    )


class ExtractResponse(BaseModel):
    fields: dict[str, str | float | None]
    confidence: dict[str, float]
    field_f1_target: float = FIELD_F1_TARGET


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/extract", response_model=ExtractResponse)
def extract(req: ExtractRequest) -> ExtractResponse:
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="text is empty")
    try:
        # from doc_ai_kv.serve import extract as _extract
        # result = _extract(req.text, req.layout_boxes_optional)
        # Stub fallback so the API runs before the model is trained.
        result = {
            "fields": {
                "invoice_no": "INV-1234567",
                "date": "2024-01-15",
                "vendor": "Acme Widgets LLC",
                "total": 1249.50,
            },
            "confidence": {
                "invoice_no": 0.92,
                "date": 0.88,
                "vendor": 0.74,
                "total": 0.90,
            },
        }
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    missing = set(FIELDS) - set(result["fields"].keys())
    if missing:
        raise HTTPException(status_code=500, detail=f"Missing fields: {missing}")
    return ExtractResponse(**result)
