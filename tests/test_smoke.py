from fastapi.testclient import TestClient

from api.main import app
from doc_ai_kv import FIELDS
from doc_ai_kv.features import candidates, canonical_date, canonical_total

client = TestClient(app)

SAMPLE_TEXT = """Acme Widgets LLC
Invoice #: INV-1234567   Date: 2024-01-15
--------------------------------------------------
  Widget A   qty=3   unit=  100.00  line=    300.00
  Widget B   qty=1   unit=  949.50  line=    949.50
--------------------------------------------------
Total: USD 1,249.50
"""


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_extract_stub():
    r = client.post("/extract", json={"text": SAMPLE_TEXT})
    assert r.status_code == 200
    body = r.json()
    assert set(body["fields"].keys()) == set(FIELDS)
    assert "field_f1_target" in body
    for c in body["confidence"].values():
        assert 0.0 <= c <= 1.0


def test_extract_empty_rejected():
    r = client.post("/extract", json={"text": "  "})
    assert r.status_code == 400


def test_regex_finds_invoice_and_total():
    cands = candidates(SAMPLE_TEXT)
    assert any("INV-1234567" in c.value for c in cands["invoice_no"])
    assert any(canonical_total(c.value) == 1249.50 for c in cands["total"])
    assert any(canonical_date(c.value) == "2024-01-15" for c in cands["date"])
