"""
Integration test for the /diagnose endpoint.
"""

import io
import pytest


@pytest.mark.integration
def test_diagnose_endpoint(client):
    """Test leaf diagnosis POST endpoint with file upload and verify SQLite storage."""
    from app.database import get_session_factory
    from app.models.diagnosis import DiagnosisRecord

    fake_file = io.BytesIO(b"fake leaf image binary data")
    response = client.post(
        "/diagnose",
        files={"image": ("tomato_leaf.jpg", fake_file, "image/jpeg")},
        data={"crop": "tomato", "language": "en", "region": "Mandya"},
    )
    assert response.status_code == 200
    data = response.json()
    assert "diagnosis" in data
    assert "risk_score" in data
    assert "advice" in data
    assert "is_uncertain" in data["diagnosis"]

    # Verify anonymous persistence in SQLite
    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        rec = db.query(DiagnosisRecord).filter(DiagnosisRecord.crop == "tomato").order_by(DiagnosisRecord.id.desc()).first()
        assert rec is not None
        assert rec.region == "Mandya"
        assert rec.farmer_id is None  # Preserves farmer anonymity
        assert rec.confidence > 0.0

