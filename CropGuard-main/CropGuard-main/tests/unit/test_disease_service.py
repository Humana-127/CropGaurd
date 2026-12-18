"""
Unit tests for the disease prediction service.
"""

import pytest

from app.services.disease_service import predict_disease


@pytest.mark.unit
def test_predict_disease_basic():
    """Verify prediction output structure."""
    fake_image_bytes = b"fake_image_content"
    result = predict_disease(fake_image_bytes, crop="tomato")
    assert result.confidence > 0.0
    assert len(result.top_3) <= 3


@pytest.mark.unit
def test_predict_disease_crop_masking():
    """Verify that all top-3 predictions belong strictly to the chosen crop."""
    fake_image_bytes = b"fake_image_content"
    result = predict_disease(fake_image_bytes, crop="potato")
    for item in result.top_3:
        assert item["class"].startswith("potato__"), f"Non-potato class leaked: {item['class']}"


@pytest.mark.unit
def test_predict_disease_abstain_threshold(monkeypatch):
    """Verify is_uncertain=True when top confidence falls below saved threshold."""
    import app.services.disease_service as ds
    # Set threshold high to force abstention
    monkeypatch.setattr(ds, "_LOADED_THRESHOLD", 0.99)
    result = ds.predict_disease(b"fake_image_content", crop="tomato")
    assert result.is_uncertain is True

