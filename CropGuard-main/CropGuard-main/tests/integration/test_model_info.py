"""Integration tests for the model metadata endpoint and crop validation."""

import io

import pytest


@pytest.mark.integration
def test_model_info_reports_selected_run(client):
    response = client.get("/model/info")
    assert response.status_code == 200

    info = response.json()
    assert info["run"] == "exp1"
    assert info["mode"] == "lab_to_field"
    assert info["supported_crops"] == ["pepper", "potato", "tomato"]
    assert "ragi" not in info["supported_crops"]
    assert info["calibration_source"].endswith("evaluation_results.json")
    assert isinstance(info["temperature"], float)
    assert isinstance(info["threshold"], float)


@pytest.mark.integration
def test_diagnose_rejects_unsupported_crop(client):
    response = client.post(
        "/diagnose",
        files={"image": ("leaf.jpg", io.BytesIO(b"fake leaf"), "image/jpeg")},
        data={"crop": "ragi", "language": "en"},
    )
    assert response.status_code == 400
    assert "not supported by the current model" in response.json()["detail"]
