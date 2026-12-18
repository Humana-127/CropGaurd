"""
Integration test for the /weather endpoint.
"""

import pytest


@pytest.mark.integration
def test_weather_endpoint_valid_district(client, monkeypatch):
    """Test retrieving weather metrics for a known Karnataka district."""
    # Mock Open-Meteo response to test without internet dependency
    import app.services.weather_service as ws
    ws.clear_weather_cache()

    def mock_fetch(lat, lon, timeout=6.0):
        return {
            "current": {
                "temperature_2m": 27.5,
                "relative_humidity_2m": 82.0,
                "precipitation": 0.5,
                "wind_speed_10m": 11.2,
            }
        }

    monkeypatch.setattr(ws, "fetch_open_meteo", mock_fetch)

    response = client.get("/weather/Mandya")
    assert response.status_code == 200
    data = response.json()
    assert data["region"] == "Mandya"
    assert data["temperature_c"] == 27.5
    assert data["humidity_percent"] == 82.0
    assert "favorable conditions" in data["disease_risk_note"].lower()


@pytest.mark.integration
def test_weather_endpoint_unknown_region(client):
    """Test error response for an unknown region."""
    response = client.get("/weather/NonExistentDistrict")
    assert response.status_code == 404
    assert "Unknown region" in response.json()["detail"]


@pytest.mark.integration
def test_weather_endpoint_api_failure_no_fabrication(client, monkeypatch):
    """Test that Open-Meteo network failures return a clear error and no fabricated numbers."""
    import app.services.weather_service as ws
    ws.clear_weather_cache()

    def mock_fetch_fail(lat, lon, timeout=6.0):
        raise ConnectionError("DNS resolution failed")

    monkeypatch.setattr(ws, "fetch_open_meteo", mock_fetch_fail)

    response = client.get("/weather/Mysuru")
    assert response.status_code == 503
    assert "No synthetic numbers were generated" in response.json()["detail"]
