"""
Unit and integration tests for Authentication and Symptom Assistant routers.
"""

import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_farmer_login():
    response = client.post(
        "/api/auth/farmer-login",
        json={
            "name": "Basavaraj Patil",
            "phone": "9876543210",
            "district": "Mandya",
            "language": "kn",
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["role"] == "farmer"
    assert data["name"] == "Basavaraj Patil"
    assert "farmer_" in data["token"]


def test_officer_login_success():
    response = client.post(
        "/api/auth/officer-login",
        json={
            "officer_id": "KA_AGRI_MANDYA_01",
            "pin": "karnataka_agri_2026",
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["role"] == "officer"
    assert "officer_" in data["token"]


def test_officer_login_invalid_pin():
    response = client.post(
        "/api/auth/officer-login",
        json={
            "officer_id": "KA_AGRI_MANDYA_01",
            "pin": "wrong_pin_9999",
        },
    )
    assert response.status_code == 401
    assert "Invalid Officer PIN" in response.json()["detail"]


def test_symptom_assistant_matched():
    response = client.post(
        "/assistant/chat",
        json={
            "crop": "tomato",
            "symptoms": "concentric dark brown rings target spots on older leaves",
            "language": "en",
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["crop"] == "tomato"
    assert len(data["matches"]) > 0
    top_match = data["matches"][0]
    assert "Early Blight" in top_match["disease_name"]
    assert "Mancozeb" in top_match["treatment"]
    assert "UAS Bangalore" in top_match["source"]
    assert data["is_uncertain"] is False


def test_symptom_assistant_inconclusive_abstain():
    response = client.post(
        "/assistant/chat",
        json={
            "crop": "tomato",
            "symptoms": "weird random purple glow at midnight",
            "language": "en",
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["is_uncertain"] is True
    assert "Raitha Samparka Kendra" in data["guidance"]


def test_symptom_assistant_kannada_query():
    response = client.post(
        "/assistant/chat",
        json={
            "crop": "tomato",
            "symptoms": "ಎಲೆಗಳ ಮೇಲೆ ಕಪ್ಪು ಸುಟ್ಟ ಕಲೆಗಳು ಮತ್ತು ಉಂಗುರ",
            "language": "kn",
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["language"] == "kn"
    assert "ಕೃಷಿ" in data["disclaimer"]
