"""
Diagnosis endpoints for disease and pest detection.
"""

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.diagnosis import DiagnosisRecord
from app.schemas.diagnosis import DiagnosisResponse
from app.services.advice_service import get_advice
from app.services.disease_service import (
    CalibrationUnavailableError,
    InvalidImageError,
    UnsupportedCropError,
    predict_disease,
)
from app.services.weather_service import get_weather
from risk.scorer import calculate_risk_score, get_risk_level

router = APIRouter(prefix="/diagnose", tags=["Diagnosis"])


@router.post("", response_model=DiagnosisResponse)
def diagnose_leaf(
    image: UploadFile = File(..., description="Leaf image file"),
    crop: str = Form(default="tomato"),
    language: str = Form(default="en"),
    region: str | None = Form(default=None),
    db: Session = Depends(get_db),
):
    """
    Upload a leaf photo to diagnose disease or pest issues.
    Stores record anonymously in SQLite (crop, disease, confidence, district, uncertain flag, timestamp).
    """
    image_bytes = image.file.read()
    try:
        diagnosis_result = predict_disease(image_bytes, crop=crop)
    except (UnsupportedCropError, InvalidImageError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except CalibrationUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    # 1. Fetch weather context if region is provided (gracefully fallback if weather API fails)
    humidity = 65.0
    temperature = 26.0
    if region:
        try:
            w_res = get_weather(region)
            humidity = w_res.humidity_percent
            temperature = w_res.temperature_c
        except Exception:
            pass  # Keep standard defaults for risk calculation if weather unavailable

    # 2. Compute risk score with source validation
    risk_score, unverified_notes = calculate_risk_score(
        disease_confidence=diagnosis_result.confidence,
        humidity=humidity,
        temperature=temperature,
        is_healthy=diagnosis_result.is_healthy,
        crop=crop,
        disease_name=diagnosis_result.disease_name,
    )
    risk_lvl = get_risk_level(risk_score)

    # 3. Formulate treatment or uncertain guidance
    if diagnosis_result.is_uncertain:
        if language == "kn":
            advice_text = "ರೋಗವನ್ನು ನಿಖರವಾಗಿ ಗುರುತಿಸಲು ಸಾಧ್ಯವಾಗಿಲ್ಲ (ಕಡಿಮೆ ವಿಶ್ವಾಸಾರ್ಹತೆ). ದಯವಿಟ್ಟು ನಿಮ್ಮ ಸಮೀಪದ ರೈತ ಸಂಪರ್ಕ ಕೇಂದ್ರವನ್ನು ಸಂಪರ್ಕಿಸಿ."
        else:
            advice_text = "Prediction confidence is below safety threshold. Please consult your local Raitha Samparka Kendra."
    elif diagnosis_result.is_healthy:
        if language == "kn":
            advice_text = "ನಿಮ್ಮ ಬೆಳೆ ಆರೋಗ್ಯಕರವಾಗಿದೆ! ಸಾಮಾನ್ಯ ಆರೈಕೆಯನ್ನು ಮುಂದುವರಿಸಿ."
        else:
            advice_text = "Crop appears healthy. Continue regular field monitoring."
    else:
        advice_res = get_advice(
            disease_name=diagnosis_result.disease_name or "",
            crop=crop,
            language=language,
        )
        advice_text = advice_res.treatment

    # 4. Anonymously persist in SQLite database (NO user identity, NO GPS)
    district_clean = region.strip() if region else None
    record = DiagnosisRecord(
        # Uploaded images are intentionally not persisted (farmer anonymity);
        # only the original filename is kept as a non-identifying reference.
        image_path=image.filename or "leaf.jpg",
        crop=crop,
        disease_name=diagnosis_result.disease_name or ("healthy" if diagnosis_result.is_healthy else "unknown"),
        confidence=diagnosis_result.confidence,
        is_healthy=diagnosis_result.is_healthy,
        is_uncertain=diagnosis_result.is_uncertain,
        risk_score=risk_score,
        risk_level=risk_lvl,
        advice_text=advice_text,
        language=language,
        region=district_clean,
    )
    db.add(record)
    db.commit()

    return DiagnosisResponse(
        diagnosis=diagnosis_result,
        risk_score=risk_score,
        risk_level=risk_lvl,
        advice=advice_text,
        language=language,
        unverified_notes=unverified_notes,
    )


@router.get("/recent")
def get_recent_diagnoses(
    limit: int = Query(default=50, ge=1, le=500),
    db: Session = Depends(get_db),
):
    """
    Retrieve recent diagnostic cases for the officer dashboard.
    """
    records = db.query(DiagnosisRecord).order_by(DiagnosisRecord.created_at.desc()).limit(limit).all()
    return [
        {
            "id": r.id,
            "crop": r.crop,
            "disease_name": r.disease_name,
            "confidence": r.confidence,
            "is_healthy": r.is_healthy,
            "is_uncertain": r.is_uncertain,
            "risk_score": r.risk_score,
            "risk_level": r.risk_level,
            "region": r.region,
            "language": r.language,
            "created_at": str(r.created_at) if r.created_at else None,
        }
        for r in records
    ]
