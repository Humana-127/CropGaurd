"""
Advice router for disease prevention and management guidelines.
"""

from fastapi import APIRouter

from app.schemas.advice import AdviceResponse
from app.services.advice_service import get_advice

router = APIRouter(prefix="/advice", tags=["Advice"])


@router.get("/{disease_name}", response_model=AdviceResponse)
def get_disease_advice(
    disease_name: str,
    crop: str = "ragi",
    language: str = "en",
):
    """
    Get prevention and management guidelines for a specific crop disease.
    """
    return get_advice(disease_name=disease_name, crop=crop, language=language)
