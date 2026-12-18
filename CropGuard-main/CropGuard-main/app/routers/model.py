"""
Model metadata endpoint.

Reports which training run the API is serving, its recorded evaluation settings,
and the crops the loaded model actually supports. The dashboard uses this for
the crop dropdown and the run footer, so neither value is duplicated client-side.
"""

from fastapi import APIRouter

from app.services.disease_service import model_info

router = APIRouter(prefix="/model", tags=["Model"])


@router.get("/info")
def get_model_info():
    """Return the selected run, its calibration, and supported crops."""
    return model_info()
