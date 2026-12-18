"""
Weather router for agricultural meteorological data and alerts.
"""

from fastapi import APIRouter, HTTPException

from app.schemas.weather import WeatherResponse
from app.services.weather_service import get_weather

router = APIRouter(prefix="/weather", tags=["Weather"])


@router.get("/{region}", response_model=WeatherResponse)
def get_region_weather(region: str):
    """
    Fetch current weather metrics and farming advisories for a region.
    Returns clear error on failure without fabricating numbers.
    """
    try:
        return get_weather(region=region)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
