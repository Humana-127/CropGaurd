"""
Weather data service using Open-Meteo API for Karnataka districts.

Features:
- Reads district coordinates from config/districts.json.
- Fetches temperature, relative humidity, and precipitation from Open-Meteo API.
- Caches responses for 30 minutes in memory.
- Strict no-fabrication rule: If the API fails or district is unknown,
  raises an explicit RuntimeError/ValueError without fabricating numbers.
"""

import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Optional, Tuple

import requests

from app.schemas.weather import WeatherResponse

logger = logging.getLogger("CropGuard.Weather")
DISTRICTS_FILE = Path("config/districts.json")

# In-memory cache: district_key -> (timestamp, WeatherResponse)
_WEATHER_CACHE: Dict[str, Tuple[datetime, WeatherResponse]] = {}
CACHE_TTL = timedelta(minutes=30)


def load_districts() -> dict:
    """Load district coordinates mapping."""
    if not DISTRICTS_FILE.exists():
        raise FileNotFoundError(f"Districts coordinate file missing: {DISTRICTS_FILE}")
    with open(DISTRICTS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def clear_weather_cache():
    """Clear in-memory weather cache (useful for tests)."""
    _WEATHER_CACHE.clear()


def fetch_open_meteo(lat: float, lon: float, timeout: float = 6.0) -> dict:
    """Execute API request to Open-Meteo."""
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": ["temperature_2m", "relative_humidity_2m", "precipitation", "wind_speed_10m"],
    }
    resp = requests.get(url, params=params, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def get_weather(region: str) -> WeatherResponse:
    """
    Get current weather for a Karnataka district.

    Args:
        region: District name (e.g. "Mandya", "Mysuru").

    Returns:
        WeatherResponse containing live meteorological metrics.

    Raises:
        ValueError: If district name is not found in config/districts.json.
        RuntimeError: If Open-Meteo API fails (NO numbers fabricated).
    """
    districts = load_districts()
    region_key = region.lower().strip().replace(" ", "_")

    if region_key not in districts:
        known = list(districts.keys())
        raise ValueError(f"Unknown region '{region}'. Known districts in Karnataka: {known}")

    now = datetime.now()
    if region_key in _WEATHER_CACHE:
        cached_time, cached_res = _WEATHER_CACHE[region_key]
        if now - cached_time < CACHE_TTL:
            return cached_res

    district_info = districts[region_key]
    lat = district_info["latitude"]
    lon = district_info["longitude"]

    try:
        data = fetch_open_meteo(lat, lon)
        current = data.get("current") or {}
        required = ("temperature_2m", "relative_humidity_2m", "precipitation", "wind_speed_10m")
        missing = [key for key in required if current.get(key) is None]
        if missing:
            raise ValueError(f"Open-Meteo response missing required fields: {missing}")
        temp = float(current["temperature_2m"])
        humidity = float(current["relative_humidity_2m"])
        precip = float(current["precipitation"])
        wind_speed = float(current["wind_speed_10m"])
    except Exception as e:
        logger.error(f"Failed to fetch live weather from Open-Meteo for {region}: {e}")
        # Enforce strict requirement: Do not fabricate numbers
        raise RuntimeError(
            f"Weather service unavailable for '{region}' via Open-Meteo: {str(e)}. "
            "No synthetic numbers were generated."
        )

    # Risk note based on moisture
    risk_note = ""
    if humidity >= 80.0:
        risk_note = f"High humidity ({humidity:.1f}%) in {district_info['name']} creates favorable conditions for fungal foliar blights."
    elif precip > 0.0:
        risk_note = f"Recent precipitation detected in {district_info['name']}. Monitor fields for waterlogging and leaf spot spread."

    response = WeatherResponse(
        region=district_info["name"],
        temperature_c=temp,
        humidity_percent=humidity,
        rain_probability=min(1.0, precip / 10.0) if precip > 0 else 0.0,
        wind_speed_kmh=wind_speed,
        description=f"Current: {temp}°C, Humidity: {humidity}%",
        disease_risk_note=risk_note,
    )

    _WEATHER_CACHE[region_key] = (now, response)
    return response
