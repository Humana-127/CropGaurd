"""
Risk assessment engine for CropGuard.
Calculates disease predispositions using parameters from config/<crop>/risk_params.json.

Rule:
Any entry without a valid 'source' must be marked TODO_VERIFY
and excluded from the score with a visible note.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

CONFIG_DIR = Path("config")


def load_crop_risk_params(crop: str) -> dict:
    """Load crop-specific environmental thresholds."""
    param_path = CONFIG_DIR / crop.lower() / "risk_params.json"
    if not param_path.exists():
        return {}
    with open(param_path, "r", encoding="utf-8") as f:
        return json.load(f)


def calculate_risk_score(
    disease_confidence: float,
    humidity: float,
    temperature: float,
    is_healthy: bool = False,
    crop: str = "tomato",
    disease_name: Optional[str] = None,
) -> Tuple[float, List[str]]:
    """
    Calculate an environmental risk score (0 - 100).

    Returns:
        (risk_score, unverified_notes)
    """
    unverified_notes: List[str] = []

    if is_healthy:
        return 5.0, unverified_notes

    base_risk = disease_confidence * 50.0  # Up to 50 from prediction confidence

    crop_params = load_crop_risk_params(crop)
    weather_factor = 0.0

    disease_key = disease_name.lower().replace(" ", "_") if disease_name else None

    # Check if crop has risk parameters for this disease
    if disease_key and disease_key in crop_params:
        params = crop_params[disease_key]
        source = params.get("source")

        if not source or source == "TODO_VERIFY":
            # Strict rule: Entry without source must be marked TODO_VERIFY and EXCLUDED from calculation
            note = f"TODO_VERIFY: Risk parameters for {crop} {disease_name} lack verified agronomy source; excluded from risk scoring."
            unverified_notes.append(note)
        else:
            # Verified entry: apply crop-specific thresholds
            crit_humidity = params.get("critical_humidity_percent", 80.0)
            temp_range = params.get("optimal_temperature_c", [20.0, 30.0])

            if humidity >= crit_humidity:
                weather_factor += 30.0
            elif humidity >= (crit_humidity - 15.0):
                weather_factor += 15.0

            if isinstance(temp_range, (list, tuple)) and len(temp_range) == 2:
                if temp_range[0] <= temperature <= temp_range[1]:
                    weather_factor += 20.0
    else:
        # Default generalized agronomy fallback
        if humidity > 80:
            weather_factor += 30.0
        elif humidity > 60:
            weather_factor += 15.0

        if 20 <= temperature <= 32:
            weather_factor += 20.0

    total_risk = min(100.0, base_risk + weather_factor)
    return round(total_risk, 2), unverified_notes


def get_risk_level(risk_score: float) -> str:
    """Classify risk score into categorical levels."""
    if risk_score >= 75.0:
        return "critical"
    if risk_score >= 50.0:
        return "high"
    if risk_score >= 25.0:
        return "medium"
    return "low"
