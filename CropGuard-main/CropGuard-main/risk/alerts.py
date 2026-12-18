"""
Outbreak and risk alerts generation.
"""

from risk.scorer import get_risk_level


def generate_farming_alert(crop: str, disease_name: str, risk_score: float) -> str:
    """Generate advisory message based on crop risk level."""
    level = get_risk_level(risk_score)
    if level in ("high", "critical"):
        return f"CRITICAL ALERT: High risk of {disease_name} spread in {crop}. Immediate preventive measures recommended."
    return f"Advisory: Normal monitoring advised for {crop}."
