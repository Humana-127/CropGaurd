"""
Pest identification service.

Stub in Phase 0. Will use the same ML pipeline as disease detection
or a separate pest-specific model in later phases.
"""


def identify_pest(image_bytes: bytes, crop: str = "ragi") -> dict:
    """
    Identify pests from a leaf/crop image.

    Args:
        image_bytes: Raw bytes of the uploaded image.
        crop: The crop type for context.

    Returns:
        Dict with pest_name and confidence.

    TODO: Implement actual pest detection in Phase 1/2.
    """
    # Phase 0 stub
    return {"pest_name": None, "confidence": 0.0, "detected": False}
