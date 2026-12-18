"""
Treatment and prevention advice service.

Loads agronomy facts from kb/diseases.json and translations from kb/translations/{en,kn}.json.
Rule:
Every Kannada string without "verified": true is shown with an
'Unverified translation, please confirm with an agricultural officer' notice.
"""

import json
from pathlib import Path
from typing import Dict, Optional

from app.schemas.advice import AdviceResponse

KB_DIR = Path("kb")
DISEASES_FILE = KB_DIR / "diseases.json"
TRANSLATIONS_DIR = KB_DIR / "translations"
UNVERIFIED_NOTICE_KN = " [ಅನಧಿಕೃತ ಅನುವಾದ / Unverified translation, please confirm with an agricultural officer]"


def load_diseases_catalog() -> list:
    """Load disease entries from knowledge base."""
    if not DISEASES_FILE.exists():
        return []
    with open(DISEASES_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def load_translations(language: str) -> dict:
    """Load language dictionary for the target language."""
    trans_file = TRANSLATIONS_DIR / f"{language}.json"
    if not trans_file.exists():
        trans_file = TRANSLATIONS_DIR / "en.json"
    if not trans_file.exists():
        return {}
    with open(trans_file, "r", encoding="utf-8") as f:
        return json.load(f)


def get_localized_string(key: str, language: str = "en", default: str = "") -> str:
    """
    Retrieve localized string.
    If language is 'kn' and entry is not marked verified: true, append unverified notice.
    """
    trans = load_translations(language)
    val = trans.get(key)
    if val is None:
        return default

    if isinstance(val, dict):
        text = val.get("text", default)
        is_verified = val.get("verified", False)
        if language == "kn" and not is_verified:
            return f"{text}{UNVERIFIED_NOTICE_KN}"
        return text

    if isinstance(val, str):
        if language == "kn":
            return f"{val}{UNVERIFIED_NOTICE_KN}"
        return val

    return str(val)


def get_advice(disease_name: str, crop: str = "tomato", language: str = "en") -> AdviceResponse:
    """
    Look up agronomy recommendations for a detected disease and crop.
    """
    catalog = load_diseases_catalog()
    crop_lower = crop.lower()
    disease_lower = disease_name.lower().replace(" ", "_")
    if "__" in disease_lower:
        disease_lower = disease_lower.split("__", 1)[1]

    match = None
    for item in catalog:
        item_crop = item.get("crop", "").lower()
        item_id = item.get("id", "").lower()
        item_name = item.get("name", "").lower().replace(" ", "_")

        if item_crop == crop_lower and (item_id == disease_lower or disease_lower in item_name):
            match = item
            break

    # Fallback search if exact crop match wasn't found
    if not match:
        for item in catalog:
            if item.get("id", "").lower() == disease_lower:
                match = item
                break

    if match:
        treatment = match.get("treatment", "Consult local agricultural extension officer.")
        prevention = match.get("prevention", "Maintain proper crop hygiene and drainage.")
        source = match.get("source", "TODO_VERIFY")
        display_name = match.get("name", disease_name)
    else:
        treatment = "Consult your local agricultural officer (Raitha Samparka Kendra)."
        prevention = "Maintain field sanitation and proper drainage."
        source = "TODO_VERIFY"
        display_name = disease_name

    # Apply localization rules if requested in Kannada
    if language == "kn":
        loc_key = f"disease_{disease_lower}"
        localized_name = get_localized_string(loc_key, language=language, default=display_name)
        localized_treatment = get_localized_string(f"{loc_key}_treatment", language=language, default=treatment)
        localized_prevention = get_localized_string(f"{loc_key}_prevention", language=language, default=prevention)
        display_name = localized_name
        treatment = localized_treatment
        prevention = localized_prevention

    return AdviceResponse(
        disease_name=display_name,
        crop=crop,
        treatment=treatment,
        prevention=prevention,
        source=source,
        language=language,
    )
