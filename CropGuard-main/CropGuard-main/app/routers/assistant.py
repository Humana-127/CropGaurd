"""
Crop & Soil Symptom Assistant Router.

Enables text-based symptom Q&A for farmers without needing an image.
Matches described symptoms against UAS Bangalore, ICAR, and agronomic guidelines.
"""

import json
import re
from pathlib import Path
from typing import List, Optional
from fastapi import APIRouter
from pydantic import BaseModel, Field

router = APIRouter(prefix="/assistant", tags=["Symptom Assistant"])

KB_FILE = Path("kb/diseases.json")

# Static Kannada symptom translations & mappings
KANNADA_KEYWORDS = {
    "ಕಪ್ಪು": "black",
    "ಹಳದಿ": "yellow",
    "ಚುಕ್ಕೆ": "spot",
    "ಸುಟ್ಟ": "blight",
    "ಉದುರುವಿಕೆ": "drop",
    "ಬಾಡುವಿಕೆ": "wilt",
    "ಬಿಳಿ ಪುಡಿ": "white powder",
    "ಉಂಗುರ": "rings",
    "ನೀರಿನ ಕಲೆ": "water-soaked",
    "ಕಂದು": "brown",
    "ಬೂದು": "grey",
    "ಕಾಂಡ": "stems",
}

DISCLAIMER_TEXT = "Prototype advice grounded in UAS Bangalore & ICAR extension guides. Not a substitute for an agricultural officer."
DISCLAIMER_TEXT_KN = "ಮಾದರಿ ಸಲಹೆಗಳು ಕೃಷಿ ವಿಸ್ತರಣಾ ಮಾರ್ಗದರ್ಶಿಗಳನ್ನು ಆಧರಿಸಿವೆ. ಅಧಿಕೃತ ಕೃಷಿ ಅಧಿಕಾರಿಯ ಪರ್ಯಾಯವಲ್ಲ."


class SymptomQueryRequest(BaseModel):
    crop: str = Field(..., description="Crop name: tomato, potato, pepper, ragi")
    symptoms: str = Field(..., min_length=3, description="Description of symptoms observed on plant or soil")
    language: str = Field(default="en", pattern="^(en|kn)$")


class SymptomMatch(BaseModel):
    disease_id: str
    disease_name: str
    crop: str
    matched_symptoms: str
    confidence_score: float
    treatment: str
    prevention: str
    source: str


class SymptomQueryResponse(BaseModel):
    query: str
    crop: str
    language: str
    matches: List[SymptomMatch]
    is_uncertain: bool
    guidance: str
    disclaimer: str


def _load_kb() -> List[dict]:
    if KB_FILE.exists():
        with open(KB_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


@router.post("/chat", response_model=SymptomQueryResponse)
def query_symptoms(payload: SymptomQueryRequest):
    """
    Analyze textual crop symptoms and return agronomy-grounded diagnoses.
    If symptoms are too vague or match poorly, returns an honest uncertain state.
    """
    kb = _load_kb()
    query_text = payload.symptoms.lower()

    # Translate common Kannada symptom words for search matching
    search_text = query_text
    for kn_word, en_word in KANNADA_KEYWORDS.items():
        if kn_word in search_text:
            search_text += f" {en_word}"

    crop_kb = [entry for entry in kb if entry.get("crop", "").lower() == payload.crop.lower()]
    
    matches: List[SymptomMatch] = []
    
    # Keyword overlap scoring
    search_tokens = set(search_text.replace(",", " ").replace(".", " ").split())
    # Remove trivial stopwords
    stopwords = {"and", "the", "in", "on", "with", "is", "of", "to", "my", "plant", "leaf", "leaves"}
    meaningful_tokens = search_tokens - stopwords

    for entry in crop_kb:
        entry_symptoms = entry.get("symptoms", "").lower()
        entry_name = entry.get("name", "").lower()
        entry_text = f"{entry_symptoms} {entry_name}"
        
        # Calculate overlap (use word boundaries for ASCII tokens so e.g. 'pot' != 'spot')
        hits = 0
        for token in meaningful_tokens:
            if token.isascii() and token.isalnum():
                if re.search(rf"\b{re.escape(token)}\b", entry_text):
                    hits += 1
            elif token in entry_text:
                hits += 1
        if hits > 0 and len(meaningful_tokens) > 0:
            score = round(min(0.95, hits / max(1, len(meaningful_tokens) * 0.6)), 2)
            if score >= 0.3:
                matches.append(
                    SymptomMatch(
                        disease_id=entry.get("id", "unknown"),
                        disease_name=entry.get("name", "Unknown Condition"),
                        crop=entry.get("crop", payload.crop),
                        matched_symptoms=entry.get("symptoms", ""),
                        confidence_score=score,
                        treatment=entry.get("treatment", "Consult local Raitha Samparka Kendra."),
                        prevention=entry.get("prevention", "Maintain crop sanitation."),
                        source=entry.get("source", "ICAR / UAS Extension Guides"),
                    )
                )

    # Sort matches by score descending
    matches.sort(key=lambda m: m.confidence_score, reverse=True)

    is_uncertain = len(matches) == 0 or (matches and matches[0].confidence_score < 0.5)

    # Localize match details when language is Kannada
    if payload.language == "kn":
        from app.services.advice_service import get_localized_string
        for m in matches:
            d_key = f"disease_{m.disease_id.lower()}"
            m.disease_name = get_localized_string(d_key, language="kn", default=m.disease_name)
            m.treatment = get_localized_string(f"{d_key}_treatment", language="kn", default=m.treatment)
            m.prevention = get_localized_string(f"{d_key}_prevention", language="kn", default=m.prevention)

    if payload.language == "kn":
        if is_uncertain:
            guidance = "ಸ್ಪಷ್ಟ ರೋಗ ಲಕ್ಷಣ ಕಂಡುಬಂದಿಲ್ಲ. ದಯವಿಟ್ಟು ಹತ್ತಿರದ ರೈತ ಸಂಪರ್ಕ ಕೇಂದ್ರ (RSK) ಅಥವಾ ಕೃಷಿ ವಿಸ್ತರಣಾಧಿಕಾರಿಗಳನ್ನು ಸಂಪರ್ಕಿಸಿ."
        else:
            guidance = f"{matches[0].disease_name} ಲಕ್ಷಣಗಳೊಂದಿಗೆ ಹೊಂದಿಕೆಯಾಗುತ್ತಿದೆ. ತಕ್ಷಣ ಶಿಫಾರಸು ಮಾಡಿದ ಕ್ರಮಗಳನ್ನು ಕೈಗೊಳ್ಳಿ."
        disclaimer = DISCLAIMER_TEXT_KN
    else:
        if is_uncertain:
            guidance = "Symptoms are inconclusive or non-specific. Please visit your nearest Raitha Samparka Kendra (RSK) or consult an agricultural officer."
        else:
            guidance = f"Symptoms strongly suggest {matches[0].disease_name}. Review suggested cultural and chemical measures below."
        disclaimer = DISCLAIMER_TEXT

    return SymptomQueryResponse(
        query=payload.symptoms,
        crop=payload.crop,
        language=payload.language,
        matches=matches[:3],
        is_uncertain=is_uncertain,
        guidance=guidance,
        disclaimer=disclaimer,
    )
