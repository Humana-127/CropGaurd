"""
Authentication router for CropGuard.

Supports:
1. Farmer Login: Simple profile-based login (Name, Phone, District, Language)
   without complex password requirements for accessibility.
2. Agricultural Officer Login: PIN/Passcode-protected authentication
   for accessing surveillance data and diagnostic correction tools.
"""

from typing import Optional

import secrets

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from app.config import get_settings

router = APIRouter(prefix="/api/auth", tags=["Authentication"])


class FarmerLoginRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=100)
    phone: Optional[str] = Field(None, max_length=15)
    district: str = Field(..., min_length=2, max_length=100)
    language: str = Field(default="kn", pattern="^(en|kn)$")


class OfficerLoginRequest(BaseModel):
    officer_id: str = Field(..., min_length=3, max_length=50)
    pin: str = Field(..., min_length=4)


class AuthResponse(BaseModel):
    success: bool
    role: str  # "farmer" or "officer"
    name: str
    district: Optional[str] = None
    language: Optional[str] = "en"
    token: str
    message: str


@router.post("/farmer-login", response_model=AuthResponse)
def login_farmer(payload: FarmerLoginRequest):
    """Authenticate or register a farmer session."""
    token = f"farmer_{payload.name.lower().replace(' ', '_')}_{payload.district.lower()}"
    return AuthResponse(
        success=True,
        role="farmer",
        name=payload.name,
        district=payload.district,
        language=payload.language,
        token=token,
        message="Farmer profile active / ರೈತರ ಪ್ರೊಫೈಲ್ ಸಕ್ರಿಯಗೊಂಡಿದೆ",
    )


@router.post("/officer-login", response_model=AuthResponse)
def login_officer(payload: OfficerLoginRequest):
    """Authenticate an agricultural surveillance officer with a secure PIN."""
    if not secrets.compare_digest(payload.pin, get_settings().officer_pin):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Officer PIN / ಅಮಾನ್ಯ ಅಧಿಕಾರಿ ಪಿನ್",
        )

    token = f"officer_{payload.officer_id.lower()}_verified"
    return AuthResponse(
        success=True,
        role="officer",
        name=f"Officer {payload.officer_id}",
        district="Karnataka State Directorate",
        language="en",
        token=token,
        message="Officer authenticated with surveillance clearance.",
    )
