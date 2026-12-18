"""
Schemas for the /advice endpoint.
"""

from pydantic import BaseModel, Field


class AdviceResponse(BaseModel):
    """Treatment and prevention advice for a specific disease."""
    disease_name: str
    crop: str = Field(default="ragi")
    treatment: str = Field(description="Recommended treatment steps")
    prevention: str = Field(description="How to prevent recurrence")
    source: str = Field(
        default="TODO_VERIFY",
        description="Source of agronomy information",
    )
    language: str = Field(default="en")
