"""
Diagnosis record model.

Stores every disease/pest diagnosis made by the ML model,
including the uploaded image path, prediction, and confidence.
This data feeds the dashboard's trend analysis.
"""

from datetime import datetime

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class DiagnosisRecord(Base):
    """A single disease/pest diagnosis result."""

    __tablename__ = "diagnoses"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)

    # Who requested the diagnosis
    farmer_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("farmers.id"), nullable=True
    )

    # What was analyzed
    image_path: Mapped[str] = mapped_column(String(500), nullable=False)
    crop: Mapped[str] = mapped_column(String(50), default="ragi")

    # ML prediction results
    disease_name: Mapped[str | None] = mapped_column(String(100), nullable=True)
    pest_name: Mapped[str | None] = mapped_column(String(100), nullable=True)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    is_healthy: Mapped[bool] = mapped_column(default=False)
    is_uncertain: Mapped[bool] = mapped_column(default=False)

    # Risk assessment
    risk_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    risk_level: Mapped[str | None] = mapped_column(
        String(20), nullable=True
    )  # low, medium, high, critical

    # Advice given
    advice_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    language: Mapped[str] = mapped_column(String(5), default="en")

    # Metadata
    region: Mapped[str | None] = mapped_column(String(100), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now()
    )
