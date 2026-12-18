"""
Farmer user model.

Stores basic farmer profile info. For the mini-project demo,
authentication is not required — this is just for tracking.
"""

from datetime import datetime

from sqlalchemy import DateTime, Integer, String, func
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class Farmer(Base):
    """A farmer who uses CropGuard via Telegram or the dashboard."""

    __tablename__ = "farmers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    phone: Mapped[str | None] = mapped_column(String(15), nullable=True)
    telegram_chat_id: Mapped[str | None] = mapped_column(String(50), unique=True, nullable=True)
    language: Mapped[str] = mapped_column(String(5), default="en")  # en, kn, hi
    region: Mapped[str | None] = mapped_column(String(100), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now()
    )
