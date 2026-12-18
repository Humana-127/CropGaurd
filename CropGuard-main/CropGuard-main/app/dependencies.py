"""
FastAPI dependency injection providers.

Centralizes all Depends() callables used across routers.
"""

from sqlalchemy.orm import Session

from app.database import get_db  # noqa: F401


def get_db_session():
    """Alias for get_db — yields a SQLAlchemy session per request."""
    yield from get_db()
