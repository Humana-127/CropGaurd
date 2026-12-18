"""
Database engine and session management.

Uses SQLAlchemy 2.0 with SQLite. The session factory provides
a dependency-injectable session for FastAPI endpoints.
"""

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import get_settings


class Base(DeclarativeBase):
    """Base class for all ORM models."""
    pass


_ENGINE = None
_SESSION_FACTORY = None


def get_engine():
    """Return the process-wide SQLAlchemy engine, creating it once."""
    global _ENGINE
    if _ENGINE is None:
        settings = get_settings()
        # SQLite needs check_same_thread=False for FastAPI's threaded usage
        connect_args = {}
        if settings.database_url.startswith("sqlite"):
            connect_args["check_same_thread"] = False
        _ENGINE = create_engine(
            settings.database_url,
            connect_args=connect_args,
            echo=settings.debug,
        )
    return _ENGINE


def get_session_factory():
    """Return the process-wide session factory bound to the engine."""
    global _SESSION_FACTORY
    if _SESSION_FACTORY is None:
        _SESSION_FACTORY = sessionmaker(autocommit=False, autoflush=False, bind=get_engine())
    return _SESSION_FACTORY


def get_db():
    """FastAPI dependency: yields a DB session, auto-closes after request."""
    SessionLocal = get_session_factory()
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def create_tables():
    """Create all tables in the database. Called once at startup."""
    engine = get_engine()
    Base.metadata.create_all(bind=engine)
