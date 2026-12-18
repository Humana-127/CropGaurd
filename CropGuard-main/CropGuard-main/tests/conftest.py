"""
Shared pytest fixtures for unit and integration testing.
"""

import os
import tempfile
from pathlib import Path

# Point the app at a throwaway database BEFORE app modules are imported,
# so running the suite never writes into the real cropguard.db.
TEST_DB_PATH = Path(tempfile.gettempdir()) / "cropguard_test.db"
os.environ["DATABASE_URL"] = f"sqlite:///{TEST_DB_PATH.as_posix()}"

import pytest
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.fixture(scope="session", autouse=True)
def isolated_test_db():
    """Start from a clean test database and remove it afterwards."""
    if TEST_DB_PATH.exists():
        TEST_DB_PATH.unlink()
    yield
    # Release pooled SQLite handles before deleting the file on Windows.
    from app.database import get_engine

    get_engine().dispose()
    if TEST_DB_PATH.exists():
        TEST_DB_PATH.unlink()


@pytest.fixture(scope="session")
def app_instance():
    """Provides a single FastAPI app instance for testing."""
    return create_app()


@pytest.fixture(scope="session")
def client(app_instance):
    """Provides an HTTP test client."""
    with TestClient(app_instance) as c:
        yield c
