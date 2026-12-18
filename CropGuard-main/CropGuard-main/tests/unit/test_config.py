"""
Unit tests for application configuration.
"""

import pytest

from app.config import get_settings


@pytest.mark.unit
def test_default_settings():
    """Verify default configuration parameters."""
    settings = get_settings()
    assert settings.api_port == 8000
    assert "sqlite" in settings.database_url
    assert settings.cropguard_run == "exp1"
