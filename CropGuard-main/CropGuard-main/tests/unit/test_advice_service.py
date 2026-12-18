"""
Unit tests for advice service and localization logic.
"""

import pytest

from app.services.advice_service import get_advice, get_localized_string, UNVERIFIED_NOTICE_KN


@pytest.mark.unit
def test_unverified_kannada_translation_notice():
    """Verify that Kannada translations without verified=True append the unverified notice."""
    # Key 'experimental_fertilizer_tip' in kn.json has verified: false
    tip = get_localized_string("experimental_fertilizer_tip", language="kn")
    assert UNVERIFIED_NOTICE_KN in tip

    # Key 'welcome' in kn.json has verified: true
    welcome = get_localized_string("welcome", language="kn")
    assert UNVERIFIED_NOTICE_KN not in welcome
    assert "ಸ್ವಾಗತ" in welcome


@pytest.mark.unit
def test_get_advice_tomato_early_blight():
    """Verify looking up verified advice for tomato early blight."""
    advice = get_advice("early_blight", crop="tomato", language="en")
    assert "Mancozeb" in advice.treatment or "Chlorothalonil" in advice.treatment
    assert advice.source != "TODO_VERIFY"
