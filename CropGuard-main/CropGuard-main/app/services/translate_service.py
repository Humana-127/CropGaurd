"""
Translation service for multilingual support.

Supports English (en), Kannada (kn), and Hindi (hi).
Phase 0 returns text as-is. Phase 3 integrates Google Translate.
"""

SUPPORTED_LANGUAGES = {"en", "kn", "hi"}


def translate(text: str, target_language: str = "en") -> str:
    """
    Translate text to the target language.

    Args:
        text: The text to translate.
        target_language: ISO language code (en, kn, hi).

    Returns:
        Translated text. Returns original if language is 'en' or unsupported.

    TODO: Integrate Google Translate API in Phase 3.
    """
    if target_language not in SUPPORTED_LANGUAGES:
        return text
    if target_language == "en":
        return text
    # Phase 0 stub — returns original text with a language tag
    return f"[{target_language}] {text}"
