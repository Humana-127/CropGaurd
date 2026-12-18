"""README/DEMO may not state a percentage that is absent from docs/results.md."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "docs" / "results.md"
PERCENTAGE = re.compile(r"(\d+(?:\.\d+)?)\s*%")


def percentages(text: str) -> set[str]:
    """Normalised percentage values, so 40% and 40.0% compare equal."""
    return {match.group(1).rstrip("0").rstrip(".") for match in PERCENTAGE.finditer(text)}


def test_docs_percentages_are_generated():
    assert RESULTS.is_file(), "docs/results.md is missing; run scripts/make_results_table.py"
    generated = percentages(RESULTS.read_text(encoding="utf-8"))

    for name in ("README.md", "DEMO.md"):
        claimed = percentages((ROOT / name).read_text(encoding="utf-8"))
        unsourced = claimed - generated
        assert not unsourced, (
            f"{name} states percentages that do not appear in docs/results.md: "
            f"{sorted(unsourced)}. Generate the number from runs/ or point at results.md."
        )
