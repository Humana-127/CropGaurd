"""Regression tests for the manifest CLI flags on the ML entry points.

These lock the interface a mixed run depends on:
``ml.data_prep --out-manifest`` and ``--manifest`` on ``ml.train``/``ml.evaluate``.
The heavy functions are stubbed, so nothing trains or scans.
"""

import importlib
import sys
from pathlib import Path

import pytest

BASELINE = Path("data/processed/manifest.csv")


def _load(module_name: str):
    pytest.importorskip("torch")
    pytest.importorskip("timm")
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:  # pragma: no cover - guarded above
        pytest.skip(str(exc))


def _invoke(module_name: str, argv: list[str], monkeypatch, stub_name: str):
    module = _load(module_name)
    captured: dict = {}
    monkeypatch.setattr(module, stub_name, lambda **kwargs: captured.update(kwargs))
    monkeypatch.setattr(sys, "argv", [module_name, *argv])
    module.main()
    return captured


@pytest.mark.unit
def test_train_manifest_flag_is_forwarded(monkeypatch):
    captured = _invoke(
        "ml.train",
        [
            "--manifest",
            "data/processed/manifest_mixed.csv",
            "--out-dir",
            "runs/exp2",
            "--mode",
            "mixed",
        ],
        monkeypatch,
        "train_model",
    )

    assert captured["manifest_path"] == Path("data/processed/manifest_mixed.csv")
    assert captured["out_dir"] == Path("runs/exp2")
    assert captured["mode"] == "mixed"


@pytest.mark.unit
def test_evaluate_manifest_flag_is_forwarded(monkeypatch):
    captured = _invoke(
        "ml.evaluate",
        [
            "--model-path",
            "runs/exp2/best_model.pth",
            "--manifest",
            "data/processed/manifest_mixed.csv",
            "--out-dir",
            "runs/eval2",
        ],
        monkeypatch,
        "evaluate_model",
    )

    assert captured["manifest_path"] == Path("data/processed/manifest_mixed.csv")
    assert captured["out_dir"] == Path("runs/eval2")
    assert captured["model_path"] == Path("runs/exp2/best_model.pth")


@pytest.mark.unit
def test_prep_out_manifest_flag_is_forwarded(monkeypatch):
    captured = _invoke(
        "ml.data_prep",
        [
            "--mode",
            "mixed",
            "--out-manifest",
            "data/processed/manifest_mixed.csv",
            "--report-path",
            "data/processed/prep_report_mixed.json",
        ],
        monkeypatch,
        "prepare_dataset",
    )

    assert captured["out_manifest_path"] == Path("data/processed/manifest_mixed.csv")
    assert captured["report_path"] == Path("data/processed/prep_report_mixed.json")
    assert captured["mode"] == "mixed"


@pytest.mark.unit
def test_defaults_still_point_at_the_baseline_manifest(monkeypatch):
    train = _invoke("ml.train", [], monkeypatch, "train_model")
    assert train["manifest_path"] == BASELINE
    assert train["out_dir"] == Path("runs/exp1")
    assert train["mode"] == "lab_to_field"

    evaluate = _invoke(
        "ml.evaluate",
        ["--model-path", "runs/exp1/best_model.pth"],
        monkeypatch,
        "evaluate_model",
    )
    assert evaluate["manifest_path"] == BASELINE
    assert evaluate["out_dir"] == Path("runs/eval1")

    prep = _invoke("ml.data_prep", [], monkeypatch, "prepare_dataset")
    assert prep["out_manifest_path"] == BASELINE
    assert prep["report_path"] == Path("data/processed/prep_report.json")
