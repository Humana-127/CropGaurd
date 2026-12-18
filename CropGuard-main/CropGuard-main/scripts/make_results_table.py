#!/usr/bin/env python
"""Generate docs/results.md from the run artifacts under runs/.

Reads only:
  runs/<run>/metrics.json            (written by ml/train.py)
  runs/<run>/run_args.json           (written by ml/train.py)
  runs/<run>/evaluation_results.json (written by ml/evaluate.py)

Columns are runs (exp1, exp2, ...). A run gets training values from its
metrics.json and evaluation values from the evaluation_results.json whose
"run.name" names it. Every cell is formatted from parsed JSON; nothing is typed
by hand.

Usage: .\\.venv\\Scripts\\python.exe scripts\\make_results_table.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT = ROOT / "docs" / "results.md"

LABEL = (
    "Baseline: lab-only training (PlantVillage), tested on PlantDoc "
    "field-proxy images."
)
MISSING = "—"
NA = "n/a"

Entry = dict[str, Any]
Getter = Callable[[Entry], str]


def pct(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%"


def num(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def load(path: Path) -> dict | None:
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def collect() -> dict[str, Entry]:
    """Map run name -> {'train': ..., 'eval': ...} artifacts."""
    if not RUNS.is_dir():
        raise SystemExit(f"no runs/ directory at {RUNS}")

    entries: dict[str, Entry] = {}
    for run_dir in sorted(p for p in RUNS.iterdir() if p.is_dir()):
        metrics = load(run_dir / "metrics.json")
        results = load(run_dir / "evaluation_results.json")
        if metrics is None and results is None:
            continue

        if metrics is not None:
            entries.setdefault(run_dir.name, {})["train"] = {
                "metrics": metrics,
                "args": load(run_dir / "run_args.json") or {},
            }
        if results is not None:
            name = (results.get("run") or {}).get("name") or run_dir.name
            entry = entries.setdefault(name, {})
            entry["eval"] = results
            entry["eval_dir"] = run_dir.name
    return entries


def train(entry: Entry) -> dict:
    return (entry.get("train") or {}).get("metrics") or {}


def args(entry: Entry) -> dict:
    return (entry.get("train") or {}).get("args") or {}


def evaluation(entry: Entry) -> dict:
    return entry.get("eval") or {}


def rate_cell(node: dict | None) -> str:
    if not node:
        return MISSING
    total = node.get("total")
    if not total:
        return NA
    return f"{pct(node['rate'])} ({node['cases']}/{total})"


def summary_rows() -> list[tuple[str, Getter]]:
    def accuracy(entry: Entry) -> str:
        test = evaluation(entry).get("test_metrics") or {}
        if "overall_accuracy" not in test:
            return MISSING
        low, high = test.get("accuracy_95_ci", [None, None])
        if low is None or high is None:
            return pct(test["overall_accuracy"], 2)
        return f"{pct(test['overall_accuracy'], 2)} ({pct(low, 2)}–{pct(high, 2)})"

    def training_shape(entry: Entry) -> str:
        values = args(entry)
        if not values:
            return MISSING
        return (
            f"{values.get('epochs', '?')} / {values.get('batch_size', '?')} / "
            f"`{values.get('device', '?')}`"
        )

    def temperature(entry: Entry) -> str:
        calib = evaluation(entry).get("calibration") or {}
        return num(calib["temperature"]) if "temperature" in calib else MISSING

    def calibration(entry: Entry) -> str:
        calib = evaluation(entry).get("calibration") or {}
        if "test_ece_before" not in calib:
            return MISSING
        return f"{num(calib['test_ece_before'])} → {num(calib['test_ece_after'])}"

    def abstain(entry: Entry) -> str:
        policy = evaluation(entry).get("abstain_policy") or {}
        if "recommended_threshold" not in policy:
            return MISSING
        return num(policy["recommended_threshold"], 2)

    def at_threshold(key: str) -> Getter:
        def cell(entry: Entry) -> str:
            policy = evaluation(entry).get("abstain_policy") or {}
            return pct(policy[key]) if key in policy else MISSING

        return cell

    def errors(key: str) -> Getter:
        def cell(entry: Entry) -> str:
            report = evaluation(entry).get(key) or {}
            return rate_cell(report.get("overall"))

        return cell

    def macro_f1(entry: Entry) -> str:
        metrics = train(entry)
        return num(metrics["test_macro_f1"]) if "test_macro_f1" in metrics else MISSING

    return [
        (
            "training mode",
            lambda e: f"`{args(e)['mode']}`" if args(e) else MISSING,
        ),
        ("epochs / batch / device", training_shape),
        ("test accuracy, crop-masked (95% CI)", accuracy),
        ("test macro-F1 (unmasked, 15-way)", macro_f1),
        ("temperature", temperature),
        ("ECE before → after (test, crop-masked)", calibration),
        ("abstain τ (from val)", abstain),
        ("accuracy @ τ (test)", at_threshold("test_accuracy_at_threshold")),
        ("coverage @ τ (test)", at_threshold("test_coverage")),
        (
            "**dangerous errors** (diseased → healthy, conf ≥ τ)",
            errors("dangerous_errors"),
        ),
        ("false alarms (healthy → disease, conf ≥ τ)", errors("false_alarms")),
    ]


def per_crop_rows(entries: dict[str, Entry], key: str) -> list[str]:
    crops: set[str] = set()
    for entry in entries.values():
        report = evaluation(entry).get(key) or {}
        crops.update(report.get("per_crop") or {})
    return sorted(crops)


def per_crop_cell(key: str, crop: str) -> Getter:
    def cell(entry: Entry) -> str:
        report = evaluation(entry).get(key) or {}
        return rate_cell((report.get("per_crop") or {}).get(crop))

    return cell


def class_names(entries: dict[str, Entry]) -> list[str]:
    names: set[str] = set()
    for entry in entries.values():
        names.update(evaluation(entry).get("per_class_at_threshold") or {})
    return sorted(names)


def class_cell(field: str, name: str) -> Getter:
    def cell(entry: Entry) -> str:
        per_class = evaluation(entry).get("per_class_at_threshold") or {}
        row = per_class.get(name)
        if row is None:
            return MISSING
        value = row.get(field)
        return NA if value is None else num(value)

    return cell


def support_cell(name: str) -> Getter:
    def cell(entry: Entry) -> str:
        per_class = evaluation(entry).get("per_class_at_threshold") or {}
        row = per_class.get(name)
        return MISSING if row is None else str(row["support"])

    return cell


def render_table(
    label: str, runs: list[str], rows: list[tuple[str, list[str]]]
) -> list[str]:
    lines = [
        "| " + label + " | " + " | ".join(runs) + " |",
        "|---" * (len(runs) + 1) + "|",
    ]
    for row_label, cells in rows:
        lines.append("| " + row_label + " | " + " | ".join(cells) + " |")
    lines.append("")
    return lines


def render(
    title: str,
    label: str,
    entries: dict[str, Entry],
    runs: list[str],
    rows: list[tuple[str, Getter]],
) -> list[str]:
    return [
        f"## {title}",
        "",
        *render_table(
            label,
            runs,
            [(row_label, [fn(entries[r]) for r in runs]) for row_label, fn in rows],
        ),
    ]


def main() -> None:
    entries = collect()
    runs = sorted(entries)
    if not runs:
        raise SystemExit("no run artifacts found under runs/")

    lines = [
        "# Results",
        "",
        "> Generated by `scripts/make_results_table.py` from `runs/*/metrics.json`",
        "> and `runs/*/evaluation_results.json`. Do not edit by hand.",
        "",
        LABEL,
        "",
    ]
    lines += render("Summary", "metric", entries, runs, summary_rows())
    lines += render(
        "Dangerous errors by crop",
        "crop",
        entries,
        runs,
        [
            (crop, per_crop_cell("dangerous_errors", crop))
            for crop in per_crop_rows(entries, "dangerous_errors")
        ],
    )
    lines += render(
        "False alarms by crop",
        "crop",
        entries,
        runs,
        [
            (crop, per_crop_cell("false_alarms", crop))
            for crop in per_crop_rows(entries, "false_alarms")
        ],
    )
    lines += render(
        "Support at τ (test split)",
        "class",
        entries,
        runs,
        [(name, support_cell(name)) for name in class_names(entries)],
    )
    lines += render(
        "Precision at τ (abstentions excluded from denominator)",
        "class",
        entries,
        runs,
        [(name, class_cell("precision", name)) for name in class_names(entries)],
    )
    lines += render(
        "Recall at τ (abstentions count as misses)",
        "class",
        entries,
        runs,
        [(name, class_cell("recall", name)) for name in class_names(entries)],
    )
    lines += [
        f"`{MISSING}` means no artifact recorded that value; `{NA}` means the",
        "denominator was zero. Runs shown: "
        + ", ".join(f"`{name}`" for name in runs)
        + ".",
        "",
    ]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} ({len(runs)} run(s))")


if __name__ == "__main__":
    main()
