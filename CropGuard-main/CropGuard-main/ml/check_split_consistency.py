#!/usr/bin/env python
"""Split-consistency audit for the CropGuard manifests.

Builds the `lab_to_field` and `mixed` manifests **in memory** (never touching
``data/processed/manifest.csv``), then answers four questions:

  0. Does the in-memory build reproduce the committed manifest exactly?
  1. What does each mode actually put in train/val/test?
  2. Are the val and test row sets identical across modes?
  3. Does any supergroup straddle splits, and is any test image a near-duplicate
     of a train image (pHash Hamming distance <= --max-hamming)?
  4. Is each demo image present in the dataset, and in which split?

Exit code: 0 if every check passes, 1 otherwise.

The split/dedup/cluster decisions come from ``ml/data_prep`` itself; only the
directory walk is repeated here, and check 0 proves it matches the committed
manifest. Per-image hashes are cached (path, size, mtime) so reruns take seconds.

Usage:
    .\\.venv\\Scripts\\python.exe ml\\check_split_consistency.py
    .\\.venv\\Scripts\\python.exe ml\\check_split_consistency.py --refresh-hashes
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.data_prep import (  # noqa: E402
    assign_splits,
    compute_phash,
    compute_sha256,
    filter_and_cluster_perceptual,
    verify_image,
)

MODES = ("lab_to_field", "mixed")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
CACHE_VERSION = 1
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
DEMO_PATTERN = r"demo_[A-Za-z0-9_\-]+\.(?:jpe?g|png)"


# --------------------------------------------------------------------------- #
# Reporting helpers
# --------------------------------------------------------------------------- #
class Report:
    def __init__(self) -> None:
        self.failures: list[str] = []
        self.warnings: list[str] = []

    def header(self, text: str) -> None:
        print(f"\n=== {text} ===")

    def info(self, text: str) -> None:
        print(f"     {text}")

    def passed(self, text: str) -> None:
        print(f"PASS {text}")

    def failed(self, text: str) -> None:
        print(f"FAIL {text}")
        self.failures.append(text)

    def warned(self, text: str) -> None:
        print(f"WARN {text}")
        self.warnings.append(text)


# --------------------------------------------------------------------------- #
# Hash cache + scan (mirrors data_prep.prepare_dataset's walk)
# --------------------------------------------------------------------------- #
def load_cache(path: Path) -> dict[str, list[Any]]:
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if payload.get("version") != CACHE_VERSION:
        return {}
    return payload.get("files", {})


def save_cache(path: Path, files: dict[str, list[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"version": CACHE_VERSION, "files": files}, indent=0),
        encoding="utf-8",
    )


def scan_raw(
    raw_dir: Path,
    source_to_domain: dict[str, str],
    cache: dict[str, list[Any]],
    refresh: bool,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Replica of data_prep.prepare_dataset's scan phase, cache-assisted."""
    own_metadata: dict[str, str] = {}
    own_meta_path = raw_dir / "own" / "metadata.csv"
    if own_meta_path.exists():
        meta = pd.read_csv(own_meta_path)
        for _, row in meta.iterrows():
            if "filename" in row and "plot_id" in row:
                own_metadata[str(row["filename"]).strip()] = str(row["plot_id"]).strip()

    stats = {"scanned": 0, "corrupt": 0, "exact_dups": 0, "hashed": 0, "cached": 0}
    seen_hashes: set[str] = set()
    records: list[dict[str, Any]] = []

    for source_dir in sorted(raw_dir.glob("*")):
        if not source_dir.is_dir() or source_dir.name.startswith("."):
            continue
        source_name = source_dir.name
        if source_name not in source_to_domain:
            raise SystemExit(
                f"Unknown data source '{source_name}' in {source_dir}; "
                "add it to config/data_sources.json first."
            )
        domain = source_to_domain[source_name]

        for class_dir in sorted(source_dir.glob("*")):
            if not class_dir.is_dir() or "__" not in class_dir.name:
                continue
            crop, disease = class_dir.name.split("__", 1)

            for img_path in sorted(class_dir.iterdir()):
                if img_path.suffix.lower() not in IMAGE_SUFFIXES:
                    continue
                stats["scanned"] += 1

                stat = img_path.stat()
                try:
                    key = img_path.relative_to(ROOT).as_posix()
                except ValueError:
                    key = img_path.resolve().as_posix()
                entry = None if refresh else cache.get(key)
                if entry and entry[0] == stat.st_size and entry[1] == stat.st_mtime_ns:
                    sha, phash = entry[2], entry[3]
                    stats["cached"] += 1
                else:
                    if not verify_image(img_path):
                        stats["corrupt"] += 1
                        cache.pop(key, None)
                        continue
                    sha = compute_sha256(img_path)
                    phash = compute_phash(img_path)
                    cache[key] = [stat.st_size, stat.st_mtime_ns, sha, phash]
                    stats["hashed"] += 1

                if sha in seen_hashes:
                    stats["exact_dups"] += 1
                    continue
                seen_hashes.add(sha)

                plot_id = own_metadata.get(img_path.name) or (
                    f"{source_name}_{class_dir.name}_{img_path.stem}"
                )
                records.append(
                    {
                        "path": str(img_path.as_posix()),
                        "crop": crop,
                        "disease": disease,
                        "source": source_name,
                        "domain": domain,
                        "plot_id": plot_id,
                        "sha256": sha,
                        "phash": phash,
                    }
                )

    return records, stats


def build_split(
    records: list[dict[str, Any]], mode: str, seed: int, max_hamming: int
) -> tuple[pd.DataFrame, int, int]:
    """Dedup/cluster (mode-independent) then split, entirely in memory."""
    work = copy.deepcopy(records)
    work, dropped_cross_domain, n_clusters = filter_and_cluster_perceptual(
        work, max_hamming_distance=max_hamming
    )
    work = assign_splits(work, mode=mode, seed=seed)
    return pd.DataFrame(work), dropped_cross_domain, n_clusters


# --------------------------------------------------------------------------- #
# Checks
# --------------------------------------------------------------------------- #
def _relative(path: str) -> str:
    """Normalise manifest paths so absolute and repo-relative forms compare equal."""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(path).as_posix()


def check_oracle(report: Report, df: pd.DataFrame, manifest: Path) -> None:
    report.header("0. In-memory lab_to_field vs committed manifest.csv")
    if not manifest.is_file():
        report.warned(f"{manifest} missing; oracle skipped")
        return
    ref = pd.read_csv(manifest)
    mine = {_relative(path): split for path, split in zip(df["path"], df["split"])}
    theirs = {_relative(path): split for path, split in zip(ref["path"], ref["split"])}
    only_mine = sorted(set(mine) - set(theirs))
    only_theirs = sorted(set(theirs) - set(mine))
    moved = sorted(p for p in set(mine) & set(theirs) if mine[p] != theirs[p])

    report.info(f"in-memory rows: {len(mine)}   manifest rows: {len(theirs)}")
    for label, items in (
        ("only in memory", only_mine),
        ("only in manifest", only_theirs),
        ("split differs", moved),
    ):
        if items:
            report.info(f"{label}: {len(items)} e.g. {items[:3]}")

    if only_mine or only_theirs or moved:
        report.failed("in-memory build does not reproduce manifest.csv")
    else:
        report.passed(f"all {len(mine)} rows match path -> split exactly")


def check_builds(report: Report, splits: dict[str, pd.DataFrame]) -> None:
    report.header("1. Manifest shape per mode")
    for mode, df in splits.items():
        counts = df.groupby(["domain", "split"]).size()
        report.info(f"{mode}: {len(df)} rows")
        for (domain, split), value in counts.items():
            report.info(f"  {domain:>5} / {split:<5} {value}")
        empty = [s for s in ("train", "val", "test") if s not in set(df["split"])]
        if empty:
            report.warned(f"{mode} has empty split(s): {', '.join(empty)}")


def check_parity(report: Report, splits: dict[str, pd.DataFrame]) -> None:
    report.header("2. val/test parity across modes")
    sets: dict[str, dict[str, set[str]]] = {}
    for mode, df in splits.items():
        sets[mode] = {
            split: set(df.loc[df["split"] == split, "path"])
            for split in ("val", "test")
        }
        report.info(
            f"{mode:<12} val {len(sets[mode]['val']):>5}"
            f"   test {len(sets[mode]['test']):>5}"
        )

    failed = False
    for split in ("val", "test"):
        a, b = sets["lab_to_field"][split], sets["mixed"][split]
        same = a == b
        report.info(
            f"{split:<4} identical: {'YES' if same else 'NO'}"
            f"   only-mixed {len(b - a)}   only-lab_to_field {len(a - b)}"
        )
        failed = failed or not same

    overlap = sets["mixed"]["val"] & sets["lab_to_field"]["test"]
    if overlap:
        share = len(overlap) / max(1, len(sets["mixed"]["val"]))
        report.info(
            f"mixed val images that are lab_to_field TEST images: "
            f"{len(overlap)}/{len(sets['mixed']['val'])} ({share:.0%})"
        )

    if failed:
        report.failed(
            "val/test row sets differ between modes (runs are not comparable)"
        )
    else:
        report.passed("val and test row sets are identical across modes")


def check_supergroups(report: Report, splits: dict[str, pd.DataFrame]) -> None:
    report.header("3a. Supergroup isolation")
    for mode, df in splits.items():
        groups = {
            split: set(df.loc[df["split"] == split, "supergroup"])
            for split in ("train", "val", "test")
        }
        collisions = {
            "train/val": groups["train"] & groups["val"],
            "train/test": groups["train"] & groups["test"],
            "val/test": groups["val"] & groups["test"],
        }
        sizes = ", ".join(f"{k} {len(v)}" for k, v in groups.items())
        report.info(f"{mode:<12} {sizes}")
        bad = {k: v for k, v in collisions.items() if v}
        if bad:
            for pair, members in bad.items():
                report.failed(
                    f"{mode}: {len(members)} supergroup(s) split across {pair} "
                    f"e.g. {sorted(members)[:2]}"
                )
        else:
            report.passed(f"{mode}: no supergroup appears in two splits")

    for mode, df in splits.items():
        field = df[df["domain"] == "field"]
        n_groups = field["supergroup"].nunique()
        n_rows = len(field)
        if n_groups >= n_rows:
            report.warned(
                f"{mode}: {n_rows} field images form {n_groups} supergroups "
                "(one per image) - plot isolation is vacuous for public data"
            )


def _hash_arrays(
    df: pd.DataFrame, phash_by_path: dict[str, str | None]
) -> tuple[list[str], np.ndarray, int]:
    paths: list[str] = []
    values: list[int] = []
    missing = 0
    for path in df["path"]:
        digest = phash_by_path.get(path)
        if not digest:
            missing += 1
            continue
        paths.append(path)
        values.append(int(digest, 16))
    return paths, np.array(values, dtype=np.uint64), missing


def near_duplicate_pairs(
    left: np.ndarray, right: np.ndarray, threshold: int, limit: int = 10
) -> tuple[int, list[tuple[int, int, int]]]:
    """Count (left, right) pairs with Hamming distance <= threshold."""
    if left.size == 0 or right.size == 0:
        return 0, []
    violations = 0
    examples: list[tuple[int, int, int]] = []
    for start in range(0, left.size, 128):
        block = left[start : start + 128]
        xor = np.bitwise_xor(block[:, None], right[None, :])
        dist = np.zeros(xor.shape, dtype=np.uint8)
        for shift in range(0, 64, 8):
            byte = ((xor >> np.uint64(shift)) & np.uint64(0xFF)).astype(np.uint8)
            dist += POPCOUNT[byte]
        hits = np.argwhere(dist <= threshold)
        violations += int(hits.shape[0])
        if len(examples) < limit:
            for i, j in hits[: max(0, limit - len(examples))]:
                examples.append((start + int(i), int(j), int(dist[i, j])))
    return violations, examples


def check_leakage(
    report: Report,
    splits: dict[str, pd.DataFrame],
    phash_by_path: dict[str, str | None],
    threshold: int,
    limit: int,
) -> None:
    report.header(f"3b. Near-duplicate leakage (pHash Hamming <= {threshold})")
    for mode, df in splits.items():
        train = df[df["split"] == "train"]
        train_paths, train_hashes, train_missing = _hash_arrays(train, phash_by_path)

        for split, is_fatal in (("test", True), ("val", False)):
            rows = df[df["split"] == split]
            paths, hashes, missing = _hash_arrays(rows, phash_by_path)
            count, examples = near_duplicate_pairs(
                hashes, train_hashes, threshold, limit
            )
            label = f"{mode}: {split} vs train"
            if count:
                message = f"{label}: {count} near-duplicate pair(s)" + (
                    f" (unhashable rows skipped: {missing})" if missing else ""
                )
                if is_fatal:
                    report.failed(message)
                else:
                    report.warned(message)
                for i, j, dist in examples:
                    report.info(f"  d={dist}  {paths[i]}  ~  {train_paths[j]}")
            else:
                report.passed(f"{label}: zero pairs within distance {threshold}")
            if missing:
                report.info(f"{label}: {missing}/{len(rows)} rows have no pHash")
        if train_missing:
            report.info(
                f"{mode}: {train_missing}/{len(train)} train rows have no pHash"
            )


def discover_demo_images(report: Report) -> list[Path]:
    demo_dir = ROOT / "data" / "demo_images"
    found: dict[str, Path] = {}
    if demo_dir.is_dir():
        for path in sorted(demo_dir.iterdir()):
            if path.suffix.lower() in IMAGE_SUFFIXES:
                found[path.name] = path

    for doc in ("DEMO.md", "README.md"):
        path = ROOT / doc
        if not path.is_file():
            continue
        for name in re.findall(DEMO_PATTERN, path.read_text(encoding="utf-8")):
            if name not in found:
                candidate = demo_dir / name
                if candidate.is_file():
                    found[name] = candidate
                else:
                    report.warned(f"{doc} references {name}, which is not on disk")

    return [found[name] for name in sorted(found)]


def check_demo_images(
    report: Report,
    splits: dict[str, pd.DataFrame],
    phash_by_path: dict[str, str | None],
    threshold: int,
) -> None:
    report.header("4. Demo images vs the dataset")
    demos = discover_demo_images(report)
    if not demos:
        report.warned("no demo images found; check 4 skipped")
        return

    for path in demos:
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        digest = compute_phash(path)
        print(f"\n     {path.name}  ({path.stat().st_size} B)")
        if digest is None:
            report.warned(f"{path.name} has no pHash (unreadable image)")
            continue
        demo_hash = np.array([int(digest, 16)], dtype=np.uint64)

        for mode, df in splits.items():
            exact = df[df["sha256"] == sha]
            if not exact.empty:
                split = exact.iloc[0]["split"]
                found = f"EXACT - {split}"
                source = exact.iloc[0]["path"]
                in_eval = split in ("val", "test")
            else:
                paths, hashes, _ = _hash_arrays(df, phash_by_path)
                if hashes.size == 0:
                    found = "no hashes available"
                    in_eval = False
                else:
                    split_by_path = dict(zip(df["path"], df["split"]))
                    dists = np.zeros(hashes.size, dtype=np.uint8)
                    xor = np.bitwise_xor(demo_hash[0], hashes)
                    for shift in range(0, 64, 8):
                        byte = ((xor >> np.uint64(shift)) & np.uint64(0xFF)).astype(
                            np.uint8
                        )
                        dists += POPCOUNT[byte]
                    nearest = int(np.argmin(dists))
                    best = int(dists[nearest])
                    source = paths[nearest]
                    split = split_by_path[source]
                    in_eval = best <= threshold and split in ("val", "test")
                    if best <= threshold:
                        found = f"near duplicate d={best} - {split}"
                    else:
                        found = f"not present (nearest d={best} in {split})"

            report.info(f"{mode:<12} {found}   <- {source}")
            if in_eval:
                report.failed(f"{path.name} is part of the {mode} eval set")
            elif "EXACT" in found or found.startswith("near duplicate"):
                report.warned(f"{path.name} is in the {mode} train split (not unseen)")


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(description="CropGuard split-consistency audit")
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument(
        "--config-sources", type=Path, default=ROOT / "config" / "data_sources.json"
    )
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "data" / "processed" / "manifest.csv"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-hamming",
        type=int,
        default=4,
        help="pHash distance treated as a near-duplicate (data_prep hardcodes 4)",
    )
    parser.add_argument("--limit", type=int, default=10, help="example pairs per check")
    parser.add_argument(
        "--cache",
        type=Path,
        default=ROOT / "data" / "processed" / "split_check_hash_cache.json",
    )
    parser.add_argument("--refresh-hashes", action="store_true")
    args = parser.parse_args()

    started = time.perf_counter()
    args.raw_dir = args.raw_dir.resolve()
    args.cache = args.cache.resolve()
    args.manifest = args.manifest.resolve()
    source_to_domain = json.loads(args.config_sources.read_text(encoding="utf-8"))

    cache = {} if args.refresh_hashes else load_cache(args.cache)
    print(f"Scanning {args.raw_dir} (cache: {args.cache.name}, {len(cache)} entries)")
    records, stats = scan_raw(
        args.raw_dir, source_to_domain, cache, args.refresh_hashes
    )
    save_cache(args.cache, cache)
    print(
        f"Scanned {stats['scanned']} files: {stats['hashed']} hashed, "
        f"{stats['cached']} from cache, {stats['corrupt']} corrupt, "
        f"{stats['exact_dups']} exact duplicates -> {len(records)} records "
        f"({time.perf_counter() - started:.1f}s)"
    )
    if args.max_hamming != 4:
        print("Note: data_prep clusters with max_hamming_distance=4")

    report = Report()
    phash_by_path = {rec["path"]: rec["phash"] for rec in records}

    splits: dict[str, pd.DataFrame] = {}
    report.header("Building manifests in memory (nothing is written)")
    for mode in MODES:
        df, dropped, clusters = build_split(records, mode, args.seed, args.max_hamming)
        splits[mode] = df
        report.info(
            f"{mode:<12} {len(df)} rows, {dropped} field images dropped as "
            f"lab duplicates, {clusters} field clusters"
        )

    check_oracle(report, splits["lab_to_field"], args.manifest)
    check_builds(report, splits)
    check_parity(report, splits)
    check_supergroups(report, splits)
    check_leakage(report, splits, phash_by_path, args.max_hamming, args.limit)
    check_demo_images(report, splits, phash_by_path, args.max_hamming)

    print(
        f"\n=== Summary ===\n"
        f"{len(report.failures)} failure(s), {len(report.warnings)} warning(s)"
    )
    for failure in report.failures:
        print(f"  FAIL {failure}")
    print(f"Elapsed {time.perf_counter() - started:.1f}s")
    return 1 if report.failures else 0


if __name__ == "__main__":
    sys.exit(main())
