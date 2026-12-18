"""
CropGuard Data Preparation and Manifest Generator.

Optimized Pipeline:
1. Scan raw images from data/raw/<source>/<crop>__<disease>/.
2. Drop corrupt images and exact SHA-256 byte duplicates.
3. Vectorized cross-domain deduplication:
   - Compute perceptual hash arrays (bool[64]).
   - Drop field images that are near-duplicates (Hamming dist <= 4) of ANY lab image.
4. Vectorized field-only clustering:
   - Pairwise distance computed ONLY among remaining field images.
   - Lab-vs-lab clustering is skipped.
5. Mode-independent, stratified field partition:
   - Field supergroups (plots + near-duplicate clusters) are split ONCE per
     seed, stratified by (crop, disease), into test (30%), val (20%) and a
     training pool (50%).
   - lab_to_field: train = lab only; pool images are held out of everything.
   - mixed: train = lab + the pool.
   - Val and test are therefore identical across modes for a given seed.
   - Supergroups (plots + near-duplicate clusters) never split across partitions.
   - Requires every class to have at least 1 val and 1 test image (warns loudly otherwise).
6. Comprehensive metric logging to data/processed/prep_report.json.
"""

import argparse
import hashlib
import json
import logging
import os
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
from PIL import Image

try:
    import imagehash
except ImportError:
    imagehash = None

logger = logging.getLogger("CropGuard.DataPrep")
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def load_domain_mapping(config_path: Path) -> Dict[str, str]:
    """Load source to domain mapping. Unknown sources raise ValueError."""
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_sha256(filepath: Path) -> str:
    """Compute exact SHA-256 hash of a file."""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_phash(filepath: Path) -> str | None:
    """Compute perceptual hash if imagehash is available."""
    if imagehash is None:
        return None
    try:
        with Image.open(filepath) as img:
            return str(imagehash.phash(img))
    except Exception:
        return None


def verify_image(filepath: Path) -> bool:
    """Verify that an image is valid and not corrupted."""
    try:
        with Image.open(filepath) as img:
            img.verify()
        with Image.open(filepath) as img:
            img.load()
        return True
    except Exception:
        return False


def hex_to_bool_array(hex_str: str) -> np.ndarray:
    """Convert a 16-character hex hash string into a 64-element boolean array."""
    val = int(hex_str, 16)
    return np.array([(val >> (63 - i)) & 1 for i in range(64)], dtype=bool)


def filter_and_cluster_perceptual(
    records: List[Dict], max_hamming_distance: int = 4
) -> Tuple[List[Dict], int, int]:
    """
    Optimized vectorized perceptual hashing:
    1. Filter out field images that are near-duplicates of ANY lab image.
    2. Cluster only remaining field images against each other.
    3. Skip lab-vs-lab clustering (lab images get independent dummy cluster IDs).

    Returns:
        (filtered_records, dropped_cross_domain_count, num_field_clusters)
    """
    has_any_phash = any(r.get("phash") for r in records)
    if (imagehash is None and not has_any_phash) or not records:
        for idx, rec in enumerate(records):
            rec["cluster_id"] = f"cluster_{idx}"
        return records, 0, 0

    lab_records = [r for r in records if r["domain"] == "lab"]
    field_records = [r for r in records if r["domain"] == "field"]

    # Assign distinct trivial cluster IDs to all lab records
    for idx, r in enumerate(lab_records):
        r["cluster_id"] = f"lab_c_{idx}"

    if not field_records:
        return lab_records, 0, 0

    # Build boolean arrays for field images
    valid_field_mask = [r.get("phash") is not None for r in field_records]
    field_hashes = np.array(
        [hex_to_bool_array(r["phash"]) for r in field_records if r.get("phash") is not None]
    )

    dropped_cross_domain = 0
    clean_field_records: List[Dict] = []
    clean_field_hashes: List[np.ndarray] = []

    # 1. Vectorized Cross-Domain Filtering: Drop field images near any lab image
    if lab_records and len(field_hashes) > 0:
        lab_valid_hashes = [
            hex_to_bool_array(r["phash"]) for r in lab_records if r.get("phash") is not None
        ]
        if lab_valid_hashes:
            lab_arr = np.array(lab_valid_hashes)  # shape (L, 64)
            # Compute pairwise distance between each field image and all lab images
            # field_hashes: (F, 64)
            field_idx = 0
            for r in field_records:
                if r.get("phash") is None:
                    clean_field_records.append(r)
                    continue

                f_vec = field_hashes[field_idx]
                field_idx += 1
                # Vectorized Hamming distance against all lab images: sum(f_vec != lab_arr, axis=1)
                dists = np.count_nonzero(f_vec != lab_arr, axis=1)
                if np.any(dists <= max_hamming_distance):
                    dropped_cross_domain += 1
                    logger.debug(f"Dropping field image {r['path']} (near-duplicate of lab image)")
                else:
                    clean_field_records.append(r)
                    clean_field_hashes.append(f_vec)
        else:
            clean_field_records = field_records
            clean_field_hashes = list(field_hashes)
    else:
        clean_field_records = field_records
        clean_field_hashes = list(field_hashes)

    # 2. Vectorized Pairwise Clustering among Field Images Only
    n_field = len(clean_field_records)
    parent = list(range(n_field))

    def find(i: int) -> int:
        if parent[i] == i:
            return i
        parent[i] = find(parent[i])
        return parent[i]

    def union(i: int, j: int) -> None:
        root_i = find(i)
        root_j = find(j)
        if root_i != root_j:
            parent[root_i] = root_j

    hashed_record_indices = [
        idx for idx, r in enumerate(clean_field_records) if r.get("phash") is not None
    ]
    if len(clean_field_hashes) > 1 and len(hashed_record_indices) == len(clean_field_hashes):
        f_matrix = np.array(clean_field_hashes)  # shape (M, 64)
        m = len(f_matrix)
        # Vectorized pairwise computation across M hashed field images
        for i in range(m):
            # Compute distances from i to all j > i
            diffs = np.count_nonzero(f_matrix[i] != f_matrix[i + 1 :], axis=1)
            matching_offsets = np.where(diffs <= max_hamming_distance)[0]
            for offset in matching_offsets:
                j = (i + 1) + offset
                union(hashed_record_indices[i], hashed_record_indices[j])

    for i in range(n_field):
        root = find(i)
        clean_field_records[i]["cluster_id"] = f"field_cluster_{root}"

    num_clusters = len({r["cluster_id"] for r in clean_field_records})
    combined = lab_records + clean_field_records
    return combined, dropped_cross_domain, num_clusters


FIELD_TEST_RATIO = 0.30
FIELD_VAL_RATIO = 0.20


def allocate_group_counts(n: int) -> Tuple[int, int]:
    """Return (n_test, n_val) for a stratum of n supergroups.

    Two groups is the minimum that can supply both a val and a test image; a
    single group can only join the pool.
    """
    if n < 2:
        return 0, 0
    n_test = max(1, int(round(n * FIELD_TEST_RATIO)))
    n_val = max(1, int(round(n * FIELD_VAL_RATIO)))
    if n_test + n_val > n:
        n_val = n - n_test
    return n_test, n_val


def partition_field_groups(
    class_of_group: Dict[str, str], seed: int
) -> Tuple[Set[str], Set[str], Set[str]]:
    """Split field supergroups once per seed, stratified by (crop, disease).

    Each stratum is shuffled with its own RNG, so adding a class never perturbs
    the partition of another one. Returns (val_groups, test_groups, pool_groups).
    """
    strata: Dict[str, List[str]] = {}
    for group, full_class in class_of_group.items():
        strata.setdefault(full_class, []).append(group)

    val_groups: Set[str] = set()
    test_groups: Set[str] = set()
    pool_groups: Set[str] = set()
    for full_class in sorted(strata):
        ordered = sorted(strata[full_class])
        random.Random(f"{seed}:{full_class}").shuffle(ordered)
        n_test, n_val = allocate_group_counts(len(ordered))
        test_groups.update(ordered[:n_test])
        val_groups.update(ordered[n_test : n_test + n_val])
        pool_groups.update(ordered[n_test + n_val :])

    return val_groups, test_groups, pool_groups


def assign_splits(records: List[Dict], mode: str, seed: int = 42) -> List[Dict]:
    """
    Assign samples to train, val, test splits.

    The field partition is computed once per seed and is independent of mode:
    - val & test: the same field supergroups in both modes.
    - lab_to_field: train = lab only; unused field supergroups are "pool".
    - mixed: train = lab + pool.
    - Connected plot/near-duplicate supergroups never split across partitions.
    """
    if mode not in ("lab_to_field", "mixed"):
        raise ValueError(
            f"Unsupported mode: {mode}. Must be 'lab_to_field' or 'mixed'."
        )

    parent: Dict[str, str] = {}

    def get_parent(item: str) -> str:
        if item not in parent:
            parent[item] = item
        if parent[item] == item:
            return item
        parent[item] = get_parent(parent[item])
        return parent[item]

    def join_items(a: str, b: str) -> None:
        ra = get_parent(a)
        rb = get_parent(b)
        if ra != rb:
            parent[ra] = rb

    for rec in records:
        p_id = f"plot:{rec['plot_id']}"
        c_id = f"cluster:{rec['cluster_id']}"
        join_items(p_id, c_id)

    for rec in records:
        rec["supergroup"] = get_parent(f"plot:{rec['plot_id']}")

    lab_records = [r for r in records if r["domain"] == "lab"]
    field_records = [r for r in records if r["domain"] == "field"]

    class_counts: Dict[str, Counter] = {}
    for rec in field_records:
        full_class = f"{rec['crop']}__{rec['disease']}"
        class_counts.setdefault(rec["supergroup"], Counter())[full_class] += 1
    class_of_group = {
        group: sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        for group, counts in class_counts.items()
    }

    val_groups, test_groups, _ = partition_field_groups(class_of_group, seed=seed)

    for rec in lab_records:
        rec["split"] = "train"

    for rec in field_records:
        if rec["supergroup"] in val_groups:
            rec["split"] = "val"
        elif rec["supergroup"] in test_groups:
            rec["split"] = "test"
        elif mode == "mixed":
            rec["split"] = "train"
        else:
            rec["split"] = "pool"

    return records


def verify_per_class_coverage(df: pd.DataFrame) -> List[str]:
    """
    Check that every crop__disease class has at least 1 image in val and 1 in test.
    Returns list of warning messages for missing classes.
    """
    warnings: List[str] = []
    full_class = df["crop"] + "__" + df["disease"]
    classes = sorted(full_class.unique().tolist())

    for c in classes:
        c_df = df[full_class == c]
        val_count = int(np.sum(c_df["split"] == "val"))
        test_count = int(np.sum(c_df["split"] == "test"))

        if val_count == 0 or test_count == 0:
            msg = (
                f"⚠️ CLASS COVERAGE WARNING: Class '{c}' has {val_count} val images "
                f"and {test_count} test images! Every class should ideally have at least 1 in val and 1 in test."
            )
            warnings.append(msg)
            logger.warning(msg)

    return warnings


def prepare_dataset(
    raw_dir: Path,
    config_sources_path: Path,
    out_manifest_path: Path,
    report_path: Path = Path("data/processed/prep_report.json"),
    mode: str = "lab_to_field",
    seed: int = 42,
) -> pd.DataFrame:
    """Scan raw images, deduplicate, cluster, split, check coverage, and export report."""
    source_to_domain = load_domain_mapping(config_sources_path)

    own_metadata = {}
    own_meta_path = raw_dir / "own" / "metadata.csv"
    if own_meta_path.exists():
        df_meta = pd.read_csv(own_meta_path)
        for _, row in df_meta.iterrows():
            if "filename" in row and "plot_id" in row:
                own_metadata[str(row["filename"]).strip()] = str(row["plot_id"]).strip()

    seen_hashes: Set[str] = set()
    records: List[Dict] = []
    raw_scanned_count = 0
    corrupt_dropped_count = 0
    exact_sha_dropped_count = 0

    for source_dir in sorted(raw_dir.glob("*")):
        if not source_dir.is_dir() or source_dir.name.startswith("."):
            continue

        source_name = source_dir.name
        if source_name not in source_to_domain:
            raise ValueError(
                f"Unknown data source '{source_name}' in {source_dir}. "
                f"Source must be defined in {config_sources_path}."
            )
        domain = source_to_domain[source_name]

        for class_dir in sorted(source_dir.glob("*")):
            if not class_dir.is_dir() or "__" not in class_dir.name:
                continue

            crop, disease = class_dir.name.split("__", 1)

            for img_path in sorted(class_dir.iterdir()):
                if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
                    continue

                raw_scanned_count += 1

                if not verify_image(img_path):
                    corrupt_dropped_count += 1
                    continue

                file_hash = compute_sha256(img_path)
                if file_hash in seen_hashes:
                    exact_sha_dropped_count += 1
                    continue
                seen_hashes.add(file_hash)

                phash_val = compute_phash(img_path)

                plot_id = own_metadata.get(img_path.name)
                if not plot_id:
                    plot_id = f"{source_name}_{class_dir.name}_{img_path.stem}"

                records.append(
                    {
                        "path": str(img_path.as_posix()),
                        "crop": crop,
                        "disease": disease,
                        "source": source_name,
                        "domain": domain,
                        "plot_id": plot_id,
                        "sha256": file_hash,
                        "phash": phash_val,
                    }
                )

    if not records:
        out_manifest_path.parent.mkdir(parents=True, exist_ok=True)
        empty_df = pd.DataFrame(
            columns=["path", "crop", "disease", "source", "domain", "plot_id", "split"]
        )
        empty_df.to_csv(out_manifest_path, index=False)
        return empty_df

    # 1. Vectorized Cross-Domain Filtering & Field-Only Clustering
    records, dropped_cross_domain, num_field_clusters = filter_and_cluster_perceptual(
        records, max_hamming_distance=4
    )

    # 2. Partition splits
    records = assign_splits(records, mode=mode, seed=seed)

    df_out = pd.DataFrame(records)
    cols = ["path", "crop", "disease", "source", "domain", "plot_id", "split"]
    df_manifest = df_out[cols]

    out_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    df_manifest.to_csv(out_manifest_path, index=False)

    # 3. Class coverage validation
    coverage_warnings = verify_per_class_coverage(df_manifest)

    # 4. Generate & Save Preparation Report
    split_counts = df_manifest["split"].value_counts().to_dict()
    report = {
        "raw_images_scanned": raw_scanned_count,
        "corrupt_images_dropped": corrupt_dropped_count,
        "exact_sha_duplicates_dropped": exact_sha_dropped_count,
        "cross_domain_near_duplicates_dropped": dropped_cross_domain,
        "total_clean_manifest_samples": len(df_manifest),
        "field_clusters_formed": num_field_clusters,
        "split_distribution": split_counts,
        "coverage_warnings": coverage_warnings,
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== Data Preparation Summary ===")
    print(f"Scanned: {raw_scanned_count}")
    print(f"Dropped Corrupt: {corrupt_dropped_count}")
    print(f"Dropped Exact SHA: {exact_sha_dropped_count}")
    print(f"Dropped Field-Near-Lab Duplicates: {dropped_cross_domain}")
    print(f"Clean Manifest: {len(df_manifest)} samples across splits: {split_counts}")
    print(f"Report saved to: {report_path}\n")

    return df_manifest


def main():
    parser = argparse.ArgumentParser(description="CropGuard Data Preparation")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--config-sources", type=Path, default=Path("config/data_sources.json")
    )
    parser.add_argument(
        "--out-manifest", type=Path, default=Path("data/processed/manifest.csv")
    )
    parser.add_argument(
        "--report-path", type=Path, default=Path("data/processed/prep_report.json")
    )
    parser.add_argument(
        "--mode",
        choices=["lab_to_field", "mixed"],
        default="lab_to_field",
        help="lab_to_field or mixed split mode",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for splitting")
    args = parser.parse_args()

    prepare_dataset(
        raw_dir=args.raw_dir,
        config_sources_path=args.config_sources,
        out_manifest_path=args.out_manifest,
        report_path=args.report_path,
        mode=args.mode,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
