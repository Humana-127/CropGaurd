"""
CropGuard Public Dataset Importer.

Maps raw downloaded folders from PlantVillage and PlantDoc into:
data/raw/<source>/<crop>__<disease>/
Filters exclusively for target crops: tomato, potato, pepper.

Usage:
  python -m ml.import_public --source-dir /path/to/downloaded --dataset plantvillage --dry-run
  python -m ml.import_public --source-dir /path/to/downloaded --dataset plantdoc
"""

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, List, Tuple


def load_config(config_path: Path) -> dict:
    """Load JSON configuration."""
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def import_dataset(
    source_dir: Path,
    dataset: str,
    raw_root: Path,
    class_map_path: Path = Path("config/class_map.json"),
    data_sources_path: Path = Path("config/data_sources.json"),
    copy_mode: str = "copy",  # copy or symlink
    dry_run: bool = False,
) -> Tuple[int, List[str]]:
    """
    Import images from downloaded directory into data/raw/<source>/<crop>__<disease>/.
    Lists all unmapped folders explicitly.
    """
    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory does not exist: {source_dir}")

    data_sources = load_config(data_sources_path)
    if dataset not in data_sources:
        raise ValueError(
            f"Dataset '{dataset}' not defined in {data_sources_path}. "
            f"Known sources: {list(data_sources.keys())}"
        )

    class_maps = load_config(class_map_path)
    if dataset not in class_maps:
        raise ValueError(f"Dataset '{dataset}' has no mapping in {class_map_path}")

    dataset_map = class_maps[dataset]
    target_source_dir = raw_root / dataset

    mapped_counts: Dict[str, int] = {}
    unmapped_dirs: List[str] = []
    total_copied = 0

    print(f"\n--- Scanning {source_dir} for dataset '{dataset}' ---")
    subdirs = [d for d in source_dir.iterdir() if d.is_dir() and not d.name.startswith(".")]

    # If subdirs are empty, check if source_dir itself contains nested train/val/test
    nested_splits = [d for d in subdirs if d.name.lower() in ("train", "val", "test", "color", "segmented")]
    search_dirs = nested_splits if nested_splits else [source_dir]

    for parent in search_dirs:
        for folder in parent.iterdir():
            if not folder.is_dir() or folder.name.startswith("."):
                continue

            folder_name = folder.name
            target_class = dataset_map.get(folder_name)

            if not target_class:
                if folder_name not in unmapped_dirs:
                    unmapped_dirs.append(folder_name)
                continue

            # Gather all image files
            images = [
                f for f in folder.glob("*")
                if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
            ]

            mapped_counts[target_class] = mapped_counts.get(target_class, 0) + len(images)
            total_copied += len(images)

            if not dry_run:
                dest_dir = target_source_dir / target_class
                dest_dir.mkdir(parents=True, exist_ok=True)
                for img in images:
                    dest_file = dest_dir / img.name
                    if dest_file.exists() or dest_file.is_symlink():
                        # Disambiguate colliding filenames across nested train/val/test subfolders
                        prefix = img.parent.parent.name
                        dest_file = dest_dir / f"{prefix}_{img.name}"
                        counter = 1
                        while dest_file.exists() or dest_file.is_symlink():
                            dest_file = dest_dir / f"{prefix}_{counter}_{img.name}"
                            counter += 1
                    if copy_mode == "symlink":
                        try:
                            if dest_file.is_symlink() or dest_file.exists():
                                dest_file.unlink()
                            dest_file.symlink_to(img.resolve())
                        except OSError:
                            shutil.copy2(img, dest_file)
                    else:
                        shutil.copy2(img, dest_file)

    # Print summary
    print(f"\n[Mapping Summary for '{dataset}'] ({'DRY RUN' if dry_run else 'EXECUTED'}):")
    for cls_name, count in sorted(mapped_counts.items()):
        print(f"  {cls_name}: {count} images")

    print(f"\nTotal images mapped: {total_copied}")

    if unmapped_dirs:
        print(f"\n[UNMAPPED FOLDERS ({len(unmapped_dirs)}) - NOT IMPORTED]:")
        for u in sorted(unmapped_dirs):
            print(f"  - {u}")
    else:
        print("\nAll folders successfully mapped!")

    return total_copied, unmapped_dirs


def main():
    parser = argparse.ArgumentParser(description="CropGuard Public Dataset Importer")
    parser.add_argument("--source-dir", type=Path, required=True, help="Path to downloaded dataset root")
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["plantvillage", "plantdoc"],
        help="Dataset name",
    )
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"), help="Output root for data/raw")
    parser.add_argument(
        "--class-map", type=Path, default=Path("config/class_map.json"), help="Path to class_map.json"
    )
    parser.add_argument(
        "--data-sources", type=Path, default=Path("config/data_sources.json"), help="Path to data_sources.json"
    )
    parser.add_argument("--copy-mode", choices=["copy", "symlink"], default="copy")
    parser.add_argument("--dry-run", action="store_true", help="Print mapping and counts without copying")
    args = parser.parse_args()

    import_dataset(
        source_dir=args.source_dir,
        dataset=args.dataset,
        raw_root=args.raw_root,
        class_map_path=args.class_map,
        data_sources_path=args.data_sources,
        copy_mode=args.copy_mode,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
