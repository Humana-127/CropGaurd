"""Regression tests for the mode-independent, stratified field partition.

The field split is computed once per seed and must be identical for
``lab_to_field`` and ``mixed``; only the training pool moves between modes.
"""

import pandas as pd
import pytest

from ml.data_prep import (
    FIELD_TEST_RATIO,
    FIELD_VAL_RATIO,
    allocate_group_counts,
    assign_splits,
)

CLASSES = [
    "pepper__bacterial_spot",
    "pepper__healthy",
    "potato__late_blight",
    "tomato__early_blight",
    "tomato__healthy",
]


def _field_records(groups_per_class: int = 8, images_per_group: int = 2):
    records = []
    for full_class in CLASSES:
        crop, disease = full_class.split("__")
        for group in range(groups_per_class):
            for image in range(images_per_group):
                records.append(
                    {
                        "path": f"field/{full_class}/{group}_{image}.jpg",
                        "crop": crop,
                        "disease": disease,
                        "source": "own",
                        "domain": "field",
                        "plot_id": f"{full_class}_{group}",
                        "cluster_id": f"{full_class}_{group}",
                    }
                )
    return records


def _lab_records(count: int = 3):
    return [
        {
            "path": f"lab/{i}.jpg",
            "crop": "tomato",
            "disease": "early_blight",
            "source": "plantvillage",
            "domain": "lab",
            "plot_id": f"lab_plot_{i}",
            "cluster_id": f"lab_cluster_{i}",
        }
        for i in range(count)
    ]


def _assign(mode: str, seed: int = 42, **kwargs) -> pd.DataFrame:
    records = _lab_records() + _field_records(**kwargs)
    return pd.DataFrame(assign_splits(records, mode=mode, seed=seed))


@pytest.mark.unit
@pytest.mark.parametrize("seed", [42, 7])
def test_val_and_test_identical_across_modes(seed: int):
    """Switching mode must not change which images are evaluated."""
    l2f = _assign("lab_to_field", seed=seed)
    mixed = _assign("mixed", seed=seed)

    for split in ("val", "test"):
        l2f_paths = set(l2f.loc[l2f["split"] == split, "path"])
        mixed_paths = set(mixed.loc[mixed["split"] == split, "path"])
        assert l2f_paths, f"{split} split is empty for seed {seed}"
        assert l2f_paths == mixed_paths, f"{split} differs between modes (seed {seed})"


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["lab_to_field", "mixed"])
def test_no_supergroup_straddles_splits(mode: str):
    df = _assign(mode)
    straddling = df.groupby("supergroup")["split"].nunique()
    assert (straddling == 1).all(), straddling[straddling > 1].to_dict()


@pytest.mark.unit
def test_every_row_belongs_to_exactly_one_split():
    df = _assign("lab_to_field")
    assert set(df["split"]) == {"train", "val", "test", "pool"}
    assert df["path"].is_unique
    assert len(df) == len(_lab_records()) + len(_field_records())


@pytest.mark.unit
def test_split_is_stratified_by_class():
    df = _assign("mixed")
    field = df[df["domain"] == "field"]
    for (crop, disease), group in field.groupby(["crop", "disease"]):
        splits = set(group["split"])
        assert {"val", "test"} <= splits, f"{crop}__{disease} has splits {splits}"


@pytest.mark.unit
def test_pool_moves_from_unused_to_train_between_modes():
    l2f = _assign("lab_to_field")
    mixed = _assign("mixed")

    pool = set(l2f.loc[l2f["split"] == "pool", "path"])
    assert pool, "expected a non-empty pool in lab_to_field"
    assert not pool & set(l2f.loc[l2f["split"] == "train", "path"])

    mixed_train = set(mixed.loc[mixed["split"] == "train", "path"])
    assert pool <= mixed_train, "mixed must train on the entire pool"


@pytest.mark.unit
def test_field_ratios_are_close_to_target():
    df = _assign("lab_to_field", groups_per_class=40)
    field = df[df["domain"] == "field"]
    total = len(field)
    share = field["split"].value_counts(normalize=True)
    assert abs(share["test"] - FIELD_TEST_RATIO) <= 0.02
    assert abs(share["val"] - FIELD_VAL_RATIO) <= 0.02
    assert abs(share["pool"] - (1 - FIELD_TEST_RATIO - FIELD_VAL_RATIO)) <= 0.02
    assert total == len(field)


@pytest.mark.unit
def test_same_seed_reproduces_and_new_seed_changes_partition():
    first = _assign("mixed", seed=42)
    second = _assign("mixed", seed=42)
    other = _assign("mixed", seed=43)

    assert first["split"].tolist() == second["split"].tolist()
    assert first["split"].tolist() != other["split"].tolist()


@pytest.mark.unit
@pytest.mark.parametrize(
    "n,expected",
    [(0, (0, 0)), (1, (0, 0)), (2, (1, 1)), (3, (1, 1)), (10, (3, 2)), (40, (12, 8))],
)
def test_allocate_group_counts(n, expected):
    """A single group cannot supply both val and test; two groups can."""
    assert allocate_group_counts(n) == expected
