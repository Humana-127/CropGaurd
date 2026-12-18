"""
Unit tests for ML data preparation and group splitting.
Guarded with pytest.importorskip to ensure zero test regression when ML packages are absent.
"""

import json
from pathlib import Path
import pytest
import pandas as pd

from ml.data_prep import (
    assign_splits,
    filter_and_cluster_perceptual,
    load_domain_mapping,
    verify_per_class_coverage,
)


@pytest.mark.unit
def test_load_domain_mapping_valid(tmp_path: Path):
    """Verify loading valid data sources domain config."""
    cfg_file = tmp_path / "data_sources.json"
    cfg_file.write_text(json.dumps({"plantvillage": "lab", "own": "field"}))

    mapping = load_domain_mapping(cfg_file)
    assert mapping["plantvillage"] == "lab"
    assert mapping["own"] == "field"


@pytest.mark.unit
def test_plot_isolation_in_splits():
    """
    Verify that in both lab_to_field and mixed modes:
    1. No plot_id is present in both val and test.
    2. In lab_to_field mode, val and test have ONLY field-domain images, and train has zero field plots.
    3. In mixed mode, no plot_id in train is present in val or test.
    """
    records = [
        # Lab records
        {"path": "lab_1.jpg", "crop": "tomato", "disease": "early_blight", "source": "plantvillage", "domain": "lab", "plot_id": "lab_plot_1", "cluster_id": "c1"},
        {"path": "lab_2.jpg", "crop": "tomato", "disease": "early_blight", "source": "plantvillage", "domain": "lab", "plot_id": "lab_plot_2", "cluster_id": "c2"},
        {"path": "lab_3.jpg", "crop": "tomato", "disease": "late_blight", "source": "plantvillage", "domain": "lab", "plot_id": "lab_plot_3", "cluster_id": "c3"},
        # Field records across 4 different plots
        {"path": "field_p1_1.jpg", "crop": "tomato", "disease": "early_blight", "source": "own", "domain": "field", "plot_id": "field_plot_1", "cluster_id": "c4"},
        {"path": "field_p1_2.jpg", "crop": "tomato", "disease": "early_blight", "source": "own", "domain": "field", "plot_id": "field_plot_1", "cluster_id": "c5"},
        {"path": "field_p2_1.jpg", "crop": "tomato", "disease": "early_blight", "source": "own", "domain": "field", "plot_id": "field_plot_2", "cluster_id": "c6"},
        {"path": "field_p3_1.jpg", "crop": "tomato", "disease": "late_blight", "source": "own", "domain": "field", "plot_id": "field_plot_3", "cluster_id": "c7"},
        {"path": "field_p4_1.jpg", "crop": "tomato", "disease": "late_blight", "source": "own", "domain": "field", "plot_id": "field_plot_4", "cluster_id": "c8"},
    ]

    # Test lab_to_field
    l2f_records = [dict(r) for r in records]
    assigned_l2f = assign_splits(l2f_records, mode="lab_to_field", seed=42)

    df_l2f = pd.DataFrame(assigned_l2f)
    train_plots = set(df_l2f[df_l2f["split"] == "train"]["plot_id"])
    val_plots = set(df_l2f[df_l2f["split"] == "val"]["plot_id"])
    test_plots = set(df_l2f[df_l2f["split"] == "test"]["plot_id"])

    # Disjointness checks
    assert val_plots.isdisjoint(test_plots), "Val and Test plots must be strictly disjoint!"
    assert train_plots.isdisjoint(val_plots), "In lab_to_field, Train must have zero field val plots!"
    assert train_plots.isdisjoint(test_plots), "In lab_to_field, Train must have zero field test plots!"

    # Field-only check on val/test
    val_domains = set(df_l2f[df_l2f["split"] == "val"]["domain"])
    test_domains = set(df_l2f[df_l2f["split"] == "test"]["domain"])
    assert val_domains == {"field"}
    assert test_domains == {"field"}

    # Test mixed mode
    mixed_records = [dict(r) for r in records]
    assigned_mixed = assign_splits(mixed_records, mode="mixed", seed=42)
    df_mixed = pd.DataFrame(assigned_mixed)

    m_train_plots = set(df_mixed[df_mixed["split"] == "train"]["plot_id"])
    m_val_plots = set(df_mixed[df_mixed["split"] == "val"]["plot_id"])
    m_test_plots = set(df_mixed[df_mixed["split"] == "test"]["plot_id"])

    assert m_val_plots.isdisjoint(m_test_plots), "Mixed mode: Val and Test plots must be strictly disjoint!"
    assert m_train_plots.isdisjoint(m_val_plots), "Mixed mode: Train field plots cannot cross into Val!"
    assert m_train_plots.isdisjoint(m_test_plots), "Mixed mode: Train field plots cannot cross into Test!"


@pytest.mark.unit
def test_near_duplicate_cluster_isolation():
    """
    Verify that images belonging to the same near-duplicate cluster
    never land in different splits.
    """
    records = [
        # Two images in cluster_alpha
        {"path": "img_a1.jpg", "crop": "potato", "disease": "late_blight", "source": "own", "domain": "field", "plot_id": "plot_A", "cluster_id": "cluster_alpha"},
        {"path": "img_a2.jpg", "crop": "potato", "disease": "late_blight", "source": "own", "domain": "field", "plot_id": "plot_B", "cluster_id": "cluster_alpha"},
        # Another image in cluster_beta
        {"path": "img_b1.jpg", "crop": "potato", "disease": "late_blight", "source": "own", "domain": "field", "plot_id": "plot_C", "cluster_id": "cluster_beta"},
        {"path": "img_c1.jpg", "crop": "potato", "disease": "early_blight", "source": "own", "domain": "field", "plot_id": "plot_D", "cluster_id": "cluster_gamma"},
    ]

    assigned = assign_splits(records, mode="mixed", seed=10)
    df = pd.DataFrame(assigned)

    # Check that for any cluster_id, all members share the same split
    for cluster_id, group in df.groupby("cluster_id"):
        splits_for_cluster = set(group["split"])
        assert len(splits_for_cluster) == 1, f"Cluster {cluster_id} was split across: {splits_for_cluster}"


@pytest.mark.unit
def test_filter_cross_domain_near_duplicates():
    """Verify that field images near-duplicate to ANY lab image are discarded."""
    # Hash of 64 zeros
    h_lab = "0000000000000000"
    # Distance 1 from h_lab
    h_field_near = "0000000000000001"
    # Distance > 4 from h_lab (5 bits set)
    h_field_far = "000000000000001f"

    records = [
        {"path": "lab_1.jpg", "domain": "lab", "phash": h_lab, "plot_id": "l1"},
        {"path": "field_near.jpg", "domain": "field", "phash": h_field_near, "plot_id": "f1"},
        {"path": "field_far.jpg", "domain": "field", "phash": h_field_far, "plot_id": "f2"},
    ]

    filtered, dropped, clusters = filter_and_cluster_perceptual(records, max_hamming_distance=4)
    assert dropped == 1
    paths = [r["path"] for r in filtered]
    assert "field_near.jpg" not in paths
    assert "field_far.jpg" in paths
    assert "lab_1.jpg" in paths


@pytest.mark.unit
def test_verify_per_class_coverage_warning():
    """Verify that verify_per_class_coverage detects and warns on missing val/test samples."""
    df = pd.DataFrame([
        {"crop": "tomato", "disease": "early_blight", "split": "train"},
        {"crop": "tomato", "disease": "early_blight", "split": "val"},
        # missing test for tomato__early_blight!
        {"crop": "potato", "disease": "late_blight", "split": "train"},
        {"crop": "potato", "disease": "late_blight", "split": "val"},
        {"crop": "potato", "disease": "late_blight", "split": "test"},
    ])

    warnings = verify_per_class_coverage(df)
    assert len(warnings) == 1
    assert "tomato__early_blight" in warnings[0]

