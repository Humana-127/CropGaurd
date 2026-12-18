# CropGuard Dataset & Data Preparation Protocol

## 1. Directory Structure

Raw input images must be organized under `data/raw/` using the following standardized schema:

```
data/raw/
├── <source>/
│   ├── <crop>__<disease>/
│   │   ├── img_001.jpg
│   │   ├── img_002.png
│   │   └── ...
│   └── ...
```

### Folder Nomenclature:
- `<source>`: Data origin identifier (e.g., `plantvillage`, `plantdoc`, `own`).
  - Mapped to domains (`lab` or `field`) via `config/data_sources.json`.
  - Unknown sources raise an explicit error.
- `<crop>__<disease>`: Two parts separated by double underscore `__`:
  - `<crop>`: Target crop (e.g., `tomato`, `potato`, `pepper`).
  - `<disease>`: Specific condition (e.g., `early_blight`, `late_blight`, `bacterial_spot`, `healthy`).

### Field Metadata (`data/raw/own/metadata.csv`):
For field captures under `source="own"`, a metadata file `data/raw/own/metadata.csv` must accompany the images:
```csv
filename,plot_id,date,notes
field_img_001.jpg,plot_mandya_01,2026-10-12,irrigated
field_img_002.jpg,plot_mandya_01,2026-10-12,irrigated
field_img_003.jpg,plot_mysore_03,2026-10-14,rainfed
```

---

## 2. Deduplication Protocol

1. **Exact Deduplication (SHA-256)**:
   - Identical image files (exact byte match) are identified via SHA-256 hash. Only one instance is preserved.
2. **Perceptual Near-Duplicate Clustering (`imagehash`)**:
   - Perceptual hash (`dhash` or `phash`) is computed for every valid image across all sources.
   - Images within a Hamming distance threshold $\le 4$ are clustered into a connected component (near-duplicate cluster).
   - **Critical Rule**: All members of a near-duplicate cluster are treated as an atomic group during dataset splitting. They **never** cross between different splits (e.g., train and test).

---

## 3. Splitting Semantics

In **BOTH** `--mode lab_to_field` and `--mode mixed`, the evaluation splits (**val** and **test**) contain **ONLY field-domain images**:

| Split | `lab_to_field` Mode | `mixed` Mode |
|---|---|---|
| **train** | **Lab-domain images only** | **All lab images + subset of field plots** |
| **val** | **Field-domain images only** (val plot subset) | **Field-domain images only** (val plot subset) |
| **test** | **Field-domain images only** (test plot subset) | **Field-domain images only** (test plot subset) |

### Plot Group Isolation
- Field images from the same `plot_id` will **never appear in more than one split**.
- If a plot or near-duplicate cluster is allocated to `test`, zero images from that plot/cluster can appear in `train` or `val`.

---

## 4. Manifest Format (`data/processed/manifest.csv`)

Running `python -m ml.data_prep` generates `data/processed/manifest.csv` containing:
- `path`: Relative path to image.
- `crop`: Target crop name.
- `disease`: Condition name.
- `source`: Dataset source (e.g., `plantvillage`, `plantdoc`, `own`).
- `domain`: `lab` or `field`.
- `plot_id`: Group identifier for field captures (or unique synthetic ID for unassigned images).
- `cluster_id`: Near-duplicate cluster identifier.
- `split`: `train`, `val`, or `test`.
