# CropGuard 🌾🛡️ — AI-Powered Smart Farming Assistant

Early detection and prevention of crop diseases for Karnataka farmers using AI-powered image analysis and localized microclimate risk forecasting.

Built as an engineering mini project based on SIH26131. The image model currently covers Solanaceae crops (**Tomato**, **Potato**, **Pepper**); **Ragi** is supported through the text-based Symptom Assistant and is planned for a future image model.

---

## 1. What It Is

CropGuard provides smallholder farmers and agricultural extension officers with a two-tiered decision support tool:
- **Eco-Friendly / Greener Theme**: Organic botanical UI with emerald, sage, and mint colors designed for accessible field usage.
- **Role-Based Authentication**:
  - **Farmer Portal**: Easy profile-based login (Name, Phone, District, Language) with immediate access to diagnostics.
  - **Agricultural Officer Portal**: PIN-protected security (`karnataka_agri_2026`) unlocking regional outbreak analytics and ground verification tools.
- **Audio / Voice Guidance in Kannada & English**: Browser-native Web Speech API voice synthesis providing spoken diagnosis, risk ratings, and treatment advice aloud for low-literacy farmers.
- **Pest & Soil Symptom Assistant**: Text and symptom Q&A without requiring a photo, matching observed signs against UAS Bangalore & ICAR agronomy guidelines with honest abstention when inconclusive.
- **Foliar Image Diagnosis**: Instant foliar disease diagnosis from mobile leaf photos, calibrated prediction confidence, an explicit **abstain / "not sure"** safety state, live microclimate disease risk assessments, and verified agronomy guidance in **English and Kannada**.

---

## 2. System Architecture

```
+-----------------------------------------------------------------------------------+
|                                  USER INTERFACES                                  |
|                                                                                   |
|   +------------------------------------+    +---------------------------------+   |
|   |   Farmer Interface (Streamlit)     |    |   Officer Analytics Portal      |   |
|   |   - Photo capture / upload (<800px)|    |   - Regional outbreak heatmaps  |   |
|   |   - English / Kannada localization |    |   - Ground truth corrections    |   |
|   +-----------------+------------------+    +----------------+----------------+   |
+---------------------|----------------------------------------|--------------------+
                      | HTTP REST                              | HTTP REST
                      v                                        v
+-----------------------------------------------------------------------------------+
|                           BACKEND GATEWAY (FastAPI)                               |
|                                                                                   |
|  POST /diagnose            GET /weather/{region}          GET /diagnose/recent    |
+---------------------+-----------------+------------------------------+------------+
                      |                 |                              |
       +--------------+                 v                              v
       |                      +--------------------+         +--------------------+
       v                      | Weather Service    |         | SQLite Persistence |
+-----------------------+     | - Open-Meteo API   |         | - diagnoses table  |
| Disease Service (ML)  |     | - 30-min cache     |         | - Anonymous logs   |
| - Crop-masked logits  |     | - No fabrication   |         +--------------------+
| - Temp scaling (T=1.3)|     +---------+----------+
| - Top-3 probabilities |               |
| - Abstain tau >= 0.65 |               |
+-----------+-----------+               |
            |                           |
            +-------------+-------------+
                          v
            +---------------------------+
            | Environmental Risk Engine |
            | - config/<crop>/params    |
            | - Sourced rule validation |
            | - TODO_VERIFY exclusion   |
            +-------------+-------------+
                          v
            +---------------------------+
            | Agronomy & Advice Service |
            | - kb/diseases.json        |
            | - kb/translations/{en,kn} |
            | - Unverified notice check |
            +---------------------------+
```

---

## 3. How to Run

### Prerequisites
- Python 3.11+
- Dependencies (inside your virtualenv, if you use one):
  ```powershell
  .\.venv\Scripts\python.exe -m pip install -r requirements.txt
  ```
  That base install is enough to run the API and dashboard in demo mode. Real model
  inference additionally needs `torch`/`timm`, which live in `requirements-ml.txt`
  (see *Model Weights & Demo Mode* below).
  On Windows, a bare `python` may resolve to the Microsoft Store alias stub and print
  "Python was not found". `.\run_demo.ps1` auto-detects a working interpreter; for manual
  commands use `.\.venv\Scripts\python.exe -m ...` or the full path to your `python.exe`.

### Option A: One-Command Demonstration (Recommended)
Run the PowerShell orchestration script:
```powershell
.\run_demo.ps1
```
This automatically starts:
1. **FastAPI backend** on `http://127.0.0.1:8000`
2. **Streamlit multi-page dashboard** on `http://localhost:8501`

Press `Ctrl+C` in your terminal to safely stop both services.

### Option B: Manual Execution
In Terminal 1 (API Server):
```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
In Terminal 2 (Streamlit Frontend):
```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

### Running Tests
Execute the comprehensive test suite (unit + integration):
```powershell
.\.venv\Scripts\python.exe -m pytest tests -v
```
Tests use a throwaway SQLite database, so they never touch `cropguard.db`.

### Model Weights & Demo Mode
This repository does **not** bundle trained weights (`*.pth` is gitignored). Until you train a model:
- the three images in `data/demo_images/` return a **clearly-labelled demo-mode** result (the dashboard shows a 🧪 caption);
- any other image returns a safe **abstain** state instead of a guess.

To enable real inference:
```bash
pip install -r requirements-ml.txt   # includes timm
# then run the pipeline (needs data/raw/, see ml/DATA.md)
python -m ml.data_prep
python -m ml.train      # writes runs/exp1/best_model.pth + classes.json
python -m ml.evaluate   # writes runs/eval1/evaluation_results.json
```
By default the service serves `runs/exp1` and locates its evaluation by `run.name` (currently `runs/eval1/evaluation_results.json`); set `CROPGUARD_RUN=exp2` to serve another run. Temperature and the abstain threshold are read from that evaluation file — there is no built-in fallback, so a run without one is rejected with HTTP 503. The crop list comes from that run's `classes.json`; an unsupported crop is rejected with HTTP 400 and an explicit message.

---

## 4. Dataset Sources & Licences

| Dataset | Source Type | Domain | Target Crops Used | Licence / Citation |
|---|---|---|---|---|
| **PlantVillage** | Laboratory (controlled lighting, uniform background) | `lab` | Tomato, Potato, Pepper | Hughes, D., Salathé, M. (2015). *An open access repository of images on plant health*. CC BY-SA 4.0 |
| **PlantDoc** | In-the-wild web scrape (natural background, field foliage) | `field` | Tomato, Potato, Pepper | Singh, D., et al. (2020). *PlantDoc: A Dataset for Visual Plant Disease Detection in Natural Field Conditions*. CoDS-COMAD 2020. MIT Licence |

---

## 5. Evaluation Results

Every number in the results table is generated from the run artifacts under `runs/`
by `scripts/make_results_table.py`. Nothing is typed by hand — regenerate with:

```powershell
.\.venv\Scripts\python.exe scripts\make_results_table.py
```

**Results: [`docs/results.md`](docs/results.md)**

> Baseline: lab-only training (PlantVillage), tested on PlantDoc field-proxy images.

---

## 6. LIMITATIONS

> [!CAUTION]
> **PLEASE READ CAREFULLY PRIOR TO DEPLOYMENT OR DEMONSTRATION:**
> 1. **Trained on public lab data plus web-scraped field images**: The ML models were trained on PlantVillage (laboratory leaves on plain paper) and PlantDoc (unfiltered web images).
> 2. **No validated farm data**: Zero real-world field imagery from operational farms in Karnataka was used during primary model training. Generalization to local smallholder field conditions has not been validated.
> 3. **Kannada text not yet reviewed**: Translations in `kb/translations/kn.json` were generated using machine translation dictionaries and have **not yet been reviewed or validated by a certified Kannada agricultural linguist or extension officer**.
> 4. **Thresholds not agronomist-approved**: Environmental humidity and temperature disease risk curves in `config/<crop>/risk_params.json` are based on general academic literature and have **not been officially approved by agronomists** at UAS Bangalore or ICAR for operational farm management.
> 5. **Ragi image diagnosis is not implemented**: The trained image classifier covers Tomato, Potato, and Pepper only. Ragi blast is available in the text-based Symptom Assistant (`kb/diseases.json`), but there is no ragi image class in `runs/exp1/classes.json` or `config/class_map.json`.
> 6. **Trained weights are not bundled**: `models/` ships no weights and no metrics; measured results live in [`docs/results.md`](docs/results.md) and weights in `runs/<run>/best_model.pth`. Until `runs/exp1/best_model.pth` is available (with `timm` installed), the API returns a clearly-labelled `demo_mode` result for the bundled demo images and a safe abstain state for everything else.
