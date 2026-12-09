# AeroCast

**Spatiotemporal PM2.5 forecasting with ensemble machine learning**

![Python](https://img.shields.io/badge/Python-3.11-blue) ![NumPy](https://img.shields.io/badge/Inference-NumPy-013243) ![scikit-learn](https://img.shields.io/badge/Training-scikit--learn-orange)

A research and coursework project for next-day particulate matter prediction across 468 monitoring stations in Bihar, India. It combines temporal and spatial features, regression ensembles, sensor quality analysis and interpolated pollution maps. The original CS771 Mini-Project 1 experiments are preserved in the executed notebook.

## Results at a glance

| Model | Validation RMSE (µg/m³) | Validation MAE (µg/m³) |
|---|---:|---:|
| Persistence | 32.75 | 17.47 |
| Ridge (29 features) | 29.58 | 18.16 |
| **AeroCast (58 features)** | **28.22** | **15.81** |

The selected ensemble reduces RMSE by approximately 13.8% relative to persistence. These are recorded model-selection validation results, not an independent test of the final refitted model.

![Lead-time evaluation](outputs/part3_rmse_vs_lead.png)

## Architecture

```mermaid
flowchart TD
    A[Hourly Bihar observations through issue time] --> B[58 temporal and spatial features]
    B --> C[Standardized Ridge]
    B --> D[Log Ridge with smearing correction]
    B --> E[Extra Trees predicting change]
    C --> F[Equal-weight ensemble]
    D --> F
    E --> F
    A --> G[Persistence]
    F --> H[90 percent ensemble + 10 percent persistence]
    G --> H
    H --> I[468 next-day noon predictions]
    I --> J[Inverse-distance weighted maps]
```

The 58 features comprise 24 hourly lags, 10 neighborhood features, 5 network features, 16 longer-history features and 3 calendar features. The model uses Ridge penalties of 1000 (linear) and 1 (log), plus 200 Extra Trees with minimum leaf size 20 and max_features 0.5. See the notebook for the full experiments and selection procedure.

## Geospatial evaluation

![Polluted-day maps](outputs/part4_map_polluted_20241127.png)

The original analysis interpolates station observations and forecasts onto 3,396 grid points at 0.05° resolution. The final model's mean daily map RMSE is 13.806 µg/m³ and mean pattern correlation is 0.621. Interpolated maps smooth errors; grid RMSE is not a substitute for station-level RMSE or independent grid observations.

## Project workflow

| Part | Experiment |
|---|---|
| 0 | Kanpur sensor cleaning, quality flags and calibration |
| 1 | Bihar persistence and Ridge baselines |
| 2 | Feature engineering, ensemble selection and ablations |
| 3 | Lead-time evaluation at 1, 3, 6, 12 and 24 hours |
| 4 | Spatial interpolation and pollution heatmaps |
| 5 | Final refit, model export and inference consistency checks |

Kanpur analysis is separate from Bihar forecasting; the cleaned Kanpur data are not used to train the Bihar model.

## Quick start

Python 3.11 is suggested. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas pytest
python scripts/demo.py
python -m pytest -q
```

The demo uses synthetic hourly inputs and the original fitted parameters. It is a functional demonstration, not a real forecast or performance benchmark.

### Forecast with your own authorized observations

```python
import pandas as pd
from forecast import forecast

history = pd.read_csv('data/history.csv', index_col=0, parse_dates=True)
prediction = forecast(history, pd.Timestamp('2024-11-30 12:00'))
print(prediction)
```

Use a nonempty, regularly spaced hourly DataFrame with station IDs as columns and timezone-naive timestamps representing IST, consistent with the original Bihar data. The intended issue time is noon IST. Provide 336 hours of history where possible. The output is a Series indexed by the 468 station IDs, targeting 24 hours after the issue time. Short histories are padded and missing values are defensively filled by the original implementation. The exported model is specifically for 24-hour forecasting, not all evaluated lead times.

Keep `forecast.py`, `model_arrays.npz` and `bihar_stations.csv` together. Inference uses NumPy and pandas, without scikit-learn or pickle.

## Reproduce training

Install `requirements.txt`, obtain the five authorized course input CSVs listed in [data instructions](data/README.md) and [original submission notes](docs/original_submission_notes.md), then open `notebook.ipynb` from the repository root. Set `DATA_DIR` if automatic discovery does not locate the files. Run Parts 0–5; skip optional Step 36 unless you have the instructor's checker. The notebook can overwrite generated output files, so work in a copy if preserving the recorded results.

Model selection used January–August 2024 training targets and September–November 2024 validation targets (91 days × 468 stations). The exported model was refitted through November for withheld December targets. December performance is unknown. November checker results after refitting are not held-out scores.

## Repository layout

```text
AeroCast/
├── forecast.py             # original NumPy inference implementation
├── model_arrays.npz        # original fitted model parameters
├── bihar_stations.csv      # station metadata required for inference
├── notebook.ipynb          # executed research workflow
├── outputs/               # recorded experiment tables and figures
├── scripts/demo.py         # synthetic inference example
├── tests/test_forecast.py  # lightweight CPU tests
├── docs/                  # provenance and audit
├── data/                  # input instructions
└── .github/workflows/      # CI configuration
```

## Limitations and responsible use

This is an academic prototype, not an operational air-quality advisory. Performance varies by season and pollution level. Validation was used for model selection. The original inference function assumes hourly, timezone-naive IST input and does not explicitly reject empty histories or irregular timestamps. The full training pipeline was not rerun during repository preparation. Source data, fitted artifacts, notebook outputs and course work may have redistribution restrictions; confirm permission before making this repository public.

## Author and acknowledgments

Preet Patel — repository preparation and project portfolio. Original CS771 Mini-Project 1 work; retain appropriate course and collaborator attribution before publication. The original notebook includes its AI-tool-use disclosure.

No public license has been selected. See [repository audit](docs/REPOSITORY_AUDIT.md).
