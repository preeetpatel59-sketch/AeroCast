# CS771 Mini-Project 1 — PM2.5 Forecasting and Heatmaps


## Files included

| File | Purpose |
|---|---|
| `notebook.ipynb` | Executed notebook with Parts 0–5: Kanpur cleaning and calibration; Bihar baselines, model development, lead-time evaluation, heatmaps and final forecast export. |
| `kanpur_hourly_clean.csv` | Part 0 hourly Kanpur measurements, with quality flags and missing observations retained. |
| `forecast.py` | Part 5 standalone `forecast(history, issue_time)` implementation. |
| `model_arrays.npz` | Final fitted model parameters exported as NumPy arrays. |
| `bihar_stations.csv` | Station IDs and coordinates required by `forecast.py`. |
| `outputs/` | Tables and plots from the notebook, including `submission_consistency_checks.csv`. |
| `report.pdf` | Project report (6 pages). |
| `requirements.txt` | Python packages needed to reproduce the notebook. |

## Running the notebook

The following instructor-provided CSV files must be in the **same input directory**:

- `kanpur_pm25_raw_jul_aug_2026.csv`
- `bihar_pm25_hourly_jan_nov_2024.csv`
- `bihar_stations.csv`
- `bihar_grid_005deg.csv`
- `bihar_boundary.csv`

These source CSV files are not duplicated in this submission, except for `bihar_stations.csv`, which is also needed for standalone forecasting.

1. Install the dependencies if necessary: `python -m pip install -r requirements.txt`.
2. Open `notebook.ipynb`. In its first code cell, set `DATA_DIR` to the directory containing the five CSVs. The saved notebook uses a Kaggle-specific path; change it for a different environment. Alternatively, set `DATA_DIR = None` to let the notebook search common local and Kaggle directories.
3. Run Parts 0–5 in order. Generated data, tables, figures and exported forecasting files are saved in `OUTPUT_DIR`, which defaults to `outputs/` under the working directory (`/kaggle/working/outputs` in Kaggle). The exported files are written to `OUTPUT_DIR/submission/`.
4. Step 35 checks the exported forecast against predictions from the refitted notebook model, checks the 468-station format and timing, and tests missing-value handling.
5. **Step 36 is optional.** It runs the instructor's separate `check_submission.py`. Set `checker_src` in that cell to the script's location. The cell creates a temporary `checker_runtime/` directory with the folder layout expected by the checker. **Skip Step 36 if the checker is not available**: as currently written, that cell raises `FileNotFoundError` when the script is absent. Step 36 is not needed to generate the fitted model or reproduce Parts 0–5.

The notebook does not need December target values. The instructor's checker script is not included in this submission ZIP.

## Forecasting model and validation

At noon (IST) on day *d*, the task is to predict PM2.5 at noon on day *d + 1* for all 468 Bihar stations, using observations available through the issue time.

The selected model has **58 features** and blends three predictors with equal weight: standardised Ridge, log-target Ridge with smearing correction, and Extra Trees fitted to the change from the current reading. The ensemble is mixed with **10% persistence**. The final fitted parameters are saved in `model_arrays.npz`; `forecast.py` uses NumPy and pandas at inference time and does not refit the model.

Model selection used training targets from January–August 2024 and held-out noon targets from **1 September to 30 November 2024** (91 days × 468 stations = 42,588 predictions):

| Model | RMSE (µg/m³) | MAE (µg/m³) |
|---|---:|---:|
| Persistence | 32.75 | 17.47 |
| 29-feature Ridge baseline | 29.58 | 18.16 |
| Selected model | **28.22** | **15.81** |

After selection, the final model was refitted on eligible targets through 30 November 2024 for the December forecasting period.

The sample submission checker calls the exported function at 30 issue times (31 October–29 November) and evaluates the resulting November targets. This checks the interface and runtime; its November RMSE is **not** a held-out test score, since November targets were included in the final refit. December target observations are withheld.

## Standalone forecasting interface

Keep the following three files together in the same directory:

```text
forecast.py
model_arrays.npz
bihar_stations.csv
```

The grader imports `forecast.py` and calls:

```python
forecast(history, issue_time)
```

- `history`: a wide hourly `pandas.DataFrame` indexed by timestamps, with one column per station and values available through `issue_time`.
- `issue_time`: the forecast issue timestamp (12:00 IST).
- Return value: a `pandas.Series` with one finite PM2.5 forecast for each of the 468 station IDs, for `issue_time + 24 hours`.

Fitted parameters are loaded from local files; the forecast function does not retrain the model.
