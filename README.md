![Project Screenshot](docs/Dashboard-preview.png)
# Dashboard deployment package — Data center power forecasting

This package contains the **existing trained model artifacts**, not newly trained models. It also includes saved training-only scalers, the exact research feature logic, a working local FastAPI forecast endpoint, an interactive proof-of-concept dashboard, and a sample of 336 recorded historical measurements.

## What is included

- `models/`: 18 **weights-only PyTorch** checkpoint files and one XGBoost JSON checkpoint. Persistence and Seasonal Naive require no weights. A total of **21 callable model choices** are in `model_registry.json`. GA and the HHO-inspired variant are effectively duplicate model configurations and predictions, but both are preserved for traceability.
- `source/`: original modeling scripts (baseline, hybrid, ablations and historical feature definitions).
- `config/`: fitted *training-only* preprocessing parameters, feature scalers and the 32-feature dictionary.
- `inference.py`: consistent historical normalization and inference. Supports all trained model variants, six forecast horizons, output in original recorded units.
- `api.py` serves the dashboard, the model registry, study results and forecast endpoints.
- `frontend/` contains the PowerScope dashboard, styles, charts and icons. It runs locally without external fonts or scripts.
- `sample_data/sample_336h_input.csv`: example real historical **recorded** input, not a live stream.
- `results/`: historical metrics and the reference research comparisons.
- `checksums.sha256`: download-integrity verification for the released artifacts.

## Local launch (Python 3.10+)

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn api:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` for the local dashboard, or `http://127.0.0.1:8000/docs` to see the API interface. **Do not expose the demo server on a public network without authentication, request limits, logging and security controls.**

## Using the dashboard

[View the dashboard preview](docs/Dashboard-preview.png)

**Overview** opens with the GA hybrid and a seven-day forecast. All 21 registered models run on the same history. Choose a model or horizon to change the view instantly. **Compare** overlays up to eight models. The history selector changes only the chart. The six horizon values each show power at that exact hour.

**Models** compares every forecast. The first columns follow the chosen horizon, while the final error columns show the historical seven-day benchmark. **Export forecast** downloads hourly predictions for all 21 models from this tab or the selected chart models from Overview.

**Sensors** shows recorded power and all 15 sensor channels. **Units guide** explains the readings and accuracy measures. The original physical units for power, ambient specific humidity and cooling water use remain unverified. Incoming fractions stay unchanged for inference and display as percentages.

**Research** contains the historical feature importance, model scores, ablation, training stability and 32 model inputs. Importing a file changes the forecast and sensor readings. It leaves the study results unchanged.

To use your own history, select **Import CSV** and download the example for column names and scales. Provide at least 336 consecutive hourly rows. The browser sends the file to the local service as UTF-8 `text/csv` via `POST /api/dashboard`. Missing sensor readings stay visible as gaps even when inference fills them. **Use sample** restores the packaged history via `GET /api/dashboard`.

## Python CLI

```bash
python inference.py --csv sample_data/sample_336h_input.csv --model GA --horizon 24
python inference.py --csv sample_data/sample_336h_input.csv --model XGBoost --horizon 168 --output result_xgb.json
```

## API example

Input must contain at least 336 **consecutive hourly** observations, each containing `timestamp`, `total_power` and the 15 historical sensor fields in `config/preprocessor.json`. Convert your incoming readings into *the same physical conventions as the training data*. The sample is in `sample_data/sample_336h_input.csv`; you can load it and POST JSON:

```python
import requests, pandas as pd
hist = pd.read_csv('sample_data/sample_336h_input.csv').to_dict('records')
response = requests.post('http://127.0.0.1:8000/api/forecast', json={
    'model': 'GA', 'horizon': 24, 'records': hist
}, timeout=120)
response.raise_for_status()
print(response.json()['forecast'][:3])
```

Every fresh observed hourly row from the sensors can be appended to a rolling history buffer. Once you have at least 336 continuous hours, send the latest observations to `/api/forecast`; no future weather or server measurements are required. The model uses only **known-in-advance calendar features** for the future. **The dashboard does not currently connect to any physical meters, database, MQTT broker, or live data feed**; you must implement that integration separately.

## Model selection based on validation, not test

- **Full 168 hours:** XGBoost was the lowest-validation-MAE tested model (11.8716); held-out test MAE was 24.7519.
- **1/6/12/24/48 hours:** persistence was the validation-selected choice under the research protocol.
- **Research hybrid:** GA-optimized TCN–BiLSTM–Attention was the lowest-full-validation-MAE optimized configuration (13.1653); its test MAE was 26.7166. HHO-inspired matched its hyperparameters and predictions.
- None of these models have been tested for **current 2026 operational conditions**. The dataset is from 2019–2020, shows a substantial operating regime shift in February 2020, and has an unverified physical power unit and timezone.

## Important restrictions

- Checkpoints originate from project experiments and may include undertrained and unstable pilot models. Some have negative held-out R².
- Neural forecasts and XGBoost predictions may be negative when extrapolating. The API does **not** clip them, because clipping would change the model predictions and hide extrapolation failure.
- Every future sensor prediction is **unknown** and excluded. The API never accepts future measured sensors into the neural decoder.
- The source preprocessor forward-fills missing sensor data for at most six hours and otherwise uses training-only medians. Missing historical *power* is rejected.
- Timestamps are treated as source-local naive timestamps; the source file does not establish a timezone. External integrations must resolve this.
- Only use PyTorch checkpoint files from trusted sources. We converted the historical checkpoint dictionaries into **weights-only** state dictionaries so `torch.load(...,weights_only=True)` can be used safely here.
- This is a **prototype decision-support dashboard**, not a validated real-time control system.

## Verify

```bash
python verify_release.py
python -m unittest discover -s tests -v
```

The script compares sample features with original training-created tensors and checks that loaded GA, DE, XGBoost, Persistence and NoAttention models reproduce saved predictions at one held-out test origin.

The dashboard tests check all models and horizons, uploaded telemetry, missing readings and invalid CSV files.
