"""Local FastAPI service for sample dashboard and authenticated-external-ingestion integration.
WARNING: Demonstration server does not implement authentication; do not expose publicly.
"""
from __future__ import annotations
import csv
import functools
from io import StringIO
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from inference import (
    HORIZONS,
    NEEDED,
    REG,
    build_features,
    forecast,
    get_schema,
    predict_from_features,
)

ROOT = Path(__file__).resolve().parent
app = FastAPI(
    title='Data Center Power Forecast API',
    version='0.3.0',
    description='Research demonstration, not production-certified.',
)
app.mount('/static', StaticFiles(directory=ROOT / 'frontend'), name='static')

MODEL_CATALOG_META: dict[str, dict[str, str]] = {
    'GA': {'category': 'Metaheuristic Hybrid', 'badge': 'Validation Selected Hybrid', 'desc': 'Genetic Algorithm-optimized TCN-BiLSTM-Attention (TCN=24, LSTM=32, Attn=16)'},
    'HHO_variant': {'category': 'Metaheuristic Hybrid', 'badge': 'HHO Variant', 'desc': 'Harris Hawks Optimization-inspired hybrid (matches GA hyperparameters)'},
    'DE': {'category': 'Metaheuristic Hybrid', 'badge': 'DE Optimized', 'desc': 'Differential Evolution-optimized TCN-BiLSTM-Attention (TCN=16, LSTM=32, Attn=16)'},
    'GWO': {'category': 'Metaheuristic Hybrid', 'badge': 'GWO Optimized', 'desc': 'Grey Wolf Optimizer-tuned hybrid (best hybrid validation R2=0.0153)'},
    'PSO': {'category': 'Metaheuristic Hybrid', 'badge': 'PSO Optimized', 'desc': 'Particle Swarm Optimization-tuned hybrid (TCN=24, LSTM=32, Attn=8)'},
    'HybridUnoptimized': {'category': 'Metaheuristic Hybrid', 'badge': 'Unoptimized Hybrid', 'desc': 'Baseline TCN-BiLSTM-Attention before metaheuristic tuning (24/24/24)'},
    'GA_seed2027': {'category': 'Seed Stability', 'badge': 'Seed 2027', 'desc': 'GA hybrid trained with random seed 2027 for stability evaluation'},
    'GA_seed2028': {'category': 'Seed Stability', 'badge': 'Seed 2028', 'desc': 'GA hybrid trained with random seed 2028 for stability evaluation'},
    'XGBoost': {'category': 'Gradient Boosting', 'badge': 'Validation Best 168h', 'desc': 'Lead-conditioned direct XGBoost regressor (46 features, MAE=11.87 val / 24.75 test)'},
    'Transformer': {'category': 'Baseline Neural', 'badge': 'Attention Baseline', 'desc': 'Direct multi-horizon Transformer encoder (hidden=24, dropout=0.1)'},
    'BiLSTM': {'category': 'Baseline Neural', 'badge': 'Recurrent Baseline', 'desc': 'Bidirectional LSTM direct forecaster (hidden=24, dropout=0.1)'},
    'LSTM': {'category': 'Baseline Neural', 'badge': 'Recurrent Baseline', 'desc': 'Standard LSTM direct forecaster (hidden=24, dropout=0.1)'},
    'GRU': {'category': 'Baseline Neural', 'badge': 'Recurrent Baseline', 'desc': 'Gated Recurrent Unit direct forecaster (hidden=24, dropout=0.1)'},
    'TCN': {'category': 'Baseline Neural', 'badge': 'Convolutional Baseline', 'desc': 'Temporal Convolutional Network direct forecaster (hidden=24, dropout=0.1)'},
    'RNN': {'category': 'Baseline Neural', 'badge': 'Recurrent Baseline', 'desc': 'Vanilla Elman RNN direct forecaster (hidden=24, dropout=0.1)'},
    'Persistence': {'category': 'Statistical Naive', 'badge': 'Validation Best 1-48h', 'desc': 'Last observed total_power carried forward across all forecast leads'},
    'SeasonalNaive': {'category': 'Statistical Naive', 'badge': 'Weekly Repeat', 'desc': 'Repeats observed power from 168 hours (7 days) prior'},
    'NoTCN': {'category': 'Ablation Study', 'badge': 'Ablation', 'desc': 'GA hybrid without Temporal Convolutional Network block (29,865 params)'},
    'NoBiLSTM': {'category': 'Ablation Study', 'badge': 'Ablation', 'desc': 'GA hybrid without Bidirectional LSTM block (27,945 params)'},
    'NoAttention': {'category': 'Ablation Study', 'badge': 'Ablation', 'desc': 'GA hybrid without Temporal Attention mechanism (35,849 params)'},
    'NoSensors': {'category': 'Ablation Study', 'badge': 'Ablation', 'desc': 'GA hybrid with all 15 ambient/cooling/server sensor channels zeroed'},
}

SENSOR_UNITS: dict[str, dict[str, str]] = {
    'total_power': {'label': 'Total Facility Power', 'unit': 'power units (unverified)', 'short_unit': 'units', 'group': 'Power Target', 'source': 'PUE: total_power'},
    'ambient_temperature_reported_c': {'label': 'Ambient Temperature', 'unit': '°C (Degrees Celsius)', 'short_unit': '°C', 'group': 'Ambient', 'source': 'H: R.Temp oC'},
    'ambient_specific_humidity_reported': {'label': 'Ambient Specific Humidity', 'unit': 'source units (unverified)', 'short_unit': 'units', 'group': 'Ambient', 'source': 'H: R.Humidity'},
    'pod1_supply_temperature': {'label': 'Pod 1 Supply Air Temp', 'unit': '°C (Degrees Celsius)', 'short_unit': '°C', 'group': 'Pod 1 Cooling', 'source': 'H: Pod 1 Supply Temp'},
    'pod1_supply_setpoint': {'label': 'Pod 1 Supply Setpoint', 'unit': '°C (Degrees Celsius)', 'short_unit': '°C', 'group': 'Pod 1 Cooling', 'source': 'H: Pod 1 Supply Setpoint'},
    'pod1_supply_relative_humidity_fraction': {'label': 'Pod 1 Supply Rel. Humidity', 'unit': 'fraction (0–1 = 0–100% RH)', 'short_unit': 'frac RH', 'group': 'Pod 1 Cooling', 'source': 'H: Pod 1 Supply R. Humidity'},
    'pod1_supply_dew_point': {'label': 'Pod 1 Supply Dew Point', 'unit': '°C (Degrees Celsius)', 'short_unit': '°C', 'group': 'Pod 1 Cooling', 'source': 'H: Pod 1 Supply Dew Point'},
    'pod1_cooler_supply_fan_speed': {'label': 'Pod 1 Cooler Supply Fan', 'unit': 'normalized speed (0–1)', 'short_unit': 'norm', 'group': 'Pod 1 Cooling', 'source': 'H: Pod 1 Cooler S. Fan spd'},
    'pod1_cooler_exhaust_fan_speed': {'label': 'Pod 1 Cooler Exhaust Fan', 'unit': 'normalized speed (0–1)', 'short_unit': 'norm', 'group': 'Pod 1 Cooling', 'source': 'H: Pod 1 Cooler E. Fan Spd'},
    'pod1_cooler_water_use': {'label': 'Pod 1 Cooler Water Use', 'unit': 'source units (unverified)', 'short_unit': 'units', 'group': 'Pod 1 Cooling', 'source': 'H: Pod 1 Cooler Water Use'},
    'pod1_server_chip_temperature': {'label': 'Pod 1 Server Chip Temp', 'unit': '°C (Degrees Celsius)', 'short_unit': '°C', 'group': 'Pod 1 Compute', 'source': 'H: Pod 1 Server Chip Temp'},
    'pod1_server_fan_speed_average': {'label': 'Pod 1 Server Fan Speed Avg', 'unit': 'RPM (Revolutions/min)', 'short_unit': 'RPM', 'group': 'Pod 1 Compute', 'source': 'H: Pod 1 Server Fan Speed Avg'},
    'pod1_server_utilization_fraction': {'label': 'Pod 1 Server Utilization', 'unit': 'fraction (0–1 = 0–100%)', 'short_unit': 'frac', 'group': 'Pod 1 Compute', 'source': 'H: Pod 1 Server Utilization'},
    'pod1_exhaust_temperature': {'label': 'Pod 1 Exhaust Air Temp', 'unit': '°C (Degrees Celsius)', 'short_unit': '°C', 'group': 'Pod 1 Exhaust', 'source': 'H: Pod 1 Exhaust Temp'},
    'pod1_exhaust_relative_humidity_fraction': {'label': 'Pod 1 Exhaust Rel. Humidity', 'unit': 'fraction (0–1 = 0–100% RH)', 'short_unit': 'frac RH', 'group': 'Pod 1 Exhaust', 'source': 'H: Pod 1 Exhaust R. Humidity'},
    'pod1_exhaust_dew_point': {'label': 'Pod 1 Exhaust Dew Point', 'unit': '°C (Degrees Celsius)', 'short_unit': '°C', 'group': 'Pod 1 Exhaust', 'source': 'H: Pod 1 Exhaust Dew Point'},
}


class ForecastPayload(BaseModel):
    model: str = 'GA'
    horizon: int = 168
    records: list[dict[str, Any]] = Field(min_length=336)


class ComparePayload(BaseModel):
    models: list[str] = Field(min_length=1, max_length=8)
    horizon: int = 168
    records: list[dict[str, Any]] = Field(min_length=336)


@functools.lru_cache(maxsize=1)
def _load_sample_df() -> pd.DataFrame:
    return pd.read_csv(ROOT / 'sample_data/sample_336h_input.csv')


def _clean_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return df.replace({np.nan: None}).to_dict('records')


@functools.lru_cache(maxsize=1)
def _load_analytics_bundle() -> dict[str, Any]:
    return {
        'horizon_metrics': _clean_records(pd.read_csv(ROOT / 'results/all_model_horizon_metrics.csv')),
        'ablation': _clean_records(pd.read_csv(ROOT / 'results/ablation_comparison.csv')),
        'seed_stability': _clean_records(pd.read_csv(ROOT / 'results/seed_stability.csv')),
        'feature_importance': _clean_records(pd.read_csv(ROOT / 'results/feature_importance.csv')),
        'horizon_selection': _clean_records(pd.read_csv(ROOT / 'results/validation_horizon_selection.csv')),
        'feature_dictionary': _clean_records(pd.read_csv(ROOT / 'config/feature_dictionary.csv')),
    }


@app.get('/api/health')
def health():
    return {
        'status': 'ok',
        'model_count': len(REG['models']),
        'live_sensor_connected': False,
        'research_only': True,
    }


@app.get('/api/schema')
def schema():
    s = get_schema()
    s['units'] = SENSOR_UNITS
    return s


@app.get('/api/models')
def models():
    items = []
    for name, info in REG['models'].items():
        meta = MODEL_CATALOG_META.get(name, {'category': 'Other', 'badge': '', 'desc': ''})
        items.append({
            'name': name,
            'type': info['type'],
            'category': meta['category'],
            'badge': meta['badge'],
            'description': meta['desc'],
            'architecture': info.get('architecture', {}),
            'validation_mae_168h': info.get('metrics_168h', {}).get('validation', {}).get('MAE'),
            'test_mae_168h': info.get('metrics_168h', {}).get('test', {}).get('MAE'),
            'metrics_168h': info.get('metrics_168h', {}),
        })
    return {
        'models': items,
        'selection': {'168h': 'XGBoost', '1-48h': 'Persistence', 'research_hybrid': 'GA'},
    }


def _telemetry(records: pd.DataFrame) -> dict[str, Any]:
    # Keep gaps visible in the readout even when inference fills missing sensors.
    df = records.copy()
    df['timestamp'] = pd.to_datetime(df['timestamp']).dt.round('h')
    df = df.sort_values('timestamp').tail(168)
    sensors = {}
    for col in ['total_power', *NEEDED]:
        vals = [None if pd.isna(v) else round(float(v), 8) for v in df[col]]
        valid = [v for v in vals if v is not None]
        meta = SENSOR_UNITS.get(col, {'label': col, 'unit': 'unverified', 'short_unit': 'units', 'group': 'Other', 'source': col})
        sensors[col] = {
            **meta,
            'latest': vals[-1],
            'min': min(valid, default=None),
            'max': max(valid, default=None),
            'mean': round(sum(valid) / len(valid), 8) if valid else None,
            'series': vals,
        }
    return {
        'timestamps': df['timestamp'].astype(str).tolist(),
        'hours': len(df),
        'input_hours': len(records),
        'missing_sensor_values': int(records[NEEDED].isna().sum().sum()),
        'sensors': sensors,
    }


@app.get('/api/telemetry')
def telemetry():
    return _telemetry(_load_sample_df())


@app.get('/api/demo')
def demo(model: str = 'GA', horizon: int = 168):
    try:
        return forecast(_load_sample_df(), model, horizon)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


def _run_compare(records: pd.DataFrame | list[dict[str, Any]], model_names: list[str], horizon: int) -> dict[str, Any]:
    if horizon not in HORIZONS:
        raise ValueError('Forecast horizon must be one of ' + str(HORIZONS))
    invalid = [m for m in model_names if m not in REG['models']]
    if invalid:
        raise ValueError('Unknown model(s): ' + ', '.join(invalid))
    x, calendar, times, hist = build_features(records)
    hist_times = pd.date_range(times[0] - pd.Timedelta(168, unit='h'), periods=168, freq='h')
    series = {}
    for m in model_names:
        y = predict_from_features(x, calendar, hist, m)
        if not np.isfinite(y).all():
            raise ValueError(f'{m} returned a non-finite prediction. Check input scales.')
        series[m] = {
            'forecast': [round(float(y[i]), 6) for i in range(horizon)],
            'exact_lead_forecast': {str(h): round(float(y[h - 1]), 6) for h in HORIZONS},
            'metrics_168h': REG['models'][m].get('metrics_168h', {}),
            'meta': MODEL_CATALOG_META.get(m, {}),
        }
    return {
        'horizon': horizon,
        'unit': 'unverified_source_units',
        'history': [{'timestamp': str(t), 'total_power': round(float(v), 5)} for t, v in zip(hist_times, hist)],
        'forecast_timestamps': [str(times[i]) for i in range(horizon)],
        'models': series,
    }


@app.get('/api/compare')
def compare_demo(models: str = Query('GA,XGBoost,Persistence'), horizon: int = 168):
    model_list = [m.strip() for m in models.split(',') if m.strip()]
    if not model_list or len(model_list) > 8:
        raise HTTPException(status_code=400, detail='Provide between 1 and 8 comma-separated model names')
    try:
        return _run_compare(_load_sample_df(), model_list, horizon)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post('/api/compare')
def compare_custom(payload: ComparePayload):
    try:
        return _run_compare(payload.records, payload.models, payload.horizon)
    except (ValueError, KeyError) as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.post('/api/forecast')
def run_forecast(payload: ForecastPayload):
    try:
        return forecast(payload.records, payload.model, payload.horizon)
    except (ValueError, KeyError) as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.get('/api/analytics')
def analytics():
    return _load_analytics_bundle()


def _dashboard_data(df: pd.DataFrame) -> dict[str, Any]:
    # Each predictor produces the full week in one pass. Switching the chart's
    # horizon only changes how many of those hourly predictions are displayed.
    result = _run_compare(df, list(REG['models']), max(HORIZONS))
    result['telemetry'] = _telemetry(df)
    return result


@app.get('/api/dashboard')
def dashboard_sample():
    return _dashboard_data(_load_sample_df())


@app.post('/api/dashboard')
def dashboard_upload(content: bytes = Body(media_type='text/csv')):
    try:
        stream = StringIO(content.decode('utf-8-sig'))
        # Validate before pandas renames duplicate headers automatically.
        header = [name.strip() for name in next(csv.reader(stream), [])]
        if not header or 'timestamp' not in header:
            raise ValueError('Use a comma-separated file with a timestamp column. Download the sample for the required format.')
        if len(set(header)) != len(header):
            raise ValueError('Column names must be unique.')
        stream.seek(0)
        df = pd.read_csv(stream, low_memory=False)
        if not isinstance(df.index, pd.RangeIndex):
            raise ValueError('The number of CSV values must match the header.')
        df.columns = df.columns.str.strip()
        required = get_schema()['required_columns']
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError('Missing columns: ' + ', '.join(missing))
        if len(df) < 336:
            raise ValueError(f'Provide at least 336 consecutive hourly readings. This file contains {len(df)}.')
        for col in ['total_power', *NEEDED]:
            try:
                df[col] = pd.to_numeric(df[col])
            except ValueError as exc:
                raise ValueError(f'Expected numeric readings in {col}.') from exc
            if col.endswith('_fraction') or col in ('pod1_cooler_supply_fan_speed', 'pod1_cooler_exhaust_fan_speed'):
                if not df[col].dropna().between(0, 1).all():
                    raise ValueError(f'Use fractions from 0 to 1 in {col}. For example, enter 25% as 0.25.')
        return _dashboard_data(df[required])
    except (ValueError, OverflowError, csv.Error) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get('/api/sample.csv')
def sample_csv():
    return FileResponse(ROOT / 'sample_data/sample_336h_input.csv',
                        filename='sample_336h_input.csv', media_type='text/csv')


@app.get('/', response_class=HTMLResponse)
def dashboard():
    return (ROOT / 'frontend/index.html').read_text(encoding='utf8')
