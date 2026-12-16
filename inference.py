"""Verified inference for the historical data-centre power forecasting research project.
No network calls; inputs must be REAL observed historical measurements.
Model weights are loaded in PyTorch weights-only mode.
"""
from __future__ import annotations
import functools, json, sys
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'source'))
from phase5_baselines import DirectForecastNet
from phase6_hybrid import TCNBiLSTMAttention
from phase10_ablation_robustness import make_model as make_ablation_model
from phase4_feature_engineering import lag_features,calendar_features

REG=json.loads((ROOT/'model_registry.json').read_text())
F4=json.loads((ROOT/'config/feature_scalers.json').read_text())
P2=json.loads((ROOT/'config/preprocessor.json').read_text())
NEEDED=F4['sensor_names']
DERIVED=F4['derived_names']
FEATURES=F4['feature_names']
HORIZONS=[1,6,12,24,48,168]
torch.set_num_threads(min(4,torch.get_num_threads()))


def get_schema()->dict:
    return {'required_columns':['timestamp','total_power',*NEEDED],
            'minimum_consecutive_hourly_observations':336,
            'timestamp_timezone':'NOT specified by the original research data',
            'power_unit':'UNVERIFIED - source numeric units',
            'forecast_lengths':HORIZONS,
            'source_dataset_period':'2019-03-05 to 2020-03-02',
            'no_live_source_connected':True}


def _history_dataframe(records:pd.DataFrame|list[dict[str,Any]])->pd.DataFrame:
    df=records.copy() if isinstance(records,pd.DataFrame) else pd.DataFrame(records)
    missing=[c for c in ['timestamp','total_power',*NEEDED] if c not in df.columns]
    if missing:raise ValueError('Missing required data columns: '+', '.join(missing))
    df=df[['timestamp','total_power',*NEEDED]].copy()
    dt=pd.to_datetime(df['timestamp'],errors='coerce')
    if dt.isna().any():raise ValueError('Invalid timestamps')
    # Match research preprocessing: round sub-second sensor timestamps to nearest hour.
    if not pd.api.types.is_datetime64_dtype(dt.dtype):raise ValueError('Timezone-aware timestamps are unsupported until source timezone is documented. Convert to consistent local source timestamps first.')
    delta=(dt.dt.round('h')-dt).abs()
    if (delta>pd.Timedelta(1, unit='s')).any():raise ValueError('Timestamps must represent measurements on hourly boundaries (<=1 second offset)')
    df['timestamp']=dt.dt.round('h')
    df=df.sort_values('timestamp').reset_index(drop=True)
    if len(df)<336:raise ValueError(f'Need >=336 continuous historical hours; received {len(df)}')
    if df['timestamp'].duplicated().any() or not (df['timestamp'].diff().dropna()==pd.Timedelta(1, unit='h')).all():
        raise ValueError('Historical timestamps must be unique and exactly one hour apart')
    for c in ['total_power',*NEEDED]:
        df[c]=pd.to_numeric(df[c],errors='coerce')
        if np.isinf(df[c].to_numpy(dtype=float)).any():raise ValueError(f'Infinite value in {c}')
    if df['total_power'].isna().any():raise ValueError('Missing historical power values cannot be safely imputed')
    if (df['total_power']<0).any():raise ValueError('Negative target power values are not supported')
    # Research causal forward-fill, bounded by 6 preceding hours. Missing remaining
    # observations fall back to original training-only medians.
    for c in NEEDED:
        df[c]=df[c].ffill(limit=6).fillna(float(P2['feature_imputation_median_train'][c]))
    if not np.isfinite(df[['total_power',*NEEDED]].to_numpy(dtype='float64')).all():
        raise ValueError('Nonfinite values after imputation')
    return df


def build_features(records:pd.DataFrame|list[dict[str,Any]])->tuple[np.ndarray,np.ndarray,pd.DatetimeIndex,np.ndarray]:
    df=_history_dataframe(records)
    y=df['total_power'].astype(float)
    t_mean=float(P2['target_mean_train']);t_std=float(P2['target_std_train'])
    feat=pd.DataFrame(index=df.index)
    feat['target_z']=(y-t_mean)/t_std
    for c in NEEDED:
        feat[c]=(df[c]-float(P2['feature_mean_train'][c]))/float(P2['feature_std_train'][c])
    lag=lag_features(y.to_numpy(dtype=float))
    for c in DERIVED:
        feat[c]=(lag[c]-float(F4['lag_feature_mean_train'][c]))/float(F4['lag_feature_std_train'][c])
    cal=calendar_features(df.timestamp).reset_index(drop=True)
    for c in F4['calendar_names']:feat[c]=cal[c]
    # For forecast origin after last observation, last 168 encoder steps are available.
    x=feat[FEATURES].iloc[-168:].to_numpy(dtype=np.float32)
    future_index=pd.date_range(df.timestamp.iloc[-1]+pd.Timedelta(1, unit='h'),periods=168,freq='h')
    future=calendar_features(future_index)[F4['calendar_names']].to_numpy(dtype=np.float32)
    if x.shape!=(168,32) or future.shape!=(168,7) or not np.isfinite(x).all():
        raise ValueError('Invalid normalized encoder or future calendar features')
    return x,future,future_index,y.iloc[-168:].to_numpy(dtype=np.float32)


@functools.lru_cache(maxsize=32)
def _load_model(name:str):
    if name not in REG['models']:raise ValueError(f'Unknown model {name}')
    entry=REG['models'][name]
    if entry['type']=='naive':return None
    if entry['type']=='xgboost':
        from xgboost import XGBRegressor
        model=XGBRegressor()
        model.load_model(str(ROOT/entry['weights']))
        return model
    arch=entry['architecture'];family=arch['family']
    if family=='baseline_neural':
        model=DirectForecastNet(arch['kind'],hidden=arch['hidden'],dropout=arch['dropout'])
    elif family=='hybrid':
        model=TCNBiLSTMAttention(**arch['model_config'])
    elif family=='ablation':
        # Uses original ablation implementation with recorded GA architecture config.
        kind=arch['variant']
        model=make_ablation_model(kind)
    else:raise ValueError('Unknown architecture: '+str(arch))
    state=torch.load(ROOT/entry['weights'],map_location='cpu',weights_only=True)
    model.load_state_dict(state,strict=True)
    return model.cpu().eval()


def predict_from_features(x:np.ndarray,future:np.ndarray,history_power:np.ndarray,model_name:str)->np.ndarray:
    model=_load_model(model_name)
    if model_name=='Persistence':
        return np.full(168,history_power[-1],dtype=np.float64)
    if model_name=='SeasonalNaive':
        return history_power.astype(np.float64).copy()
    if model_name=='XGBoost':
        # Exact same feature construction as phase5_baselines.build_xgb_context / xgb_matrix.
        z=x[:,0]
        context=np.concatenate([x[-1,:].astype(np.float32),
          np.asarray([z[-24:].mean(),z[-24:].std(ddof=0),z.mean(),z.std(ddof=0),z[-24],z[-168]],dtype=np.float32)])
        lead=np.arange(1,169,dtype=np.float32)/168.0
        X=np.column_stack([np.repeat(context[None,:],168,axis=0),future,lead]).astype(np.float32)
        pred_z=model.predict(X).reshape(168)
    else:
        if model_name=='NoSensors':
            x=x.copy();x[:,1:16]=0.0
        with torch.inference_mode():
            pred_z=model(torch.from_numpy(x[None,:,:]),torch.from_numpy(future[None,:,:])).numpy()[0]
    return pred_z.astype(np.float64)*float(P2['target_std_train'])+float(P2['target_mean_train'])


def forecast(records:pd.DataFrame|list[dict[str,Any]], model_name:str='GA',horizon:int=168)->dict:
    if horizon not in HORIZONS:raise ValueError('Forecast horizon must be one of '+str(HORIZONS))
    x,calendar,times,hist=build_features(records)
    y=predict_from_features(x,calendar,hist,model_name)
    entries=REG['models'][model_name]
    return {'model':model_name,'horizon':horizon,'unit':'unverified_source_units',
      'selection_note':'XGBoost is validation-selected for full 168h; Persistence for 1–48h. GA is the selected hybrid; use validation not test to choose.',
      'is_live':False,'source':'Provided 336+ consecutive historical hourly sensor measurements; no live ingestion connected',
      'history':[{ 'timestamp':str(t), 'total_power':round(float(v),5)} for t,v in zip(pd.date_range(times[0]-pd.Timedelta(168, unit='h'),periods=168,freq='h'),hist)],
      'forecast':[{ 'timestamp':str(times[i]),'lead_hours':i+1,'predicted_power':round(float(y[i]),6)} for i in range(horizon)],
      'exact_lead_forecast':{str(h):round(float(y[h-1]),6) for h in HORIZONS},
      'metrics_168h':entries.get('metrics_168h',{}),
      'quality_notes':['Future sensor values are not used.','Results extrapolated outside the 2019–2020 study period are not validated for current operation.','Unit and timezone of source data are unverified.']}


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--csv',default=str(ROOT/'sample_data/sample_336h_input.csv'))
    p.add_argument('--model',default='GA',choices=list(REG['models']))
    p.add_argument('--horizon',type=int,default=24)
    p.add_argument('--output',default=str(ROOT/'sample_data/sample_forecast_output.json'))
    args=p.parse_args()
    out=forecast(pd.read_csv(args.csv),args.model,args.horizon)
    Path(args.output).write_text(json.dumps(out,indent=2))
    print(f'Wrote {args.output} | model={args.model} | horizon={args.horizon} | first forecast={out["forecast"][0]["predicted_power"]:.4f}')
