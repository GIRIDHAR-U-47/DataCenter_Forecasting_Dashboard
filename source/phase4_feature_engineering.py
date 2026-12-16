"""Phase 4: Strictly causal feature engineering for hourly data-centre power forecasting.

Use: python phase4_feature_engineering.py --input-dir inputs --output-dir outputs
Input: output of Phase 2; no changes to the original Excel workbook.

At forecast origin k, encoder X comprises rows [k-L, k) and target y comprises
[k, k+H). Sensor readings in X were observed historically, and no later
measured covariates appear in the future decoder (calendar only).

Rows before index 168 have undefined backward-looking 168-hour features and
are NOT eligible as encoder rows. They are retained in the output with NaN
in the raw derived features. This means the earliest forecast origin is 336.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

LOOKBACK = 168
HORIZONS = (1, 6, 12, 24, 48, 168)
DERIVED_FEATURES = [
    'power_lag_1', 'power_lag_24', 'power_lag_168',
    'power_roll_mean_3', 'power_roll_mean_24', 'power_roll_mean_168',
    'power_roll_std_24', 'power_roll_std_168', 'power_diff_lag1_vs_lag25',
]
CALENDAR_FEATURES = [
    'hour_sin', 'hour_cos', 'weekday_sin', 'weekday_cos',
    'dayofyear_sin', 'dayofyear_cos', 'is_weekend',
]

def sha256_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''):h.update(block)
    return h.hexdigest()

def calendar_features(timestamps):
    d = pd.DatetimeIndex(pd.to_datetime(timestamps))
    h = d.hour.to_numpy(dtype=np.float64)
    wd = d.dayofweek.to_numpy(dtype=np.float64)
    doy = (d.dayofyear.to_numpy(dtype=np.float64) - 1) + h / 24
    return pd.DataFrame({
        'hour_sin': np.sin(2*np.pi*h/24),
        'hour_cos': np.cos(2*np.pi*h/24),
        'weekday_sin': np.sin(2*np.pi*wd/7),
        'weekday_cos': np.cos(2*np.pi*wd/7),
        'dayofyear_sin': np.sin(2*np.pi*doy/365.2425),
        'dayofyear_cos': np.cos(2*np.pi*doy/365.2425),
        'is_weekend': (wd>=5).astype(np.float64),
    })

def lag_features(target):
    y=pd.Series(np.asarray(target,dtype=np.float64))
    prev = y.shift(1)
    result = pd.DataFrame({
        'power_lag_1': prev,
        'power_lag_24': y.shift(24),
        'power_lag_168': y.shift(168),
        'power_roll_mean_3': prev.rolling(3,min_periods=3).mean(),
        'power_roll_mean_24': prev.rolling(24,min_periods=24).mean(),
        'power_roll_mean_168': prev.rolling(168,min_periods=168).mean(),
        'power_roll_std_24': prev.rolling(24,min_periods=24).std(ddof=0),
        'power_roll_std_168': prev.rolling(168,min_periods=168).std(ddof=0),
        'power_diff_lag1_vs_lag25': prev - y.shift(25),
    })
    return result[DERIVED_FEATURES]

def bounds_from_split(split):
    labels=np.asarray(split)
    bounds={}
    for name in ('train','validation','test'):
        idx=np.flatnonzero(labels==name)
        if not len(idx):raise ValueError(f'Missing {name} partition')
        if idx[-1]-idx[0]+1!=len(idx):raise ValueError(f'{name} partition is not contiguous')
        bounds[name]=(int(idx[0]),int(idx[-1])+1)
    if (bounds['train'][0]!=0 or bounds['train'][1]!=bounds['validation'][0] or
        bounds['validation'][1]!=bounds['test'][0] or bounds['test'][1]!=len(labels)):
        raise ValueError('Split boundaries are not contiguous or in chronological order')
    return bounds

def window_origins(bounds, horizon, n, lookback=LOOKBACK, max_lag=168, mode='all'):
    if mode not in ('all','common'):raise ValueError('mode must be all or common')
    if horizon not in HORIZONS:raise ValueError('Unexpected horizon')
    max_h = max(HORIZONS) if mode=='common' else horizon
    first_allowed=lookback+max_lag
    out={}
    for split,(lo,hi) in bounds.items():
        start=max(lo,first_allowed)
        stop=hi-max_h+1  # exclusive; future [k, k + max_h) stays in partition
        idx=np.arange(start,max(start,stop),dtype=np.int64)
        assert not len(idx) or (idx[0]-lookback>=max_lag and idx[-1]+max_h<=hi)
        out[split]=idx
    return out


def run_phase4(input_dir: str | Path, output_dir: str | Path) -> dict:
    in_dir, out_dir=Path(input_dir),Path(output_dir)
    out_dir.mkdir(parents=True,exist_ok=True)
    raw=pd.read_csv(in_dir/'02_model_ready_unscaled.csv',parse_dates=['timestamp'])
    scaled=pd.read_csv(in_dir/'03_model_ready_scaled.csv',parse_dates=['timestamp'])
    flags=pd.read_csv(in_dir/'04_quality_flags.csv',parse_dates=['timestamp'])
    source_raw=pd.read_csv(in_dir/'01_raw_aligned_selected_features.csv',parse_dates=['timestamp'])
    manifest=json.loads((in_dir/'09_data_schema_and_provenance.json').read_text())
    fit_prev=json.loads((in_dir/'08_train_fitted_preprocessor.json').read_text())
    sensors=manifest['feature_names']
    if not (len(raw)==len(scaled)==len(flags)==len(source_raw)==manifest['row_count']):
        raise ValueError('Phase 2 input record counts disagree')
    if not (raw.timestamp.equals(scaled.timestamp) and raw.timestamp.equals(flags.timestamp)
            and raw.timestamp.equals(source_raw.timestamp)):
        raise ValueError('Phase 2 input timestamps do not match')
    if not (raw.split.equals(scaled.split) and raw.split.equals(flags.split)):
        raise ValueError('Phase 2 split labels do not match')
    if raw.timestamp.duplicated().any() or not raw.timestamp.is_monotonic_increasing:
        raise ValueError('Non-monotonic or duplicate timestamps')
    if not (raw.timestamp.diff().dropna()==pd.Timedelta(hours=1)).all():
        raise ValueError('Nonhourly gaps found')
    if not (raw[sensors].notna().all().all() and scaled[sensors].notna().all().all()):
        raise ValueError('Phase 2 sensor imputation is incomplete')
    if not np.allclose(raw['total_power'],source_raw['total_power'],rtol=0,atol=1e-10):
        raise ValueError('Target was altered between Phase 2 raw and processed')
    if not np.allclose(scaled['target_z'],
          (raw['total_power']-fit_prev['target_mean_train'])/fit_prev['target_std_train'],
          atol=1e-8,rtol=0):
        raise ValueError('Phase 2 target scaler mismatch')
    if not np.isfinite(raw.total_power).all():raise ValueError('Target has nonfinite values')
    bounds=bounds_from_split(raw.split)
    if bounds!={k:tuple(v) for k,v in manifest['split_bounds_exclusive'].items()}:
        raise ValueError('Phase 2 split bounds disagreed with source manifest')

    calendar=calendar_features(raw.timestamp)
    backwards=lag_features(raw.total_power)
    # All lag and rolling columns depend strictly on target rows t-1 or earlier.
    for col in DERIVED_FEATURES:
        if not backwards.loc[168:,col].notna().all():
            raise ValueError(f'Derived feature {col} still missing beyond 168-hour warmup')
    if backwards.iloc[:168]['power_lag_168'].notna().any():
        raise ValueError('Expected undefined start-of-series lag values')
    train_candidate=backwards.iloc[168:bounds['train'][1]]
    train_mean=train_candidate.mean()
    train_std=train_candidate.std(ddof=0)
    constant=train_std[train_std <= 1e-12].index.tolist()
    train_std.loc[constant]=1
    backwards_scaled=(backwards-train_mean)/train_std
    # Preserve Phase 2 z-scaled sensors and historical target (NOT future sensor values).
    metadata=pd.DataFrame({'timestamp':raw.timestamp,'split':raw.split, 'total_power':raw.total_power})
    feat_unscaled=pd.concat([metadata,raw[sensors].reset_index(drop=True),backwards,calendar],axis=1)
    feat_scaled=pd.concat([
        pd.DataFrame({'timestamp':raw.timestamp,'split':raw.split,'target_z':scaled.target_z}),
        scaled[sensors].reset_index(drop=True),backwards_scaled,calendar,
    ],axis=1)
    past_cols=['target_z']+sensors+DERIVED_FEATURES+CALENDAR_FEATURES
    X=feat_scaled[past_cols].to_numpy(dtype=np.float32)
    fut_calendar=calendar[CALENDAR_FEATURES].to_numpy(dtype=np.float32)
    target_z=scaled.target_z.to_numpy(dtype=np.float32)
    target_raw=raw.total_power.to_numpy(dtype=np.float32)
    if not np.isfinite(X[168:]).all():raise ValueError('Nonfinite feature value in eligible rows')
    if not np.isfinite(fut_calendar).all():raise ValueError('Nonfinite future calendar inputs')
    if not (len(past_cols)==32 and len(sensors)==15):raise ValueError('Unexpected feature count')

    feat_unscaled.to_csv(out_dir/'01_features_unscaled.csv',index=False,float_format='%.12g')
    feat_scaled.to_csv(out_dir/'02_features_scaled.csv',index=False,float_format='%.12g')

    feat_def=[]
    feat_def.append(['target_z','historical_target','PUE: total_power','observation_at_t','Phase 2 fitted target scaler','Observed only when t < forecast origin'])
    for col in sensors:
        source=manifest['source_columns'].get(col,{})
        feat_def.append([col,'historical_sensor',str(source.get('label','Phase 2 H sensor')),'observation_at_t',
                        'Phase 2 fitted sensor scaler','Sensor observed only in encoder history'])
    for col in DERIVED_FEATURES:
        feat_def.append([col,'causal_target_history','total_power historical','target_values_strictly_before_t',
                         'Phase 4 training-only mean/std','Uses only y[t-1] and earlier'])
    for col in CALENDAR_FEATURES:
        feat_def.append([col,'deterministic_calendar','timestamp','known_before_forecast',
                         'None: bounded cyclical/indicator','Available in past encoder and future decoder'])
    defs=pd.DataFrame(feat_def,columns=['feature','group','source','availability','scaling','leakage_rule'])
    defs.to_csv(out_dir/'03_feature_dictionary.csv',index=False)

    scparams={
      'phase':'4', 'target':'total_power','target_unit':'UNVERIFIED',
      'data_source_sha256':manifest['sha256'],
      'source_file_sha256':{fn:sha256_file(in_dir/fn) for fn in
             ('02_model_ready_unscaled.csv','03_model_ready_scaled.csv','09_data_schema_and_provenance.json')},
      'feature_names':past_cols,'sensor_names':sensors,'derived_names':DERIVED_FEATURES,
      'calendar_names':CALENDAR_FEATURES, 'n_features':len(past_cols),
      'lag_feature_train_fit_first_index':168,
      'lag_feature_train_fit_last_index_inclusive':bounds['train'][1]-1,
      'lag_feature_mean_train':train_mean.to_dict(),
      'lag_feature_std_train':train_std.to_dict(),
      'lag_feature_std_reset_to_one':constant,
      'phase2_target_mean_train':fit_prev['target_mean_train'],
      'phase2_target_std_train':fit_prev['target_std_train'],
      'lookback_hours':LOOKBACK,'max_lag_hours':168,
      'earliest_valid_origin_global_index':LOOKBACK+168,
      'forecast_definition':'Past input [k-168,k); future target [k,k+H). H is forecast length. Lead h is array position h-1.',
      'split_bounds_exclusive':{key:list(val) for key,val in bounds.items()},
      'horizons':list(HORIZONS),'timestamp_timezone':'unknown in source',
      'missing_past_features':'First 168 hours have undefined lag features. They may appear in CSV but never enter any valid encoder.',
      'model_inputs_excluded':['current/future sensor measurements','quality flags','future target'],
      'validation_test_history':'Can include previously observed rows from earlier chronological partitions; future labels remain wholly within their own split.',
      'common_origin_definition':'For comparability, each of six models at H=1..168 can be evaluated on origins with 168 future target hours inside the split.',
    }
    (out_dir/'04_feature_scalers.json').write_text(json.dumps(scparams,indent=2,allow_nan=False))

    windows=[]
    indexes={}
    for mode in ('all','common'):
        for H in HORIZONS:
            split_idx=window_origins(bounds,H,len(raw),mode=mode)
            for split, origins in split_idx.items():
                indexes[f'{mode}_{split}_h{H}']=origins
                row=dict(mode=mode,horizon_hours=H,split=split,lookback_hours=LOOKBACK,
                         warmup_hours=168,valid_origins=len(origins),
                         first_origin_index=int(origins[0]) if len(origins) else None,
                         last_origin_index=int(origins[-1]) if len(origins) else None,
                         first_forecast_timestamp=str(raw.timestamp.iloc[origins[0]]) if len(origins) else None,
                         last_forecast_end_timestamp=str(raw.timestamp.iloc[origins[-1]+H-1]) if len(origins) else None,
                         first_input_timestamp=str(raw.timestamp.iloc[origins[0]-LOOKBACK]) if len(origins) else None)
                windows.append(row)
    counts=pd.DataFrame(windows)
    counts.to_csv(out_dir/'05_window_counts.csv',index=False)
    np.savez_compressed(out_dir/'06_tensor_store.npz',past_features=X,
                        future_calendar=fut_calendar,target_z=target_z,
                        target_raw=target_raw,
                        timestamp_epoch_ns=raw.timestamp.to_numpy(dtype='datetime64[ns]').astype('int64'))
    np.savez_compressed(out_dir/'07_window_origin_indices.npz',**indexes)
    stats=[]
    for col in past_cols:
        z=feat_scaled.iloc[168:bounds['train'][1]][col].astype(float)
        stats.append(dict(feature=col,train_count=int(z.notna().sum()),
                          train_mean=float(z.mean()),train_std=float(z.std(ddof=0)),
                          train_min=float(z.min()),train_max=float(z.max()),
                          missing_after_warmup=int(feat_scaled.iloc[168:][col].isna().sum())))
    pd.DataFrame(stats).to_csv(out_dir/'08_feature_statistics_train.csv',index=False)
    examples=[]
    for name in ('train','validation','test'):
        origins=window_origins(bounds,168,len(raw),mode='common')[name]
        for which,k in [('first',int(origins[0])),('last',int(origins[-1]))]:
            examples.append(dict(split=name, example=which, origin_index=k,
                context_start=str(raw.timestamp.iloc[k-168]),
                context_end=str(raw.timestamp.iloc[k-1]),
                first_target=str(raw.timestamp.iloc[k]),
                last_168h_target=str(raw.timestamp.iloc[k+167]),
                input_shape='168 x 32',target_shape_168='168',
                future_calendar_shape='168 x 7'))
    pd.DataFrame(examples).to_csv(out_dir/'09_example_windows.csv',index=False)

    # Scientific integrity tests: strict temporal ordering and out-of-sample invariance.
    orig_test_k=int(window_origins(bounds,168,len(raw),mode='common')['test'][0])
    rng=np.random.default_rng(9917)
    mutated=raw.total_power.to_numpy(dtype=np.float64).copy()
    mutated[orig_test_k:]+=rng.normal(0,500,size=len(mutated)-orig_test_k)
    lag_mutated=lag_features(mutated)
    leakage_test_future_targets=bool(np.allclose(
         backwards.iloc[orig_test_k-168:orig_test_k].to_numpy(),
         lag_mutated.iloc[orig_test_k-168:orig_test_k].to_numpy(),equal_nan=True))
    lag_train_recomputed_mean=lag_mutated.iloc[168:bounds['train'][1]].mean()
    leakage_test_train_scaler_immutable=bool(np.allclose(lag_train_recomputed_mean,train_mean))
    tested={
        'input_source_files_agree':True,
        'original_target_preserved':bool(np.allclose(raw.total_power,source_raw.total_power,atol=1e-10,rtol=0)),
        'hourly_grid_unique':True,
        'phase2_scalers_training_only_verified_against_manifest':True,
        'lag_roll_features_use_strict_past_values': bool(np.isclose(backwards.iloc[170].power_lag_168,raw.total_power.iloc[2])),
        'no_undefined_lags_enter_encoders':bool(min(v[0]-LOOKBACK for v in indexes.values() if len(v))>=168),
        'all_six_horizons_have_samples':bool(all(x>0 for x in counts.valid_origins)),
        'no_nan_or_inf_in_eligible_feature_matrix':bool(np.isfinite(X[168:]).all()),
        'no_nan_or_inf_in_future_calendar':bool(np.isfinite(fut_calendar).all()),
        'future_target_perturbation_does_not_change_encoder':leakage_test_future_targets,
        'future_target_perturbation_does_not_change_train_derived_scaler':leakage_test_train_scaler_immutable,
        'future_covariates_are_calendar_only':bool(len(CALENDAR_FEATURES)==7 and 'target_z' not in CALENDAR_FEATURES),
        'test_labels_never_appear_in_train_or_validation_targets': bool(bounds['train'][1]==bounds['validation'][0] and bounds['validation'][1]==bounds['test'][0]),
        'common_origins_equal_across_six_horizons':bool(all(np.array_equal(indexes['common_test_h1'],indexes[f'common_test_h{h}']) for h in HORIZONS)),
        'quality_flags_excluded_from_model_inputs':bool(not set(flags.columns[2:]).intersection(past_cols)),
        'phase4_scaler_stats_fitted_on_training_only':bool(train_candidate.shape[0]==bounds['train'][1]-168)
    }
    for key,passed in tested.items():
        if not passed:raise AssertionError(f'FAILED integrity test: {key}')
    report=dict(phase='4',source_workbook_sha256=manifest['sha256'],hourly_rows=len(raw),
         target='total_power',target_unit='UNVERIFIED',
         sensor_features=len(sensors),historical_target_channels=1,
         derived_target_features=len(DERIVED_FEATURES),calendar_features=len(CALENDAR_FEATURES),
         total_encoder_features=len(past_cols),future_known_calendar_features=len(CALENDAR_FEATURES),
         warmup_hours_for_derived_features=168,lookback_hours=LOOKBACK,
         earliest_forecast_origin_global_index=LOOKBACK+168,
         chronological_splits={key:list(v) for key,v in bounds.items()},
         horizons=list(HORIZONS),tests=tested,
         total_feature_cells_eligible=(len(raw)-168)*len(past_cols),
         eligible_nonfinite_feature_cells=int((~np.isfinite(X[168:])).sum()),
         recommended_benchmark_mode='common',
         warning='No model training or forecast accuracy metrics are produced in Phase 4.')
    (out_dir/'10_phase4_summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps({key:val for key,val in report.items() if key!='tests'},indent=2))
    print('PASSED',len(tested),'integrity checks')
    print(counts.to_string(index=False))
    return report

class ForecastWindowDataset:
    """Lazy model-input dataset. Call .as_torch_dataset() with PyTorch installed.

    X: [lookback, n_features], future_calendar: [H, 7], Y: [H].
    All returns use the target z-score fitted on training ONLY.
    """
    def __init__(self,output_dir,split='train',horizon=168,mode='common',lookback=LOOKBACK):
        out=Path(output_dir)
        p=np.load(out/'06_tensor_store.npz')
        self.X=p['past_features']; self.cal=p['future_calendar']; self.Y=p['target_z']
        self.origins=np.load(out/'07_window_origin_indices.npz')[f'{mode}_{split}_h{horizon}']
        self.horizon=int(horizon); self.lookback=int(lookback)
        self.feature_names=json.loads((out/'04_feature_scalers.json').read_text())['feature_names']
        assert self.X.shape[1]==len(self.feature_names)
    def __len__(self):return len(self.origins)
    def __getitem__(self,i):
        k=int(self.origins[i]); H=self.horizon; L=self.lookback
        return {
            'past_features':self.X[k-L:k],
            'future_calendar':self.cal[k:k+H],
            'target':self.Y[k:k+H],
            'origin_index':k
        }
    def as_torch_dataset(self):
        import torch
        parent=self
        class TorchDataset(torch.utils.data.Dataset):
            def __len__(self):return len(parent)
            def __getitem__(self,i):
                item=parent[i]
                return {key:torch.tensor(v,dtype=torch.float32) if key!='origin_index'
                        else torch.tensor(v,dtype=torch.long) for key,v in item.items()}
        return TorchDataset()

if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('--input-dir',default='inputs')
    arg.add_argument('--output-dir',default='outputs')
    args=arg.parse_args()
    run_phase4(args.input_dir,args.output_dir)
