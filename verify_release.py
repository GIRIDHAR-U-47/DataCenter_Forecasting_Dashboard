"""Reproducibility checks against original frozen feature and prediction arrays."""
from pathlib import Path
import json, sys
import numpy as np,pandas as pd
from inference import build_features, forecast, REG, _load_model, get_schema
ROOT=Path(__file__).resolve().parent
# These reference arrays are packaged in research_reference solely for verification.
ref=ROOT/'research_reference'
raw=pd.read_csv(ROOT/'sample_data/sample_336h_input.csv')
x,cal,ts,history=build_features(raw)
origin=int(json.loads((ROOT/'sample_data/sample_metadata.json').read_text())['forecast_origin_global_index'])
z=np.load(ref/'06_tensor_store.npz')
assert x.shape==(168,32) and cal.shape==(168,7)
err=float(np.max(np.abs(x-z['past_features'][origin-168:origin])))
assert err<0.0001,f'Feature mismatch vs saved Phase 4: {err}'
calerr=float(np.max(np.abs(cal-z['future_calendar'][origin:origin+168])))
assert calerr<0.00001,f'Calendar mismatch: {calerr}'
assert len(REG['models'])==21
print('PASS: feature reconstruction vs frozen Phase 4',err,'calendar',calerr)
for name in REG['models']:
    _load_model(name)
print('PASS: all saved model state_dicts loaded:',len(REG['models']))
for name,filename in [('GA','GA_test_forecast_168h.npz'),('DE','DE_test_forecast_168h.npz'),('XGBoost','XGBoost_test_forecast_168h.npz'),('NoAttention','no_attention_test_forecast_168h.npz')]:
    archive=np.load(ref/filename)
    pos=np.where(archive['origins']==origin)[0]
    assert len(pos)==1,(name,origin)
    result=forecast(raw,model_name=name,horizon=168)
    v=np.asarray([r['predicted_power'] for r in result['forecast']])
    expected=archive['prediction'][int(pos[0])]
    diff=float(np.max(np.abs(v-expected)))
    assert diff<0.005,f'{name} prediction mismatch: {diff}'
    print('PASS:',name,'same forecast as research checkpoint, max absolute deviation',diff)
# Persistence exact
r=forecast(raw,'Persistence',24)
assert all(abs(p['predicted_power']-history[-1])<1e-4 for p in r['forecast'])
print('PASS: Persistence baseline')
print('ALL DASHBOARD RELEASE CHECKS PASSED')
