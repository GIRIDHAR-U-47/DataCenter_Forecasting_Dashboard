"""Phase 10: architectural ablations, sensor feature ablation, seed sensitivity,
and controlled input stress tests on the frozen Phase 4/Phase 7 protocol.

Each ablation trains on the *complete* training origins with Phase 7 GA hyperparameters.
Epoch selection uses validation standardized SmoothL1, never test errors.
The GA baseline is a frozen Phase 7 checkpoint, not reselected using test performance.
Study remains exploratory: not all variants have repeated seeds and data has regime shift.
"""
from __future__ import annotations
import os,json,hashlib,copy,time,argparse
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
from phase6_hybrid import (TCNBiLSTMAttention,seed_everything,load_phase4,fit,infer,
                           save_forecasts,evaluate_grid,metrics)

SEED_ORIGINAL=2026
GA_CFG={'tcn_channels':24,'lstm_hidden':32,'attention_dim':16,'learning_rate':0.0013020497459091947,'dropout':0.1115}
SENSOR_INDICES=list(range(1,16))
H=[1,6,12,24,48,168]

class ChannelProjection(nn.Module):
    """1x1 independent-time mapping: replaces temporal TCN (no conv temporal context)."""
    def __init__(self,ci,co):
        super().__init__();self.proj=nn.Conv1d(ci,co,kernel_size=1);self.norm=nn.LayerNorm(co)
    def forward(self,x):return torch.nn.functional.gelu(self.norm(self.proj(x).transpose(1,2))).transpose(1,2)

class PointwiseHistoryEncoder(nn.Module):
    """No LSTM or sequential recurrence: independent step-wise MLP."""
    def __init__(self,ci,co):
        super().__init__();self.map=nn.Sequential(nn.Linear(ci,co),nn.GELU())
    def forward(self,x):return self.map(x),None

class NoTemporalAttention(TCNBiLSTMAttention):
    """Replace horizon-query attention with unweighted mean historical context."""
    def __init__(self, **kw):
        super().__init__(**kw)
        self.key=nn.Identity();self.val=nn.Identity();self.query=nn.Identity()
    def forward(self,x,calendar,return_attention=False):
        if x.ndim!=3 or x.shape[1:]!=(168,32) or calendar.shape[1:]!=(168,7):
            raise ValueError('Expected historical [B,168,32], calendar [B,168,7]')
        a=x.transpose(1,2)
        for block in self.tcn:a=block(a)
        observed,_=self.bilstm(a.transpose(1,2))
        batch=observed.shape[0]
        lead=torch.arange(1,169,device=x.device,dtype=x.dtype).reshape(1,168,1).expand(batch,-1,-1)/168
        future=torch.cat([calendar,lead],dim=-1)
        context=observed.mean(dim=1,keepdim=True).expand(-1,168,-1)
        latest=observed[:,-1:,:].expand(-1,168,-1)
        decoder=torch.cat([context,latest,future],dim=-1)
        out=x[:,-1,0,None]+self.head(decoder).squeeze(-1)
        if return_attention:return out,None
        return out

def make_model(kind):
    kw={k:GA_CFG[k] for k in ('tcn_channels','lstm_hidden','attention_dim','dropout')}
    if kind=='no_attention':return NoTemporalAttention(**kw)
    model=TCNBiLSTMAttention(**kw)
    if kind=='no_tcn':
        model.tcn=nn.ModuleList([ChannelProjection(32,GA_CFG['tcn_channels'])])
    elif kind=='no_bilstm':
        model.bilstm=PointwiseHistoryEncoder(GA_CFG['tcn_channels'],2*GA_CFG['lstm_hidden'])
    elif kind in ('full_seed','no_sensors'):
        pass
    else:raise ValueError(kind)
    return model

def masked_features(arr):
    a=dict(arr)
    a['past_features']=np.ascontiguousarray(arr['past_features'].copy())
    a['past_features'][:,SENSOR_INDICES]=0.0
    return a

def check_original_checkpoint(inputs,arr,origins,meta,device,outputs):
    checkpoint=torch.load(inputs/'GA_best.pt',map_location='cpu',weights_only=False)
    params=checkpoint['params'];assert all(params[k]==GA_CFG[k] for k in GA_CFG)
    model=make_model('full_seed').to(device)
    model.load_state_dict(checkpoint['state_dict']);model.eval()
    tmean=float(meta['phase2_target_mean_train']);tstd=float(meta['phase2_target_std_train'])
    reproduction=[]
    for split in ('validation','test'):
        stored=np.load(inputs/f'GA_{split}_forecast_168h.npz')
        ids=origins[split]
        assert np.array_equal(stored['origins'],ids)
        preds=(infer(model,arr,ids,device,batch_size=192)*tstd+tmean).astype('float32')
        maxdiff=float(np.max(np.abs(preds-stored['prediction'])))
        assert maxdiff<0.002,f'GA checkpoint mismatch: {split}, {maxdiff}'
        reproduction.append({'split':split,'max_abs_prediction_difference':maxdiff,
                            'check':'PASS','origins':len(ids)})
        print('Reference GA reproduction',split,'maxdiff',maxdiff,flush=True)
    pd.DataFrame(reproduction).to_csv(outputs/'checkpoint_reproduction.csv',index=False)
    return model

def metrics_groups(true,pred,date_axis):
    regime=np.datetime64('2020-02-26T00:00:00','ns')
    mask_pre=date_axis<regime
    mask_post=~mask_pre
    rows=[]
    for h in H:
        for label,mask in [('pre_regime',mask_pre[:,:h]),('post_regime',mask_post[:,:h])]:
            if mask.sum()==0:continue
            stat=metrics(true[:,:h][mask],pred[:,:h][mask])
            rows.append({'horizon':h,'cohort':label,'observations':int(mask.sum()),**stat})
    return rows

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--inputs',default='inputs');ap.add_argument('--root',default='.')
    ap.add_argument('--device',default='auto',choices=['auto','cpu','cuda']);ap.add_argument('--threads',type=int,default=3)
    ap.add_argument('--epochs',type=int,default=5);ap.add_argument('--patience',type=int,default=3)
    ap.add_argument('--variants',default='no_tcn,no_bilstm,no_attention,no_sensors,full_seed2027,full_seed2028')
    args=ap.parse_args();root=Path(args.root);inp=Path(args.inputs);out=root/'outputs';ck=root/'checkpoints';out.mkdir(exist_ok=True,parents=True);ck.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(args.threads);device=torch.device('cuda' if (args.device=='auto' and torch.cuda.is_available()) else 'cpu' if args.device=='auto' else args.device)
    arr,origins,meta=load_phase4(inp)
    original_hash=hashlib.sha256((inp/'06_tensor_store.npz').read_bytes()).hexdigest()
    ga=check_original_checkpoint(inp,arr,origins,meta,device,out)
    m=float(meta['phase2_target_mean_train']);std=float(meta['phase2_target_std_train'])
    registry=[];curves=[];refitrows=[]
    for variant in [s.strip() for s in args.variants.split(',') if s.strip()]:
        seed=2027 if variant=='full_seed2027' else 2028 if variant=='full_seed2028' else 2026
        kind='full_seed' if variant.startswith('full_seed') else variant
        arr_used=masked_features(arr) if variant=='no_sensors' else arr
        seed_everything(seed);model=make_model(kind).to(device)
        cfg={'max_epochs':args.epochs,'patience':args.patience,'batch_size':128,'learning_rate':GA_CFG['learning_rate'],'min_delta':.0002}
        print(f'=== {variant}: seed {seed} params {sum(p.numel() for p in model.parameters()):,} ===',flush=True)
        t=time.perf_counter();model,history,details=fit(model,arr_used,origins,device,cfg)
        for line in history:curves.append({'variant':variant,'seed':seed,**line})
        ckpath=ck/f'{variant}_best.pt'
        torch.save({'state_dict':model.state_dict(),'variant':variant,'seed':seed,'arch_ga_params':GA_CFG,
                    'best_epoch':details['best_epoch'],'training_origin_count':len(origins['train']),
                    'selection':'validation standardized SmoothL1','tensor_sha256':original_hash},ckpath)
        summary={'model':variant,'kind':kind,'seed':seed,'epoch_budget':args.epochs,'best_epoch':details['best_epoch'],
                 'trained_epochs':details['epochs_trained'],'parameters':details['parameters'],
                 'training_seconds':details['training_seconds'],'best_validation_smoothL1_z':details['best_validation_smoothL1_z'],
                 'model_checkpoint':str(ckpath.relative_to(root))}
        for split in ('validation','test'):
            ids=origins[split]
            pz=infer(model,arr_used,ids,device,batch_size=192)
            pred=(pz*std+m).astype('float32')
            truth=save_forecasts(out,variant,split,ids,arr,pred)
            refitrows+=evaluate_grid(variant,split,truth,pred)
            q=metrics(truth,pred)
            summary[f'{split}_MAE']=q['MAE'];summary[f'{split}_RMSE']=q['RMSE'];summary[f'{split}_R2']=q['R2']
        registry.append(summary)
        pd.DataFrame(registry).to_csv(out/'ablation_training_summary.csv',index=False)
        pd.DataFrame(refitrows).to_csv(out/'ablation_horizon_metrics.csv',index=False)
        pd.DataFrame(curves).to_csv(out/'ablation_training_history.csv',index=False)
        print(f'=== {variant} DONE validation {summary["validation_MAE"]:.4f} test {summary["test_MAE"]:.4f} time {time.perf_counter()-t:.1f}s ===',flush=True)
    # Original frozen GA and XGBoost: preserve comparison, never tune using test.
    for name in ('GA','XGBoost'):
        for split in ('validation','test'):
            z=np.load(inp/f'{name}_{split}_forecast_168h.npz')
            assert np.array_equal(z['origins'],origins[split]);refitrows+=evaluate_grid(name,split,z['truth'],z['prediction'])
    pd.DataFrame(refitrows).to_csv(out/'all_horizon_metrics.csv',index=False)
    # Multiple-seed 3-run full GA results: frozen GA original + two independent reruns.
    seedrows=[]
    for name,seed in [('GA',2026),('full_seed2027',2027),('full_seed2028',2028)]:
        for split in ('validation','test'):
            file=inp/f'GA_{split}_forecast_168h.npz' if name=='GA' else out/f'{name}_{split}_forecast_168h.npz'
            z=np.load(file);metric=metrics(z['truth'],z['prediction'])
            seedrows.append({'model':name,'seed':seed,'split':split,'origins':len(z['origins']),**metric})
    pd.DataFrame(seedrows).to_csv(out/'seed_stability.csv',index=False)
    # Evaluation-only robustness stress tests of the frozen GA checkpoint; no retraining.
    evalrows=[]
    rng=np.random.default_rng(4401)
    ids=origins['test'];truth=np.stack([arr['target_raw'][i:i+168] for i in ids])
    forecast_dates=arr['timestamp_epoch_ns'][ids[:,None]+np.arange(168)[None,:]].astype('datetime64[ns]')
    scenarios={'clean':None,'sensor_noise_0p5z':'sensor_noise',
               'sensor_dropout_20pct':'sensor_dropout',
               'last24_sensor_mask':'recent_sensor_dropout',
               'history_power_noise_0p1z':'power_noise'}
    for name,mode in scenarios.items():
        if mode is None:
            stored=np.load(inp/'GA_test_forecast_168h.npz');p=stored['prediction'];assert np.array_equal(stored['truth'],truth)
        else:
            noisy=dict(arr); features=arr['past_features'].copy();
            if mode=='sensor_noise':
                features[:,SENSOR_INDICES]+=rng.normal(0,.5,(len(features),len(SENSOR_INDICES))).astype(np.float32)
            elif mode=='sensor_dropout':
                dropout=rng.random((len(features),len(SENSOR_INDICES)))<.2
                sel=features[:,SENSOR_INDICES].copy();sel[dropout]=0;features[:,SENSOR_INDICES]=sel
            elif mode=='recent_sensor_dropout':
                # Mask sensor readings at hours in [origin-24, origin) for every test origin.
                # This modifies the global input array once; overlapping origin history
                # is conservatively masked wherever any test window is affected.
                mask=np.zeros(len(features),dtype=bool)
                for i in ids: mask[i-24:i]=True
                features[np.ix_(mask,SENSOR_INDICES)]=0
            elif mode=='power_noise':
                features[:,0]+=rng.normal(0,.1,len(features)).astype(np.float32)
            noisy['past_features']=features
            p=(infer(ga,noisy,ids,device,batch_size=192)*std+m).astype('float32')
        q=metrics(truth,p)
        evalrows.append({'scenario':name,'split':'test','MAE':q['MAE'],'RMSE':q['RMSE'],'R2':q['R2'],
                         'delta_MAE_from_clean':None,'selected_using_test':False})
        grouped=metrics_groups(truth,p,forecast_dates)
        for row in grouped:row['scenario']=name
        pd.DataFrame(grouped).to_csv(out/f'{name}_regime_cohorts.csv',index=False)
        np.savez_compressed(out/f'{name}_test_forecast.npz',origins=ids,truth=truth,prediction=p,
                            timestamp_ns=arr['timestamp_epoch_ns'][ids],forecast_timestamps_ns=arr['timestamp_epoch_ns'][ids[:,None]+np.arange(168)[None,:]])
        print('ROBUSTNESS',name,round(q['MAE'],4),flush=True)
    base=evalrows[0]['MAE']
    for row in evalrows:row['delta_MAE_from_clean']=row['MAE']-base
    pd.DataFrame(evalrows).to_csv(out/'ga_input_stress_tests.csv',index=False)
    # Recompute summary of regime-shift (model comparisons) with a common test target-time mask.
    regime=[]
    for name in ('GA','XGBoost','no_tcn','no_bilstm','no_attention','no_sensors','full_seed2027','full_seed2028'):
        z=np.load(inp/f'{name}_test_forecast_168h.npz' if name in ('GA','XGBoost') else out/f'{name}_test_forecast_168h.npz')
        assert np.array_equal(z['origins'],ids)
        for r in metrics_groups(z['truth'],z['prediction'],forecast_dates):regime.append({'model':name,**r})
    pd.DataFrame(regime).to_csv(out/'regime_cohort_metrics.csv',index=False)
    run={'phase':'10','classification':'pilot_ablation_and_robustness','source_phase4_tensor_sha256':original_hash,
         'reference':'GA validation-selected checkpoint from Phase 7','hyperparameters':GA_CFG,
         'train_origins':len(origins['train']),'validation_origins':len(origins['validation']),'test_origins':len(origins['test']),
         'training_seed_orig':2026,'repeated_full_GA_seeds':[2026,2027,2028],
         'epoch_budget_new_runs':args.epochs,'patience':args.patience,'device':str(device),'threads':args.threads,
         'sensor_indices':SENSOR_INDICES,'ablation_variants':args.variants,
         'model_selection':'validation standardized SmoothL1',
         'notes':['These are ablations of the GA-selected architecture at a fixed hyperparameter configuration.',
                  'Ablations do not have matched parameter counts; single-seed comparisons can be unstable.',
                  'Perturbation stress tests are evaluation-only, pre-registered here, and cannot support retraining/model selection.',
                  'Future calendar known ahead, future targets never enter input.',
                  'Regime shift etiology and power units unverified.',
                  'Checkpoint-based evaluations are retrospective, not forward live forecasts.']}
    (out/'run_protocol.json').write_text(json.dumps(run,indent=2))
    print('PHASE 10 RUN COMPLETE',len(registry),'trained model variants and',len(evalrows),'stress conditions',flush=True)

if __name__=='__main__':main()
