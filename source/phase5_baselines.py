"""Phase 5: truthful reproducible baseline benchmarking for multi-horizon data-center power forecasting.
All models use historical observations and known-ahead calendar fields only.
Neural models train direct 168-output forecasting; XGBoost trains a lead-conditioned shared estimator.
Train/validation/test common origins from frozen Phase 4, split by future label timestamps.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, os, random, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

HORIZONS=[1,6,12,24,48,168]
MODELS=['Persistence','SeasonalNaive','XGBoost','RNN','LSTM','GRU','BiLSTM','TCN','Transformer']


def set_seed(seed:int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False


def load_data(src):
    src=Path(src)
    z=np.load(src/'06_tensor_store.npz')
    ids=np.load(src/'07_window_origin_indices.npz')
    params=json.loads((src/'04_feature_scalers.json').read_text())
    data={k:z[k] for k in z.files}
    origins={sp:ids[f'common_{sp}_h168'] for sp in ('train','validation','test')}
    assert len(data['target_raw'])==8736 and data['past_features'].shape==(8736,32)
    assert data['future_calendar'].shape==(8736,7)
    for sp,k in origins.items():
        assert min(k)>=336 and max(k)+168<=8736
    assert max(origins['train'])+167<min(origins['validation'])
    assert max(origins['validation'])+167<min(origins['test'])
    assert all(np.array_equal(ids[f'common_{sp}_h{h}'],origins[sp]) for sp in origins for h in HORIZONS)
    return data,origins,params


class Windows(Dataset):
    def __init__(self,data,origins):
        self.x=data['past_features'];self.fc=data['future_calendar'];self.y=data['target_z'];self.ids=np.asarray(origins)
        self.shift168=np.arange(168);self.shift_past=np.arange(-168,0)
    def __len__(self):return len(self.ids)
    def __getitem__(self,i):
        k=int(self.ids[i]); return (torch.from_numpy(self.x[k-168:k]),
               torch.from_numpy(self.fc[k:k+168]),
               torch.from_numpy(self.y[k:k+168]))


class Encoder(nn.Module):
    def __init__(self,kind,hidden=48,dropout=.1):
        super().__init__(); self.kind=kind;self.hidden=hidden
        if kind in ('RNN','LSTM','GRU','BiLSTM'):
            cl={'RNN':nn.RNN,'LSTM':nn.LSTM,'GRU':nn.GRU,'BiLSTM':nn.LSTM}[kind]
            self.layers=cl(32,hidden,batch_first=True,bidirectional=kind=='BiLSTM')
            self.output_size=hidden*(2 if kind=='BiLSTM' else 1)
        elif kind=='TCN':
            self.blocks=nn.ModuleList();cin=32
            for d in [1,2,4,8,16,32,64]:
                self.blocks.append(CausalBlock(cin,hidden,kernel=3,dilation=d,dropout=dropout))
                cin=hidden
            self.output_size=hidden
        elif kind=='Transformer':
            self.project=nn.Linear(32,hidden)
            self.patch=nn.Conv1d(hidden,hidden,4,stride=4)
            enc=nn.TransformerEncoderLayer(d_model=hidden,nhead=4,dim_feedforward=hidden*2,dropout=dropout,batch_first=True,norm_first=False)
            self.transformer=nn.TransformerEncoder(enc,num_layers=2,enable_nested_tensor=False)
            self.output_size=hidden
        else:raise ValueError(kind)
    def forward(self,x):
        if self.kind in ('RNN','LSTM','GRU','BiLSTM'):
            out,_=self.layers(x)
            return out[:,-1]
        if self.kind=='TCN':
            v=x.transpose(1,2)
            for block in self.blocks:v=block(v)
            return v[:,:,-1]
        v=self.project(x).transpose(1,2)
        v=self.patch(v).transpose(1,2)
        pos=position_encoding(v.shape[1],v.shape[2],v.device,v.dtype)
        out=self.transformer(v+pos)
        return out[:,-1]


class CausalBlock(nn.Module):
    def __init__(self,cin,cout,kernel,dilation,dropout=.1):
        super().__init__();self.pad=(kernel-1)*dilation
        self.conv=nn.Conv1d(cin,cout,kernel,dilation=dilation,padding=0)
        self.skip=nn.Conv1d(cin,cout,1) if cin!=cout else nn.Identity()
        self.norm=nn.GroupNorm(1,cout)
        self.drop=nn.Dropout(dropout)
    def forward(self,x):
        y=self.conv(nn.functional.pad(x,(self.pad,0)))
        return torch.relu(self.drop(self.norm(y))+self.skip(x))


def position_encoding(seq,dim,dev,dtype):
    p=torch.arange(seq,device=dev,dtype=dtype)[:,None]
    inv=torch.exp(torch.arange(0,dim,2,device=dev,dtype=dtype)*(-np.log(10000.0)/dim))
    pe=torch.zeros((1,seq,dim),device=dev,dtype=dtype)
    pe[0,:,0::2]=torch.sin(p*inv)
    pe[0,:,1::2]=torch.cos(p*inv)
    return pe


class DirectForecastNet(nn.Module):
    def __init__(self,kind,hidden=48,dropout=.1):
        super().__init__()
        self.encoder=Encoder(kind,hidden,dropout)
        self.leads=torch.arange(1,169).float().reshape(1,168,1)/168
        self.head=nn.Sequential(nn.Linear(self.encoder.output_size+8,64),nn.GELU(),nn.Dropout(dropout),nn.Linear(64,1))
    def forward(self,x,future_calendar):
        z=self.encoder(x)
        b=z.shape[0];t=future_calendar.shape[1]
        lead=torch.arange(1,t+1,device=x.device,dtype=x.dtype).reshape(1,t,1).expand(b,-1,-1)/168
        h=z[:,None,:].expand(-1,t,-1)
        dec=torch.cat([h,future_calendar,lead],dim=-1)
        return x[:,-1,0,None]+self.head(dec).squeeze(-1)


def get_raw_target(data,ids):
    return np.stack([data['target_raw'][k:k+168] for k in ids]).astype('float32')


def forecast_naive(data,ids,kind):
    raw=data['target_raw']
    if kind=='Persistence':return np.repeat(raw[ids-1,None],168,axis=1).astype(np.float32)
    if kind=='SeasonalNaive':return np.stack([raw[k-168:k] for k in ids]).astype(np.float32)
    raise ValueError(kind)


def metrics(truth,pred):
    a=np.asarray(truth,dtype=np.float64).ravel();b=np.asarray(pred,dtype=np.float64).ravel()
    assert len(a)==len(b) and np.isfinite(a).all() and np.isfinite(b).all()
    ae=np.abs(a-b); e=a-b
    denom=np.abs(a).sum()
    return {'MAE':float(ae.mean()),'RMSE':float(np.sqrt(np.mean(e*e))),
            'R2':float(r2_score(a,b)) if np.var(a)>0 else None,
            'WAPE_pct':float(100*ae.sum()/denom) if denom>0 else None,
            'sMAPE_pct':float(np.mean(200*ae/(np.abs(a)+np.abs(b)+1e-8)))}


def score_forecasts(model_name,split,truth,pred):
    records=[]
    for H in HORIZONS:
        for mode,a,b in [('cumulative',truth[:,:H],pred[:,:H]),('exact_lead',truth[:,H-1],pred[:,H-1])]:
            rec={'model':model_name,'split':split,'horizon_hours':H,
                 'evaluation':mode,'origins':len(truth),'evaluated_points':a.size}
            rec.update(metrics(a,b)); records.append(rec)
    return records


def build_xgb_context(data,ids):
    x=data['past_features'];tz=data['target_z'];k=np.asarray(ids,dtype=np.int64)
    # Entire context strictly before each forecast origin.
    last=x[k-1];y24=np.stack([tz[i-24:i] for i in k]);y168=np.stack([tz[i-168:i] for i in k]);
    context=np.column_stack([last,y24.mean(axis=1),y24.std(axis=1),y168.mean(axis=1),y168.std(axis=1),tz[k-24],tz[k-168]])
    assert context.shape==(len(ids),38) and np.isfinite(context).all()
    return context.astype(np.float32)


def sample_xgb_leads(n,seed):
    rng=np.random.default_rng(seed)
    anchors=np.asarray([1,2,3,4,6,8,12,18,24,36,48,72,96,120,144,168],dtype=np.int16)
    random_leads=rng.integers(1,169,size=(n,8),dtype=np.int16)
    return np.column_stack([np.broadcast_to(anchors,(n,len(anchors))),random_leads]).astype(np.int16)


def xgb_matrix(data,ids,leads,context=None):
    k=np.asarray(ids,dtype=np.int64)
    n,m=leads.shape
    if context is None:context=build_xgb_context(data,k)
    indices=k[:,None]+leads.astype(np.int64)-1
    assert np.max(indices)<len(data['target_z']) and np.min(indices)>=0
    return np.concatenate([
        np.broadcast_to(context[:,None,:],(n,m,context.shape[1])).reshape(n*m,-1),
        data['future_calendar'][indices].reshape(n*m,7),
        (leads.astype(np.float32).reshape(-1,1)/168)
    ],axis=1).astype(np.float32)


def predict_xgb(model,data,ids,batch_origins=400):
    predictions=[]
    for off in range(0,len(ids),batch_origins):
        sub=ids[off:off+batch_origins]
        leads=np.broadcast_to(np.arange(1,169,dtype=np.int16),(len(sub),168))
        inp=xgb_matrix(data,sub,leads)
        predictions.append(model.predict(inp).reshape(len(sub),168))
    return np.concatenate(predictions,axis=0)


def fit_xgb(data,origins,config):
    from xgboost import XGBRegressor
    train=origins['train'];val=origins['validation']
    seeds={'train':config['seed']+100,'val':config['seed']+200}
    t0=time.time()
    tr_leads=sample_xgb_leads(len(train),seeds['train'])
    val_leads=sample_xgb_leads(len(val),seeds['val'])
    X=xgb_matrix(data,train,tr_leads); y=data['target_z'][train[:,None]+tr_leads.astype('int64')-1].flatten()
    XV=xgb_matrix(data,val,val_leads); yv=data['target_z'][val[:,None]+val_leads.astype('int64')-1].flatten()
    model=XGBRegressor(n_estimators=config['xgb_trees'],max_depth=5,learning_rate=0.06,
        min_child_weight=4,subsample=.85,colsample_bytree=.85,
        objective='reg:squarederror',tree_method='hist',n_jobs=config['threads'],random_state=config['seed'])
    model.fit(X,y,eval_set=[(XV,yv)],verbose=False)
    return model,{'training_seconds':time.time()-t0,'samples_train':len(y),'samples_val':len(yv),'features':X.shape[1],
      'trees':config['xgb_trees'],'train_anchor_leads':list(np.unique(tr_leads).astype(int))}


def predict_neural(model,data,ids,config,device):
    dl=DataLoader(Windows(data,ids),batch_size=config['batch_size']*2,shuffle=False,num_workers=0)
    out=[]
    model.eval()
    with torch.no_grad():
        for x,fc,_ in dl:
            pred=model(x.to(device),fc.to(device))
            out.append(pred.cpu().numpy())
    return np.vstack(out).astype(np.float32)


def fit_neural(kind,data,origins,params,config,device,checkpoints):
    set_seed(config['seed'])
    model=DirectForecastNet(kind,hidden=config['hidden'],dropout=config['dropout']).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=1e-4)
    train_loader=DataLoader(Windows(data,origins['train']),batch_size=config['batch_size'],shuffle=True,num_workers=0)
    val_loader=DataLoader(Windows(data,origins['validation']),batch_size=config['batch_size']*2,shuffle=False,num_workers=0)
    best=float('inf');bad_epochs=0;best_epoch=-1;state=None;history=[];t0=time.time()
    for epoch in range(1,config['max_epochs']+1):
        model.train();tr_loss=0;n_tr=0
        for x,fc,y in train_loader:
            x=x.to(device);fc=fc.to(device);y=y.to(device)
            optimizer.zero_grad(set_to_none=True)
            yh=model(x,fc)
            loss=nn.functional.smooth_l1_loss(yh,y,beta=1.0)
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.0)
            optimizer.step();tr_loss+=loss.item()*len(x);n_tr+=len(x)
        model.eval();val_loss=0;n_val=0
        with torch.no_grad():
            for x,fc,y in val_loader:
                yh=model(x.to(device),fc.to(device))
                lv=nn.functional.smooth_l1_loss(yh,y.to(device),beta=1.0)
                val_loss+=lv.item()*len(x);n_val+=len(x)
        val_loss/=n_val;tr_loss/=n_tr
        history.append({'model':kind,'epoch':epoch,'train_smoothL1_z':tr_loss,'validation_smoothL1_z':val_loss})
        print(f'[{kind}] epoch={epoch:02d} train={tr_loss:.5f} val={val_loss:.5f}',flush=True)
        if val_loss<best-config['min_delta']:
            best=val_loss;best_epoch=epoch;bad_epochs=0;state=copy.deepcopy(model.state_dict())
        else:
            bad_epochs+=1
            if bad_epochs>=config['patience']:break
    model.load_state_dict(state)
    checkpoint_path=checkpoints/f'{kind}_seed{config["seed"]}.pt'
    torch.save({'model':kind,'state_dict':state,'config':config,'input_features':params['feature_names'],
       'target_train_mean':params['phase2_target_mean_train'],'target_train_std':params['phase2_target_std_train'],
       'best_epoch':best_epoch,'validation_loss_z':best},checkpoint_path)
    fit={'training_seconds':time.time()-t0,'epochs_trained':len(history),'selected_epoch':best_epoch,
         'best_val_smoothL1_z':best,'parameters':sum(p.numel() for p in model.parameters()),
         'checkpoint':str(checkpoint_path.name)}
    return model,fit,history


def output_files(model,split,origins,data,pred,output,rows):
    true=get_raw_target(data,origins)
    assert pred.shape==true.shape==(len(origins),168)
    assert np.isfinite(pred).all()
    rows.extend(score_forecasts(model,split,true,pred))
    np.savez_compressed(output/f'{model}_{split}_forecast_168h.npz',
        origins=origins, timestamp_ns=data['timestamp_epoch_ns'][origins],truth=true,prediction=pred,
        forecast_timestamps_ns=data['timestamp_epoch_ns'][origins[:,None]+np.arange(168)[None,:]])
    # Independent six-lead forecast comparison
    lead_ids=np.asarray(HORIZONS)-1
    p=pd.DataFrame({'model':model,'split':split,'origin':origins,
                    'forecast_origin':pd.to_datetime(data['timestamp_epoch_ns'][origins]).astype(str)})
    for H,ix in zip(HORIZONS,lead_ids):
        p[f'y_true_h{H}']=true[:,ix];p[f'y_pred_h{H}']=pred[:,ix]
    p.to_csv(output/f'{model}_{split}_six_leads.csv',index=False)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',required=True)
    ap.add_argument('--out',required=True)
    ap.add_argument('--max-epochs',type=int,default=12)
    ap.add_argument('--patience',type=int,default=4)
    ap.add_argument('--batch-size',type=int,default=128)
    ap.add_argument('--hidden',type=int,default=48)
    ap.add_argument('--learning-rate',type=float,default=.001)
    ap.add_argument('--dropout',type=float,default=.1)
    ap.add_argument('--xgb-trees',type=int,default=160)
    ap.add_argument('--seed',type=int,default=2026)
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--models',default='Persistence,SeasonalNaive,XGBoost,RNN,LSTM,GRU,BiLSTM,TCN,Transformer')
    ap.add_argument('--device',default='auto')
    ap.add_argument('--min-delta',type=float,default=.0002)
    a=ap.parse_args()
    out=Path(a.out);output=out/'outputs';chk=out/'checkpoints';fig=out/'figures'
    for d in [out,output,chk,fig]:d.mkdir(parents=True,exist_ok=True)
    config={'max_epochs':a.max_epochs,'patience':a.patience,'batch_size':a.batch_size,
      'hidden':a.hidden,'learning_rate':a.learning_rate,'dropout':a.dropout,'xgb_trees':a.xgb_trees,
      'seed':a.seed,'threads':a.threads,'min_delta':a.min_delta}
    set_seed(a.seed);torch.set_num_threads(a.threads)
    device=torch.device('cuda' if (a.device=='auto' and torch.cuda.is_available()) else (a.device if a.device!='auto' else 'cpu'))
    config['device_used']=str(device);config['torch_version']=torch.__version__
    data,origins,params=load_data(a.source)
    (output/'run_config.json').write_text(json.dumps(config,indent=2))
    (output/'origin_and_data_integrity.json').write_text(json.dumps({'input_phase4_sha256':hashlib.sha256((Path(a.source)/'06_tensor_store.npz').read_bytes()).hexdigest(),
      'origins':{k:len(v) for k,v in origins.items()},'target_unit':params['target_unit'],
      'forecast_protocol':'Direct 168-hour sequence, reporting cumulative 1..H and exact lead H on fixed common origins',
      'no_test_selection':True,'device':str(device),'per_seed_runs':1},indent=2))
    model_names=[m.strip() for m in a.models.split(',') if m.strip()]
    assert set(model_names)<=set(MODELS)
    records=[];fits=[];losses=[]
    for name in model_names:
        start=time.time()
        print('\n=== START',name,'===',flush=True)
        if name in ('Persistence','SeasonalNaive'):
            detail={'training_seconds':0,'parameters':0,'epochs_trained':0}
            predicted={sp:forecast_naive(data,ids,name) for sp,ids in origins.items() if sp!='train'}
        elif name=='XGBoost':
            mdl,detail=fit_xgb(data,origins,config)
            mdl.save_model(str(chk/'XGBoost_seed2026.json'))
            detail['checkpoint']='XGBoost_seed2026.json'
            m=params['phase2_target_mean_train'];sd=params['phase2_target_std_train']
            predicted={sp:(predict_xgb(mdl,data,ids)*sd+m).astype(np.float32)
                       for sp,ids in origins.items() if sp!='train'}
        else:
            mdl,detail,history=fit_neural(name,data,origins,params,config,device,chk)
            losses.extend(history)
            m=params['phase2_target_mean_train'];sd=params['phase2_target_std_train']
            predicted={sp:(predict_neural(mdl,data,ids,config,device)*sd+m).astype(np.float32)
                for sp,ids in origins.items() if sp!='train'}
            del mdl
        for sp,pred in predicted.items():
            output_files(name,sp,origins[sp],data,pred,output,records)
        fits.append({'model':name,**detail,'total_wall_seconds':time.time()-start})
        pd.DataFrame(records).to_csv(output/'model_metrics_all.csv',index=False)
        pd.DataFrame(fits).to_csv(output/'model_training_details.csv',index=False)
        if losses:pd.DataFrame(losses).to_csv(output/'training_curves.csv',index=False)
        row=next(r for r in records if r['model']==name and r['split']=='validation' and r['horizon_hours']==168 and r['evaluation']=='cumulative')
        print(f'=== END {name}: validation MAE 168={row["MAE"]:.3f}, seconds={fits[-1]["total_wall_seconds"]:.1f} ===',flush=True)
    # Select on VALIDATION 168-h cumulative MAE, never on test.
    metric_df=pd.DataFrame(records)
    validation=metric_df.query('split == "validation" and horizon_hours == 168 and evaluation == "cumulative"').sort_values('MAE')
    best=str(validation.iloc[0]['model'])
    selected={'winner_validation_168_cumulative_MAE':best,'selection_metric':'Validation 168-hour cumulative MAE',
       'selection_uses_test_labels':False,'eligible_models':model_names,
       'validation_ranking':validation[['model','MAE','RMSE','R2']].to_dict(orient='records')}
    (output/'selection_validation_only.json').write_text(json.dumps(selected,indent=2))
    print('SELECTED BY VALIDATION',best,flush=True)

if __name__=='__main__':main()
