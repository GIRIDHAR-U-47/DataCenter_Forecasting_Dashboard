"""Phase 6: TCN-BiLSTM-horizon-conditioned Temporal Attention multi-horizon forecasting.

Inputs are frozen Phase 4 tensors; identical evaluation origins as Phase 5.
Training is selected by validation SmoothL1, while validation cumulative 168-h MAE is also reported.
No future target/measurement covariates enter the model. No optimization/XAI claims.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, os, random, time
from pathlib import Path
import numpy as np, pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader

HORIZONS=[1,6,12,24,48,168]


def seed_everything(seed:int):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False


def load_phase4(root):
    root=Path(root)
    z=np.load(root/'06_tensor_store.npz',allow_pickle=False)
    idx=np.load(root/'07_window_origin_indices.npz',allow_pickle=False)
    meta=json.loads((root/'04_feature_scalers.json').read_text())
    arr={k:z[k] for k in z.files}
    origins={sp:idx[f'common_{sp}_h168'] for sp in ('train','validation','test')}
    assert arr['past_features'].shape==(8736,32)
    assert arr['future_calendar'].shape==(8736,7)
    assert all(np.isfinite(arr['past_features'][k-168:k]).all() for sp in origins for k in origins[sp][::100])
    assert all(min(v)>=336 and max(v)+168<=8736 for v in origins.values())
    assert max(origins['train'])+167<min(origins['validation'])
    assert max(origins['validation'])+167<min(origins['test'])
    for sp in origins:
        for h in HORIZONS:assert np.array_equal(idx[f'common_{sp}_h{h}'],origins[sp])
    return arr,origins,meta

class Windows(Dataset):
    def __init__(self,arr,origins):
        self.arr=arr;self.origins=np.asarray(origins,dtype=np.int64)
    def __len__(self):return len(self.origins)
    def __getitem__(self,i):
        k=int(self.origins[i]);a=self.arr
        return (torch.from_numpy(a['past_features'][k-168:k]),
                torch.from_numpy(a['future_calendar'][k:k+168]),
                torch.from_numpy(a['target_z'][k:k+168]))

class ResidualCausalConv(nn.Module):
    def __init__(self,ci,co,kernel,dilation,dropout):
        super().__init__()
        self.pad=(kernel-1)*dilation
        self.conv=nn.Conv1d(ci,co,kernel_size=kernel,dilation=dilation)
        self.skip=nn.Conv1d(ci,co,1) if ci!=co else nn.Identity()
        self.norm=nn.LayerNorm(co)
        self.drop=nn.Dropout(dropout)
    def forward(self,x):
        y=self.conv(nn.functional.pad(x,(self.pad,0)))
        return self.drop(nn.functional.gelu(self.norm((y+self.skip(x)).transpose(1,2)).transpose(1,2)))

class TCNBiLSTMAttention(nn.Module):
    """Direct 168-output forecaster with horizon-conditioned dot-product historical attention.
    Input:  B x 168 x 32  (only observations < forecast origin)
    Known-ahead: B x 168 x 7  (deterministic calendar only)
    Output: B x 168, standardized training target units.
    """
    def __init__(self,in_channels=32,calendar_channels=7,tcn_channels=24,
                 lstm_hidden=24,attention_dim=24,kernel_size=3,
                 dilations=(1,2,4,8,16,32),dropout=.1):
        super().__init__();self.dropout_rate=dropout
        self.tcn=nn.ModuleList();ci=in_channels
        for d in dilations:
            self.tcn.append(ResidualCausalConv(ci,tcn_channels,kernel_size,d,dropout));ci=tcn_channels
        self.bilstm=nn.LSTM(tcn_channels,lstm_hidden,batch_first=True,bidirectional=True)
        d=lstm_hidden*2
        self.key=nn.Linear(d,attention_dim)
        self.val=nn.Linear(d,d)
        self.query=nn.Sequential(nn.Linear(calendar_channels+1,attention_dim),nn.Tanh())
        self.head=nn.Sequential(nn.Linear(d+d+calendar_channels+1,64),nn.GELU(),
                                nn.Dropout(dropout),nn.Linear(64,1))
        self.attention_dim=attention_dim
    def forward(self,x,calendar,return_attention=False):
        if x.ndim!=3 or x.shape[1:]!=(168,32):raise ValueError('x must have [B,168,32] shape')
        if calendar.ndim!=3 or calendar.shape[1:]!=(168,7):raise ValueError('calendar must have [B,168,7] shape')
        a=x.transpose(1,2)
        for layer in self.tcn:a=layer(a)
        observed,_=self.bilstm(a.transpose(1,2)) # all historical positions only
        batch=observed.shape[0]
        lead=torch.arange(1,169,device=x.device,dtype=x.dtype).reshape(1,168,1).expand(batch,-1,-1)/168
        future=torch.cat([calendar,lead],dim=-1)
        q=self.query(future)
        k=self.key(observed)
        scores=torch.bmm(q,k.transpose(1,2))/(self.attention_dim**.5)
        weights=torch.softmax(scores,dim=-1)  # [batch, future lead, historical hour]
        context=torch.bmm(weights,self.val(observed))
        latest=observed[:,-1:,:].expand(-1,168,-1)
        decode=torch.cat([context,latest,future],dim=-1)
        output=x[:,-1,0,None]+self.head(decode).squeeze(-1)
        if return_attention:return output,weights
        return output


def metrics(y,p):
    a=np.asarray(y,dtype='float64').ravel();b=np.asarray(p,dtype='float64').ravel()
    assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    ae=np.abs(a-b);den=np.abs(a).sum();e=a-b
    r2=None if np.var(a)==0 else float(1-(e**2).sum()/((a-a.mean())**2).sum())
    return {'MAE':float(ae.mean()),'RMSE':float(np.sqrt((e**2).mean())),
            'R2':r2,'WAPE_pct':float(100*ae.sum()/den) if den>0 else None,
            'sMAPE_pct':float((200*ae/(np.abs(a)+np.abs(b)+1e-8)).mean())}

def evaluate_grid(model_name,split,y,p):
    res=[]
    for h in HORIZONS:
        for mode in ('cumulative','exact_lead'):
            a=y[:,:h] if mode=='cumulative' else y[:,h-1]
            b=p[:,:h] if mode=='cumulative' else p[:,h-1]
            res.append(dict(model=model_name,split=split,horizon_hours=h,evaluation=mode,
                            origins=len(y),evaluated_points=a.size,**metrics(a,b)))
    return res

def infer(model,arr,origins,device,batch_size=128,return_attention=False):
    dl=DataLoader(Windows(arr,origins),batch_size=batch_size,shuffle=False,num_workers=0)
    raw=[];attention=[]
    model.eval()
    with torch.inference_mode():
        for x,cal,_ in dl:
            if return_attention: y,att=model(x.to(device),cal.to(device),True);attention.append(att.cpu().numpy())
            else:y=model(x.to(device),cal.to(device))
            raw.append(y.cpu().numpy())
    pred=np.vstack(raw)
    if return_attention:return pred,np.concatenate(attention)
    return pred

def fit(model,arr,origins,device,cfg):
    train=DataLoader(Windows(arr,origins['train']),batch_size=cfg['batch_size'],shuffle=True,num_workers=0)
    val=DataLoader(Windows(arr,origins['validation']),batch_size=cfg['batch_size']*2,shuffle=False,num_workers=0)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=1e-4)
    best=float('inf');best_epoch=0;best_state=None;wait=0;history=[];t0=time.monotonic()
    for epoch in range(1,cfg['max_epochs']+1):
        model.train();train_sum=0;train_count=0
        for x,fc,y in train:
            x=x.to(device);fc=fc.to(device);y=y.to(device)
            opt.zero_grad(set_to_none=True)
            pred=model(x,fc)
            loss=nn.functional.smooth_l1_loss(pred,y,beta=1.)
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
            train_sum+=loss.item()*len(x);train_count+=len(x)
        model.eval();val_sum=0;val_count=0
        with torch.inference_mode():
            for x,fc,y in val:
                pred=model(x.to(device),fc.to(device))
                loss=nn.functional.smooth_l1_loss(pred,y.to(device),beta=1.)
                val_sum+=loss.item()*len(x);val_count+=len(x)
        tr=train_sum/train_count;vl=val_sum/val_count
        history.append({'epoch':epoch,'training_smoothL1_z':tr,'validation_smoothL1_z':vl,'elapsed_seconds':time.monotonic()-t0})
        print(f'Epoch {epoch:02d} | train loss {tr:.6f} | validation loss {vl:.6f} | {history[-1]["elapsed_seconds"]:.1f}s elapsed',flush=True)
        if vl<best-cfg['min_delta']:
            best=vl;best_epoch=epoch;best_state=copy.deepcopy(model.state_dict());wait=0
        else:
            wait+=1
            if wait>=cfg['patience']:
                print(f'Early stopping at epoch {epoch}; best epoch={best_epoch}',flush=True);break
    assert best_state is not None
    model.load_state_dict(best_state)
    return model,history,{'best_epoch':best_epoch,'best_validation_smoothL1_z':best,
                          'epochs_trained':len(history),'training_seconds':time.monotonic()-t0,
                          'parameters':sum(p.numel() for p in model.parameters())}


def save_forecasts(out,modelname,sp,ids,arr,forecast):
    true=np.stack([arr['target_raw'][k:k+168] for k in ids]).astype(np.float32)
    ts=arr['timestamp_epoch_ns']
    assert true.shape==forecast.shape==(len(ids),168) and np.isfinite(forecast).all()
    np.savez_compressed(out/f'{modelname}_{sp}_forecast_168h.npz',origins=ids,
                        timestamp_ns=ts[ids],truth=true,prediction=forecast,
                        forecast_timestamps_ns=ts[ids[:,None]+np.arange(168)[None,:]])
    sample=pd.DataFrame({'origin':ids,'origin_timestamp':pd.to_datetime(ts[ids]).astype(str)})
    for h in HORIZONS:
        sample[f'y_true_h{h}']=true[:,h-1];sample[f'y_pred_h{h}']=forecast[:,h-1]
    sample.to_csv(out/f'{modelname}_{sp}_six_leads.csv',index=False)
    return true

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',default='inputs');ap.add_argument('--out',default='.')
    ap.add_argument('--max-epochs',type=int,default=15);ap.add_argument('--patience',type=int,default=5)
    ap.add_argument('--batch-size',type=int,default=128);ap.add_argument('--learning-rate',type=float,default=.001)
    ap.add_argument('--tcn-channels',type=int,default=24);ap.add_argument('--lstm-hidden',type=int,default=24)
    ap.add_argument('--attention-dim',type=int,default=24);ap.add_argument('--dropout',type=float,default=.1)
    ap.add_argument('--seed',type=int,default=2026);ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');ap.add_argument('--min-delta',type=float,default=.0002)
    a=ap.parse_args(); out=Path(a.out);os.makedirs(out/'outputs',exist_ok=True);os.makedirs(out/'checkpoints',exist_ok=True)
    torch.set_num_threads(a.threads);seed_everything(a.seed)
    device=torch.device('cuda' if (a.device=='auto' and torch.cuda.is_available()) else (a.device if a.device!='auto' else 'cpu'))
    arr,origins,scalers=load_phase4(a.source)
    cfg=dict(max_epochs=a.max_epochs,patience=a.patience,batch_size=a.batch_size,
             learning_rate=a.learning_rate,tcn_channels=a.tcn_channels,lstm_hidden=a.lstm_hidden,
             attention_dim=a.attention_dim,dropout=a.dropout,seed=a.seed,threads=a.threads,
             device=str(device),torch_version=torch.__version__,min_delta=a.min_delta,
             feature_count=32,history=168,output_leads=168,future_covariates=7,
             train_count=len(origins['train']),validation_count=len(origins['validation']),test_count=len(origins['test']),
             phase4_tensor_sha256=hashlib.sha256((Path(a.source)/'06_tensor_store.npz').read_bytes()).hexdigest())
    (out/'outputs'/'run_config.json').write_text(json.dumps(cfg,indent=2))
    model=TCNBiLSTMAttention(tcn_channels=a.tcn_channels,lstm_hidden=a.lstm_hidden,
                             attention_dim=a.attention_dim,dropout=a.dropout).to(device)
    model,history,details=fit(model,arr,origins,device,cfg)
    (out/'outputs'/'training_details.json').write_text(json.dumps(details,indent=2))
    pd.DataFrame(history).to_csv(out/'outputs'/'training_curve.csv',index=False)
    torch.save({'model_name':'TCNBiLSTMAttention','state_dict':model.state_dict(),
                'model_config':{k:cfg[k] for k in ('tcn_channels','lstm_hidden','attention_dim','dropout')},
                'run_config':cfg,'selected_epoch':details['best_epoch'],
                'target_train_mean':scalers['phase2_target_mean_train'],
                'target_train_std':scalers['phase2_target_std_train'],
                'feature_names':scalers['feature_names']},out/'checkpoints'/f'TCNBiLSTMAttention_seed{a.seed}.pt')
    mean=float(scalers['phase2_target_mean_train']);std=float(scalers['phase2_target_std_train'])
    all_rows=[]
    for sp in ('validation','test'):
        ids=origins[sp];pred_z=infer(model,arr,ids,device,batch_size=a.batch_size*2)
        pred=(pred_z*std+mean).astype(np.float32)
        truth=save_forecasts(out/'outputs','TCNBiLSTMAttention',sp,ids,arr,pred)
        all_rows+=evaluate_grid('TCNBiLSTMAttention',sp,truth,pred)
    pd.DataFrame(all_rows).to_csv(out/'outputs'/'model_metrics_all.csv',index=False)
    # Attention weights for representative validation origins only; attention weights != causal explanations.
    # Avoid using test examples to select modeling/training settings.
    sample_ids=origins['validation'][[0,len(origins['validation'])//2,len(origins['validation'])-1]]
    _,attention=infer(model,arr,sample_ids,device,batch_size=3,return_attention=True)
    np.savez_compressed(out/'outputs'/'validation_attention_examples.npz',origins=sample_ids,
                        weights=attention.astype('float32'),horizons=np.asarray(HORIZONS))
    # independently recheck saved forecasts & numeric metrics
    for sp in ('validation','test'):
        z=np.load(out/'outputs'/f'TCNBiLSTMAttention_{sp}_forecast_168h.npz')
        computed=metrics(z['truth'],z['prediction'])
        record=next(r for r in all_rows if r['split']==sp and r['horizon_hours']==168 and r['evaluation']=='cumulative')
        assert all(abs(computed[k]-record[k])<1e-10 for k in ('MAE','RMSE','R2','WAPE_pct','sMAPE_pct'))
        assert np.array_equal(z['origins'],origins[sp]);assert z['prediction'].shape==(len(origins[sp]),168)
    print('COMPLETE. Validation/test metrics:',flush=True)
    for sp in ('validation','test'):
        rec=next(r for r in all_rows if r['split']==sp and r['horizon_hours']==168 and r['evaluation']=='cumulative')
        print(sp,{k:round(rec[k],4) for k in ('MAE','RMSE','R2','WAPE_pct','sMAPE_pct')},flush=True)

if __name__=='__main__':main()
