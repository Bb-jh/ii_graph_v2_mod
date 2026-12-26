#!/usr/bin/env python3
"""RECAST E1-02: portable item-level OOF content -> U1 behavior-context prediction.

Example: python predict_content_e1.py --data-dir ... --behavior-npz ... --output-dir ...
No machine-specific paths. Does not touch U2/U3 interactions.
"""
import argparse
import csv
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read_ids(path):
    with open(path, newline='') as f:
        r = csv.DictReader(f, delimiter='\t')
        if r.fieldnames is None:
            raise ValueError('Empty item_mapping.tsv')
        names = r.fieldnames
        asin_col = next((c for c in ('parent_asin','asin','item_asin') if c in names), None)
        id_col = next((c for c in ('item_id','item_idx','item_index') if c in names), None)
        if asin_col is None or id_col is None:
            raise ValueError(f'Expected ASIN and item ID columns; got {names}')
        pairs = [(int(row[id_col]), row[asin_col]) for row in r]
    if len(set(i for i,_ in pairs)) != len(pairs):
        raise ValueError('Duplicate integer item IDs')
    return [a for _,a in sorted(pairs)]


def metrics(y, pred, prior):
    mse = float(np.mean((y-pred)**2))
    base = float(np.mean((y-prior)**2))
    return {'mse': mse, 'prior_mse': base, 'normalized_gain': float(1-mse/base) if base>0 else None}


class MLP(nn.Module):
    def __init__(self, din, dout, hidden, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(din,hidden),nn.ReLU(),nn.Dropout(dropout),
                                 nn.Linear(hidden,hidden//2),nn.ReLU(),nn.Dropout(dropout),
                                 nn.Linear(hidden//2,dout))
    def forward(self,x): return self.net(x)


def fit_mlp(xtr, ytr, xval, yval, args, device, seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    model = MLP(xtr.shape[1], ytr.shape[1], args.hidden, args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    ds = TensorDataset(torch.from_numpy(xtr),torch.from_numpy(ytr))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed),num_workers=0)
    xv=torch.from_numpy(xval).to(device); yv=torch.from_numpy(yval).to(device)
    best=float('inf'); state=None; patience=0; best_epoch=0
    for ep in range(1,args.epochs+1):
        model.train()
        for xb,yb in loader:
            xb=xb.to(device); yb=yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss=((model(xb)-yb)**2).mean()
            loss.backward(); optimizer.step()
        model.eval()
        with torch.no_grad():
            val=float(((model(xv)-yv)**2).mean().item())
        if val < best-args.min_delta:
            best=val; best_epoch=ep; patience=0
            state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:
            patience+=1
            if patience>=args.patience: break
    model.load_state_dict(state)
    return model, best_epoch


def predict(model, x, device, batch=4096):
    model.eval(); outputs=[]
    with torch.no_grad():
        for start in range(0,len(x),batch):
            outputs.append(model(torch.from_numpy(x[start:start+batch]).to(device)).cpu().numpy())
    return np.concatenate(outputs,axis=0)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--behavior-npz',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--folds',type=int,default=5)
    p.add_argument('--ridge-alpha',type=float,default=100.)
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--patience',type=int,default=12)
    p.add_argument('--min-delta',type=float,default=1e-7)
    p.add_argument('--hidden',type=int,default=512)
    p.add_argument('--dropout',type=float,default=0.1)
    p.add_argument('--batch-size',type=int,default=512)
    p.add_argument('--lr',type=float,default=1e-3)
    p.add_argument('--weight-decay',type=float,default=1e-4)
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--smoke',action='store_true',help='Run only one fold; outputs marked incomplete')
    args=p.parse_args()
    if args.folds<2: raise ValueError('folds must be >=2')
    if args.hidden<2: raise ValueError('hidden must be >=2')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device=('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
    if device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    args.output_dir.mkdir(parents=True,exist_ok=True)
    clip_path=args.data_dir/'clip_vit_b32_aligned.npz'
    map_path=args.data_dir/'item_mapping.tsv'
    with np.load(clip_path,allow_pickle=False) as c:
        clip_ids=c['item_ids'].astype(str)
        t=c['text_embeddings'].astype(np.float32)
        im=c['image_embeddings'].astype(np.float32)
        tm=c['text_valid_mask'].astype(bool)
        iv=c['image_valid_mask'].astype(bool)
    with np.load(args.behavior_npz,allow_pickle=False) as b:
        y=b['context_u1'].astype(np.float32)
        support=b['context_support_u1'].astype(np.int64)
    mapped=read_ids(map_path)
    if len(mapped)!=len(clip_ids) or set(mapped)!=set(clip_ids):
        raise ValueError('Mapping and CLIP ASIN sets mismatch')
    pos={a:i for i,a in enumerate(clip_ids)}
    take=np.array([pos[a] for a in mapped],dtype=np.int64)
    t=t[take]; im=im[take]; tm=tm[take]; iv=iv[take]
    if y.shape[0]!=len(mapped): raise ValueError('Behavior rows do not match mapping')
    if not np.isfinite(y).all() or not np.isfinite(t).all() or not np.isfinite(im).all():
        raise ValueError('Nonfinite embeddings/targets')
    t[~tm]=0; im[~iv]=0
    x=np.concatenate([t,im,tm[:,None].astype(np.float32),iv[:,None].astype(np.float32)],axis=1)
    eligible=np.flatnonzero((support>0)&tm)
    if len(eligible)<args.folds: raise ValueError('Too few eligible items')
    print(f'Items={len(mapped)} eligible={len(eligible)} missing_image={int((~iv).sum())} device={device}',flush=True)
    folds=KFold(n_splits=args.folds,shuffle=True,random_state=args.seed)
    oof_ridge=np.full_like(y,np.nan); oof_mlp=np.full_like(y,np.nan)
    oof_prior=np.full_like(y,np.nan); fold_id=np.full(len(mapped),-1,dtype=np.int16)
    results=[]
    for fold,(train_local,test_local) in enumerate(folds.split(eligible)):
        if args.smoke and fold>0: break
        tr=eligible[train_local]; te=eligible[test_local]
        # Inner split only for MLP early stopping. Outer OOF test items never used for fitting/selection.
        rng=np.random.default_rng(args.seed+fold)
        shuffled=rng.permutation(tr)
        nv=max(1,int(round(0.1*len(shuffled))))
        inner_val=shuffled[:nv]; inner_tr=shuffled[nv:]
        scaler=StandardScaler().fit(x[inner_tr]);
        xs_tr=scaler.transform(x[inner_tr]).astype(np.float32)
        xs_val=scaler.transform(x[inner_val]).astype(np.float32)
        xs_te=scaler.transform(x[te]).astype(np.float32)
        # Scale targets only using inner training data to avoid hidden label leakage.
        ym=y[inner_tr].mean(axis=0)
        ys=y[inner_tr].std(axis=0); ys=np.maximum(ys,1e-6)
        model,epoch=fit_mlp(xs_tr,(y[inner_tr]-ym)/ys,xs_val,(y[inner_val]-ym)/ys,
                            args,device,args.seed+fold)
        pred_mlp=predict(model,xs_te,device)*ys+ym
        # Ridge uses full outer training fold, and its own training-only scaler.
        scaler_r=StandardScaler().fit(x[tr]); xr_tr=scaler_r.transform(x[tr]); xr_te=scaler_r.transform(x[te]);
        ridge=Ridge(alpha=args.ridge_alpha).fit(xr_tr,y[tr])
        pred_r=ridge.predict(xr_te).astype(np.float32)
        prior=np.broadcast_to(y[tr].mean(axis=0),y[te].shape).copy()
        oof_ridge[te]=pred_r; oof_mlp[te]=pred_mlp; oof_prior[te]=prior; fold_id[te]=fold
        res={'fold':fold,'train_items':len(tr),'test_items':len(te),'mlp_best_epoch':epoch,
             'ridge':metrics(y[te],pred_r,prior),'mlp':metrics(y[te],pred_mlp,prior)}
        results.append(res)
        print(f"fold={fold} mlp_gain={res['mlp']['normalized_gain']:.5f} ridge_gain={res['ridge']['normalized_gain']:.5f} epoch={epoch}",flush=True)
    evaluated=eligible[fold_id[eligible]>=0]
    aggregate={'ridge':metrics(y[evaluated],oof_ridge[evaluated],oof_prior[evaluated]),
               'mlp':metrics(y[evaluated],oof_mlp[evaluated],oof_prior[evaluated])}
    out_npz=args.output_dir/'content_oof_e1.npz'
    np.savez_compressed(out_npz, item_ids=np.asarray(mapped), eligible_mask=(support>0)&tm,
                        evaluated_mask=fold_id>=0,fold_id=fold_id,
                        prediction_mlp=oof_mlp,prediction_ridge=oof_ridge,
                        prediction_prior=oof_prior)
    summary={'protocol_version':'recast_e1_content_oof_v1','seed':args.seed,'folds_requested':args.folds,
             'folds_completed':len(results),'complete':not args.smoke,
             'items_total':len(mapped),'items_eligible':len(eligible),'items_evaluated':len(evaluated),
             'target':'U1 context, not independent U2 behavioral validation',
             'oof_note':'OOF excludes target item from predictor training; U1 SVD teacher remains transductive',
             'device':device,'model':'MLP and Ridge','hyperparameters':{
                 'hidden':args.hidden,'epochs':args.epochs,'patience':args.patience,'dropout':args.dropout,
                 'ridge_alpha':args.ridge_alpha,'lr':args.lr,'weight_decay':args.weight_decay},
             'aggregate':aggregate,'folds':results,
             'inputs_sha256':{'clip':digest(clip_path),'mapping':digest(map_path),'behavior':digest(args.behavior_npz)},
             'artifact_sha256':digest(out_npz)}
    (args.output_dir/'content_oof_manifest.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({'complete':summary['complete'],'aggregate':aggregate,'artifact':str(out_npz)},indent=2),flush=True)

if __name__=='__main__': main()
