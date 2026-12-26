#!/usr/bin/env python3
"""E1-03a: candidate PCA directions from item-level OOF content predictions.
No U2/U3 data are loaded. This does NOT establish collaborative validity.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--content-npz',required=True)
    p.add_argument('--output-dir',required=True)
    p.add_argument('--source',choices=['mlp','ridge'],default='mlp')
    p.add_argument('--n-directions',type=int,default=32)
    args=p.parse_args()
    src=Path(args.content_npz); out=Path(args.output_dir)
    if not src.is_file(): p.error(f'Input not found: {src}')
    if args.n_directions<1: p.error('--n-directions must be positive')
    with np.load(src,allow_pickle=False) as z:
        required={'item_ids','eligible_mask','evaluated_mask','fold_id',f'prediction_{args.source}'}
        if not required.issubset(z.files): p.error(f'Missing NPZ keys: {sorted(required-set(z.files))}')
        ids=z['item_ids']; eligible=z['eligible_mask']; evaluated=z['evaluated_mask']; folds=z['fold_id']; pred=z[f'prediction_{args.source}']
    if pred.ndim!=2 or len(ids)!=len(pred) or eligible.shape!=(len(ids),) or evaluated.shape!=(len(ids),):
        p.error('Shape mismatch in input arrays')
    mask=eligible & evaluated
    if not np.array_equal(mask,eligible): p.error('Some eligible items are not evaluated; full OOF required')
    if np.any(folds[mask]<0): p.error('Invalid fold IDs for evaluated items')
    X=pred[mask].astype(np.float64)
    if not np.isfinite(X).all(): p.error('Nonfinite OOF predictions')
    n,d=X.shape; k=min(args.n_directions,d,n-1)
    mean=X.mean(axis=0)
    centered=X-mean
    _,singular,vt=np.linalg.svd(centered,full_matrices=False)
    components=vt[:k].copy()
    # Deterministic orientation: largest absolute loading positive.
    for i in range(k):
        j=np.argmax(np.abs(components[i]))
        if components[i,j]<0: components[i]*=-1
    projected=(pred.astype(np.float64)-mean)@components.T
    projected[~mask]=0.0  # unsupported items are not assigned validated scores
    total=float(np.sum(singular**2))
    ratios=(singular[:k]**2/total) if total>0 else np.zeros(k)
    out.mkdir(parents=True,exist_ok=True)
    dst=out/'direction_candidates_e1.npz'
    np.savez_compressed(dst,item_ids=ids,eligible_mask=eligible,evaluated_mask=evaluated,
                        fold_id=folds,source=args.source,mean=mean.astype(np.float32),
                        components=components.astype(np.float32),
                        projected=projected.astype(np.float32),
                        explained_variance_ratio=ratios.astype(np.float32))
    manifest={'protocol_version':'recast_e1_direction_candidates_v1',
              'source':args.source,'items_total':int(len(ids)),'items_eligible':int(n),
              'embedding_dim':int(d),'directions':int(k),
              'explained_variance_ratio_sum':float(ratios.sum()),
              'input_sha256':sha256(src),'artifact_sha256':sha256(dst),
              'warning':'Global candidate PCA only; no U2/U3 used. Directions are NOT validated. Node-local PCA must be refit after parent membership is defined. OOF predictions were built from a transductive U1 teacher.'}
    (out/'direction_candidates_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest,indent=2))

if __name__=='__main__': main()
