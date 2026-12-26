#!/usr/bin/env python3
"""RECAST E1-01: U1-only degree-normalized SVD and leave-self-out behavior contexts.
Portable: paths are CLI arguments. U2/U3 interactions are never loaded.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD


def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data-dir',type=Path,required=True)
    ap.add_argument('--split-dir',type=Path,required=True)
    ap.add_argument('--output-dir',type=Path,required=True)
    ap.add_argument('--rank',type=int,default=64)
    ap.add_argument('--seed',type=int,default=42)
    args=ap.parse_args()
    data=args.data_dir; split=args.split_dir; out=args.output_dir
    if args.rank<2: ap.error('rank must be >=2')
    out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((split/'split_manifest.json').read_text())
    if manifest['seed']!=args.seed: raise ValueError('Seed differs from split manifest')
    for name in ['train.jsonl','item_mapping.tsv']:
        if digest(data/name)!=manifest['source_sha256'][name]:
            raise ValueError(f'Source checksum mismatch: {name}')
    users=[]
    with (split/'user_split.tsv').open(newline='') as f:
        for row in csv.DictReader(f,delimiter='\t'):
            if row['split']=='U1':users.append(row['user_id'])
    uidx={u:i for i,u in enumerate(users)}
    if len(uidx)!=len(users):raise ValueError('Duplicate U1 user')
    asins={}
    with (data/'item_mapping.tsv').open(newline='') as f:
        for row in csv.DictReader(f,delimiter='\t'):
            asins[row['parent_asin']]=int(row['item_id'])
    nitems=len(asins)
    if sorted(asins.values())!=list(range(nitems)):raise ValueError('Noncontiguous item ids')
    rows=[];cols=[]
    with (data/'train.jsonl').open() as f:
        for line in f:
            if not line.strip():continue
            e=json.loads(line)
            u=uidx.get(e['user_id'])
            if u is not None:
                rows.append(u);cols.append(asins[e['parent_asin']])
    A=sparse.coo_matrix((np.ones(len(rows),dtype=np.float32),(rows,cols)),shape=(len(users),nitems)).tocsr()
    A.sum_duplicates()
    if np.any(A.data>1):raise ValueError('Duplicate U1 interactions')
    du=np.asarray(A.sum(axis=1)).ravel()
    di=np.asarray(A.sum(axis=0)).ravel()
    norm_u=np.zeros_like(du);norm_i=np.zeros_like(di)
    norm_u[du>0]=1/np.sqrt(du[du>0]);norm_i[di>0]=1/np.sqrt(di[di>0])
    B=sparse.diags(norm_u)@A@sparse.diags(norm_i)
    rank=min(args.rank,min(B.shape)-1)
    svd=TruncatedSVD(n_components=rank,n_iter=7,random_state=args.seed)
    svd.fit(B)
    # Item embedding V Sigma; zero-degree items have no behavior embedding.
    s=(svd.components_.T*svd.singular_values_).astype(np.float32)
    s[di==0]=0
    # For each (u,i), average embeddings of other items in that user's U1 history.
    user_sum=np.asarray(A@s,dtype=np.float32)
    context=np.zeros_like(s)
    support=np.zeros(nitems,dtype=np.int32)
    # COO traverses only observed U1 interactions; no dense item-item graph.
    coo=A.tocoo()
    valid=du[coo.row]>1
    rr=coo.row[valid];cc=coo.col[valid]
    contributions=(user_sum[rr]-s[cc])/(du[rr,None]-1)
    np.add.at(context,cc,contributions)
    np.add.at(support,cc,1)
    observed=support>0
    context[observed]/=support[observed,None]
    np.savez_compressed(out/'behavior_u1.npz',item_embeddings=s,context_u1=context,
        item_degree_u1=di.astype(np.int32),context_support_u1=support,
        singular_values=svd.singular_values_.astype(np.float32))
    summary={'protocol_version':'recast_e1_u1_behavior_v1','seed':args.seed,
        'rank_requested':args.rank,'rank_actual':rank,'users_u1':len(users),
        'events_u1':int(A.nnz),'items':nitems,
        'items_with_u1':int(np.count_nonzero(di)),
        'items_with_context':int(observed.sum()),
        'items_without_context':int((~observed).sum()),
        'explained_variance_ratio_sum':float(svd.explained_variance_ratio_.sum()),
        'input_sha256':{'user_split.tsv':digest(split/'user_split.tsv'),
            'train.jsonl':digest(data/'train.jsonl'),'item_mapping.tsv':digest(data/'item_mapping.tsv')},
        'artifact_sha256':digest(out/'behavior_u1.npz'),
        'definition':{'matrix':'D_user^-1/2 A_U1 D_item^-1/2',
            'item_embedding':'V Sigma from truncated SVD',
            'context':'mean over U1 users interacting with item i of mean s_j over other items j in user history',
            'unsupported_items':'zero vectors with explicit support=0'},
        'note':'Only U1 events are used; no U2/U3 data loaded. This is a frozen candidate representation, not validated C1.'}
    (out/'behavior_manifest.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({k:summary[k] for k in ['rank_actual','users_u1','events_u1','items_with_u1','items_with_context','items_without_context','explained_variance_ratio_sum']},indent=2))
    print('Wrote behavior_u1.npz and behavior_manifest.json')

if __name__=='__main__':main()
