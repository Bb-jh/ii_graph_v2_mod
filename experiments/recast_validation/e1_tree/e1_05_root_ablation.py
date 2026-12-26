#!/usr/bin/env python3
"""E1-05 exploratory ROOT ablation, U1 + U2-selection ONLY.
No U2-evaluation/U3 is loaded. Equal 28D, k=3, shared history split.
Reports target-slot null (NOT full degree-preserving edge swaps).
"""
import argparse, csv, hashlib, json
from pathlib import Path
from collections import defaultdict
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA


def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def score(labels, contexts, targets, owners, prior, tau, shuffled=None):
    y=labels[targets if shuffled is None else shuffled]
    k=len(prior)
    counts=np.stack([np.bincount(labels[c],minlength=k) for c in contexts]).astype(float)
    probs=(counts+tau*prior)/(counts.sum(1,keepdims=True)+tau)
    ce_hist=-np.log(np.maximum(probs[owners,y],1e-12)).mean()
    ce_prior=-np.log(np.maximum(prior[y],1e-12)).mean()
    return float(ce_prior-ce_hist),float(ce_prior),float(ce_hist)


def main():
    ap=argparse.ArgumentParser()
    for name in ['data-dir','split-dir','behavior-npz','content-npz','directions-npz','direction-tsv','root-quality-manifest','output-dir']:
        ap.add_argument('--'+name,required=True,type=Path)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--k',type=int,default=3)
    ap.add_argument('--tau',type=float,default=2.)
    ap.add_argument('--permutations',type=int,default=199)
    ap.add_argument('--min-child-fraction',type=float,default=.05)
    a=ap.parse_args()
    if a.k<2 or a.tau<=0 or a.permutations<19:ap.error('invalid k/tau/permutations')
    with open(a.root_quality_manifest,encoding='utf8') as f:quality=json.load(f)
    if quality.get('chosen_k')!=a.k or quality.get('seed')!=a.seed:
        raise ValueError('k/seed mismatch with E1-04b quality manifest')
    with np.load(a.directions_npz,allow_pickle=False) as f:
        ids=f['item_ids'].astype(str); eligible=f['eligible_mask'].astype(bool)
        components=f['components'].astype(float); mean=f['mean'].astype(float)
    with np.load(a.behavior_npz,allow_pickle=False) as f:
        behavior=f['item_embeddings'].astype(float); degree=f['item_degree_u1'].astype(float)
    with np.load(a.content_npz,allow_pickle=False) as f:
        content_ids=f['item_ids'].astype(str); content_mask=f['eligible_mask'].astype(bool)
    clip_path=a.data_dir/'clip_vit_b32_aligned.npz'
    with np.load(clip_path,allow_pickle=False) as f:
        clip_ids=f['item_ids'].astype(str)
        text=f['text_embeddings'].astype(np.float32)
        image=f['image_embeddings'].astype(np.float32)
        image_valid=f['image_valid_mask'].astype(bool)
    if not (np.array_equal(ids,content_ids) and np.array_equal(ids,clip_ids) and np.array_equal(eligible,content_mask)):
        raise ValueError('NPZ item alignment/eligibility mismatch')
    if behavior.shape!=(len(ids),64) or components.shape[1]!=64:raise ValueError('behavior dimension mismatch')
    mapping={}
    with open(a.data_dir/'item_mapping.tsv',newline='',encoding='utf8') as f:
        for r in csv.DictReader(f,delimiter='\t'):mapping[r['parent_asin']]=int(r['item_id'])
    if len(mapping)!=len(ids) or any(ids[i]!=asin for asin,i in mapping.items()):raise ValueError('mapping mismatch')
    selected=[]
    with open(a.direction_tsv,newline='',encoding='utf8') as f:
        for r in csv.DictReader(f,delimiter='\t'):
            if r['variant']=='raw' and int(r['selected'])==1:selected.append(int(r['direction']))
    selected=sorted(set(selected)); dim=len(selected)
    if dim<2:raise ValueError('too few selected directions')
    u2=set()
    with open(a.split_dir/'user_split.tsv',newline='',encoding='utf8') as f:
        for r in csv.DictReader(f,delimiter='\t'):
            if r['split']=='U2':u2.add(r['user_id'])
    histories=defaultdict(set)
    with open(a.data_dir/'train.jsonl',encoding='utf8') as f:
        for line in f:
            if not line.strip():continue
            r=json.loads(line)
            if r['user_id'] in u2:
                idx=mapping[r['parent_asin']]
                if eligible[idx]:histories[r['user_id']].add(idx)
    histories={u:np.asarray(sorted(v),dtype=np.int32) for u,v in histories.items() if len(v)>=2}
    users=sorted(histories); rng=np.random.default_rng(a.seed)
    users=[users[i] for i in rng.permutation(len(users))]
    selection=users[:int(len(users)*.5)]
    rng=np.random.default_rng(a.seed+11)
    contexts=[]; targets=[]; owners=[]
    for u in selection:
        perm=rng.permutation(histories[u]); n=max(1,len(perm)//2)
        ctx,tgt=perm[:n],perm[n:]
        if not len(tgt):continue
        owner=len(contexts);contexts.append(ctx)
        targets.extend(tgt.tolist());owners.extend([owner]*len(tgt))
    targets=np.asarray(targets,dtype=np.int32);owners=np.asarray(owners,dtype=np.int32)
    if len(targets)!=quality['selection_target_events']:raise ValueError('selection view mismatch')
    # All representations have identical dimension, but their information content differs.
    # PCA fitted only to eligible item features, never to U2 labels or targets.
    rng_features={}
    rng_features['behavior_only']=PCA(n_components=dim,svd_solver='full').fit_transform(behavior[eligible])
    # Mask missing image; append validity indicator before PCA.
    clip=np.concatenate([text,image*image_valid[:,None],image_valid[:,None].astype(np.float32)],axis=1)
    rng_features['content_only']=PCA(n_components=dim,svd_solver='randomized',random_state=a.seed).fit_transform(clip[eligible])
    rng_features['content_predictive']=(behavior[eligible]-mean)@components[selected].T
    rows=[]; output_labels={}; nulls={}
    for name,raw in rng_features.items():
        sd=np.maximum(raw.std(axis=0),1e-10)
        x=(raw-raw.mean(axis=0))/sd
        km=KMeans(n_clusters=a.k,random_state=a.seed,n_init=10,max_iter=300)
        fit=km.fit_predict(x)
        labels=np.full(len(ids),-1,dtype=np.int16);labels[eligible]=fit
        sizes=np.bincount(fit,minlength=a.k)
        prior_counts=np.bincount(labels[targets],minlength=a.k)
        prior=(prior_counts+1)/(len(targets)+a.k)
        gain,ce_prior,ce_hist=score(labels,contexts,targets,owners,prior,a.tau)
        # A fixed U1-degree-weighted prior is a weak popularity baseline.
        pop_mass=np.bincount(labels[eligible],weights=degree[eligible],minlength=a.k)
        pop_prior=(pop_mass+1)/(pop_mass.sum()+a.k)
        ce_pop=float(-np.log(np.maximum(pop_prior[labels[targets]],1e-12)).mean())
        null=np.empty(a.permutations)
        for j in range(a.permutations):
            shuffled=np.random.default_rng(a.seed+10000+j).permutation(targets)
            null[j]=score(labels,contexts,targets,owners,prior,a.tau,shuffled)[0]
        nulls[name]=null
        rows.append(dict(model=name,k=a.k,dimension=dim,cluster_sizes=','.join(map(str,sizes)),
                         min_child_fraction=float(sizes.min()/eligible.sum()),
                         structure_pass=int(sizes.min()/eligible.sum()>=a.min_child_fraction),
                         gain_nats=gain,prior_ce_nats=ce_prior,history_ce_nats=ce_hist,
                         gain_over_u1_degree_prior_nats=ce_pop-ce_hist,
                         null_mean_nats=float(null.mean()),null_std_nats=float(null.std()),
                         null_p=float((1+np.sum(null>=gain))/(a.permutations+1))))
        output_labels[name]=labels
        print(f'{name}: sizes={sizes.tolist()} gain={gain:.6f} null_p={rows[-1]["null_p"]:.4f}',flush=True)
    # Exploratory cross-method maxT, fixed candidate family (not direction/k selection corrected).
    maxnull=np.max(np.stack([nulls[n] for n in rng_features]),axis=0)
    for row in rows:
        row['maxT_p_exploratory']=float((1+np.sum(maxnull>=row['gain_nats']))/(a.permutations+1))
    out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
    tsv=out/'root_ablation_selection.tsv'
    with open(tsv,'w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
    npz=out/'root_ablation_labels.npz'
    np.savez_compressed(npz,item_ids=ids,eligible_mask=eligible,**{n+'_labels':v for n,v in output_labels.items()})
    inputs=[a.data_dir/'train.jsonl',a.data_dir/'item_mapping.tsv',clip_path,
            a.split_dir/'user_split.tsv',a.behavior_npz,a.content_npz,a.directions_npz,
            a.direction_tsv,a.root_quality_manifest]
    manifest=dict(protocol_version='recast_e1_05_root_ablation_selection_pilot_v1',
        exploratory=True,seed=a.seed,k=a.k,dimension=dim,tau=a.tau,
        selection_users=len(selection),selection_target_events=len(targets),
        permutations=a.permutations,results=rows,
        inputs_sha256={str(p):sha(p) for p in inputs},
        table_sha256=sha(tsv),artifact_sha256=sha(npz),
        limitations=[
            'Only U2-selection loaded; U2-evaluation and U3 are never accessed.',
            'U2-selection previously screened directions and k; all significance is exploratory.',
            'All methods have equal dimensionality/k but not equal information content or matched cluster balance.',
            'PCA content baseline uses raw CLIP and missing-image mask; no hyperparameter tuning.',
            'Null shuffles target slots, preserving target-side item frequency and user target counts, not full bipartite degree sequence.',
            'Popularity comparator is a U1-degree-weighted prior, NOT a conditional popularity model.',
            'No node-local recursion, formal MDL, cold-item evaluation, or final C1 proof.'
        ])
    (out/'root_ablation_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'complete':True,'results':rows},indent=2))

if __name__=='__main__':main()
