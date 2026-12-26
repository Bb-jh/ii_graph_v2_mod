#!/usr/bin/env python3
"""E1-04b: exploratory root quality control, selection-only. Never reads U3.

Rebuilds E1-04 U1 KMeans candidates deterministically. Adds structural filters,
U2-selection child support, a U1-degree-weighted popularity-only prior, and an
explicit BIC/MDL-inspired per-target penalty. Does NOT re-use U2-evaluation.
This is not a confirmatory test, full degree-preserving null, or final C1 tree.
"""
import argparse, csv, hashlib, json
from pathlib import Path
from collections import defaultdict
import numpy as np
from sklearn.cluster import KMeans

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser()
    for arg in ('data-dir','split-dir','directions-npz','direction-tsv','behavior-npz','root-manifest','output-dir'):
        ap.add_argument('--'+arg,required=True,type=Path)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--min-child-fraction',type=float,default=.05)
    ap.add_argument('--min-child-target-events',type=int,default=100)
    ap.add_argument('--min-child-users',type=int,default=100)
    ap.add_argument('--tau',type=float,default=2.)
    ap.add_argument('--variant',choices=['raw','u1_degree_residual'],default='raw')
    a=ap.parse_args()
    if not 0<a.min_child_fraction<1 or a.tau<=0: ap.error('invalid threshold/tau')
    with open(a.root_manifest,encoding='utf-8') as f: old=json.load(f)
    if old.get('protocol_version')!='recast_e1_root_pilot_v1' or old.get('seed')!=a.seed or old.get('variant')!=a.variant or old.get('tau')!=a.tau:
        raise ValueError('Root manifest seed/variant/tau mismatch')
    with np.load(a.directions_npz,allow_pickle=False) as z:
        ids=z['item_ids'].astype(str); eligible=z['eligible_mask'].astype(bool)
        components=z['components'].astype('float64'); mean=z['mean'].astype('float64')
    with np.load(a.behavior_npz,allow_pickle=False) as z:
        emb=z['item_embeddings'].astype('float64'); degree=z['item_degree_u1'].astype('float64')
    assert emb.shape==(len(ids),components.shape[1]) and degree.shape==(len(ids),)
    selected=[]
    with open(a.direction_tsv,newline='',encoding='utf-8') as f:
        for r in csv.DictReader(f,delimiter='\t'):
            if r['variant']==a.variant and int(r['selected'])==1: selected.append(int(r['direction']))
    selected=sorted(set(selected))
    if selected!=old['selected_directions']: raise ValueError('Direction selection mismatch with E1-04')
    asin_to_idx={}
    with open(a.data_dir/'item_mapping.tsv',newline='',encoding='utf-8') as f:
        for r in csv.DictReader(f,delimiter='\t'):
            asin_to_idx[r['parent_asin']]=int(r['item_id'])
    if len(asin_to_idx)!=len(ids) or any(ids[i]!=asin for asin,i in asin_to_idx.items()):
        raise ValueError('item mapping misaligned')
    u2=set()
    with open(a.split_dir/'user_split.tsv',newline='',encoding='utf-8') as f:
        for r in csv.DictReader(f,delimiter='\t'):
            if r['split']=='U2': u2.add(r['user_id'])
    histories=defaultdict(set)
    with open(a.data_dir/'train.jsonl',encoding='utf-8') as f:
        for line in f:
            if not line.strip():continue
            r=json.loads(line)
            if r['user_id'] in u2:
                i=asin_to_idx[r['parent_asin']]
                if eligible[i]:histories[r['user_id']].add(i)
    histories={u:np.asarray(sorted(v),dtype=np.int32) for u,v in histories.items() if len(v)>=2}
    users=sorted(histories)
    rng=np.random.default_rng(a.seed)
    users=[users[i] for i in rng.permutation(len(users))]
    selection_users=users[:int(len(users)*.5)]
    # Match E1-04 selection views EXACTLY.
    rng=np.random.default_rng(a.seed+11)
    contexts=[]; targets=[]; owners=[]
    for u in selection_users:
        perm=rng.permutation(histories[u]); n=max(1,len(perm)//2)
        ctx,tgt=perm[:n],perm[n:]
        if not len(tgt):continue
        owner=len(contexts); contexts.append(ctx)
        targets.extend(tgt.tolist()); owners.extend([owner]*len(tgt))
    targets=np.asarray(targets,dtype=np.int32); owners=np.asarray(owners,dtype=np.int32)
    if len(targets)!=old['selection_target_events']:raise ValueError('U2-selection target count mismatch')
    projected=(emb-mean)@components[selected].T
    train_x=projected[eligible]
    sd=np.maximum(train_x.std(axis=0),1e-10)
    train_x=(train_x-train_x.mean(axis=0))/sd
    out=a.output_dir; out.mkdir(parents=True,exist_ok=True)
    rows=[]; artifacts={}
    for k in map(int,old['candidate_k']):
        km=KMeans(n_clusters=k,random_state=a.seed,n_init=10,max_iter=300)
        fit=km.fit_predict(train_x)
        labels=np.full(len(ids),-1,dtype=np.int16);labels[eligible]=fit
        sizes=np.bincount(fit,minlength=k)
        if sizes.tolist()!=old['candidates'][str(k)]['sizes']:
            raise ValueError(f'k={k}: reconstructed cluster sizes differ from E1-04')
        target_labels=labels[targets]
        target_events=np.bincount(target_labels,minlength=k)
        user_support=np.zeros(k,dtype=np.int32)
        for ctx in contexts:
            user_support[np.unique(labels[ctx])]+=1
        # target-side unique users are the relevant predictive support
        target_user_support=np.zeros(k,dtype=np.int32)
        for u in range(len(contexts)):
            target_user_support[np.unique(target_labels[owners==u])]+=1
        prior=(target_events+1.)/(len(targets)+k) # original E1-04 prior
        counts=np.zeros((len(contexts),k),dtype=np.float64)
        for u,ctx in enumerate(contexts):counts[u]=np.bincount(labels[ctx],minlength=k)
        probs=(counts+a.tau*prior)/(counts.sum(axis=1,keepdims=True)+a.tau)
        ce_hist=float(-np.log(np.maximum(probs[owners,target_labels],1e-12)).mean())
        ce_prior=float(-np.log(np.maximum(prior[target_labels],1e-12)).mean())
        gain=ce_prior-ce_hist
        if abs(gain-old['candidates'][str(k)]['selection_gain_nats'])>1e-8:
            raise ValueError(f'k={k}: gain mismatch: {gain} vs old manifest')
        # U1 degree weighted child mass: fixed, no U2 target fit.
        pop_counts=np.bincount(labels[eligible],weights=degree[eligible],minlength=k)
        pop_prior=(pop_counts+1.)/(pop_counts.sum()+k)
        ce_pop=float(-np.log(np.maximum(pop_prior[target_labels],1e-12)).mean())
        gain_over_pop=ce_pop-ce_hist
        # BIC-like penalty for (k-1) prior parameters, per target event.
        # NOT a full code-length for the KMeans tree or conditional predictor.
        penalty=(k-1)*np.log(len(targets))/(2*len(targets))
        mdl_proxy=gain-penalty
        frac=sizes/eligible.sum()
        structure=bool(np.all(frac>=a.min_child_fraction))
        support=bool(np.all(target_events>=a.min_child_target_events) and np.all(target_user_support>=a.min_child_users))
        positive=bool(gain>0 and gain_over_pop>0 and mdl_proxy>0)
        # Use previous selection maxT p without re-testing, same preselected candidate family.
        pval=float(old['candidates'][str(k)]['selection_maxT_p'])
        pass_all=structure and support and positive and pval<=.05
        row=dict(k=k,cluster_sizes=','.join(map(str,sizes)),min_child_fraction=float(frac.min()),
                 target_events=','.join(map(str,target_events)),target_users=','.join(map(str,target_user_support)),
                 selection_gain_nats=gain,selection_gain_over_u1_popularity_nats=gain_over_pop,
                 u1_popularity_ce_nats=ce_pop,selection_maxT_p=pval,
                 bic_proxy_penalty_nats=penalty,mdl_proxy_gain_nats=mdl_proxy,
                 structure_pass=int(structure),support_pass=int(support),score_pass=int(positive),pass_all=int(pass_all))
        rows.append(row);artifacts[k]=labels
        print(f'k={k} min_fraction={frac.min():.4f} gain={gain:.5f} over_pop={gain_over_pop:.5f} pass={pass_all}',flush=True)
    passed=[r for r in rows if r['pass_all']]
    chosen=max(passed,key=lambda r:(r['mdl_proxy_gain_nats'],-r['k']))['k'] if passed else None
    table=out/'root_quality_candidates.tsv'
    with table.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
    artifact=out/'root_quality_candidate.npz'
    if chosen is not None:
        np.savez_compressed(artifact,item_ids=ids,eligible_mask=eligible,labels=artifacts[chosen],k=np.int16(chosen),selected_directions=np.asarray(selected,dtype=np.int16))
    paths=[a.data_dir/'train.jsonl',a.data_dir/'item_mapping.tsv',a.split_dir/'user_split.tsv',a.directions_npz,a.direction_tsv,a.behavior_npz,a.root_manifest]
    report=dict(protocol_version='recast_e1_root_quality_pilot_v1',complete=True,seed=a.seed,
        thresholds=dict(min_child_fraction=a.min_child_fraction,min_child_target_events=a.min_child_target_events,min_child_users=a.min_child_users),
        selection_users=len(contexts),selection_target_events=len(targets),candidate_k=list(map(int,old['candidate_k'])),
        chosen_k=chosen,chosen_is_exploratory=True,selection_only=True,
        candidates={str(r['k']):r for r in rows},inputs_sha256={str(p):sha(p) for p in paths},
        table_sha256=sha(table),artifact_sha256=sha(artifact) if chosen is not None else None,
        limitations=['U2-selection already screened directions; reused p-values are exploratory.',
                     'U2-evaluation was inspected in earlier E1-04; deliberately NOT accessed here.',
                     'U1 degree-weighted child prior is a popularity-only baseline, not a conditional popularity predictor.',
                     'BIC-inspired penalty accounts only for k-1 prior parameters, not KMeans centers, directions, or tree complexity.',
                     'No full bipartite degree-preserving null, no cold-item validation, no node-local recursion.',
                     'U3 never loaded.'])
    (out/'root_quality_manifest.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(chosen_k=chosen,passed_k=[r['k'] for r in passed],table=str(table),manifest=str(out/'root_quality_manifest.json')),indent=2))
if __name__=='__main__':main()
