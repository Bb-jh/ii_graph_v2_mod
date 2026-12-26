#!/usr/bin/env python3
"""E1-05b controlled exploratory root ablation. U1 and U2-selection only.
Constrained Lloyd heuristic, shared min cluster size, U1-trained degree-bin baseline,
paired user bootstrap. Not an exact constrained K-means optimum or confirmatory test.
"""
import argparse,csv,json,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from scipy.special import logsumexp

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

def constrained_lloyd(x,k,min_n,seed,n_init=10,max_iter=60):
 """Greedy capacity repair followed by centroid updates; feasibility, not optimality."""
 n,d=x.shape; best=None
 for trial in range(n_init):
  km=KMeans(n_clusters=k,random_state=seed+trial,n_init=1,max_iter=100)
  labels=km.fit_predict(x);centers=km.cluster_centers_.copy()
  for iteration in range(max_iter):
   dist=((x[:,None,:]-centers[None,:,:])**2).sum(axis=2)
   new=dist.argmin(axis=1).astype(np.int16)
   sizes=np.bincount(new,minlength=k)
   # Assign closest candidate to underfilled clusters from donor clusters with spare capacity.
   for dest in np.argsort(sizes):
    need=int(min_n-sizes[dest])
    if need<=0:continue
    donor=np.where(sizes[new]>min_n)[0]  # recalculated below when moved
    candidates=np.where(new!=dest)[0]
    costs=dist[candidates,dest]-dist[candidates,new[candidates]]
    order=np.argsort(costs,kind='stable')
    moved=0
    for idx in order:
     i=candidates[idx];src=int(new[i])
     if sizes[src]<=min_n:continue
     new[i]=dest;sizes[src]-=1;sizes[dest]+=1;moved+=1
     if moved==need:break
    if moved<need:raise RuntimeError('cannot enforce min size')
   new_centers=np.stack([x[new==j].mean(axis=0) for j in range(k)])
   if np.array_equal(labels,new):
    labels=new;centers=new_centers;break
   labels=new;centers=new_centers
  inertia=float(((x-centers[labels])**2).sum())
  if best is None or inertia<best[0]:best=(inertia,labels.copy(),iteration+1)
 return best

def read_split(path):
 u1=set();u2=set()
 with open(path,newline='',encoding='utf8') as f:
  for r in csv.DictReader(f,delimiter='\t'):
   if r['split']=='U1':u1.add(r['user_id'])
   elif r['split']=='U2':u2.add(r['user_id'])
 return u1,u2

def user_view(histories,seed):
 users=sorted(histories);rng=np.random.default_rng(seed)
 users=[users[i] for i in rng.permutation(len(users))]
 selection=users[:int(len(users)*.5)]
 rng=np.random.default_rng(seed+11)
 contexts=[];targets=[];owners=[]
 for u in selection:
  perm=rng.permutation(histories[u]);n=max(1,len(perm)//2)
  ctx,tgt=perm[:n],perm[n:]
  if len(tgt)==0:continue
  owner=len(contexts);contexts.append(ctx)
  targets.extend(tgt.tolist());owners.extend([owner]*len(tgt))
 return selection,contexts,np.asarray(targets,dtype=np.int32),np.asarray(owners,dtype=np.int32)

def model_losses(labels,contexts,targets,owners,prior,tau,degree,degree_bins,u1_weight):
 k=len(prior)
 counts=np.stack([np.bincount(labels[c],minlength=k) for c in contexts]).astype(float)
 probs=(counts+tau*prior)/(counts.sum(axis=1,keepdims=True)+tau)
 y=labels[targets]
 history=-np.log(np.maximum(probs[owners,y],1e-12))
 priorloss=-np.log(np.maximum(prior[y],1e-12))
 # U1-only degree-bin baseline predicts child from U1 popularity-bin of target item.
 bins=np.digitize(np.log1p(degree),degree_bins)
 tab=np.zeros((len(degree_bins)+1,k),dtype=float)
 np.add.at(tab,(bins[labels>=0],labels[labels>=0]),u1_weight[labels>=0])
 # Each bin has its own U1-derived child frequency, smoothed to global U1 prior.
 global_prior=(np.bincount(labels[labels>=0],weights=u1_weight[labels>=0],minlength=k)+1)
 global_prior/=global_prior.sum()
 tab+=10*global_prior[None,:]
 tab/=tab.sum(axis=1,keepdims=True)
 popularity=-np.log(np.maximum(tab[bins[targets],y],1e-12))
 return history,priorloss,popularity

def main():
 ap=argparse.ArgumentParser()
 for name in ('data-dir','split-dir','behavior-npz','content-npz','directions-npz','direction-tsv','root-quality-manifest','output-dir'):
  ap.add_argument('--'+name,required=True,type=Path)
 ap.add_argument('--seed',type=int,default=42);ap.add_argument('--k',type=int,default=3)
 ap.add_argument('--tau',type=float,default=2.);ap.add_argument('--min-child-fraction',type=float,default=.05)
 ap.add_argument('--bootstraps',type=int,default=1000);ap.add_argument('--n-init',type=int,default=10)
 ap.add_argument('--smoke',action='store_true')
 a=ap.parse_args()
 if a.smoke:a.bootstraps=30;a.n_init=2
 with open(a.root_quality_manifest,encoding='utf8') as f:q=json.load(f)
 if q['chosen_k']!=a.k or q['seed']!=a.seed:raise ValueError('quality manifest mismatch')
 with np.load(a.directions_npz,allow_pickle=False) as f:
  ids=f['item_ids'].astype(str);eligible=f['eligible_mask'].astype(bool);components=f['components'].astype(float);mean=f['mean'].astype(float)
 with np.load(a.behavior_npz,allow_pickle=False) as f:
  behavior=f['item_embeddings'].astype(float);degree=f['item_degree_u1'].astype(float)
 with np.load(a.content_npz,allow_pickle=False) as f:
  if not np.array_equal(ids,f['item_ids'].astype(str)) or not np.array_equal(eligible,f['eligible_mask']):raise ValueError('content alignment')
 with np.load(a.data_dir/'clip_vit_b32_aligned.npz',allow_pickle=False) as f:
  if not np.array_equal(ids,f['item_ids'].astype(str)):raise ValueError('CLIP alignment')
  text=f['text_embeddings'].astype(np.float32);image=f['image_embeddings'].astype(np.float32);valid=f['image_valid_mask'].astype(bool)
 mapping={}
 with open(a.data_dir/'item_mapping.tsv',newline='',encoding='utf8') as f:
  for r in csv.DictReader(f,delimiter='\t'):mapping[r['parent_asin']]=int(r['item_id'])
 if len(mapping)!=len(ids) or any(ids[i]!=asin for asin,i in mapping.items()):raise ValueError('mapping mismatch')
 selected=[]
 with open(a.direction_tsv,newline='',encoding='utf8') as f:
  for r in csv.DictReader(f,delimiter='\t'):
   if r['variant']=='raw' and int(r['selected'])==1:selected.append(int(r['direction']))
 selected=sorted(set(selected));dim=len(selected)
 if dim<2:raise ValueError('insufficient directions')
 u1,u2=read_split(a.split_dir/'user_split.tsv');h2=defaultdict(set)
 # Read ONLY U1 and U2-selection-eligible histories. Never use U3 events.
 with open(a.data_dir/'train.jsonl',encoding='utf8') as f:
  for line in f:
   if not line.strip():continue
   r=json.loads(line);u=r['user_id']
   if u in u2:
    idx=mapping[r['parent_asin']]
    if eligible[idx]:h2[u].add(idx)
 h2={u:np.asarray(sorted(v),dtype=np.int32) for u,v in h2.items() if len(v)>=2}
 selection,contexts,targets,owners=user_view(h2,a.seed)
 if len(targets)!=q['selection_target_events']:raise ValueError('U2 selection view differs from E1-04b')
 n=int(eligible.sum());min_n=int(np.ceil(n*a.min_child_fraction))
 clip=np.concatenate([text,image*valid[:,None],valid[:,None].astype(np.float32)],axis=1)
 feats={
  'behavior_only':PCA(n_components=dim,svd_solver='full').fit_transform(behavior[eligible]),
  'content_only':PCA(n_components=dim,svd_solver='randomized',random_state=a.seed).fit_transform(clip[eligible]),
  'content_predictive':(behavior[eligible]-mean)@components[selected].T
 }
 # Bin boundaries fixed from U1 item-degree distribution; no U2 target labels used.
 degree_bins=np.unique(np.quantile(np.log1p(degree[eligible]),[.2,.4,.6,.8]))
 rows=[];losses={};label_out={};rng=np.random.default_rng(a.seed+300)
 for name,raw in feats.items():
  sd=np.maximum(raw.std(axis=0),1e-10);x=(raw-raw.mean(axis=0))/sd
  inertia,fit,iters=constrained_lloyd(x,a.k,min_n,a.seed,n_init=a.n_init)
  labels=np.full(len(ids),-1,dtype=np.int16);labels[eligible]=fit
  sizes=np.bincount(fit,minlength=a.k)
  prior=(np.bincount(labels[targets],minlength=a.k)+1)/(len(targets)+a.k)
  history,priorloss,poploss=model_losses(labels,contexts,targets,owners,prior,a.tau,degree,degree_bins,degree)
  # user-level means avoid treating events of same user as independent
  count=np.bincount(owners,minlength=len(contexts))
  user_gain=np.bincount(owners,weights=priorloss-history,minlength=len(contexts))/count
  user_pop_gain=np.bincount(owners,weights=poploss-history,minlength=len(contexts))/count
  losses[name]=(user_gain,user_pop_gain)
  rows.append(dict(model=name,k=a.k,dimension=dim,cluster_sizes=','.join(map(str,sizes)),
   min_child_fraction=float(sizes.min()/n),structure_pass=int(sizes.min()>=min_n),
   gain_nats=float(np.mean(priorloss-history)),gain_over_u1_degree_bin_nats=float(np.mean(poploss-history)),
   prior_ce_nats=float(priorloss.mean()),history_ce_nats=float(history.mean()),
   degree_bin_ce_nats=float(poploss.mean()),mean_user_gain_nats=float(user_gain.mean()),
   mean_user_pop_gain_nats=float(user_pop_gain.mean()),inertia=inertia,lloyd_iterations=iters))
  label_out[name+'_labels']=labels
  print(name,rows[-1]['cluster_sizes'],'gain',rows[-1]['gain_nats'],'pop_delta',rows[-1]['gain_over_u1_degree_bin_nats'],flush=True)
 # Shared resampled U2-selection user IDs for paired differences. Exploratory CI only.
 pairs=[];names=list(feats)
 for i in range(len(names)):
  for j in range(i+1,len(names)):
   x,y=names[i],names[j]
   for metric,ix in [('gain',0),('pop_gain',1)]:
    diff=losses[x][ix]-losses[y][ix]
    draws=np.empty(a.bootstraps)
    for b in range(a.bootstraps):draws[b]=diff[rng.integers(0,len(diff),len(diff))].mean()
    pairs.append(dict(model_a=x,model_b=y,metric=metric,mean_difference=float(diff.mean()),
     ci95_low=float(np.quantile(draws,.025)),ci95_high=float(np.quantile(draws,.975))))
 out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
 tsv=out/'controlled_ablation_selection.tsv'
 with open(tsv,'w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
 pair_tsv=out/'paired_bootstrap.tsv'
 with open(pair_tsv,'w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,fieldnames=list(pairs[0]),delimiter='\t');w.writeheader();w.writerows(pairs)
 npz=out/'controlled_root_labels.npz';np.savez_compressed(npz,item_ids=ids,eligible_mask=eligible,**label_out)
 paths=[a.data_dir/'train.jsonl',a.data_dir/'item_mapping.tsv',a.data_dir/'clip_vit_b32_aligned.npz',a.split_dir/'user_split.tsv',a.behavior_npz,a.content_npz,a.directions_npz,a.direction_tsv,a.root_quality_manifest]
 manifest=dict(protocol_version='recast_e1_05b_controlled_pilot_v1',complete=not a.smoke,exploratory=True,
  seed=a.seed,k=a.k,dimension=dim,min_child_fraction=a.min_child_fraction,min_child_items=min_n,
  selection_users=len(selection),selection_target_events=len(targets),tau=a.tau,
  bootstraps=a.bootstraps,n_init=a.n_init,degree_bin_boundaries_log1p=degree_bins.tolist(),
  results=rows,paired_bootstrap=pairs,inputs_sha256={str(p):sha(p) for p in paths},
  table_sha256=sha(tsv),paired_table_sha256=sha(pair_tsv),artifact_sha256=sha(npz),
  limitations=['Only U2-selection is evaluated; U2-evaluation and U3 not loaded.',
   'Direction/k previously selected using U2-selection: all estimates and bootstrap intervals exploratory.',
   'Constrained Lloyd uses greedy capacity repair; not a globally optimal constrained K-means solver.',
   'U1 degree-bin baseline predicts target child from target popularity bin, not user-conditioned popularity.',
   'Child distributions differ; absolute cross-method gains and paired differences are not causal method effects.',
   'No full bipartite edge-swap null, formal MDL, or cold-item validation.'])
 (out/'controlled_ablation_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8')
 print(json.dumps({'complete':not a.smoke,'results':rows,'paired_bootstrap':pairs},indent=2))
if __name__=='__main__':main()
