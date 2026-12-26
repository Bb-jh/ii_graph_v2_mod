#!/usr/bin/env python3
"""RECAST E1-06 exploratory: root realizability + node-local depth-2 candidates.
Uses U1-derived artifacts and U2-selection histories ONLY; U3/evaluation never read.
Do not treat selection-set gains as confirmatory, or claim formal MDL/Holm validity.
"""
import argparse,csv,json,hashlib,math
from pathlib import Path
from collections import defaultdict
import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

def digest(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

def split_users(p):
 u2=set()
 with open(p,newline='',encoding='utf8') as f:
  for r in csv.DictReader(f,delimiter='\t'):
   if r['split']=='U2':u2.add(r['user_id'])
 return u2

def user_views(histories,seed):
 users=sorted(histories);rng=np.random.default_rng(seed)
 users=[users[i] for i in rng.permutation(len(users))]
 selection=users[:len(users)//2]
 rng=np.random.default_rng(seed+11)
 contexts=[];targets=[];owners=[]
 for u in selection:
  perm=rng.permutation(histories[u]);n=max(1,len(perm)//2)
  ctx,tgt=perm[:n],perm[n:]
  if not len(tgt):continue
  owner=len(contexts);contexts.append(ctx)
  targets.extend(tgt.tolist());owners.extend([owner]*len(tgt))
 return contexts,np.asarray(targets,dtype=np.int32),np.asarray(owners,dtype=np.int32)

def balanced_kmeans(x,k,min_n,seed,n_init):
 if len(x)<k*min_n:raise ValueError('infeasible minimum size')
 best=None
 for trial in range(n_init):
  km=KMeans(n_clusters=k,n_init=1,random_state=seed+trial,max_iter=100)
  labels=km.fit_predict(x).astype(np.int16);centers=km.cluster_centers_.copy()
  for iteration in range(30):
   dist=((x[:,None,:]-centers[None,:,:])**2).sum(axis=2)
   new=dist.argmin(axis=1).astype(np.int16)
   sizes=np.bincount(new,minlength=k)
   for dest in np.argsort(sizes):
    need=int(min_n-sizes[dest])
    if need<=0:continue
    cand=np.where(new!=dest)[0]
    costs=dist[cand,dest]-dist[cand,new[cand]]
    moved=0
    for jj in np.argsort(costs,kind='stable'):
     i=cand[jj];src=int(new[i])
     if sizes[src]<=min_n:continue
     new[i]=dest;sizes[src]-=1;sizes[dest]+=1;moved+=1
     if moved>=need:break
    if moved<need:raise RuntimeError('capacity repair failed')
   centers=np.stack([x[new==j].mean(axis=0) for j in range(k)])
   if np.array_equal(new,labels):labels=new;break
   labels=new
  inertia=float(((x-centers[labels])**2).sum())
  if best is None or inertia<best[0]:best=(inertia,labels.copy())
 return best

def oof_root_realizability(x,labels,eligible,seed,folds):
 ix=np.flatnonzero(eligible & (labels>=0));y=labels[ix].astype(int)
 classes,counts=np.unique(y,return_counts=True)
 if len(classes)<2 or min(counts)<folds:raise ValueError('root classes too small for OOF')
 splitter=StratifiedKFold(n_splits=folds,shuffle=True,random_state=seed)
 loss=[];prior_loss=[];acc=[]
 for train,test in splitter.split(x[ix],y):
  mu=x[ix[train]].mean(axis=0);sd=x[ix[train]].std(axis=0).clip(1e-6)
  xt=(x[ix[train]]-mu)/sd;xv=(x[ix[test]]-mu)/sd
  clf=LogisticRegression(C=.001,max_iter=500,solver='lbfgs')
  clf.fit(xt,y[train]);p=clf.predict_proba(xv)
  lut={int(c):j for j,c in enumerate(clf.classes_)}
  target=np.asarray([lut[int(t)] for t in y[test]])
  prior=(np.bincount(y[train],minlength=max(classes)+1)+1).astype(float)
  prior/=prior.sum()
  loss.extend(-np.log(np.maximum(p[np.arange(len(test)),target],1e-12)))
  prior_loss.extend(-np.log(np.maximum(prior[y[test]],1e-12)))
  acc.extend((clf.classes_[p.argmax(axis=1)]==y[test]).astype(float))
 ce=float(np.mean(loss));base=float(np.mean(prior_loss));gain=base-ce
 return {'items':len(ix),'classes':counts.tolist(),'oof_ce_nats':ce,'prior_ce_nats':base,
         'oof_gain_nats':gain,'normalized_realizability':float(gain/base) if base>0 else None,
         'oof_accuracy':float(np.mean(acc)),'note':'OOF items, but U1 teacher is transductive'}

def parent_gain(parent,child_labels,contexts,targets,owners,tau):
 """Evaluate within-parent conditional prediction using context items in same parent.
 Returns event-weighted CE gain and support. Prior is selection target child distribution.
 """
 tgt_mask=(parent[targets]>=0)
 # Caller supplies parent label array with >=0 for items in this parent only.
 t=targets[tgt_mask];o=owners[tgt_mask]
 if len(t)==0:return None
 valid=child_labels[t]>=0
 t=t[valid];o=o[valid]
 if len(t)==0:return None
 k=int(child_labels.max())+1
 prior=(np.bincount(child_labels[t],minlength=k)+1).astype(float)
 prior/=prior.sum()
 counts=np.zeros((len(contexts),k),dtype=float)
 for i,c in enumerate(contexts):
  c=c[parent[c]>=0];c=c[child_labels[c]>=0]
  if len(c):counts[i]=np.bincount(child_labels[c],minlength=k)
 probs=(counts+tau*prior[None,:])/(counts.sum(axis=1,keepdims=True)+tau)
 y=child_labels[t]
 hist=-np.log(np.maximum(probs[o,y],1e-12))
 base=-np.log(np.maximum(prior[y],1e-12))
 sizes=np.bincount(y,minlength=k)
 users=[len(np.unique(o[y==j])) for j in range(k)]
 return {'target_events':len(t),'child_target_events':sizes.tolist(),
         'child_target_users':users,'prior_ce_nats':float(base.mean()),
         'history_ce_nats':float(hist.mean()),'gain_nats':float((base-hist).mean())}

def main():
 ap=argparse.ArgumentParser()
 for s in ('data-dir','split-dir','behavior-npz','content-npz','directions-npz','root-labels-npz','output-dir'):
  ap.add_argument('--'+s,required=True,type=Path)
 ap.add_argument('--seed',type=int,default=42)
 ap.add_argument('--folds',type=int,default=5)
 ap.add_argument('--max-depth2-k',type=int,default=5)
 ap.add_argument('--max-node-dim',type=int,default=16)
 ap.add_argument('--min-child-fraction',type=float,default=.05)
 ap.add_argument('--min-child-events',type=int,default=100)
 ap.add_argument('--min-child-users',type=int,default=100)
 ap.add_argument('--tau',type=float,default=2.)
 ap.add_argument('--n-init',type=int,default=5)
 ap.add_argument('--smoke',action='store_true')
 a=ap.parse_args()
 if a.smoke:a.n_init=1;a.max_depth2_k=3
 with np.load(a.root_labels_npz,allow_pickle=False) as f:
  ids=f['item_ids'].astype(str);eligible=f['eligible_mask'].astype(bool)
  root={n:f[n+'_labels'].astype(np.int16) for n in ('behavior_only','content_only','content_predictive')}
 with np.load(a.behavior_npz,allow_pickle=False) as f:
  if len(f['item_embeddings'])!=len(ids):raise ValueError('behavior length mismatch')
  behavior=f['item_embeddings'].astype(np.float32)
 with np.load(a.content_npz,allow_pickle=False) as f:
  if not np.array_equal(ids,f['item_ids'].astype(str)):raise ValueError('content ids mismatch')
  pred=f['prediction_mlp'].astype(np.float32)
  evaluated=f['evaluated_mask'].astype(bool)
 with np.load(a.directions_npz,allow_pickle=False) as f:
  if not np.array_equal(ids,f['item_ids'].astype(str)):raise ValueError('direction ids mismatch')
 with np.load(a.data_dir/'clip_vit_b32_aligned.npz',allow_pickle=False) as f:
  if not np.array_equal(ids,f['item_ids'].astype(str)):raise ValueError('CLIP ids mismatch')
  text=f['text_embeddings'].astype(np.float32);image=f['image_embeddings'].astype(np.float32)
  valid=f['image_valid_mask'].astype(bool)
 clip=np.concatenate([text,image*valid[:,None],valid[:,None].astype(np.float32)],axis=1)
 mapping={}
 with open(a.data_dir/'item_mapping.tsv',newline='',encoding='utf8') as f:
  for r in csv.DictReader(f,delimiter='\t'):mapping[r['parent_asin']]=int(r['item_id'])
 if len(mapping)!=len(ids) or any(ids[i]!=asin for asin,i in mapping.items()):raise ValueError('mapping mismatch')
 u2=split_users(a.split_dir/'user_split.tsv')
 histories=defaultdict(set)
 with open(a.data_dir/'train.jsonl',encoding='utf8') as f:
  for line in f:
   if not line.strip():continue
   r=json.loads(line)
   if r['user_id'] in u2:
    j=mapping[r['parent_asin']]
    if eligible[j]:histories[r['user_id']].add(j)
 histories={u:np.asarray(sorted(v),dtype=np.int32) for u,v in histories.items() if len(v)>=2}
 contexts,targets,owners=user_views(histories,a.seed)
 print('U2 selection:',len(contexts),'target events:',len(targets),flush=True)
 if not np.array_equal(eligible,evaluated):
  raise ValueError('OOF prediction coverage differs from eligible mask')
 # 06-A: CLIP -> child OOF classification for three roots.
 realizability={}
 for name,labels in root.items():
  if np.any(labels[~eligible]>=0):raise ValueError('root labels outside eligible set')
  realizability[name]=oof_root_realizability(clip,labels,eligible,a.seed,a.folds)
  print('06-A',name,realizability[name],flush=True)
 # 06-B/C/D: each root child has its OWN PCA on U1-trained OOF content predictions.
 # This is exploratory and reuses global content predictor; node-local predictor refit is NOT done.
 parent_labels=root['content_predictive'];rows=[];output={'item_ids':ids,'eligible_mask':eligible,'root_labels':parent_labels}
 n_parents=int(parent_labels[eligible].max())+1
 for parent_id in range(n_parents):
  mask=eligible & (parent_labels==parent_id);ix=np.flatnonzero(mask)
  if len(ix)<10:continue
  dims=min(a.max_node_dim,len(ix)-1,pred.shape[1]);pca=PCA(n_components=dims,svd_solver='full')
  projected=pca.fit_transform(pred[ix])
  # Build parent-local coordinates in U1 behavior space, centered using parent U1 items.
  x=(behavior[ix]-behavior[ix].mean(axis=0))@pca.components_.T
  x=(x-x.mean(axis=0))/np.maximum(x.std(axis=0),1e-8)
  parent_mask=np.full(len(ids),-1,dtype=np.int16);parent_mask[ix]=parent_id
  for k in range(2,min(a.max_depth2_k,5)+1):
   min_n=int(math.ceil(len(ix)*a.min_child_fraction))
   if len(ix)<k*min_n:continue
   inertia,fit=balanced_kmeans(x,k,min_n,a.seed+100*parent_id+10*k,a.n_init)
   child=np.full(len(ids),-1,dtype=np.int16);child[ix]=fit
   scores=parent_gain(parent_mask,child,contexts,targets,owners,a.tau)
   if scores is None:continue
   sizes=np.bincount(fit,minlength=k)
   structural=bool(sizes.min()>=min_n)
   support=bool(min(scores['child_target_events'])>=a.min_child_events and min(scores['child_target_users'])>=a.min_child_users)
   row={'parent':parent_id,'parent_items':len(ix),'k':k,'node_local_dims':dims,
        'cluster_sizes':','.join(map(str,sizes)),'min_child_fraction':float(sizes.min()/len(ix)),
        'structure_pass':int(structural),'support_pass':int(support),
        'positive_gain':int(scores['gain_nats']>0),
        'candidate_pass_exploratory':int(structural and support and scores['gain_nats']>0),
        'inertia':inertia,**scores}
   rows.append(row);output[f'parent{parent_id}_k{k}_labels']=child
   print('06-D',parent_id,k,'sizes',sizes.tolist(),'gain',round(scores['gain_nats'],6),
         'support',support,flush=True)
 out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
 tsv=out/'depth2_candidates.tsv'
 with open(tsv,'w',newline='',encoding='utf8') as f:
  if rows:
   fieldnames=list(rows[0]);w=csv.DictWriter(f,fieldnames=fieldnames,delimiter='\t');w.writeheader()
   for row in rows:w.writerow({key:json.dumps(val) if isinstance(val,list) else val for key,val in row.items()})
 npz=out/'depth2_candidates.npz';np.savez_compressed(npz,**output)
 inputs=[a.root_labels_npz,a.behavior_npz,a.content_npz,a.directions_npz,
         a.data_dir/'clip_vit_b32_aligned.npz',a.data_dir/'item_mapping.tsv',
         a.data_dir/'train.jsonl',a.split_dir/'user_split.tsv']
 manifest={'protocol_version':'recast_e1_06_node_local_pilot_v1','complete':not a.smoke,
           'exploratory':True,'seed':a.seed,'root_model':'content_predictive',
           'root_realizability':realizability,'depth2_candidates':rows,
           'selection_users':len(contexts),'selection_target_events':len(targets),
           'inputs_sha256':{str(p):digest(p) for p in inputs},
           'artifact_sha256':digest(npz),'table_sha256':digest(tsv),
           'limitations':['Only U2-selection; U2-evaluation and U3 not loaded.',
           'OOF content probe uses U1-derived transductive teacher labels.',
           'Depth2 PCA is node-local, but MLP content predictor is global, not node-local refit.',
           'Depth2 selection is exploratory: no Holm, null permutation, formal MDL, or stop decision.',
           'Root and direction selection reused U2-selection; no confirmatory inference.',
           'Constrained K-means uses heuristic capacity repair, not exact solver.',
           'Target CE prior estimated on U2-selection target events; this is a descriptive pilot.']}
 (out/'depth2_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
 print('WROTE',out/'depth2_manifest.json')
if __name__=='__main__':main()
