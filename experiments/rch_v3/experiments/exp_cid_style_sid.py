#!/usr/bin/env python3
"""Independent CID-style hierarchical collaborative indexing baseline for RCH v3.

NOT a faithful reproduction of the published CID paper. Makes hierarchical
collaborative item IDs with truncated SVD + recursive KMeans; fits independent
content routers ONLY for items without collaborative fit labels. Never reads
RCH teacher/tree/item_paths or tokenizer/SID artifacts.

Commands:
  python experiments/exp_cid_style_sid.py --root . --action prepare
  python experiments/exp_cid_style_sid.py --root . --action preflight
  python experiments/exp_cid_style_sid.py --root . --action run --gpu 1
  python experiments/exp_cid_style_sid.py --root . --action collect
"""
from __future__ import annotations
import argparse
import json
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml


def load(path):
    with path.open(encoding='utf8') as f:
        return json.load(f)


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf8')


def check(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def feature_matrix(path, n):
    with np.load(path, allow_pickle=False) as data:
        t = np.asarray(data['text'], dtype=np.float32).copy()
        im = np.asarray(data['image'], dtype=np.float32).copy()
    if t.shape[0] != n or im.shape[0] != n:
        raise ValueError('content.npz does not match events item count')
    for x in (t, im):
        x[~np.isfinite(x)] = 0
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    return np.concatenate([t, im], axis=1)


def prepare(source, out, args):
    from scipy.sparse import csr_matrix
    from sklearn.decomposition import TruncatedSVD
    from sklearn.cluster import KMeans
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import Normalizer, StandardScaler
    from sklearn.linear_model import LogisticRegression
    import joblib

    events = load(check(source/'events.json'))
    original = yaml.safe_load(check(source/'config.yaml').read_text(encoding='utf8'))
    if original['dataset'] != args.dataset:
        raise ValueError('Dataset mismatch in source config')
    items = [str(v) for v in events['items']]
    n = len(items)
    if len(set(items)) != n:
        raise ValueError('Duplicate catalog IDs')
    fit = sorted(set(map(int, events['fit'])))
    if not fit or min(fit) < 0 or max(fit) >= n:
        raise ValueError('Bad fit indices')
    fit_set = set(fit)
    fit_pos = {idx: j for j, idx in enumerate(fit)}
    u1 = sorted(set(map(int, events['U1'])))
    u1_pos = {idx: j for j, idx in enumerate(u1)}
    if not u1:
        raise ValueError('U1 is empty')

    # Only U1 TRAIN interactions, and only FIT items. Explicitly exclude
    # valid/test, U2/U3, cold and non-fit items: no held-out behavior leakage.
    rows, cols = [], []
    for entry in events['train']:
        uid, iid = int(entry[0]), int(entry[1])
        if uid in u1_pos and iid in fit_pos:
            rows.append(u1_pos[uid]); cols.append(fit_pos[iid])
    if not rows:
        raise ValueError('No U1 train/fit interactions; cannot build behavior tree')
    matrix = csr_matrix((np.ones(len(rows), dtype=np.float32),
                         (rows, cols)), shape=(len(u1), len(fit)), dtype=np.float32)
    matrix.data[:] = 1.0 # binary implicit interactions
    n_no_behavior = int(np.count_nonzero(np.asarray(matrix.getnnz(axis=0)) == 0))
    print(f'Behavior matrix: {matrix.shape}, nnz={matrix.nnz}, '
          f'fit_with_no_U1_train={n_no_behavior}', flush=True)
    rank = min(args.svd_dim, min(matrix.shape)-1)
    if rank < 2:
        raise ValueError('Not enough U1 users/fit items for SVD')
    # Work on items x users: item representation learned from U1 interaction only.
    svd = TruncatedSVD(n_components=rank, n_iter=7, random_state=args.seed)
    z = svd.fit_transform(matrix.T)
    z = Normalizer().fit_transform(z).astype(np.float32)
    print(f'SVD: dim={rank} explained_variance={svd.explained_variance_ratio_.sum():.4f}', flush=True)

    branch_factors = [int(x) for x in args.branches.split(',')]
    if any(x < 2 for x in branch_factors):
        raise ValueError('All branching factors must be >=2')
    if args.sid_length <= len(branch_factors):
        raise ValueError('SID length must exceed tree depth for item disambiguation')
    depth = len(branch_factors)
    dedup_digits = args.sid_length - depth
    dedup_capacity = args.dedup_base ** dedup_digits
    paths = {i: () for i in fit}
    parents = [((), np.arange(len(fit), dtype=np.int64))]
    tree_stats = []
    # Fixed-depth collaborative clustering, independent of Q_B, content R,
    # teacher acceptance thresholds, OOF CE, etc.
    for d, branching in enumerate(branch_factors):
        new_parents = []
        for prefix, local in parents:
            if len(local) < branching:
                # Tiny parents cannot split; keep a deterministic child 0.
                labels = np.zeros(len(local), dtype=np.int32)
                actual = 1
            else:
                km = KMeans(n_clusters=branching, random_state=args.seed+d*1000+
                            sum((int(v)+1)*(j+1)*100 for j,v in enumerate(prefix)), n_init=5)
                labels = km.fit_predict(z[local])
                actual = int(len(set(labels.tolist())))
            for j, lab in zip(local, labels):
                paths[fit[int(j)]] = prefix+(int(lab),)
            for lab in sorted(set(labels.tolist())):
                sub = local[labels == lab]
                new_parents.append((prefix+(int(lab),), sub))
            tree_stats.append({'depth':d+1, 'parent':list(prefix), 'n_items':len(local),
                               'requested_children':branching, 'actual_children':actual})
        parents = new_parents
        print(f'TREE level {d+1}: nodes={len(parents)}', flush=True)
    assert all(len(path) == depth for path in paths.values())

    X = feature_matrix(check(source/'content.npz'), n)
    predicted = {i: () for i in range(n) if i not in fit_set}
    # Independent content routers used only to index unknown/unseen items;
    # existing fit items retain genuine collaborative CID paths.
    for d in range(depth):
        prefixes = sorted(set(path[:d] for path in paths.values()))
        for prefix in prefixes:
            local = [i for i in fit if paths[i][:d] == prefix]
            y = np.array([paths[i][d] for i in local], dtype=np.int64)
            unique = sorted(set(y.tolist()))
            receivers = [i for i, path in predicted.items() if path == prefix]
            if len(unique) == 1:
                for i in receivers: predicted[i] += (unique[0],)
                continue
            clf = make_pipeline(StandardScaler(), LogisticRegression(
                C=args.router_C, max_iter=600, random_state=args.seed))
            clf.fit(X[local], y)
            name = f'router_depth{d+1}_parent' + (('_'+'_'.join(map(str,prefix))) if prefix else '_root') + '.joblib'
            joblib.dump(clf, out/name)
            for begin in range(0, len(receivers), 4096):
                sub = receivers[begin:begin+4096]
                if not sub: continue
                labels = clf.predict(X[sub])
                for i, lab in zip(sub, labels):
                    predicted[i] += (int(lab),)
        print(f'ROUTER level {d+1}: routed {len(predicted)} non-fit items', flush=True)
    if any(len(v) != depth for v in predicted.values()):
        raise ValueError('Some unknown items failed content routing')

    # Tree tokens have fixed-position namespaces; children are 0..branch-1.
    vocab = {}
    for d, branch in enumerate(branch_factors):
        for k in range(branch):
            vocab[f'T{d+1}:{k}'] = len(vocab)
    for d in range(dedup_digits):
        for k in range(args.dedup_base):
            vocab[f'D{d+1}:{k}'] = len(vocab)
    all_paths = {**paths, **predicted}
    groups = defaultdict(list)
    for idx, path in all_paths.items():
        groups[path].append(idx)
    max_leaf = max(map(len, groups.values()))
    if max_leaf > dedup_capacity:
        raise ValueError(f'Dedup overflow: {max_leaf} items in a leaf, capacity={dedup_capacity}. '
                         'Increase sid-length or dedup-base.')
    sids = {}
    for path, members in groups.items():
        # Prioritize training fit items for stable ID ordering, no heldout labels.
        members = sorted(members, key=lambda i: (i not in fit_set, items[i]))
        prefix_tokens = [vocab[f'T{d+1}:{x}'] for d,x in enumerate(path)]
        for seq, idx in enumerate(members):
            digits = [0]*dedup_digits
            rem=seq
            for j in range(dedup_digits-1,-1,-1):
                digits[j] = rem % args.dedup_base
                rem //= args.dedup_base
            sids[items[idx]] = prefix_tokens+[vocab[f'D{d+1}:{digit}'] for d,digit in enumerate(digits)]
    if len(sids) != n or len({tuple(v) for v in sids.values()}) != n:
        raise AssertionError('SID coverage or uniqueness failed')

    source_cfg = original.copy()
    source_cfg['run'] = args.run
    source_cfg['tokenizer'] = dict(original['tokenizer'])
    source_cfg['tokenizer']['levels'] = args.sid_length - 1
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source/'events.json', out/'events.json')
    (out/'config.yaml').write_text(yaml.safe_dump(source_cfg, allow_unicode=True,sort_keys=False),encoding='utf8')
    save(out/'item2sid.json', sids)
    save(out/'sid_vocab.json',vocab)
    save(out/'cid_tree_stats.json',tree_stats)
    save(out/'cid_paths.json',{items[idx]:list(path) for idx,path in paths.items()})
    save(out/'cid_nonfit_predicted_paths.json',{items[idx]:list(path) for idx,path in predicted.items()})
    save(out/'cid_manifest.json',{
        'method':'independent CID-style U1 behavioral SVD + recursive KMeans',
        'not_official_CID_reimplementation':True,
        'never_uses_RCH_teacher_or_RCH_tokenizer':True,
        'fit_labels':'U1 train behavior only',
        'nonfit_labels':'content router trained on fit CID paths',
        'train_fit_uses_behavior_paths':True,
        'train_fit_U1_missing_behavior':n_no_behavior,
        'branches':branch_factors,'svd_dim':rank,'max_leaf':max_leaf,
        'sid_length':args.sid_length,'dedup_base':args.dedup_base,
        'fit_count':len(fit),'catalog_count':n,'seed':args.seed,
        'note':'Last tokens are deterministic item disambiguation, not content-generatable. '
               'Cold-start scores should not be treated as a faithful CID cold-start result.',
    })
    (out/'.generate_sid.done').touch()
    print(f'PREPARED: catalog={n} fit={len(fit)} depth={depth} '
          f'sid_len={args.sid_length} max_leaf={max_leaf} '
          f'vocab={len(vocab)} unique={len(sids)}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--dataset',default='Musical_Instruments')
    p.add_argument('--source-run',default='rch_musical_e300')
    p.add_argument('--run',default='cid_style_musical_e300')
    p.add_argument('--action',required=True,choices=['prepare','preflight','run','collect'])
    p.add_argument('--branches',default='4,4,4')
    p.add_argument('--svd-dim',type=int,default=64)
    p.add_argument('--router-C',type=float,default=0.001)
    p.add_argument('--sid-length',type=int,default=5)
    p.add_argument('--dedup-base',type=int,default=256)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--gpu',type=int,default=1)
    args = p.parse_args()
    root=args.root.expanduser().resolve()
    sys.path.insert(0,str(root))
    src=root/'results'/args.dataset/args.source_run
    out=root/'results'/args.dataset/args.run
    if args.action=='prepare':
        if out.exists() and any(out.iterdir()):
            raise FileExistsError(f'Output already exists; refusing overwrite: {out}')
        check(src/'events.json');check(src/'content.npz');check(src/'config.yaml')
        out.mkdir(parents=True,exist_ok=True)
        prepare(src,out,args)
        return
    cfg=yaml.safe_load(check(out/'config.yaml').read_text())
    if args.action=='preflight':
        from recommender.model import Catalog, Trie, build_model
        events=load(check(out/'events.json'))
        sids=load(check(out/'item2sid.json'))
        cat=Catalog.build(events['items'],sids,cfg)
        model=build_model(cfg,cat)
        Trie(cat,sorted(events['fit']+events['item_val']))
        print(f'PREFLIGHT PASS: items={len(events["items"])} '
              f'unique_sids={len(set(map(tuple,sids.values())))} '
              f'vocab={cat.vocabulary} params={sum(x.numel() for x in model.parameters())}',flush=True)
        return
    if args.action=='run':
        import os
        from threadpoolctl import threadpool_limits
        from recommender.train import execute as train_execute
        from recommender.evaluate import execute as evaluate_execute

        events = load(check(out/'events.json'))
        sids = load(check(out/'item2sid.json'))
        assert len(sids) == len(events['items']), "SID coverage mismatch"
        assert len({tuple(v) for v in sids.values()}) == len(sids), "Duplicate SID"

        device = f"cuda:{args.gpu}"
        os.environ["OMP_NUM_THREADS"] = str(cfg["threads"])

        stages = [
            ("train_recommender", train_execute),
            ("evaluate", evaluate_execute),
        ]

        with threadpool_limits(limits=cfg["threads"]):
            for name, execute in stages:
                marker = out / f".{name}.done"
                if marker.exists():
                    print(f"{name}: already complete", flush=True)
                    continue
                print(f"RUN {name} directly on {device}", flush=True)
                execute(cfg, out, device)
                marker.touch()
                print(f"{name}: complete", flush=True)
        return
    for title,run in [('RCH',src),('CID-style',out)]:
        metrics=run/'metrics.json'
        if not metrics.is_file():
            print(f'{title}: metrics missing: {metrics}')
            continue
        m=load(metrics)
        c=m.get('checkpoint_selection',{})
        print(f'{title}: best_epoch={c.get("epoch")} valid_ndcg@10={c.get("valid_ndcg@10")}')
        for split in ('warm_test','cold_test'):
            x=m.get(split,{})
            print(' ',split, 'count',x.get('count'), 'HR@10',x.get('HR@10'),
                  'NDCG@10',x.get('NDCG@10'))

if __name__=='__main__':
    main()
