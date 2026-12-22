#!/usr/bin/env python3
"""Content-routed Pure Tree-as-SID baseline, compatible with RCH v3 T5.

Uses accepted fit-item teacher paths, but predicts paths from content for ALL
items, including fit items. Tokens have fixed length (default 5), consisting
of D teacher-level routing tokens (with padding for early leaves) followed by
(5-D) base-N dedup digits. No RQ tokens. This is a content-routed (not oracle)
Tree-as-SID baseline; no heldout behavior labels are used for SID generation.

Requires a completed RCH source run (events.json, content.npz, item_paths.json,
teacher_summary.json, config.yaml). The baseline's own run directory will be
created with copied source inputs and stage markers for the original trainer.

Usage:
 python experiments/exp_pure_tree_sid.py --root . --source-run rch_musical_e300 --action prepare
 python experiments/exp_pure_tree_sid.py --root . --source-run rch_musical_e300 --action preflight
 python experiments/exp_pure_tree_sid.py --root . --source-run rch_musical_e300 --action run --gpu 1
 python experiments/exp_pure_tree_sid.py --root . --source-run rch_musical_e300 --action collect
"""
from __future__ import annotations
import argparse
import json
import math
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml


def read(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def require(path):
    if not path.is_file():
        raise FileNotFoundError(f'Missing required source file: {path}')
    return path


def sig_to_features(content_path, items):
    # content.npz was produced by data.prepare aligned to events['items'].
    # Normalize separately, consistent with content-routed Hybrid baseline.
    with np.load(content_path, allow_pickle=False) as d:
        if 'text' not in d or 'image' not in d:
            raise ValueError('content.npz must contain text, image')
        t = np.asarray(d['text'], dtype=np.float32).copy()
        v = np.asarray(d['image'], dtype=np.float32).copy()
    if len(t) != len(items) or len(v) != len(items):
        raise ValueError(f'content rows {len(t)}/{len(v)} != events items {len(items)}')
    for x in (t, v):
        x[~np.isfinite(x)] = 0.0
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    X = np.concatenate((t, v), axis=1)
    if not np.isfinite(X).all():
        raise ValueError('Non-finite features')
    return X


def compute_tree_sids(source, out, cfg, args):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score
    import joblib

    events = read(require(source / 'events.json'))
    items = [str(x) for x in events['items']]
    if len(set(items)) != len(items):
        raise ValueError('Duplicate catalog item IDs')
    idx = {it: i for i, it in enumerate(items)}
    paths_raw = read(require(source / 'item_paths.json'))
    fit = set(int(i) for i in events['fit'])
    if set(paths_raw) != {items[i] for i in fit}:
        raise ValueError('Teacher paths must match fit item IDs exactly; dataset/source-run mismatch?')
    paths = {}
    for item, info in paths_raw.items():
        p = info['path'] if isinstance(info, dict) else info
        if not isinstance(p, list) or not p:
            raise ValueError(f'Invalid teacher path: {item}={p}')
        paths[item] = tuple(str(x) for x in p)
    tree_depth = max(len(x) for x in paths.values())
    sid_length = args.sid_length
    if tree_depth >= sid_length:
        raise ValueError(f'Max tree depth={tree_depth} leaves no dedup tokens in SID length={sid_length}; increase --sid-length')
    ndigits = sid_length - tree_depth
    capacity = args.dedup_base ** ndigits
    X = sig_to_features(source / 'content.npz', items)
    fit_ids = [items[i] for i in sorted(fit)]
    tree_parents = sorted({p[:d] for p in paths.values() for d in range(len(p))}, key=lambda p: (len(p), p))
    split_parents = []
    predicted = [() for _ in items]
    report = []

    def classifier():
        return make_pipeline(StandardScaler(), LogisticRegression(C=args.C, max_iter=1000, solver='lbfgs', random_state=args.seed))

    # Top-down routing, fitted strictly on fit-item teacher labels.
    # Stop on leaf nodes where no valid trained child split exists.
    for parent in tree_parents:
        d = len(parent)
        local = [item for item in fit_ids if len(paths[item]) > d and paths[item][:d] == parent]
        labels = np.array([paths[item][d] for item in local])
        children = sorted(set(labels))
        if not local:
            continue
        eligible = [i for i, p in enumerate(predicted) if p == parent]
        if len(children) == 1:
            # Deterministic continuation, no classifier or label leakage.
            for i in eligible:
                predicted[i] = parent + (children[0],)
            report.append({'parent':list(parent),'n_fit':len(local),'classes':1,'deterministic':True,
                           'train_accuracy_optimistic':1.0})
            continue
        Xfit = X[[idx[it] for it in local]]
        clf = classifier()
        clf.fit(Xfit, labels)
        yhat_fit = clf.predict(Xfit)
        report.append({'parent':list(parent), 'n_fit':len(local), 'classes':len(children),
                       'deterministic':False,'train_accuracy_optimistic':float(accuracy_score(labels,yhat_fit))})
        joblib.dump(clf, out / ('router_root.joblib' if not parent else 'router_' + '_'.join(parent) + '.joblib'))
        for start in range(0, len(eligible), args.predict_batch):
            sub = eligible[start:start+args.predict_batch]
            yh = clf.predict(X[sub])
            for j, label in zip(sub, yh):
                predicted[j] = parent + (str(label),)
        print(f'ROUTER parent={parent or "ROOT"} fit={len(local)} classes={len(children)} '
              f'train_acc(optimistic)={report[-1]["train_accuracy_optimistic"]:.4f}',flush=True)

    # Every path is assigned by content inference, including fit items.
    empty = sum(not p for p in predicted)
    if empty:
        raise RuntimeError(f'{empty} items have empty predicted paths; check root split')
    path_agreement = {}
    for depth in range(1, tree_depth + 1):
        eligible = [it for it in fit_ids if len(paths[it]) >= depth]
        if eligible:
            hits = sum(predicted[idx[it]][:depth] == paths[it][:depth] for it in eligible)
            path_agreement[str(depth)] = {'n_fit':len(eligible),'agreement_optimistic':hits/len(eligible)}

    # Namespaced tree token vocab from fit-only observed labels + early-leaf padding.
    # Pad explicitly represents absence of further split (no teacher label inference).
    tree_vocab = {}
    vocab = {}
    for d in range(tree_depth):
        values = sorted({paths[it][d] for it in fit_ids if len(paths[it]) > d})
        values.append('LEAF_PAD')
        for value in values:
            key = f'T{d+1}:{value}'
            vocab[key] = len(vocab)
    for d in range(ndigits):
        for digit in range(args.dedup_base):
            key = f'D{d+1}:{digit}'
            vocab[key] = len(vocab)

    semantic = {}
    for it, p in zip(items, predicted):
        x = list(p[:tree_depth]) + ['LEAF_PAD'] * max(0, tree_depth - len(p))
        semantic[it] = tuple(vocab[f'T{d+1}:{value}'] for d, value in enumerate(x))
    groups = defaultdict(list)
    for it in items:
        groups[semantic[it]].append(it)
    largest_group = max(len(v) for v in groups.values())
    if largest_group > capacity:
        raise ValueError(f'Dedup overflow: largest leaf={largest_group} > {args.dedup_base}^{ndigits}={capacity}; '
                         'increase SID length or --dedup-base')

    # All items get globally fixed, deterministic dedup digits, WITHOUT using
    # held-out behavior or evaluation targets. Fit members receive indices first.
    # This provides unique IDs but a held-out item's dedup digits are arbitrary.
    sids = {}
    for prefix, members in groups.items():
        fit_members = sorted(it for it in members if idx[it] in fit)
        other_members = sorted(it for it in members if idx[it] not in fit)
        for n, it in enumerate(fit_members + other_members):
            digits = [0] * ndigits
            rem = n
            for k in range(ndigits-1, -1, -1):
                digits[k] = rem % args.dedup_base
                rem //= args.dedup_base
            sids[it] = list(prefix) + [vocab[f'D{d+1}:{digit}'] for d, digit in enumerate(digits)]
    assert all(len(sid)==sid_length for sid in sids.values())
    assert len({tuple(v) for v in sids.values()}) == len(items)
    fit_prefixes = [semantic[items[i]] for i in fit]
    fit_counts = Counter(fit_prefixes)
    collision_items = sum(n for n in fit_counts.values() if n > 1)
    write(out/'item2sid.json', sids)
    write(out/'sid_vocab.json', vocab)
    write(out/'router_diagnostics.json', report)
    write(out/'predicted_tree_paths.json', {it: list(p) for it,p in zip(items,predicted)})
    write(out/'collisions.json', {
        'baseline':'pure_tree_content_router',
        'fit_prefix_collision_item_fraction': collision_items / len(fit),
        'fit_prefix_groups': len(fit_counts),
        'max_full_prefix_group': largest_group,
        'sid_total_collisions_after_dedup': 0,
        'sid_length': sid_length,
        'tree_depth': tree_depth,
        'dedup_digits': ndigits,
        'dedup_base': args.dedup_base,
        'optimistic_fit_routing_agreement': path_agreement,
    })
    write(out/'pure_tree_manifest.json', {
        'method':'Pure Tree-as-SID: content router + Tree path + multi-digit dedup; no RQ',
        'fit_only_teacher_supervision':True,
        'all_items_content_routed_including_fit':True,
        'codebook':None,
        'depth':tree_depth,
        'sid_length':sid_length,
        'num_fit':len(fit),
        'num_catalog':len(items),
        'C':args.C,
        'seed':args.seed,
        'dedup_base':args.dedup_base,
        'source_run':str(source),
        'warning':'Dedup digits depend on deterministic ASIN ordering and are NOT content-inferable. '
                  'This is a diagnostic comparator with non-semantic leaf disambiguation; '
                  'cold-item T5 performance can be especially limited.'
    })
    print(f'PREPARED: fit={len(fit)} catalog={len(items)} tree_depth={tree_depth} '
          f'dedup_digits={ndigits} max_leaf={largest_group} '
          f'fit_leaf_collision={collision_items/len(fit):.4f} vocab={len(vocab)}', flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--dataset', default='Musical_Instruments')
    p.add_argument('--source-run', default='rch_musical_e300')
    p.add_argument('--run', default='pure_tree_musical_e300')
    p.add_argument('--action', choices=['prepare','preflight','run','collect'], required=True)
    p.add_argument('--sid-length', type=int, default=5)
    p.add_argument('--dedup-base', type=int, default=256)
    p.add_argument('--C', type=float, default=0.001)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--predict-batch', type=int, default=4096)
    p.add_argument('--gpu', type=int, default=1)
    args=p.parse_args()
    root=args.root.expanduser().resolve()
    sys.path.insert(0,str(root))
    src=root/'results'/args.dataset/args.source_run
    out=root/'results'/args.dataset/args.run
    if args.action=='prepare':
        if out.exists() and any(out.iterdir()):
            raise FileExistsError(f'Output not empty: {out}; refusing to overwrite existing experiments')
        config=yaml.safe_load(require(src/'config.yaml').read_text())
        if config.get('dataset')!=args.dataset:
            raise ValueError(f'Config dataset {config.get("dataset")} != {args.dataset}')
        required=('events.json','item_paths.json','teacher_summary.json','content.npz')
        for f in required:
            require(src/f)
        out.mkdir(parents=True,exist_ok=False)
        for f in ('events.json','teacher_summary.json'):
            shutil.copy2(src/f,out/f)
        compute_tree_sids(src,out,config,args)
        config['run']=args.run
        config['tokenizer']['levels']=args.sid_length - 1
        (out/'config.yaml').write_text(yaml.safe_dump(config,sort_keys=False,allow_unicode=True),encoding='utf-8')
        (out/'.generate_sid.done').touch()
        print(f'PREPARED CONFIG {out/"config.yaml"}',flush=True)
        return
    require(out/'config.yaml')
    config=yaml.safe_load((out/'config.yaml').read_text())
    if args.action=='preflight':
        from recommender.model import Catalog, Trie, build_model
        events=read(require(out/'events.json'))
        sids=read(require(out/'item2sid.json'))
        cat=Catalog.build(events['items'],sids,config)
        model=build_model(config,cat)
        Trie(cat, sorted(events['fit']+events['item_val']))
        print(f'PASS catalog={len(events["items"])} unique={len(set(map(tuple,sids.values())))} '
              f'vocab={cat.vocabulary} params={sum(x.numel() for x in model.parameters())}',flush=True)
        return
    if args.action=='run':
        for script in ('train_recommender','evaluate'):
            cmd=[sys.executable,str(root/'scripts'/f'{script}.py'),'--config',str(out/'config.yaml'),'--gpu',str(args.gpu)]
            print('RUN', ' '.join(cmd), flush=True)
            subprocess.run(cmd,cwd=root,check=True)
        return
    for label, folder in [('RCH',src),('TREE',out)]:
        m=folder/'metrics.json'
        if not m.is_file():
            print(f'{label}: metrics not available: {m}')
            continue
        result=read(m)
        best=result.get('checkpoint_selection') or {}
        print(f'{label}: best_epoch={best.get("epoch")} valid_NDCG@10={best.get("valid_ndcg@10")}')
        for split in ('warm_test','cold_test'):
            x=result.get(split,{})
            print(' ',split,'count',x.get('count'),'HR@10',x.get('HR@10'),'NDCG@10',x.get('NDCG@10'))

if __name__=='__main__':
    main()
