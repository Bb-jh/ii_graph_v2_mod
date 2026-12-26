#!/usr/bin/env python3
"""E1-03b: U2 user-held-out collaborative consistency of U1-only PCA directions.

Exploratory screening, NOT a proof of tree split utility. No U3 events loaded.
Null permutes target item slots: preserves target item frequencies and per-user target
counts, but not the full original bipartite graph degrees or source-user structure.
"""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def pearson_columns(x, y):
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    den = np.sqrt((x*x).sum(axis=0) * (y*y).sum(axis=0))
    return np.divide((x*y).sum(axis=0), den, out=np.zeros(x.shape[1]), where=den > 1e-20)


def holm(p):
    n = len(p)
    order = np.argsort(p)
    adjusted = np.zeros(n, dtype=np.float64)
    maximum = 0.0
    for rank, j in enumerate(order):
        maximum = max(maximum, min(1.0, (n-rank)*p[j]))
        adjusted[j] = maximum
    return adjusted


def build_views(histories, users, rng, min_history):
    context, target, owner, counts = [], [], [], []
    for user in users:
        items = histories[user]
        if len(items) < min_history:
            continue
        perm = rng.permutation(items)
        n_ctx = max(1, len(items)//2)
        a, b = perm[:n_ctx], perm[n_ctx:]
        if not len(b):
            continue
        uid = len(counts)
        context.append(a)
        target.extend(b.tolist())
        owner.extend([uid] * len(b))
        counts.append(len(b))
    if not counts:
        raise ValueError('No eligible U2 users with at least two distinct items')
    return context, np.asarray(target, dtype=np.int32), np.asarray(owner, dtype=np.int32), np.asarray(counts, dtype=np.int32)


def evaluate(z, views, permutations, rng):
    contexts, target, owner, counts = views
    n = len(counts)
    x = np.stack([z[a].mean(axis=0) for a in contexts]).astype(np.float64)
    def target_means(slots):
        sums = np.zeros((n, z.shape[1]), dtype=np.float64)
        np.add.at(sums, owner, z[slots])
        return sums / counts[:, None]
    y = target_means(target)
    observed = pearson_columns(x, y)
    exceed = np.zeros(z.shape[1], dtype=np.int64)
    null_sum = np.zeros(z.shape[1], dtype=np.float64)
    null_sq = np.zeros(z.shape[1], dtype=np.float64)
    for _ in range(permutations):
        shuffled = rng.permutation(target)
        val = pearson_columns(x, target_means(shuffled))
        exceed += (val >= observed)
        null_sum += val
        null_sq += val*val
    p = (exceed + 1.0)/(permutations + 1.0)
    mean = null_sum/permutations
    std = np.sqrt(np.maximum(0, null_sq/permutations - mean*mean))
    return dict(correlation=observed, null_mean=mean, null_std=std, p=p,
                users=n, target_events=int(len(target)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', type=Path, required=True)
    ap.add_argument('--split-dir', type=Path, required=True)
    ap.add_argument('--directions-npz', type=Path, required=True)
    ap.add_argument('--behavior-npz', type=Path, required=True)
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--selection-fraction', type=float, default=0.5)
    ap.add_argument('--min-history', type=int, default=2)
    ap.add_argument('--permutations', type=int, default=999)
    ap.add_argument('--alpha', type=float, default=0.05)
    ap.add_argument('--smoke', action='store_true', help='Quick structural check, not valid significance test')
    args = ap.parse_args()
    if not (0 < args.selection_fraction < 1): ap.error('selection fraction must be in (0,1)')
    if args.min_history < 2 or args.permutations < 19: ap.error('min-history>=2 and permutations>=19 required')
    paths = [args.data_dir/'train.jsonl', args.data_dir/'item_mapping.tsv',
             args.split_dir/'user_split.tsv', args.directions_npz, args.behavior_npz]
    for p in paths:
        if not p.is_file(): ap.error(f'Missing input: {p}')
    with np.load(args.directions_npz, allow_pickle=False) as f:
        item_ids = f['item_ids'].astype(str)
        z = f['projected'].astype(np.float64)
        eligible = f['eligible_mask'].astype(bool)
    with np.load(args.behavior_npz, allow_pickle=False) as f:
        degree = f['item_degree_u1'].astype(np.float64)
    if z.ndim != 2 or len(z) != len(item_ids) or len(degree) != len(z):
        raise ValueError('Array shapes do not align')
    mapping = {}
    with (args.data_dir/'item_mapping.tsv').open(newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f, delimiter='\t'):
            mapping[r['parent_asin']] = int(r['item_id'])
    if len(mapping) != len(item_ids) or any(item_ids[i] != asin for asin, i in mapping.items()):
        raise ValueError('NPZ item_ids do not match item_mapping.tsv; refusing unsafe alignment')
    u2 = set()
    with (args.split_dir/'user_split.tsv').open(newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f, delimiter='\t'):
            if r['split'] == 'U2': u2.add(r['user_id'])
    histories = defaultdict(set)
    with (args.data_dir/'train.jsonl').open(encoding='utf-8') as f:
        for line in f:
            if not line.strip(): continue
            r = json.loads(line)
            if r['user_id'] not in u2: continue
            idx = mapping[r['parent_asin']]
            if eligible[idx]: histories[r['user_id']].add(idx)
    histories = {u: np.asarray(sorted(items), dtype=np.int32) for u, items in histories.items()
                 if len(items) >= args.min_history}
    users = sorted(histories)
    rng = np.random.default_rng(args.seed)
    users = [users[i] for i in rng.permutation(len(users))]
    cut = int(len(users)*args.selection_fraction)
    if cut == 0 or cut == len(users): raise ValueError('Not enough eligible users')
    select_users, eval_users = users[:cut], users[cut:]
    select_views = build_views(histories, select_users, np.random.default_rng(args.seed+11), args.min_history)
    eval_views = build_views(histories, eval_users, np.random.default_rng(args.seed+17), args.min_history)
    perms = 39 if args.smoke else args.permutations
    # Popularity sensitivity: remove U1 degree's linear effect from each direction.
    # Fitting uses U1-only item degrees, so it never accesses U2 evaluation labels.
    log_degree = np.log1p(degree)
    x = log_degree[eligible]
    x_center = x - x.mean()
    z_center = z[eligible] - z[eligible].mean(axis=0)
    beta = (x_center[:,None]*z_center).sum(axis=0) / max(float(x_center@x_center), 1e-12)
    z_resid = z - (log_degree[:,None]-x.mean())*beta[None,:] - z[eligible].mean(axis=0)
    z_resid[~eligible] = 0
    results = {}
    for label, vectors in [('raw', z), ('u1_degree_residual', z_resid)]:
        sel = evaluate(vectors, select_views, perms, np.random.default_rng(args.seed+101))
        ev = evaluate(vectors, eval_views, perms, np.random.default_rng(args.seed+202))
        sel_adj = holm(sel['p'])
        selected = np.flatnonzero((sel_adj <= args.alpha) & (sel['correlation'] > 0))
        results[label] = {'selection': sel, 'evaluation': ev, 'selection_holm_p': sel_adj,
                          'selected_directions': selected}
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, res in results.items():
        for d in range(z.shape[1]):
            s, e = res['selection'], res['evaluation']
            rows.append({'variant':label,'direction':d,'selection_corr':float(s['correlation'][d]),
                         'selection_null_mean':float(s['null_mean'][d]),
                         'selection_p':float(s['p'][d]),'selection_holm_p':float(res['selection_holm_p'][d]),
                         'selected':int(d in res['selected_directions']),
                         'evaluation_corr':float(e['correlation'][d]),
                         'evaluation_null_mean':float(e['null_mean'][d]),
                         'evaluation_p_descriptive':float(e['p'][d])})
    tsv = out/'direction_u2_validation.tsv'
    with tsv.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t')
        w.writeheader(); w.writerows(rows)
    def summarize(label):
        res=results[label]; selected=res['selected_directions']; ev=res['evaluation']
        return {'selected_directions_zero_based':selected.tolist(),
                'selected_count':len(selected),
                'evaluation_selected_corr_mean':float(ev['correlation'][selected].mean()) if len(selected) else None,
                'evaluation_selected_positive_count':int((ev['correlation'][selected]>0).sum()),
                'evaluation_selected_nominal_p_le_0_05':int((ev['p'][selected]<=0.05).sum()),
                'selection_users':res['selection']['users'],
                'evaluation_users':ev['users'],
                'selection_target_events':res['selection']['target_events'],
                'evaluation_target_events':ev['target_events']}
    report={'protocol_version':'recast_e1_u2_direction_consistency_v1',
            'seed':args.seed,'complete':not args.smoke,'permutations':perms,
            'alpha':args.alpha,'candidate_directions':z.shape[1],
            'u2_users_total':len(u2),'u2_users_eligible':len(users),
            'excluded_items_no_u1_context':int((~eligible).sum()),
            'variants':{label:summarize(label) for label in results},
            'inputs_sha256':{p.name:sha256(p) for p in paths},
            'table_sha256':sha256(tsv),
            'limitations':['U2 within-user consistency, not held-out tree split gain.',
                           'Target-slot shuffle preserves target item frequency and user target counts, not full bipartite degree sequence.',
                           'U2 user halves are disjoint; candidate directions were derived from transductive U1 teacher.',
                           'Popularity residual is linear in log(1+U1 item degree), not a comprehensive popularity control.',
                           'Selection Holm correction applies to 32 directions per variant; variants are exploratory.',
                           'Evaluation nominal p-values are descriptive, not corrected confirmatory familywise tests.',
                           'U3 is never loaded.']}
    (out/'direction_u2_manifest.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report,indent=2))
    print(f'Wrote {tsv} and {out/"direction_u2_manifest.json"}')

if __name__=='__main__': main()
