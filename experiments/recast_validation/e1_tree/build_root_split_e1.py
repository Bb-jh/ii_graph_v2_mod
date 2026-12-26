#!/usr/bin/env python3
"""E1-04 exploratory root split: U1-only candidates, U2 selection/evaluation.

This is a ROOT pilot, not the frozen C1 node-local tree or a confirmatory test.
U3 never loaded. Target-slot null preserves target-side item frequencies and per-user
slot counts, not the complete bipartite degree sequence.
"""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def views(histories, users, seed):
    rng = np.random.default_rng(seed)
    ctx, tgt, owner = [], [], []
    for user in users:
        items = histories[user]
        perm = rng.permutation(items)
        n = max(1, len(perm) // 2)
        a, b = perm[:n], perm[n:]
        if len(b) == 0:
            continue
        idx = len(ctx)
        ctx.append(a)
        tgt.extend(b.tolist())
        owner.extend([idx] * len(b))
    return ctx, np.asarray(tgt, dtype=np.int32), np.asarray(owner, dtype=np.int32)


def counts_for_context(labels, ctx, k):
    result = np.zeros((len(ctx), k), dtype=np.float64)
    for u, items in enumerate(ctx):
        result[u] = np.bincount(labels[items], minlength=k)
    return result


def score(labels, v, prior, tau, target_override=None):
    ctx, target, owner = v
    target = target if target_override is None else target_override
    k = len(prior)
    context_counts = counts_for_context(labels, ctx, k)
    probs = (context_counts + tau * prior[None, :]) / (context_counts.sum(axis=1, keepdims=True) + tau)
    y = labels[target]
    model_ce = -np.log(np.clip(probs[owner, y], 1e-12, 1)).mean()
    prior_ce = -np.log(np.clip(prior[y], 1e-12, 1)).mean()
    return float(prior_ce - model_ce), float(prior_ce), float(model_ce)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--split-dir', type=Path, required=True)
    p.add_argument('--directions-npz', type=Path, required=True)
    p.add_argument('--direction-tsv', type=Path, required=True)
    p.add_argument('--behavior-npz', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--k-values', type=int, nargs='+', default=[2, 3, 4, 5])
    p.add_argument('--variant', choices=['raw', 'u1_degree_residual'], default='raw')
    p.add_argument('--tau', type=float, default=2.0)
    p.add_argument('--permutations', type=int, default=999)
    p.add_argument('--alpha', type=float, default=0.05)
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    if a.tau <= 0 or a.permutations < 19 or not 0 < a.alpha < 1:
        p.error('tau>0, permutations>=19, alpha in (0,1) required')
    if len(set(a.k_values)) != len(a.k_values) or min(a.k_values) < 2:
        p.error('k-values must be unique and >=2')
    inputs = [a.data_dir/'train.jsonl', a.data_dir/'item_mapping.tsv',
              a.split_dir/'user_split.tsv', a.directions_npz, a.direction_tsv, a.behavior_npz]
    for f in inputs:
        if not f.is_file(): p.error(f'Missing input: {f}')
    with np.load(a.directions_npz, allow_pickle=False) as f:
        ids = f['item_ids'].astype(str)
        eligible = f['eligible_mask'].astype(bool)
        components = f['components'].astype(np.float64)
        mean = f['mean'].astype(np.float64)
    with np.load(a.behavior_npz, allow_pickle=False) as f:
        behavior = f['item_embeddings'].astype(np.float64)
    if behavior.shape != (len(ids), components.shape[1]):
        raise ValueError('Behavior and direction dimensionality mismatch')
    selected = []
    with a.direction_tsv.open(newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f, delimiter='\t'):
            if r['variant'] == a.variant and int(r['selected']) == 1:
                selected.append(int(r['direction']))
    selected = sorted(set(selected))
    if not selected: raise ValueError('No selected directions in E1-03b TSV')
    if max(selected) >= len(components): raise ValueError('Selected direction outside PCA components')
    mapping = {}
    with (a.data_dir/'item_mapping.tsv').open(newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f, delimiter='\t'):
            mapping[r['parent_asin']] = int(r['item_id'])
    if len(mapping) != len(ids) or any(ids[i] != asin for asin, i in mapping.items()):
        raise ValueError('NPZ / item_mapping.tsv alignment mismatch')
    u2 = set()
    with (a.split_dir/'user_split.tsv').open(newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f, delimiter='\t'):
            if r['split'] == 'U2': u2.add(r['user_id'])
    histories = defaultdict(set)
    with (a.data_dir/'train.jsonl').open(encoding='utf-8') as f:
        for line in f:
            if not line.strip(): continue
            r = json.loads(line)
            if r['user_id'] in u2:
                idx = mapping[r['parent_asin']]
                if eligible[idx]: histories[r['user_id']].add(idx)
    histories = {u: np.asarray(sorted(v), dtype=np.int32) for u, v in histories.items() if len(v) >= 2}
    users = sorted(histories)
    rng = np.random.default_rng(a.seed)
    users = [users[i] for i in rng.permutation(len(users))]
    cut = int(len(users) * .5)
    select_v = views(histories, users[:cut], a.seed + 11)
    eval_v = views(histories, users[cut:], a.seed + 17)
    if len(select_v[1]) == 0 or len(eval_v[1]) == 0: raise ValueError('Empty U2 split')
    # Fixed U1-only candidate features. PCA is fitted on OOF content predictions,
    # but KMeans is fitted on U1 item behavior embeddings, not U2 data.
    projected = (behavior - mean) @ components[selected].T
    train_x = projected[eligible]
    # Normalize each direction by U1 behavioral standard deviation to avoid
    # arbitrary scale dominance; same transformation for all items.
    sd = np.maximum(train_x.std(axis=0), 1e-10)
    train_x = (train_x - train_x.mean(axis=0)) / sd
    candidate = {}
    for k in a.k_values:
        km = KMeans(n_clusters=k, random_state=a.seed, n_init=10, max_iter=300)
        fit_labels = km.fit_predict(train_x)
        labels = np.full(len(ids), -1, dtype=np.int16)
        labels[eligible] = fit_labels
        counts = np.bincount(labels[eligible], minlength=k)
        if counts.min() < 50:
            print(f'WARNING k={k}: minimum cluster size {counts.min()} <50')
        # Prior is estimated from U2-selection target only, frozen for evaluation.
        prior_counts = np.bincount(labels[select_v[1]], minlength=k)
        prior = (prior_counts + 1.0) / (prior_counts.sum() + k)
        sel_gain, sel_prior_ce, sel_model_ce = score(labels, select_v, prior, a.tau)
        ev_gain, ev_prior_ce, ev_model_ce = score(labels, eval_v, prior, a.tau)
        candidate[k] = dict(labels=labels, prior=prior, sizes=counts,
                            selection_gain=sel_gain, selection_prior_ce=sel_prior_ce,
                            selection_model_ce=sel_model_ce, evaluation_gain=ev_gain,
                            evaluation_prior_ce=ev_prior_ce, evaluation_model_ce=ev_model_ce)
        print(f'k={k} selection_gain={sel_gain:.6f} evaluation_gain={ev_gain:.6f} min_size={counts.min()}', flush=True)
    # Family-wise maxT permutation test on the U2-selection set. All candidate
    # k's share each target permutation; context and target marginal fixed.
    perms = 39 if a.smoke else a.permutations
    sel_null = {k: np.zeros(perms) for k in candidate}
    eval_null = {k: np.zeros(perms) for k in candidate}
    for j in range(perms):
        rng_s = np.random.default_rng(a.seed + 10000 + j)
        rng_e = np.random.default_rng(a.seed + 20000 + j)
        shuffled_s = rng_s.permutation(select_v[1])
        shuffled_e = rng_e.permutation(eval_v[1])
        for k, c in candidate.items():
            sel_null[k][j] = score(c['labels'], select_v, c['prior'], a.tau, shuffled_s)[0]
            eval_null[k][j] = score(c['labels'], eval_v, c['prior'], a.tau, shuffled_e)[0]
    max_null = np.max(np.stack([sel_null[k] for k in candidate]), axis=0)
    for k, c in candidate.items():
        c['selection_maxT_p'] = float((1 + (max_null >= c['selection_gain']).sum()) / (perms + 1))
        c['evaluation_p_descriptive'] = float((1 + (eval_null[k] >= c['evaluation_gain']).sum()) / (perms + 1))
    eligible_k = [k for k, c in candidate.items() if c['selection_gain'] > 0 and c['selection_maxT_p'] <= a.alpha]
    chosen = max(eligible_k, key=lambda k: candidate[k]['selection_gain']) if eligible_k else None
    out = a.output_dir
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, c in candidate.items():
        rows.append({'k': k, 'cluster_sizes': ','.join(map(str,c['sizes'])),
                     'selection_gain_nats':c['selection_gain'], 'selection_maxT_p':c['selection_maxT_p'],
                     'evaluation_gain_nats':c['evaluation_gain'],
                     'evaluation_p_descriptive':c['evaluation_p_descriptive']})
    table = out/'root_candidates_e1.tsv'
    with table.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t')
        w.writeheader(); w.writerows(rows)
    artifact = out/'root_split_e1.npz'
    if chosen is not None:
        c = candidate[chosen]
        np.savez_compressed(artifact, item_ids=ids, eligible_mask=eligible,
                            labels=c['labels'], selected_directions=np.asarray(selected,dtype=np.int16),
                            k=np.int16(chosen), selection_prior=c['prior'].astype(np.float32))
    report = {'protocol_version':'recast_e1_root_pilot_v1','complete':not a.smoke,
              'seed':a.seed,'variant':a.variant,'tau':a.tau,'permutations':perms,
              'u2_selection_users':cut,'u2_evaluation_users':len(users)-cut,
              'selection_target_events':len(select_v[1]),'evaluation_target_events':len(eval_v[1]),
              'selected_directions':selected,'candidate_k':a.k_values,
              'chosen_k':chosen,'selection_pass':chosen is not None,
              'candidates':{str(k):{'sizes':c['sizes'].tolist(),
                    'selection_gain_nats':c['selection_gain'],
                    'selection_maxT_p':c['selection_maxT_p'],
                    'evaluation_gain_nats':c['evaluation_gain'],
                    'evaluation_p_descriptive':c['evaluation_p_descriptive']} for k,c in candidate.items()},
              'input_sha256':{str(path):digest(path) for path in inputs},
              'table_sha256':digest(table),
              'artifact_sha256':digest(artifact) if chosen is not None else None,
              'limitations':[
                'Exploratory global root split; not node-local recursive C1, no MDL.',
                'U2-selection was previously used to screen directions in E1-03b; maxT only corrects k selection conditional on that screen, not joint direction/k selection.',
                'U2-evaluation users are disjoint from U2-selection and have not been used for tuning in this script; repeated human-in-the-loop evaluation can invalidate confirmatory status.',
                'Target-slot permutation preserves target item frequencies and user target counts, not full bipartite degree sequence.',
                'U1 SVD teacher is transductive; U3 is not accessed.',
                'No popularity-only predictor, full degree-preserving edge-swap null, or cold-item validation in this pilot.',
                'History predictor uses fixed Dirichlet-smoothed child histogram; tau is preselected, not tuned.',
              ]}
    (out/'root_split_manifest.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:report[k] for k in ['complete','chosen_k','selection_pass','candidates']},indent=2))
    print(f'Wrote {table}, {out/"root_split_manifest.json"}' + (f', {artifact}' if chosen else ' (no root artifact: no candidate passed)'))

if __name__ == '__main__': main()
