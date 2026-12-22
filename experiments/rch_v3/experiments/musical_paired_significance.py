"""Paired warm-test bootstrap for Musical RCH vs CID-style.

Reuse the repository's exact checkpoint evaluation code. Does not retrain models.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from recommender.evaluate import histories, ranks
from recommender.model import Catalog, Trie, build_model
from scripts._stage import config, read


def per_example(rank):
    if rank is None or rank > 10:
        return (0.0, 0.0)
    return (1.0, 1.0 / math.log2(rank + 1))


def predict(run_dir, data, cfg, device):
    catalog = Catalog.build(data['items'], read(run_dir / 'item2sid.json'), cfg)
    model = build_model(cfg, catalog).to(device)
    model.load_state_dict(torch.load(run_dir / 'recommender.pt', map_location=device, weights_only=True))
    print(f'Running {run_dir.name} evaluation on {device}', flush=True)
    predicted = ranks(model, catalog, Trie(catalog, range(len(data['items']))), data['test'], histories(data), cfg, device)
    if len(predicted) != len(data['test']):
        raise ValueError('Unexpected prediction length')
    if any(pred_item != row[1] for (pred_item, _), row in zip(predicted, data['test'])):
        raise ValueError('Prediction order does not match events.json test rows')
    torch.cuda.empty_cache() if str(device).startswith('cuda') else None
    return np.asarray([per_example(rank) for _, rank in predicted], dtype=np.float64)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='.')
    parser.add_argument('--device', default='cpu', help='cuda:1, cuda:0, or cpu')
    parser.add_argument('--reps', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--reuse-scores', action='store_true', help='Skip model inference if previous scores exist')
    args = parser.parse_args()
    root = Path(args.root).resolve()
    base = root / 'results/Musical_Instruments'
    runs = ['rch_musical_e300', 'cid_style_musical_e300']
    score_path = base / 'paired_warm_rch_vs_cid_scores.npz'
    report_path = base / 'paired_warm_rch_vs_cid_significance.json'
    torch.set_grad_enabled(False)

    if args.reuse_scores:
        with np.load(score_path) as stored:
            scores_a = stored['rch']
            scores_b = stored['cid']
            n = int(stored['n_warm'])
    else:
        ds = [read(base / run / 'events.json') for run in runs]
        for key in ('items', 'users', 'test', 'cold'):
            if ds[0][key] != ds[1][key]:
                raise ValueError(f'Run event alignment mismatch: {key}')
        # Distinct user IDs are preserved by the shared user index.
        users = [row[0] for row in ds[0]['test']]
        if len(set(users)) != len(users):
            raise ValueError('Repeated test users: use user-cluster bootstrap instead')
        cold = set(ds[0]['cold'])
        warm_mask = np.fromiter((row[1] not in cold for row in ds[0]['test']), bool, count=len(ds[0]['test']))
        n = int(warm_mask.sum())
        if n == 0:
            raise ValueError('No warm test entries')
        print('Aligned test rows:', len(ds[0]['test']), 'warm:', n, flush=True)
        scores = []
        for run, data in zip(runs, ds):
            run_dir = base / run
            cfg = config(run_dir / 'config.yaml')
            torch.set_num_threads(cfg['threads'])
            outcome = predict(run_dir, data, cfg, args.device)
            scores.append(outcome[warm_mask])
            del outcome
        scores_a, scores_b = scores
        np.savez_compressed(score_path, rch=scores_a, cid=scores_b, n_warm=n)
        print('Saved per-example scores to', score_path, flush=True)

    if scores_a.shape != scores_b.shape or scores_a.shape != (n, 2):
        raise ValueError('Paired score shape mismatch')
    diff = scores_a - scores_b
    rng = np.random.default_rng(args.seed)
    reps = args.reps
    if reps < 100:
        raise ValueError('At least 100 resamples required')
    boot = np.empty((reps, 2), dtype=np.float64)
    # Chunk to avoid allocating a huge 10000 x 54072 index matrix.
    for start in range(0, reps, 32):
        stop = min(start + 32, reps)
        indices = rng.integers(0, n, size=(stop - start, n))
        boot[start:stop] = diff[indices].mean(axis=1)
    # Paired sign-flip permutation, two-sided; independent of bootstrap CI.
    permutation_extreme = np.zeros(2, dtype=np.int64)
    observed = diff.mean(axis=0)
    for start in range(0, reps, 32):
        size = min(32, reps - start)
        signs = rng.integers(0, 2, size=(size, n), dtype=np.int8) * 2 - 1
        perm = (signs @ diff) / n
        permutation_extreme += (np.abs(perm) >= np.abs(observed)).sum(axis=0)
    pvals = (permutation_extreme + 1) / (reps + 1)
    result = {'n_warm': n, 'bootstrap_resamples': reps, 'paired_permutation_resamples': reps, 'seed': args.seed, 'metrics': {}}
    for idx, metric in enumerate(('HR@10', 'NDCG@10')):
        ci = np.quantile(boot[:, idx], [0.025, 0.975])
        result['metrics'][metric] = {
            'rch_mean': float(scores_a[:, idx].mean()),
            'cid_mean': float(scores_b[:, idx].mean()),
            'difference': float(observed[idx]),
            'relative_improvement_percent': float(100 * observed[idx] / scores_b[:, idx].mean()),
            'bootstrap_95ci_difference': [float(ci[0]), float(ci[1])],
            'paired_sign_flip_p_two_sided': float(pvals[idx]),
        }
        print(f'{metric}: RCH={scores_a[:, idx].mean():.6f}, CID={scores_b[:, idx].mean():.6f}, '
              f'delta={observed[idx]:+.6f}, 95% CI=[{ci[0]:+.6f}, {ci[1]:+.6f}], p={pvals[idx]:.6f}')
    report_path.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print('Saved report:', report_path)


if __name__ == '__main__':
    main()
