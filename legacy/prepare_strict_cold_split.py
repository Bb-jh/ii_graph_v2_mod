#!/usr/bin/env python3
"""Strict cold-item split derived from an existing frozen 5core_v2 split (stdlib only).

Why derive instead of re-processing raw data:
  same item universe + item_mapping.tsv -> existing CLIP embeddings stay aligned.

Policy
  * item release time  = first interaction timestamp of the item (Amazon has no reliable release date)
  * cutoff T           = release time of the item at the (1 - cold_frac) quantile
  * cold items         = items released at or after T  (never seen in any training data)
  * training period    = all events with ts < T  -> contains NO cold-item event by construction
  * val items          = random fraction of non-cold items, tagged for content-realizability checks
                         (their events are kept; downstream code decides how to hold them out)
  * users              = hash-based U1 / U2 / U3 (default 50/25/25), deterministic given seed
  * train.jsonl        = each user's training-period events except the last one
  * valid.jsonl        = each user's last training-period event (warm, for T5 early stopping)
  * test.jsonl         = each user's FIRST event at/after T, history = training-period events;
                         target tagged warm/cold, catalog = items released at or before target ts
Users with no training-period history are dropped from evaluation (counted in manifest).
"""
import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path


def load_events(src):
    events = []
    for part in ('train', 'valid', 'test'):
        with (src / f'{part}.jsonl').open(encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    events.append((r['user_id'], r['parent_asin'], int(r['timestamp'])))
    return events


def user_bucket(uid, seed, fracs):
    h = int(hashlib.sha256(f'{seed}:{uid}'.encode()).hexdigest()[:12], 16) / 16 ** 12
    acc = 0.0
    for name, fr in zip(('U1', 'U2', 'U3'), fracs):
        acc += fr
        if h < acc:
            return name
    return 'U3'


def write_jsonl(path, rows):
    with path.open('w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--src', type=Path, required=True, help='frozen 5core_v2 dir (train/valid/test.jsonl, item_mapping.tsv)')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--cold-frac', type=float, default=0.10, help='fraction of items (latest released) made cold')
    p.add_argument('--val-frac', type=float, default=0.10, help='fraction of non-cold items tagged val')
    p.add_argument('--user-fracs', default='0.5,0.25,0.25', help='U1,U2,U3')
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    fracs = [float(x) for x in a.user_fracs.split(',')]
    assert len(fracs) == 3 and abs(sum(fracs) - 1) < 1e-9, 'user fracs must be 3 values summing to 1'
    if a.out.exists() and any(a.out.iterdir()):
        p.error(f'Refusing to overwrite nonempty output dir: {a.out}')
    a.out.mkdir(parents=True, exist_ok=True)

    events = load_events(a.src)
    events.sort(key=lambda e: (e[2], e[0], e[1]))
    first_ts = {}
    for u, i, t in events:
        if i not in first_ts:
            first_ts[i] = t

    # ---- item split -------------------------------------------------------------
    items_by_release = sorted(first_ts, key=lambda i: (first_ts[i], i))
    n_cold = int(round(len(items_by_release) * a.cold_frac))
    cutoff = first_ts[items_by_release[len(items_by_release) - n_cold]]
    cold = {i for i in items_by_release if first_ts[i] >= cutoff}  # ties at T go cold too
    warm = sorted(i for i in items_by_release if i not in cold)
    rng = random.Random(a.seed)
    val = set(rng.sample(warm, int(round(len(warm) * a.val_frac))))
    item_split = {i: ('cold' if i in cold else 'val' if i in val else 'fit') for i in first_ts}

    # ---- user sequences ----------------------------------------------------------
    seqs = defaultdict(list)
    for u, i, t in events:
        seqs[u].append((i, t))
    train, valid, test = [], [], []
    user_split = {}
    c = defaultdict(int)
    for u, seq in seqs.items():
        user_split[u] = user_bucket(u, a.seed, fracs)
        hist = [(i, t) for i, t in seq if t < cutoff]
        future = [(i, t) for i, t in seq if t >= cutoff]
        if len(hist) >= 2:
            train += [dict(user_id=u, parent_asin=i, timestamp=t) for i, t in hist[:-1]]
            valid.append(dict(user_id=u, parent_asin=hist[-1][0], timestamp=hist[-1][1]))
        elif len(hist) == 1:
            train.append(dict(user_id=u, parent_asin=hist[0][0], timestamp=hist[0][1]))
            c['users_single_hist_train_only'] += 1
        if future:
            if not hist:
                c['eval_users_dropped_no_history'] += 1
                continue
            i, t = future[0]
            test.append(dict(user_id=u, parent_asin=i, timestamp=t,
                             target_type='cold' if i in cold else 'warm', user_split=user_split[u]))

    # ---- leakage audit (hard failures) -------------------------------------------
    for name, rows in (('train', train), ('valid', valid)):
        bad = [r for r in rows if r['parent_asin'] in cold or r['timestamp'] >= cutoff]
        if bad:
            raise RuntimeError(f'LEAK: {len(bad)} {name} rows contain cold items or post-cutoff events')
    if any(first_ts[r['parent_asin']] > r['timestamp'] for r in test):
        raise RuntimeError('Catalog violation: a test target was released after its own timestamp')

    # ---- write -------------------------------------------------------------------
    write_jsonl(a.out / 'train.jsonl', train)
    write_jsonl(a.out / 'valid.jsonl', valid)
    write_jsonl(a.out / 'test.jsonl', test)
    (a.out / 'item_mapping.tsv').write_bytes((a.src / 'item_mapping.tsv').read_bytes())
    with (a.out / 'item_split.tsv').open('w', encoding='utf-8') as f:
        f.write('parent_asin\tfirst_ts\tsplit\n')
        for i in items_by_release:
            f.write(f'{i}\t{first_ts[i]}\t{item_split[i]}\n')
    with (a.out / 'user_split.tsv').open('w', encoding='utf-8') as f:
        f.write('user_id\tsplit\n')
        for u in sorted(user_split):
            f.write(f'{u}\t{user_split[u]}\n')

    n_items = len(first_ts)
    cold_test = sum(r['target_type'] == 'cold' for r in test)
    train_items = {r['parent_asin'] for r in train} | {r['parent_asin'] for r in valid}
    manifest = dict(
        version='strict_cold_v1', source=str(a.src), seed=a.seed,
        policy=dict(release_time='first interaction timestamp', cold_frac=a.cold_frac,
                    val_frac=a.val_frac, user_fracs=fracs,
                    test='first post-cutoff event per user; history = pre-cutoff events',
                    valid='last pre-cutoff event per user'),
        cutoff_ts=cutoff,
        items=dict(total=n_items, fit=sum(v == 'fit' for v in item_split.values()),
                   val=len(val), cold=len(cold),
                   warm_items_never_in_train=len(set(warm) - train_items)),
        events=dict(total=len(events), pre_cutoff=sum(t < cutoff for _, _, t in events),
                    post_cutoff=sum(t >= cutoff for _, _, t in events),
                    train=len(train), valid=len(valid), test=len(test)),
        test_targets=dict(cold=cold_test, warm=len(test) - cold_test,
                          by_user_split={s: sum(r['user_split'] == s for r in test) for s in ('U1', 'U2', 'U3')},
                          cold_by_user_split={s: sum(r['user_split'] == s and r['target_type'] == 'cold' for r in test)
                                              for s in ('U1', 'U2', 'U3')}),
        users=dict(total=len(seqs), **{k: v for k, v in c.items()},
                   by_split={s: sum(v == s for v in user_split.values()) for s in ('U1', 'U2', 'U3')}),
        leakage_audit='PASS: no cold item and no post-cutoff event in train/valid; all test targets released by their timestamp',
        caveats=['5-core property is not re-enforced after the time split',
                 'only the first post-cutoff event per user is evaluated',
                 'val items are tags only; their events remain in train'],
    )
    manifest['file_sha256'] = {n: sha256(a.out / n) for n in
                               ('train.jsonl', 'valid.jsonl', 'test.jsonl', 'item_split.tsv', 'user_split.tsv')}
    (a.out / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({k: manifest[k] for k in ('cutoff_ts', 'items', 'events', 'test_targets', 'users')}, indent=2))


if __name__ == '__main__':
    main()
