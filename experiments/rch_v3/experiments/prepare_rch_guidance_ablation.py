#!/usr/bin/env python3
"""Prepare isolated RCH v3 G1/G2 tokenizer ablations using saved fit-only teacher.

Usage: python experiments/prepare_rch_guidance_ablation.py --root .
"""
import argparse
import json
import shutil
from pathlib import Path

import yaml

RUNS = {
    'G1': ('rch_g1_guidance', [0.2, 1.0, 0.5]),
    'G2': ('rch_g2_guidance', [0.4, 1.0, 0.5]),
}
REQUIRED = ['events.json','content.npz','tree.json','item_paths.json','teacher_summary.json']


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--root', type=Path, default=Path.cwd())
    a.add_argument('--source-run', default='rch_v3_e300')
    a.add_argument('--models', nargs='+', choices=list(RUNS), default=['G1','G2'])
    args = a.parse_args()
    root = args.root.resolve()
    base = root/'results'/'Industrial_and_Scientific'
    src = base/args.source_run
    original = src/'config.yaml'
    if not original.exists():
        raise FileNotFoundError(f'Missing source config: {original}')
    cfg = yaml.safe_load(original.read_text())
    if not isinstance(cfg, dict) or cfg.get('dataset')!='Industrial_and_Scientific':
        raise ValueError('Unexpected config dataset')
    if cfg['tokenizer'].get('tree_weights') != [0.1,0.5,0.5]:
        raise ValueError(f'Unexpected original tree_weights: {cfg["tokenizer"].get("tree_weights")!r}')
    for fname in REQUIRED:
        if not (src/fname).is_file():
            raise FileNotFoundError(f'Missing teacher input: {src/fname}')
    events = json.loads((src/'events.json').read_text())
    paths = json.loads((src/'item_paths.json').read_text())
    fit_asins = {events['items'][i] for i in events['fit']}
    if set(paths) != fit_asins:
        raise ValueError(f'Fit teacher mismatch: paths={len(paths)} fit={len(fit_asins)}')
    for key in ('train_recommender','evaluate'):
        if not (root/'scripts'/f'{key}.py').exists():
            raise FileNotFoundError(f'Missing {key} script')
    for short in args.models:
        run_name, weights = RUNS[short]
        dst = base/run_name
        if dst.exists() and any(dst.iterdir()):
            raise FileExistsError(f'Abortion: nonempty output already exists: {dst}')
        dst.mkdir(parents=True, exist_ok=True)
        for fname in REQUIRED:
            shutil.copy2(src/fname, dst/fname)
        variant = json.loads(json.dumps(cfg))
        variant['run'] = run_name
        variant['tokenizer']['tree_weights'] = weights
        config_path = root/'configs'/f'{run_name}.yaml'
        if config_path.exists():
            raise FileExistsError(f'Config already exists: {config_path}')
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(yaml.safe_dump(variant, sort_keys=False, allow_unicode=True))
        # scripts._stage requires the teacher stage to be marked complete.
        # Teacher outputs are immutable copies, so do not rerun teacher.
        (dst/'.build_teacher.done').touch()
        print(f'PREPARED {short}: run={run_name} tree_weights={weights}', flush=True)
        print(f'  Config: {config_path}', flush=True)
        print(f'  Output: {dst}', flush=True)
    print('Preparation complete. Train tokenizer -> generate SID -> inspect collisions -> T5.', flush=True)


if __name__=='__main__':
    main()
