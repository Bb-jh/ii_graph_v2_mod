#!/usr/bin/env python3
"""Post-hoc RCH Teacher/Code agreement and potential anchor coverage (CPU only).

Uses ONLY saved item_paths.json (fit labels), item2sid.json, and events.json.
The anchor-eligibility measures are corpus-level proxies, NOT the exact
training minibatch anchor ratio in tokenizer/model.py.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_mutual_info_score, normalized_mutual_info_score


def read(path):
    with path.open(encoding='utf-8') as f:
        return json.load(f)


def choose(values, n):
    return sum(v*(v-1)//2 for v in values) if n >= 2 else 0


def analyze_group(rows):
    """rows contain (true_child_label, observed_code_token)."""
    n = len(rows)
    children = Counter(t for t, c in rows)
    codes = Counter(c for t, c in rows)
    joints = Counter(rows)
    same_child_pairs = choose(children.values(), n)
    same_code_pairs = choose(codes.values(), n)
    both_pairs = choose(joints.values(), n)
    diff_child_pairs = n*(n-1)//2 - same_child_pairs
    labels = [t for t, c in rows]
    preds = [c for t, c in rows]
    informative = len(children) >= 2 and len(codes) >= 2 and n >= 3
    return {
        'n': n, 'num_children': len(children), 'num_codes': len(codes),
        'same_child_pairs': same_child_pairs, 'diff_child_pairs': diff_child_pairs,
        'same_code_given_same_child': both_pairs/same_child_pairs if same_child_pairs else None,
        'same_code_given_different_child': (same_code_pairs-both_pairs)/diff_child_pairs if diff_child_pairs else None,
        'ami': float(adjusted_mutual_info_score(labels, preds)) if informative else None,
        'nmi': float(normalized_mutual_info_score(labels, preds)) if informative else None,
        'both_pairs': both_pairs, 'diff_child_same_code_pairs': same_code_pairs-both_pairs,
        'candidate_anchor_items': sum(cnt for child, cnt in children.items() if cnt >= 2) if len(children)>=2 else 0,
        'eligible_positive_items': sum(cnt for child,cnt in children.items() if cnt>=2) if len(children)>=2 else 0,
        'items_with_positive_and_negative': sum(cnt for child,cnt in children.items() if cnt>=2 and n>cnt) if len(children)>=2 else 0,
    }


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.cwd())
    p.add_argument('--dataset',default='Musical_Instruments')
    p.add_argument('--run',default='rch_musical_e300')
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    run=args.root.resolve()/'results'/args.dataset/args.run
    events=read(run/'events.json')
    true=read(run/'item_paths.json')
    sid=read(run/'item2sid.json')
    items=events['items']
    fit=[int(i) for i in events['fit']]
    assert len(set(fit))==len(fit)
    assert len(set(items))==len(items)
    fit_ids=[items[i] for i in fit]
    assert set(fit_ids)==set(true), f'Fit labels mismatch: fit={len(fit_ids)}, paths={len(true)}'
    assert set(items).issubset(set(sid)), 'SID coverage mismatch'
    paths={k:(v['path'] if isinstance(v,dict) else v) for k,v in true.items()}
    assert all(isinstance(v,list) for v in paths.values())
    codes={k:sid[k] for k in fit_ids}
    assert all(isinstance(v,list) for v in codes.values()), 'Expected item2sid lists'
    depths=sorted(set(range(1,max(len(x) for x in paths.values())+1)))
    levels=max(len(v) for v in codes.values())
    print('DATASET',args.dataset,'RUN',args.run)
    print('FIT',len(fit),'CATALOG',len(items),'SID LENGTH',levels,'TEACHER MAX DEPTH',max(depths))
    print('NOTE: Corpus-level anchor eligibility is NOT training-batch anchor ratio.')
    output={'dataset':args.dataset,'run':args.run,'fit_items':len(fit),'catalog_items':len(items),'levels':[]}
    for d in depths:
        # Teacher child at depth d (1-indexed) is compared with RQ code at depth d.
        # Only items whose teacher has that child participate.
        eligible=[k for k in fit_ids if len(paths[k])>=d and len(codes[k])>=d]
        byparent=defaultdict(list)
        bystratum=defaultdict(list)
        for k in eligible:
            t=tuple(str(x) for x in paths[k][:d-1]); child=str(paths[k][d-1])
            c=str(codes[k][d-1]); prefix=tuple(str(x) for x in codes[k][:d-1])
            byparent[t].append((child,c))
            bystratum[(t,prefix)].append((child,c))

        parent_out=[]
        numer_same=denom_same=numer_diff=denom_diff=0
        ami_weight=ami_n=0
        for parent,rows in sorted(byparent.items()):
            a=analyze_group(rows)
            a['teacher_parent']=list(parent)
            parent_out.append(a)
            numer_same+=a['both_pairs']; denom_same+=a['same_child_pairs']
            numer_diff+=a['diff_child_same_code_pairs']; denom_diff+=a['diff_child_pairs']
            if a['ami'] is not None:
                ami_weight+=a['ami']*a['n']; ami_n+=a['n']

        stratum_out=[]
        potential=0; potential_by_parent=Counter(); informative_groups=0
        for (parent,prefix),rows in sorted(bystratum.items()):
            a=analyze_group(rows)
            eligible_anchor=a['items_with_positive_and_negative']
            potential+=eligible_anchor
            potential_by_parent[parent]+=eligible_anchor
            if eligible_anchor: informative_groups+=1
            stratum_out.append({'teacher_parent':list(parent),'code_prefix':list(prefix),
                                'n':a['n'],'children':a['num_children'],
                                'eligible_anchor_items':eligible_anchor})
        fraction=potential/len(eligible) if eligible else 0.
        d_out={'depth':d,'fit_eligible':len(eligible),'num_teacher_parents':len(byparent),
               'parent_weighted_ami':ami_weight/ami_n if ami_n else None,
               'same_code_given_same_child':numer_same/denom_same if denom_same else None,
               'same_code_given_different_child':numer_diff/denom_diff if denom_diff else None,
               'potential_anchor_items_in_full_fit':potential,
               'potential_anchor_fraction_of_depth_eligible':fraction,
               'potential_anchor_fraction_of_all_fit':potential/len(fit),
               'num_hard_prefix_strata':len(bystratum),
               'num_hard_prefix_strata_with_pos_and_neg':informative_groups,
               'teacher_parents':parent_out,'strata':stratum_out}
        output['levels'].append(d_out)
        print(f'\nDEPTH {d} | teacher-eligible={len(eligible)} | parents={len(byparent)}')
        print('  parent-weighted AMI:',round(d_out['parent_weighted_ami'],5) if ami_n else 'N/A')
        print('  P(same code | same teacher child):',round(d_out['same_code_given_same_child'],5) if denom_same else 'N/A')
        print('  P(same code | diff teacher child):',round(d_out['same_code_given_different_child'],5) if denom_diff else 'N/A')
        print('  HARD-PREFIX structural candidate anchors: ',f'{potential}/{len(eligible)} = {fraction:.4%}',sep='')
        print('  hard prefix strata / with both positives and negatives:',len(bystratum),'/',informative_groups)
        print('  (Actual minibatch anchors may be much lower due to batch sampling and loss implementation.)')
        print('  Teacher parent breakdown (top 12 by size):')
        for r in sorted(parent_out,key=lambda x:-x['n'])[:12]:
            print('   parent=',r['teacher_parent'],'n=',r['n'],'children=',r['num_children'],
                  'AMI=',None if r['ami'] is None else round(r['ami'],4),
                  'same-child agree=',None if r['same_code_given_same_child'] is None else round(r['same_code_given_same_child'],4))

    out=args.output or run/'teacher_code_anchor_analysis.json'
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(output,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
    print('\nSAVED',out)

if __name__=='__main__':
    main()
