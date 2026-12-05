"""Freeze reviewed main dataset v1, conservative groups and real-only splits.

Keep all pilot-linked groups in training; assign new groups with fixed seed before
model fitting. Source image paths in the published manifest are export-relative.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from prepare_main_dataset import write_csv


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',type=Path,required=True)
    ap.add_argument('--decisions',type=Path,required=True)
    ap.add_argument('--links',type=Path,required=True)
    ap.add_argument('--dataset',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    if args.output.exists():
        raise FileExistsError('Frozen versions must not be overwritten.')
    rows=read(args.input);by_id={r['id']:r for r in rows}
    decisions={r['id']:r for r in read(args.decisions)}
    assert set(decisions)==set(by_id)
    parents={r['candidate_group']:r['candidate_group'] for r in rows}
    def find(g):
        while parents[g]!=g:
            parents[g]=parents[parents[g]];g=parents[g]
        return g
    for link in read(args.links):
        assert link['a'] in by_id and link['b'] in by_id
        a=find(by_id[link['a']]['candidate_group']);b=find(by_id[link['b']]['candidate_group'])
        parents[max(a,b)]=min(a,b)
    pilot_roots={find(r['candidate_group']) for r in rows if r['origin']=='pilot'}
    kept=[];excluded=[];dimensions=Counter()
    for r in rows:
        r=dict(r)
        r['physical_group']=find(r['candidate_group'])
        r['decision']=decisions[r['id']]['decision']
        r['review_reason']=decisions[r['id']]['reason']
        r['pilot_linked']=str(r['physical_group'] in pilot_roots)
        r['path']=r['path'].split('boxcondition_v1/')[1]
        if r['decision']!='keep':
            r['split']='excluded';excluded.append(r);continue
        p=args.dataset/r['path']
        assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
        with Image.open(p) as im:
            im.load();dimensions[f'{im.width}x{im.height}']+=1
        r['split']='train';r['status']='accepted_v1_visual_review'
        kept.append(r)
    fresh=[r for r in kept if r['pilot_linked']=='False']
    y=np.array([int(r['label']) for r in fresh]);groups=np.array([r['physical_group'] for r in fresh])
    splitter=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=20261205)
    for fold,(_,ids) in enumerate(splitter.split(np.zeros((len(fresh),1)),y,groups)):
        for i in ids:fresh[i]['split']=['test','validation','train'][fold]
    split_groups={s:{r['physical_group'] for r in kept if r['split']==s} for s in ['train','validation','test']}
    assert not split_groups['train']&split_groups['validation']
    assert not split_groups['train']&split_groups['test']
    assert not split_groups['validation']&split_groups['test']
    assert all(r['split']=='train' for r in kept if r['pilot_linked']=='True')
    assert len({r['sha256'] for r in kept})==len(kept)
    splits={s:dict(images=sum(r['split']==s for r in kept),groups=len(split_groups[s]),
                  labels=dict(Counter(r['label'] for r in kept if r['split']==s))) for s in split_groups}
    assert all(set(v['labels'])=={'0','1'} for v in splits.values())
    args.output.mkdir(parents=True)
    write_csv(args.output/'manifest.csv',kept)
    write_csv(args.output/'excluded.csv',excluded)
    group_sizes=Counter(r['physical_group'] for r in kept)
    summary=dict(version='main_v1',reviewed_decisive_images=len(rows),accepted_images=len(kept),
        excluded_images=len(excluded),labels=dict(Counter(r['label'] for r in kept)),
        conservative_groups=len(group_sizes),largest_group_images=max(group_sizes.values()),
        dimensions=dict(dimensions),splits=splits,seed=20261205,
        splitting='All pilot-linked components train-only. Fresh groups assigned test/validation/train by fixed 3-fold StratifiedGroupKFold. No model results used.',
        features={k:dict(Counter(r[k] if r[k] else 'unknown' for r in kept)) for k in ['graphics','tape','marks']},
        test_evaluated=False,manifest_sha256=hashlib.sha256((args.output/'manifest.csv').read_bytes()).hexdigest(),
        limitations=['Visual photographic screening is not independent source authentication.',
                    'Candidate groups are conservative leakage-control components, not verified independent physical boxes.',
                    'Transitive candidate over-grouping retained rather than risk splitting suspected relatives.',
                    'No unseen-design generalization claim; pilot feature tags are missing, not false.',
                    'Visual review is assistant screening against user labels, not expert inter-rater validation.'])
    (args.output/'data_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    axes[0].bar(['Retained','Excluded'],[len(kept),len(excluded)],color=['#246b91','#aab7c4']);axes[0].set_title('Review outcomes (302 decisive labels)')
    axes[1].bar(['Not punctured','Punctured'],[sum(r['label']=='0' for r in kept),sum(r['label']=='1' for r in kept)],color=['#246b91','#d88732']);axes[1].set_title('Accepted labels')
    for label,color in [('0','#246b91'),('1','#d88732')]:
        vals=[splits[s]['labels'].get(label,0) for s in splits]
        bottom=[splits[s]['labels'].get('0',0) if label=='1' else 0 for s in splits]
        axes[2].bar(list(splits),vals,bottom=bottom,label=['Not punctured','Punctured'][int(label)],color=color)
    axes[2].set_title('Locked splits');axes[2].legend()
    for ax in axes:ax.set_ylabel('Images')
    fig.tight_layout();fig.savefig(args.output/'data_overview.svg');plt.close(fig)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
