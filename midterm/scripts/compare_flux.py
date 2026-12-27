"""Compare both accepted edits per matched pair against real-only training."""
import argparse, csv, json, os
from pathlib import Path
import numpy as np
import torch
from run_main_baseline import extract, fit_classifier, metrics, average_precision_score, write_csv

root = Path(__file__).resolve().parents[1]
def read(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', type=Path)
    args = parser.parse_args()
    os.environ['TORCH_HOME'] = str(root/'outputs/torch_cache')
    torch.set_num_threads(4)
    torch.manual_seed(42)
    np.random.seed(42)
    base = root/'reports/main_dataset/v1'
    batch = root/'outputs/flux_main_200_v1'
    audit = batch/'review_audit_38de56d7ac73'
    data = read(base/'manifest.csv')
    train = {r['id']:r for r in data if r['split']=='train'}
    val = [r for r in data if r['split']=='validation']
    assert len(train)==133 and len(val)==43
    assert not {r['physical_group'] for r in train.values()} & {r['physical_group'] for r in data if r['split']!='train'}
    rows = list(train.values()) + val
    pairs = read(audit/'matched_candidates.csv')
    assert len(pairs)==64 and len({r['output_sha256'] for r in pairs})==64
    for i,j in zip(pairs[::2],pairs[1::2]):
        assert (i['arm'],j['arm'])==('generic','targeted')
        assert all(i[k]==j[k] for k in ['source_id','pair_id','intended_label'])
    for r in pairs:
        source = train[r['source_id']]
        assert source['label']==r['intended_label'] and source['sha256']==r['source_sha256']
        assert r['effective_status']=='accept'
        rows.append(dict(path=batch/r['pair_id']/(r['arm']+'.png'),sha256=r['output_sha256'],label=source['label']))
    x,device = extract(rows,args.dataset)
    y = np.array([int(r['label']) for r in rows])
    predictions = [dict(id=r['id'],label=r['label'],graphics=r['graphics']) for r in val]
    results = {}
    ref = read(base/'validation_predictions.csv')
    assert [r['id'] for r in val]==[r['id'] for r in ref]
    for name,extra in [('real',[]),('generic',range(176,240,2)),('targeted',range(177,240,2))]:
        idx = list(range(133))+list(extra)
        clf = fit_classifier(x[idx],y[idx])
        scores = clf.predict_proba(x[133:176])[:,1]
        pred = (scores>=.5).astype(int)
        if name=='real':
            assert pred.tolist()==[int(r['prediction']) for r in ref]
        for r,p,s in zip(predictions,pred,scores):
            r[name]=int(p)
            r[name+'_score']=float(s)
        results[name]=dict(**metrics(y[133:176],pred),average_precision=average_precision_score(y[133:176],scores),
            training_images=len(idx), errors=[r['id'] for r in predictions if r[name]!=int(r['label'])])
    out = root/'reports/main_dataset/flux_comparison'
    out.mkdir(exist_ok=True)
    write_csv(out/'predictions.csv',predictions)
    report=dict(device=device,unique_sources=len({r['source_id'] for r in pairs}),validation=results,
        review=json.loads((audit/'summary.json').read_text()),reserved_test_evaluated=False)
    (out/'results.json').write_text(json.dumps(report,indent=2))
    print(report['unique_sources'],results)

if __name__=='__main__':
    main()
