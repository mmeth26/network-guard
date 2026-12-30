"""Evaluate your locally generated Network Guard v3 models without fitting."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import webbrowser
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, average_precision_score
import network_guard_v3 as v3


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def metrics(y,pred,score):
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {'rows':len(y),'true_positive':int(tp),'false_positive':int(fp),'false_negative':int(fn),'true_negative':int(tn),
            'precision':float(precision_score(y,pred,zero_division=0)) if pred.any() else None,
            'recall':float(recall_score(y,pred,zero_division=0)) if (y==1).any() else None,
            'f1':float(f1_score(y,pred,zero_division=0)) if (y==1).any() else None,
            'false_positive_rate':float(fp/(fp+tn)) if fp+tn else None,
            'average_precision':float(average_precision_score(y,score)) if len(np.unique(y))==2 else None}


def evaluate(model_path,metrics_path,normal_path,dev_path,test_path,out,limit=50000):
    out=Path(out)
    if out.exists():raise ValueError('Use a fresh output directory')
    paths=[Path(p).resolve() for p in [normal_path,dev_path,test_path]]
    if len(set(paths))!=3:raise ValueError('New-day CSV must differ from both earlier CSVs')
    saved=json.loads(Path(metrics_path).read_text())
    if saved.get('split_identity_overlap')!=0 or saved.get('features')!=v3.FEATURES:
        raise ValueError('Expected metrics from the v3 grouped run')
    if saved.get('cleaning',{}).get('normal',{}).get('sampled_rows')!=limit or saved.get('cleaning',{}).get('development',{}).get('sampled_rows')!=limit:
        raise ValueError('max-rows must match the original v3 run to reconstruct its sampled identities')
    before=digest(model_path)
    # Only load models you generated locally. Pickle/joblib is not a safe interchange format.
    bundle=joblib.load(model_path)
    if bundle['features']!=v3.FEATURES or bundle['thresholds']!=saved['thresholds']:
        raise ValueError('Model and metrics do not match')
    print('Reconstructing earlier sampled identities (no training)...')
    n=v3.load(normal_path,limit,42);d=v3.load(dev_path,limit,43)
    if len(n)!=saved['cleaning']['normal']['sampled_rows'] or len(d)!=saved['cleaning']['development']['sampled_rows']:
        raise ValueError('Source files do not reconstruct the recorded sample sizes')
    previous=set(v3.identities(n))|set(v3.identities(d))
    print('Loading new capture and applying frozen models...')
    test=v3.load(test_path,limit,44)
    overlap=v3.identities(test).isin(previous).to_numpy()
    xi=bundle['if_preprocess'].transform(test[v3.FEATURES])
    xr=bundle['rf_preprocess'].transform(test[v3.FEATURES])
    scores={'isolation_forest':-bundle['isolation_forest'].score_samples(xi),
            'simple_rule':np.abs(xi).max(axis=1),
            'random_forest':bundle['random_forest'].predict_proba(xr)[:,1]}
    y=v3.labels(test);thresholds=bundle['thresholds'];results={};details=[]
    for cohort,mask in [('all_sampled',np.ones(len(test),dtype=bool)),('no_exact_previous_overlap',~overlap)]:
        results[cohort]={k:metrics(y[mask],(s>thresholds[k])[mask],s[mask]) for k,s in scores.items()} if mask.any() else {}
        for label in sorted(test.Label.unique()):
            selected=mask&test.Label.eq(label).to_numpy()
            if not selected.any():continue
            for name,score in scores.items():
                count=int(selected.sum());flagged=int((selected&(score>thresholds[name])).sum())
                details.append(dict(cohort=cohort,label=label,detector=name,flows=count,flagged=flagged,flagged_fraction=flagged/count))
    if digest(model_path)!=before:raise ValueError('Model file changed during evaluation')
    report={'evaluation':'Frozen-model cross-day transfer check. No fitting, calibration, threshold selection or model overwrite.',
            'model_sha256':before,'inputs':{str(p):digest(p) for p in [normal_path,dev_path,test_path]},
            'features':v3.FEATURES,'thresholds':thresholds,'sampled_test_rows':len(test),
            'previous_exact_overlap_rows':int(overlap.sum()),'metrics':results,'per_label':details,
            'limits':['Earlier v3 artifacts do not store training input checksums. Reconstruction uses supplied files and original sampling seeds; matching size alone cannot prove input identity.',
                      'Overlap means identical selected measurements, not necessarily the same underlying connection. Both full and overlap-filtered results are reported.',
                      'Wednesday includes different attack scenarios. This evaluates transfer across captures and attack types, not repeat performance on the same attack families.',
                      'One historical lab dataset does not establish production performance. Do not tune using this result and continue calling it an untouched holdout.']}
    out.mkdir(parents=True)
    scored=test.copy();scored['previous_exact_overlap']=overlap
    for name,score in scores.items():scored[name+'_score']=score;scored[name+'_alert']=score>thresholds[name]
    scored.to_csv(out/'scored_flows.csv',index=False)
    (out/'metrics.json').write_text(json.dumps(report,indent=2))
    tables=''.join('<h2>'+html.escape(name)+'</h2>'+pd.DataFrame(data).T.to_html(float_format=lambda x:f'{x:.4f}') for name,data in results.items())
    page=f'''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Network Guard transfer check</title><style>body{{font:15px system-ui;margin:30px;background:#f4f7fa;color:#183347}}section{{background:white;padding:24px;overflow:auto}}td,th{{padding:10px;border-bottom:1px solid #ddd;text-align:left}}table{{border-collapse:collapse}}p,li{{line-height:1.6}}</style><h1>Frozen-model transfer check</h1><p>{html.escape(report['evaluation'])}</p><p>{len(test)} sampled flows; {int(overlap.sum())} match previous selected-feature identities.</p><section>{tables}<h2>By traffic label</h2>{pd.DataFrame(details).to_html(index=False,float_format=lambda x:f'{x:.4f}')}</section><ul>{''.join('<li>'+html.escape(s)+'</li>' for s in report['limits'])}</ul><p>Model SHA256: {before}. Original model file verified unchanged. Null metrics indicate an undefined rate, not zero performance.</p>'''
    (out/'report.html').write_text(page)
    print(json.dumps(results,indent=2));print('Report:',(out/'report.html').resolve())
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,default=Path('v3_grouped_run1/models.joblib'))
    p.add_argument('--training-metrics',type=Path,default=Path('v3_grouped_run1/metrics.json'))
    p.add_argument('--normal-csv',type=Path,required=True);p.add_argument('--development-csv',type=Path,required=True)
    p.add_argument('--test-csv',type=Path,required=True);p.add_argument('--max-rows',type=int,default=50000)
    p.add_argument('--out',default='v3_wednesday_frozen_run1');p.add_argument('--open',action='store_true')
    a=p.parse_args()
    try:
        if a.max_rows<1000:raise ValueError('max-rows must be at least 1000')
        evaluate(a.model,a.training_metrics,a.normal_csv,a.development_csv,a.test_csv,a.out,a.max_rows)
        if a.open:webbrowser.open((Path(a.out)/'report.html').resolve().as_uri())
    except (ValueError,OSError,KeyError) as e:p.exit(1,str(e)+'\n')


if __name__=='__main__':main()
