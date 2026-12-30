"""Expanded CICIDS2017 development comparison. No dental workflow or live capture."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import webbrowser
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
import network_guard as base
import platform
from importlib.metadata import version

FEATURES = base.FEATURES + ['Fwd Packet Length Mean', 'Fwd Packet Length Std',
 'Bwd Packet Length Mean', 'Bwd Packet Length Std', 'Flow IAT Mean', 'Flow IAT Std',
 'Fwd IAT Mean', 'Bwd IAT Mean', 'Min Packet Length', 'Max Packet Length',
 'Packet Length Mean', 'Packet Length Std', 'FIN Flag Count', 'SYN Flag Count',
 'RST Flag Count', 'PSH Flag Count', 'ACK Flag Count', 'URG Flag Count', 'Down/Up Ratio']


def load(path, limit, seed):
    rng = np.random.default_rng(seed)
    sample = None
    for chunk in pd.read_csv(path, chunksize=20000, encoding='utf-8-sig', low_memory=False):
        chunk.columns = chunk.columns.str.strip()
        if chunk.columns.duplicated().any(): raise ValueError('Duplicate CSV column names')
        missing = set(FEATURES+['Label'])-set(chunk.columns)
        if missing: raise ValueError('Missing columns: '+', '.join(sorted(missing)))
        chunk = chunk[FEATURES+['Label']].copy()
        chunk['Label'] = chunk.Label.astype('string').str.strip()
        if chunk.Label.isna().any() or chunk.Label.eq('').any(): raise ValueError('Missing labels')
        for c in FEATURES:
            chunk[c] = pd.to_numeric(chunk[c], errors='coerce').replace([np.inf,-np.inf],np.nan)
            chunk.loc[chunk[c]<0,c] = np.nan
        chunk['_sample'] = rng.random(len(chunk))
        sample = chunk if sample is None else pd.concat([sample,chunk],ignore_index=True)
        sample = sample.nsmallest(limit,'_sample')
    if sample is None: raise ValueError('Empty input file')
    sample = sample.drop(columns='_sample').reset_index(drop=True)
    h = identities(sample)
    conflicts = sample.assign(_identity=h).groupby('_identity').Label.nunique().gt(1)
    ambiguous = h.isin(conflicts[conflicts].index)
    sample['_ambiguous'] = ambiguous.to_numpy()
    sample.attrs['cleaning'] = {
        'file': str(path), 'sampled_rows': len(sample),
        'ambiguous_groups_retained': int(conflicts.sum()),
        'ambiguous_rows_retained': int(ambiguous.sum()),
        'ambiguous_rows_by_label': {str(k):int(v) for k,v in sample.loc[ambiguous,'Label'].value_counts().items()},
        'rows_removed': 0}
    print(f'{Path(path).name}: kept all {len(sample)} sampled flows, including {int(ambiguous.sum())} ambiguous rows.')
    return sample



def identities(d): return pd.util.hash_pandas_object(d[FEATURES], index=False)
def grouped_split(frame, test_size, seed):
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    a,b = next(splitter.split(frame, groups=identities(frame)))
    return frame.iloc[a].copy(), frame.iloc[b].copy()

def labels(d): return d.Label.str.upper().ne('BENIGN').astype(int).to_numpy()
def preprocessor():
    return Pipeline([('impute',SimpleImputer(strategy='median')),
                     ('log',FunctionTransformer(np.log1p)),('scale',StandardScaler())])


def evaluate(normal, development, output, seed=42):
    cleaning = {'normal': normal.attrs.get('cleaning', {}),
                'development': development.attrs.get('cleaning', {})}
    normal = normal[normal.Label.str.upper().eq('BENIGN')].copy()
    # Preserve every sampled Tuesday flow; remove shared identities from Monday.
    overlap = identities(normal).isin(set(identities(development)))
    normal = normal.loc[~overlap].reset_index(drop=True)
    if len(normal)<500 or len(development)<500:
        raise ValueError('Insufficient rows after cross-input separation')
    fit_n, cal_n = grouped_split(normal, .25, seed)
    fit_d, rest = grouped_split(development, .4, seed)
    cal_d, hold_d = grouped_split(rest, .5, seed+1)
    partitions = [fit_d, cal_d, hold_d]
    groups = [set(identities(d)) for d in partitions]
    if any(groups[i] & groups[j] for i,j in [(0,1),(0,2),(1,2)]):
        raise ValueError('Feature identity overlap between development splits')
    if any(len(np.unique(labels(d)))!=2 for d in partitions):
        raise ValueError('A grouped split lacks benign or attack rows; increase sample size. No automatic seed search is performed.')
    if fit_n[FEATURES].isna().all().any() or fit_d[FEATURES].isna().all().any():
        raise ValueError('Entirely missing fitting feature')
    p_if = preprocessor(); x_n = p_if.fit_transform(fit_n[FEATURES])
    c_n = p_if.transform(cal_n[FEATURES]); test_if = p_if.transform(hold_d[FEATURES])
    forest = IsolationForest(n_estimators=200,max_samples=256,random_state=seed,n_jobs=2).fit(x_n)
    threshold_if = float(np.quantile(-forest.score_samples(c_n),.99))
    threshold_rule = float(np.quantile(np.abs(c_n).max(axis=1),.99))
    p_rf = preprocessor(); x_d = p_rf.fit_transform(fit_d[FEATURES])
    rf = RandomForestClassifier(n_estimators=200,min_samples_leaf=3,class_weight='balanced',random_state=seed,n_jobs=2).fit(x_d,labels(fit_d))
    # RF threshold uses separate Tuesday calibration benign rows, not holdout labels.
    benign_cal = cal_d[cal_d.Label.str.upper().eq('BENIGN')]
    if len(benign_cal)<100: raise ValueError('Need 100 benign RF calibration rows')
    threshold_rf = float(np.quantile(rf.predict_proba(p_rf.transform(benign_cal[FEATURES]))[:,1],.99))
    scores = {'isolation_forest':-forest.score_samples(test_if),
              'simple_rule':np.abs(test_if).max(axis=1),
              'random_forest':rf.predict_proba(p_rf.transform(hold_d[FEATURES]))[:,1]}
    thresholds = dict(isolation_forest=threshold_if,simple_rule=threshold_rule,random_forest=threshold_rf)
    y = labels(hold_d)
    metrics = {k:base.metric(y,v>thresholds[k],v) for k,v in scores.items()}
    per_label=[]
    for label in sorted(hold_d.Label.unique()):
        mask=hold_d.Label.eq(label).to_numpy()
        for name,s in scores.items():
            n=int(mask.sum()); flagged=int(((s>thresholds[name])&mask).sum())
            per_label.append(dict(label=label,detector=name,flows=n,flagged=flagged,flagged_fraction=flagged/n))
    ambiguity_results=[]
    ambiguity=hold_d.get('_ambiguous',pd.Series(False,index=hold_d.index)).to_numpy(dtype=bool)
    for group,mask in [('ambiguous',ambiguity),('unambiguous',~ambiguity)]:
        for name,score in scores.items():
            truth=y[mask];pred=(score>thresholds[name])[mask]
            tp=int(((truth==1)&pred).sum());fp=int(((truth==0)&pred).sum())
            attacks=int((truth==1).sum());benign=int((truth==0).sum())
            ambiguity_results.append(dict(group=group,detector=name,rows=int(mask.sum()),attacks=attacks,benign=benign,
                true_positive=tp,false_positive=fp,recall=tp/attacks if attacks else None,
                false_positive_rate=fp/benign if benign else None))
    report={'ambiguity_results':ambiguity_results,'split_identity_overlap':0,'cleaning': cleaning, 'evaluation':'DEVELOPMENT ONLY: grouped Tuesday split; 60/20/20 targets apply to feature-identity groups, not row counts. All sampled Tuesday rows retained. Not independent-day validation.',
            'seed':seed,'features':FEATURES,'normal_fit':len(fit_n),'normal_calibration':len(cal_n),
            'development_fit':len(fit_d),'development_calibration':len(cal_d),'development_holdout':len(hold_d),
            'monday_overlap_rows_removed':int(overlap.sum()),'thresholds':thresholds,'metrics':metrics,'per_label':per_label,
            'limits':['RF learns labeled attacks; IF learns benign patterns. Different training information, same held-out rows.',
                      'Ambiguous and consistent repeated Tuesday flows are retained. All identical selected-feature groups are confined to one split. Feature ambiguity is defined within the sampled CSV, not the full capture.',
                      'IF/rule thresholds use Monday benign calibration; RF uses Tuesday benign calibration. Calibration distributions differ.',
                      'No IPs, labels, timestamps or ports enter features. Grouping removes exact selected-feature overlap; related but non-identical capture traffic can still correlate across splits.',
                      'Tuesday has already informed development. Do not present these results as final generalization performance.',
                      'Log transform and expanded features are proposed changes, not guaranteed improvements.']}
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    # Save calibration scores for threshold analysis
    calibration = cal_d.reset_index(drop=True).copy()
    calibration["random_forest_score"] = rf.predict_proba(
        p_rf.transform(calibration[FEATURES])
    )[:, 1]
    calibration.to_csv(output / "development_calibration_scores.csv", index=False)
    scored=hold_d.reset_index(drop=True).copy()
    for k,v in scores.items():scored[k+'_score']=v;scored[k+'_alert']=v>thresholds[k]
    scored.to_csv(output/'scored_flows.csv',index=False)
    (output/'metrics.json').write_text(json.dumps(report,indent=2))
    joblib.dump(dict(if_preprocess=p_if,rf_preprocess=p_rf,isolation_forest=forest,random_forest=rf,
                     thresholds=thresholds,features=FEATURES),output/'models.joblib')
    table=pd.DataFrame(metrics).T.to_html(float_format=lambda x:f'{x:.4f}')
    ambiguity_table=pd.DataFrame(ambiguity_results).to_html(index=False,float_format=lambda x:f'{x:.4f}')
    detail=pd.DataFrame(per_label).to_html(index=False,float_format=lambda x:f'{x:.4f}')
    page=f'''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Network Guard v3</title><style>body{{font:15px system-ui;margin:35px;background:#f4f7fa;color:#183347}}section{{background:white;padding:24px;margin:20px 0;overflow:auto;border-radius:10px}}td,th{{padding:10px;text-align:left;border-bottom:1px solid #ddd}}table{{border-collapse:collapse}}p,li{{max-width:1000px;line-height:1.6}}</style><h1>Network Guard v3</h1><p>{html.escape(report['evaluation'])}</p><section><h2>Detector comparison</h2><p>{len(FEATURES)} features. Same {len(hold_d)} held-out development rows for all detectors.</p>{table}</section><section><h2>Results by traffic label</h2><p>Flagged fraction is recall for attack labels and false-positive rate for BENIGN.</p>{detail}</section><section><h2>Ambiguous vs. unambiguous flows</h2><p>Blank metrics mean no eligible rows in that subgroup.</p>{ambiguity_table}</section><h2>Cleaning summary</h2><pre>{html.escape(json.dumps(cleaning,indent=2))}</pre><h2>How to interpret this run</h2><ul>{''.join('<li>'+html.escape(s)+'</li>' for s in report['limits'])}</ul><p>No live monitoring. Random Forest scores are not calibrated attack probabilities. v1 metrics use different rows and features, so are not a controlled improvement comparison.</p>'''
    (output/'report.html').write_text(page)
    print(json.dumps(metrics,indent=2));print('Report:',(output/'report.html').resolve())
    return report

def file_sha256(path):
    """Identify a file by its contents."""
    digest = hashlib.sha256()

    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def create_run_manifest(normal_path, development_path, max_rows):
    """Record inputs and settings before training."""
    return {
        "python_version": platform.python_version(),
        "packages": {
            name: version(name)
            for name in ["numpy", "pandas", "scikit-learn", "joblib"]
        },
        "inputs": {
            "normal": {
                "filename": Path(normal_path).name,
                "sha256": file_sha256(normal_path),
            },
            "development": {
                "filename": Path(development_path).name,
                "sha256": file_sha256(development_path),
            },
        },
        "code_sha256": {
            "network_guard_v3.py": file_sha256(__file__),
            "network_guard.py": file_sha256(base.__file__),
        },
        "max_rows_per_file": max_rows,
        "sampling_seeds": {"normal": 42, "development": 43},
        "training_seed": 42,
        "features": FEATURES,
    }

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--normal-csv',type=Path,required=True);p.add_argument('--development-csv',type=Path,required=True)
    p.add_argument('--out',default='v3_grouped_run1');p.add_argument('--max-rows',type=int,default=50000);p.add_argument('--open',action='store_true')
    a=p.parse_args()
    try:
        if a.normal_csv.resolve()==a.development_csv.resolve():raise ValueError('Use separate baseline and development files')
        if a.max_rows<1000:raise ValueError('max-rows must be at least 1000')
        print("Recording input files and environment...")
        manifest = create_run_manifest(
            a.normal_csv,
            a.development_csv,
            a.max_rows
        )
        print('Loading benign baseline CSV...')
        n=load(a.normal_csv,a.max_rows,42)
        print('Loading labeled development CSV...')
        d=load(a.development_csv,a.max_rows,43)
        print('Training models and generating development report...')
        evaluate(n,d,a.out)
        manifest["model_sha256"] = file_sha256(
            Path(a.out) / "models.joblib"
        )

        manifest_path = Path(a.out) / "run_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2),
            encoding="utf-8"
        )
        if a.open:webbrowser.open((Path(a.out)/'report.html').resolve().as_uri())
    except (ValueError,OSError) as e:p.exit(1,str(e)+'\n')


if __name__=='__main__':main()
