"""Offline network-flow anomaly detection. Run --demo or supply separate CIC CSVs."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import webbrowser
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ['Flow Duration', 'Total Fwd Packets', 'Total Backward Packets',
            'Total Length of Fwd Packets', 'Total Length of Bwd Packets',
            'Flow Bytes/s', 'Flow Packets/s']


def clean(frame):
    frame = frame.copy()
    frame.columns = frame.columns.str.strip()
    if frame.columns.duplicated().any():
        raise ValueError('Duplicate column names after trimming whitespace')
    missing = set(FEATURES + ['Label']) - set(frame.columns)
    if missing:
        raise ValueError('Missing CIC-style columns: ' + ', '.join(sorted(missing)))
    frame = frame[FEATURES + ['Label']].copy()
    frame['Label'] = frame['Label'].astype('string').str.strip()
    if frame['Label'].isna().any() or (frame['Label'] == '').any():
        raise ValueError('Evaluation requires a nonempty Label for every flow')
    for c in FEATURES:
        frame[c] = pd.to_numeric(frame[c], errors='coerce').replace([np.inf, -np.inf], np.nan)
        frame.loc[frame[c] < 0, c] = np.nan
    return frame


def load_csv(path, limit, seed):
    # Bounded random-priority sample across the full file, not only its first rows.
    rng = np.random.default_rng(seed)
    sample = None
    for chunk in pd.read_csv(path, chunksize=25000, encoding='utf-8-sig', low_memory=False):
        chunk = clean(chunk)
        chunk['_priority'] = rng.random(len(chunk))
        sample = chunk if sample is None else pd.concat([sample, chunk], ignore_index=True)
        if len(sample) > limit:
            sample = sample.nsmallest(limit, '_priority')
    if sample is None:
        raise ValueError('Empty CSV')
    return sample.drop(columns='_priority').reset_index(drop=True)


def demo(seed):
    rng = np.random.default_rng(seed)
    def make(n, attack=False):
        x = rng.lognormal([12, 2.5, 2, 8, 8, 9, 3], [.9, .8, .8, 1, 1, 1, .8], (n, 7))
        if attack:
            x[:, [1, 5, 6]] *= rng.uniform(3, 15, (n, 3))
        d = pd.DataFrame(x, columns=FEATURES)
        d['Label'] = 'SIMULATED_ATTACK' if attack else 'BENIGN'
        return d
    train = make(2500)
    test = pd.concat([make(900), make(100, True)], ignore_index=True).sample(frac=1, random_state=seed)
    return train, test.reset_index(drop=True)


def identities(frame):
    # Feature identity excludes label, so conflicting labels cannot hide leakage.
    return pd.util.hash_pandas_object(frame[FEATURES], index=False)


def metric(y, pred, scores):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(precision=float(precision_score(y, pred, zero_division=0)),
                recall=float(recall_score(y, pred, zero_division=0)),
                f1=float(f1_score(y, pred, zero_division=0)),
                false_positive_rate=float(fp / (fp + tn)) if fp + tn else None,
                average_precision=float(average_precision_score(y, scores)),
                true_positive=int(tp), false_positive=int(fp), false_negative=int(fn), true_negative=int(tn))


def run(train, test, out, provenance, seed=42, target_fpr=.01):
    if not 0 < target_fpr < .5:
        raise ValueError('target-fpr must be between 0 and 0.5')
    train, test = clean(train), clean(test)
    original = len(train), len(test)
    train = train.loc[~identities(train).duplicated()].copy()
    test = test.loc[~identities(test).duplicated()].copy()
    overlap = identities(test).isin(set(identities(train)))
    removed_overlap = int(overlap.sum())
    test = test.loc[~overlap].copy()
    normal = train.loc[train.Label.str.upper() == 'BENIGN', FEATURES]
    if len(normal) < 500:
        raise ValueError('Need at least 500 distinct benign training flows')
    fit, calibration = train_test_split(normal, test_size=.25, random_state=seed)
    if fit.isna().all().any():
        raise ValueError('A feature is entirely missing in the fitting data')
    y = (test.Label.str.upper() != 'BENIGN').astype(int).to_numpy()
    if len(np.unique(y)) != 2:
        raise ValueError('Test set must contain both benign and attack flows after overlap removal')
    preprocess = Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())])
    xfit = preprocess.fit_transform(fit)
    xcal = preprocess.transform(calibration)
    xtest = preprocess.transform(test[FEATURES])
    model = IsolationForest(n_estimators=200, max_samples=256, contamination='auto', random_state=seed, n_jobs=2)
    model.fit(xfit)
    # Higher = more anomalous. Thresholds frozen from benign calibration ONLY.
    cal_if = -model.score_samples(xcal)
    test_if = -model.score_samples(xtest)
    if_threshold = float(np.quantile(cal_if, 1-target_fpr))
    # Simple baseline: largest absolute standardized deviation across these features.
    cal_rule = np.abs(xcal).max(axis=1)
    rule_score = np.abs(xtest).max(axis=1)
    rule_threshold = float(np.quantile(cal_rule, 1-target_fpr))
    report = {'provenance': provenance, 'seed': seed, 'features': FEATURES,
              'sklearn_version': sklearn.__version__, 'input_rows': original,
              'train_deduplicated': len(train), 'test_evaluated': len(test), 'overlap_removed': removed_overlap,
              'fit_benign': len(fit), 'calibration_benign': len(calibration),
              'test_attack_fraction': float(y.mean()), 'target_calibration_fpr': target_fpr,
              'thresholds': {'isolation_forest': if_threshold, 'simple_rule': rule_threshold},
              'metrics': {'isolation_forest': metric(y, test_if > if_threshold, test_if),
                          'simple_rule': metric(y, rule_score > rule_threshold, rule_score)}}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    joblib.dump({'preprocess': preprocess, 'model': model, 'features': FEATURES,
                 'if_threshold': if_threshold, 'rule_threshold': rule_threshold}, out/'model.joblib')
    results = test.reset_index(drop=True).copy()
    results['anomaly_score'] = test_if
    results['if_alert'] = test_if > if_threshold
    results['rule_alert'] = rule_score > rule_threshold
    results['largest_deviation_feature'] = [FEATURES[i] for i in np.abs(xtest).argmax(axis=1)]
    results.to_csv(out/'scored_flows.csv', index=False)
    (out/'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    cards = ''.join(f'<tr><td>{name}</td>'+''.join(f'<td>{m[k]:.3f}</td>' for k in ['precision','recall','f1','false_positive_rate','average_precision'])+'</tr>' for name,m in report['metrics'].items())
    top = results.sort_values('anomaly_score', ascending=False).head(100).to_html(index=False, escape=True, float_format=lambda x:f'{x:.3f}')
    body = f'''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Network Guard report</title>
<style>body{{font:15px system-ui;background:#f4f7fa;color:#183347;margin:35px}}h1{{font-size:34px}}.panel{{background:white;padding:24px;margin:20px 0;border-radius:10px;overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:12px}}td,th{{padding:10px;text-align:left;border-bottom:1px solid #dde4ec}}p{{max-width:950px;line-height:1.6}}</style>
<h1>Network Guard</h1><p>{html.escape(provenance)}</p><div class="panel"><h2>Isolation Forest vs. simple rules</h2><p>Fit: {len(fit)} benign flows. Calibration: {len(calibration)} benign flows. Test: {len(test)} flows. Attack fraction: {y.mean():.1%}. Overlap removed: {removed_overlap}.</p><table><tr><th>Detector</th><th>Precision</th><th>Recall</th><th>F1</th><th>False positive rate</th><th>Average precision</th></tr>{cards}</table></div>
<p>Anomaly scores are not attack probabilities. The feature deviation is descriptive context, not a causal explanation of the forest. Thresholds use benign calibration data, never test labels. No live monitoring or blocking.</p><div class="panel"><h2>100 highest anomaly scores</h2>{top}</div>'''
    (out/'report.html').write_text(body, encoding='utf-8')
    print(json.dumps(report['metrics'], indent=2))
    print('Report:', (out/'report.html').resolve())
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--demo', action='store_true')
    p.add_argument('--train-csv', type=Path)
    p.add_argument('--test-csv', type=Path)
    p.add_argument('--out', default='results')
    p.add_argument('--max-rows', type=int, default=100000)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--target-fpr', type=float, default=.01)
    p.add_argument('--open', action='store_true')
    a = p.parse_args()
    try:
        if a.max_rows < 1000:
            raise ValueError('max-rows must be at least 1000')
        if a.demo:
            if a.train_csv or a.test_csv:
                raise ValueError('Choose demo OR CSV inputs')
            train, test = demo(a.seed)
            provenance = 'SYNTHETIC DEMO. Results illustrate operation only, not real-world detection accuracy.'
        else:
            if not a.train_csv or not a.test_csv or a.train_csv.resolve() == a.test_csv.resolve():
                raise ValueError('Supply separate --train-csv and --test-csv files, or use --demo')
            train = load_csv(a.train_csv, a.max_rows, a.seed)
            test = load_csv(a.test_csv, a.max_rows, a.seed+1)
            def digest(path):
                h=hashlib.sha256()
                with path.open('rb') as stream:
                    for block in iter(lambda: stream.read(1024*1024), b''): h.update(block)
                return h.hexdigest()
            provenance = f'USER CSV BENCHMARK: train={a.train_csv.name} SHA256={digest(a.train_csv)}; test={a.test_csv.name} SHA256={digest(a.test_csv)}. Sampling capped per file; not a full-dataset or production claim.'
        run(train, test, a.out, provenance, a.seed, a.target_fpr)
        if a.open: webbrowser.open((Path(a.out)/'report.html').resolve().as_uri())
    except (ValueError, OSError) as e:
        p.exit(1, str(e)+'\n')


if __name__ == '__main__': main()
