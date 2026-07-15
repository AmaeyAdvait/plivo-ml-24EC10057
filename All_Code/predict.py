"""Final EOT predictor.

    python predict.py --data_dir eot_data/english --out predictions.csv
    python predict.py --data_dir eot_data/hindi   --out predictions.csv

Loads a SAVED, pre-trained model (model_english.pkl / model_hindi.pkl) --
does not refit on the data it's run against. Language is detected robustly
from the `turn_id` prefix in labels.csv (falls back to the data_dir path
string, then to the Hindi model as the more conservative default since the
hidden test set is described as mostly Hindi).

Feature extraction (features_ext.extract_features) obeys the causality rule:
for a pause at `pause_start`, only audio[0:pause_start] is ever touched.
"""
import argparse
import csv
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from features import load_wav
from features_ext import extract_features


def detect_language(rows, data_dir):
    prefixes = [r['turn_id'].split('__')[0].lower() for r in rows if '__' in r['turn_id']]
    if prefixes:
        en_votes = sum(1 for p in prefixes if p.startswith('en'))
        hi_votes = sum(1 for p in prefixes if p.startswith('hi'))
        if en_votes > hi_votes:
            return 'english'
        if hi_votes > en_votes:
            return 'hindi'
    path_lower = data_dir.lower()
    if 'english' in path_lower or '/en' in path_lower:
        return 'english'
    if 'hindi' in path_lower or '/hi' in path_lower:
        return 'hindi'
    # Conservative default: hidden test set is described as mostly Hindi.
    return 'hindi'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', required=True)
    ap.add_argument('--out', default='predictions.csv')
    args = ap.parse_args()

    rows = list(csv.DictReader(open(os.path.join(args.data_dir, 'labels.csv'))))
    lang = detect_language(rows, args.data_dir)

    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f'model_{lang}.pkl')
    with open(model_path, 'rb') as f:
        bundle = pickle.load(f)
    scaler, clf, feature_names = bundle['scaler'], bundle['clf'], bundle['feature_names']
    print(f'detected language: {lang}  ({len(feature_names)}-feature model: {model_path})')

    cache = {}
    turn_prior = {}
    out_rows = []
    for r in rows:
        path = os.path.join(args.data_dir, r['audio_file'])
        if path not in cache:
            cache[path] = load_wav(path)
        x, sr = cache[path]
        tid = r['turn_id']
        prior_durs = turn_prior.get(tid, [])

        feat = extract_features(x, sr, float(r['pause_start']),
                                 prior_pause_durs=prior_durs,
                                 pause_index=int(r['pause_index']))
        vec = np.array([[feat[name] for name in feature_names]], dtype=np.float64)
        p = float(clf.predict_proba(scaler.transform(vec))[0, 1])

        out_rows.append({'turn_id': tid, 'pause_index': r['pause_index'], 'p_eot': f'{p:.4f}'})

        # this pause's duration becomes known for FUTURE pauses in the same turn
        # (already-elapsed pauses are legitimate causal context -- see RUNLOG)
        dur = float(r['pause_end']) - float(r['pause_start'])
        turn_prior.setdefault(tid, []).append(dur)

    with open(args.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['turn_id', 'pause_index', 'p_eot'])
        w.writeheader()
        w.writerows(out_rows)
    print(f'wrote {len(out_rows)} predictions -> {args.out}')


if __name__ == '__main__':
    main()
