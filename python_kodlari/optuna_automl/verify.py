"""Independent native-model readback, trial/family choice and metric checks."""
from pathlib import Path
import json
import hashlib

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

import model_v4_protokol as protocol
from .models import ALGORITHMS, BASELINES, design, baseline


def _read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def _sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _predict(bundle, frame):
    kwargs = {'thread_count': 2} if bundle['learner'] == 'catboost' else {}
    native = bundle['model'].predict(design(bundle, frame), **kwargs)
    return np.clip(frame[bundle['anchor_feature']].to_numpy(float) + np.asarray(native, float), 0, None)


def _assert_rows(rows, frame, prediction, target):
    assert len(rows) == len(frame)
    assert rows.sube_id.astype(str).tolist() == frame.sube_id.astype(str).tolist()
    assert rows.hedef_donemi.tolist() == frame.hedef_donemi.tolist()
    np.testing.assert_allclose(rows.tahmin_tl, prediction, rtol=0, atol=1e-6)
    if 'gercek_tl' in rows:
        np.testing.assert_allclose(rows.gercek_tl, frame['y_' + target + '_tl'], rtol=0, atol=1e-6)


def verify(directory):
    root = Path(directory).resolve(); manifest = _read(root / 'manifest.json'); decision = _read(root / 'ortak_model_secimi.json')
    for name, digest in manifest['artifact_hashes'].items():
        path = (root / name).resolve()
        assert path.is_relative_to(root) and _sha(path) == digest, name
    for name, digest in manifest['training_input_hashes'].items(): assert _sha(root / 'veri' / name) == digest
    for name, digest in manifest['code_hashes'].items(): assert _sha(root / 'code' / name) == digest
    frames = {n: pd.read_csv(root / 'veri' / (n + '.csv'), dtype={'sube_id': str}) for n in ['train', 'validation', 'test', 'ocak2027_tahmin_girdisi']}
    assert frames['train'].hedef_donemi.max() < frames['validation'].hedef_donemi.min()
    assert frames['validation'].hedef_donemi.max() < frames['test'].hedef_donemi.min()
    assert frames['test'].hedef_donemi.max() < frames['ocak2027_tahmin_girdisi'].hedef_donemi.min()
    validation = pd.read_csv(root / 'sonuclar/algoritma_dogrulama_tahminleri.csv', dtype={'sube_id': str})
    predictions = pd.read_csv(root / 'sonuclar/tahminler.csv', dtype={'sube_id': str})
    future = pd.read_csv(root / 'sonuclar/ocak2027_tahminleri.csv', dtype={'sube_id': str})
    history = pd.read_csv(root / 'sonuclar/arama_gecmisi.csv')
    assert len(history) == manifest['trial_count']
    assert len(decision['candidates']) == 18
    for candidate in decision['candidates']:
        target, group, algorithm = candidate['target'], candidate['group'], candidate['learner']
        trials = history[history.gosterge.eq(target) & history.sube_grubu.eq(group) & history.algoritma.eq(algorithm)]
        best = trials.sort_values(['valid_wape', 'record_id']).iloc[0]
        assert int(best.record_id) == candidate['record_id']
        assert json.loads(best.config_json) == candidate['config']
        bundle = joblib.load(root / 'modeller' / candidate['validation_file'])
        assert (bundle['target'], bundle['group'], bundle['learner']) == (target, group, algorithm)
        train = frames['train'][frames['train'].buyuk_sehir_grubu.eq(group)]
        assert bundle['training_rows'] == len(train) and bundle['training_label_end'] == train.hedef_donemi.max()
        part = frames['validation'][frames['validation'].buyuk_sehir_grubu.eq(group)]
        native = _predict(bundle, part)
        rows = validation[validation.gosterge.eq(target) & validation.sube_grubu.eq(group) & validation.model.eq(algorithm)]
        _assert_rows(rows, part, native, target)
        recomputed = np.abs(part['y_' + target + '_tl'].to_numpy() - native).sum() / np.abs(part['y_' + target + '_tl']).sum()
        np.testing.assert_allclose([recomputed], [best.valid_wape], rtol=1e-12, atol=1e-14)
    family_scores = {}
    for algorithm in ALGORITHMS:
        indicators = {}
        for target in protocol.TARGETS:
            rows = validation[validation.gosterge.eq(target) & validation.model.eq(algorithm)]
            indicators[target] = float(np.abs(rows.gercek_tl - rows.tahmin_tl).sum() / np.abs(rows.gercek_tl).sum())
        family_scores[algorithm] = float(np.mean(list(indicators.values())))
        saved = next(r for r in decision['algorithm_scores'] if r['learner'] == algorithm)
        for target in protocol.TARGETS: np.testing.assert_allclose(saved['indicator_wape'][target], indicators[target], rtol=1e-12)
        np.testing.assert_allclose(saved['mean_indicator_wape'], family_scores[algorithm], rtol=1e-12)
    selected = min(ALGORITHMS, key=lambda a: (family_scores[a], a))
    assert selected == decision['selected_learner'] == manifest['selected_learner']
    assert decision['selection_policy'] == 'one_algorithm_all_indicators_and_groups'
    assert decision['selection_uses_validation_only'] and not decision['reference_eligible']
    metas = [_read(p) for p in sorted((root / 'modeller').glob('*__metadata.json'))]
    assert len(metas) == 6 and {(m['target'], m['group']) for m in metas} == {(t, g) for t in protocol.TARGETS for g in protocol.GROUPS}
    for meta in metas:
        target, group = meta['target'], meta['group']
        assert meta['common_algorithm'] and meta['best_learner'] == selected
        parts = {name: frame[frame.buyuk_sehir_grubu.eq(group)] for name, frame in frames.items()}
        for phase, name in [('validation', 'validation'), ('evaluation', 'test'), ('production', 'ocak2027_tahmin_girdisi')]:
            bundle = joblib.load(root / 'modeller' / meta[phase + '_file'])
            assert bundle['learner'] == selected and bundle['parameters'] == meta['best_config']
            train_names = ['train'] if phase == 'validation' else ['train', 'validation'] if phase == 'evaluation' else ['train', 'validation', 'test']
            training = pd.concat([parts[n] for n in train_names], ignore_index=True)
            assert bundle['training_label_end'] == training.hedef_donemi.max() and bundle['training_rows'] == len(training)
            native = _predict(bundle, parts[name])
            for model in ['optuna_automl', 'secilen_sistem']:
                rows = (future if phase == 'production' else predictions)
                rows = rows[rows.gosterge.eq(target) & rows.sube_grubu.eq(group) & rows.model.eq(model)]
                if phase != 'production': rows = rows[rows.split.eq(name.upper())]
                _assert_rows(rows, parts[name], native, target)
        for split in ['validation', 'test']:
            for name in BASELINES:
                rows = predictions[predictions.gosterge.eq(target) & predictions.sube_grubu.eq(group) & predictions.model.eq(name) & predictions.split.eq(split.upper())]
                _assert_rows(rows, parts[split], baseline(name, parts[split], parts['train'], target), target)
    assert len(list((root / 'modeller').glob('*.joblib'))) == 30
    for filename, keys in [('model_metrikleri.csv', ['gosterge', 'model', 'split', 'sube_grubu']), ('toplam_metrikler.csv', ['gosterge', 'model', 'split']), ('aylik_metrikler.csv', ['gosterge', 'model', 'split', 'hedef_donemi', 'sube_grubu'])]:
        for record in pd.read_csv(root / 'sonuclar' / filename).to_dict('records'):
            part = predictions
            for key in keys:
                if key == 'sube_grubu' and record[key] == 'ALL': continue
                part = part[part[key].eq(record[key])]
            y, p = part.gercek_tl.to_numpy(), part.tahmin_tl.to_numpy(); assert len(y) == record['n']
            expected = [np.mean(np.abs(y - p)), np.sqrt(np.mean((y - p) ** 2)), np.abs(y - p).sum() / np.abs(y).sum(), r2_score(y, p), (p.sum() - y.sum()) / y.sum()]
            np.testing.assert_allclose(expected, [record[k] for k in ['mae_tl', 'rmse_tl', 'wape', 'r2', 'toplam_sapma_orani']], rtol=1e-10, atol=1e-6)
    return {'independent_30_bundles_reloaded': True, 'global_selection_recomputed_from_validation': True,
            'one_family_verified_in_all_six_cells': True, 'all_metrics_recomputed': True,
            'best_trials_and_native_exports_verified': True, 'training_time_boundaries_verified': True,
            'input_code_and_artifact_hashes_verified': True}
