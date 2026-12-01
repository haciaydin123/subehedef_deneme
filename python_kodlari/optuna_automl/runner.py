"""Six Optuna studies, validation-only global family selection, native refits."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import time

import numpy as np
import optuna
import pandas as pd
from threadpoolctl import threadpool_limits

import model_v4_protokol as protocol
from .models import ALGORITHMS, INITIAL, BASELINES, parameters, fit_bundle, predict_bundle, export, tree_count, baseline

ROOT = Path(__file__).resolve().parents[2]


def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path, value): Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
def table(path, rows): pd.DataFrame(rows).to_csv(path, index=False, encoding='utf-8-sig', float_format='%.17g')


def settings(path):
    config = read(path)
    if set(config['algorithms']) != set(ALGORITHMS) or len(config['algorithms']) != 3:
        raise ValueError('The same three algorithms must be searched in every cell')
    if config['trials_per_cell'] < 3 or config['budget_seconds_per_cell'] <= 0 or config['threads'] < 1:
        raise ValueError('At least three trials, a positive time budget and positive thread count are required')
    return config


def scored(frame, target, group, name, prediction, split):
    return [{'gosterge': target, 'sube_grubu': group, 'model': name, 'split': split,
             'sube_id': str(row.sube_id), 'hedef_donemi': str(row.hedef_donemi),
             'gercek_tl': float(getattr(row, 'y_' + target + '_tl')), 'tahmin_tl': float(pred)}
            for row, pred in zip(frame.itertuples(), prediction)]


def metric_tables(predictions):
    metrics, totals, monthly = [], [], []
    for fields, part in predictions.groupby(['gosterge', 'model', 'split', 'sube_grubu'], sort=False):
        metrics.append(dict(zip(['gosterge', 'model', 'split', 'sube_grubu'], fields)) | protocol.metrics(part.gercek_tl, part.tahmin_tl))
    for fields, part in predictions.groupby(['gosterge', 'model', 'split'], sort=False):
        totals.append(dict(zip(['gosterge', 'model', 'split'], fields)) | protocol.metrics(part.gercek_tl, part.tahmin_tl))
    for group in ['ALL'] + protocol.GROUPS:
        block = predictions if group == 'ALL' else predictions[predictions.sube_grubu.eq(group)]
        for fields, part in block.groupby(['gosterge', 'model', 'split', 'hedef_donemi'], sort=False):
            monthly.append(dict(zip(['gosterge', 'model', 'split', 'hedef_donemi'], fields)) | {'sube_grubu': group} | protocol.metrics(part.gercek_tl, part.tahmin_tl))
    return metrics, totals, monthly


def family_decision(validation):
    scores = []
    for algorithm in ALGORITHMS:
        indicators = {}
        for target in protocol.TARGETS:
            part = validation[validation.gosterge.eq(target) & validation.model.eq(algorithm)]
            denominator = float(np.abs(part.gercek_tl).sum())
            if part.empty or denominator <= 0:
                raise ValueError('Missing/nonpositive validation target total')
            indicators[target] = float(np.abs(part.gercek_tl - part.tahmin_tl).sum() / denominator)
        scores.append({'learner': algorithm, 'indicator_wape': indicators, 'mean_indicator_wape': float(np.mean(list(indicators.values())))})
    selected = min(scores, key=lambda row: (row['mean_indicator_wape'], row['learner']))['learner']
    return selected, scores


def run(source, config_path, output=None):
    source = Path(source).resolve(); config_path = Path(config_path).resolve(); config = settings(config_path)
    paths = {name: source / 'veri' / (name + '.csv') for name in ['train', 'validation', 'test', 'ocak2027_tahmin_girdisi']}
    input_hashes = {p.name: sha(p) for p in paths.values()}
    code_files = sorted(Path(__file__).parent.glob('*.py')) + [ROOT / 'python_kodlari' / name for name in ['model_v4_protokol.py', 'pipeline.py', 'optuna_pipeline.py', 'optuna_tahmin.py']]
    code_hashes = {str(p.relative_to(ROOT / 'python_kodlari')): sha(p) for p in code_files}
    signature = hashlib.sha256(json.dumps([config, input_hashes, code_hashes], sort_keys=True).encode()).hexdigest()[:12]
    out = Path(output).resolve() if output else ROOT / 'outputs/optuna_automl' / signature
    if out.exists(): raise FileExistsError('Existing run is preserved: ' + str(out))
    # Only TRAIN and VALIDATION labels are opened before the family is frozen.
    frames = {name: pd.read_csv(paths[name], dtype={'sube_id': str}) for name in ['train', 'validation']}
    for frame in frames.values():
        if frame[['sube_id', 'hedef_donemi']].duplicated().any(): raise ValueError('Duplicate branch/label period')
        if set(frame.buyuk_sehir_grubu) != set(protocol.GROUPS): raise ValueError('Both geographic groups are required')
        if not (frame.ozellik_donemi < frame.hedef_donemi).all(): raise ValueError('Features must precede labels')
    if frames['train'].hedef_donemi.max() >= frames['validation'].hedef_donemi.min(): raise ValueError('Overlapping time splits')
    for folder in ['veri', 'modeller', 'sonuclar', 'code']: (out / folder).mkdir(parents=True, exist_ok=True)
    for name, path in paths.items(): shutil.copy2(path, out / 'veri' / path.name)
    save(out / 'settings.json', config)
    started = time.perf_counter(); validations = []; candidates = []; logs = []; metadata = []; cached = {}; search_total = 0.
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with threadpool_limits(limits=config['threads']):
        for group in protocol.GROUPS:
            for target in protocol.TARGETS:
                train = frames['train'][frames['train'].buyuk_sehir_grubu.eq(group)]
                valid = frames['validation'][frames['validation'].buyuk_sehir_grubu.eq(group)]
                if train.empty or valid.empty: raise ValueError('Empty training/validation cell')
                denominator = float(np.abs(valid['y_' + target + '_tl']).sum())
                if denominator <= 0: raise ValueError('WAPE needs a positive validation target total')
                cell = target + '__' + group; cell_started = time.perf_counter(); best = {}
                study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=config['seed'] + len(metadata)))
                for algorithm in config['algorithms']:
                    study.enqueue_trial({'algorithm': algorithm, **INITIAL[algorithm]})

                def objective(trial):
                    algorithm = trial.suggest_categorical('algorithm', list(ALGORITHMS))
                    params = parameters(trial, algorithm)
                    tick = time.perf_counter(); bundle = fit_bundle(algorithm, params, train, target, group, config)
                    prediction = predict_bundle(bundle, valid)
                    error = float(np.abs(valid['y_' + target + '_tl'].to_numpy(float) - prediction).sum())
                    wape = error / denominator; mae = error / len(valid)
                    trial.set_user_attr('validation_mae_tl', mae)
                    logs.append({'gosterge': target, 'sube_grubu': group, 'record_id': trial.number, 'algoritma': algorithm,
                                 'arama_saniye': time.perf_counter() - cell_started, 'deneme_saniye': time.perf_counter() - tick,
                                 'valid_mae_tl': mae, 'valid_wape': wape, 'config_json': json.dumps(params, sort_keys=True)})
                    key = (wape, trial.number)
                    if algorithm not in best or key < best[algorithm][0]: best[algorithm] = (key, bundle, prediction, params)
                    return wape

                # Guarantee one completed candidate per family before the soft budget applies.
                study.optimize(objective, n_trials=3)
                remaining = config['budget_seconds_per_cell'] - (time.perf_counter() - cell_started)
                if config['trials_per_cell'] > 3 and remaining > 0:
                    study.optimize(objective, n_trials=config['trials_per_cell'] - 3, timeout=remaining)
                elapsed = time.perf_counter() - cell_started; search_total += elapsed
                for algorithm in ALGORITHMS:
                    key, bundle, prediction, params = best[algorithm]
                    file = cell + '__' + algorithm + '__validation.joblib'
                    export(out / 'modeller' / file, bundle, valid)
                    cached[(target, group, algorithm)] = (bundle, params)
                    validations += scored(valid, target, group, algorithm, prediction, 'VALIDATION')
                    candidates.append({'target': target, 'group': group, 'learner': algorithm, 'record_id': key[1],
                                       'validation_wape': key[0], 'config': params, 'validation_file': file, 'actual_trees': tree_count(bundle)})
                metadata.append({'target': target, 'group': group, 'search_seconds': elapsed,
                                 'search_budget_seconds': max(elapsed, config['budget_seconds_per_cell']),
                                 'trials': len(study.trials), 'trial_counts': {a: sum(t.params['algorithm'] == a for t in study.trials) for a in ALGORITHMS}})
                print(f'Optuna {cell}: {len(study.trials)} trials, {elapsed:.2f}s', flush=True)
        validation = pd.DataFrame(validations)
        selected, algorithm_scores = family_decision(validation)
        decision = {'selection_policy': 'one_algorithm_all_indicators_and_groups', 'selected_learner': selected,
                    'selection_metric': 'unweighted mean of three bank-wide VALIDATION WAPEs',
                    'algorithm_scores': algorithm_scores, 'candidates': candidates, 'reference_eligible': False,
                    'selection_uses_validation_only': True, 'test_is_reused_historical_benchmark': True}
        save(out / 'ortak_model_secimi.json', decision)
        table(out / 'sonuclar/algoritma_dogrulama_tahminleri.csv', validations)
        print('Shared family frozen before TEST: ' + selected, flush=True)
        frames.update({name: pd.read_csv(paths[name], dtype={'sube_id': str}) for name in ['test', 'ocak2027_tahmin_girdisi']})
        if frames['validation'].hedef_donemi.max() >= frames['test'].hedef_donemi.min(): raise ValueError('Overlapping validation and test')
        if frames['test'].hedef_donemi.max() >= frames['ocak2027_tahmin_girdisi'].hedef_donemi.min(): raise ValueError('Forecast must follow test')
        rows = []; forecasts = []
        for meta in metadata:
            target, group = meta['target'], meta['group']; cell = target + '__' + group
            parts = {name: frame[frame.buyuk_sehir_grubu.eq(group)] for name, frame in frames.items()}
            original, params = cached[(target, group, selected)]
            train_valid = pd.concat([parts['train'], parts['validation']], ignore_index=True)
            full = pd.concat([train_valid, parts['test']], ignore_index=True)
            evaluation = fit_bundle(selected, params, train_valid, target, group, config)
            production = fit_bundle(selected, params, full, target, group, config)
            eval_file = cell + '__evaluation.joblib'; prod_file = cell + '__production.joblib'
            eval_prediction = export(out / 'modeller' / eval_file, evaluation, parts['test'])
            future_prediction = export(out / 'modeller' / prod_file, production, parts['ocak2027_tahmin_girdisi'])
            for split, part, pred in [('VALIDATION', parts['validation'], predict_bundle(original, parts['validation'])), ('TEST', parts['test'], eval_prediction)]:
                for name in ['optuna_automl', 'secilen_sistem']: rows += scored(part, target, group, name, pred, split)
                for name in BASELINES: rows += scored(part, target, group, name, baseline(name, part, parts['train'], target), split)
            for name in ['optuna_automl', 'secilen_sistem']:
                forecasts += [{'gosterge': target, 'sube_grubu': group, 'model': name, 'sube_id': str(r.sube_id),
                               'hedef_donemi': str(r.hedef_donemi), 'tahmin_tl': float(p)} for r, p in zip(parts['ocak2027_tahmin_girdisi'].itertuples(), future_prediction)]
            meta.update(best_learner=selected, common_algorithm=True, best_config=params, actual_trees=tree_count(original),
                        validation_file=cell + '__' + selected + '__validation.joblib', evaluation_file=eval_file, production_file=prod_file,
                        selected_candidate='optuna_automl', features=original['features'])
            save(out / 'modeller' / (cell + '__metadata.json'), meta)
    metrics, totals, monthly = metric_tables(pd.DataFrame(rows))
    for name, values in [('model_metrikleri', metrics), ('toplam_metrikler', totals), ('aylik_metrikler', monthly), ('tahminler', rows), ('ocak2027_tahminleri', forecasts), ('arama_gecmisi', logs)]:
        table(out / 'sonuclar' / (name + '.csv'), values)
    updates = []
    for meta in metadata:
        best = float('inf')
        for row in logs:
            if row['gosterge'] == meta['target'] and row['sube_grubu'] == meta['group'] and row['algoritma'] == selected and row['valid_wape'] < best:
                best = row['valid_wape']; updates.append({**row, 'en_iyi_valid_wape': best})
    for path in code_files:
        target = out / 'code' / path.relative_to(ROOT / 'python_kodlari'); target.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(path, target)
    shutil.copy2(ROOT / 'python_kodlari/requirements_optuna.txt', out / 'requirements.txt')
    manifest = {'run_id': out.name, 'framework': 'optuna', 'selected_learner': selected,
                'selection_policy': decision['selection_policy'], 'algorithms': list(ALGORITHMS), 'settings': config,
                'feature_count': len(protocol.features(next(iter(protocol.TARGETS)), 'hareketli')), 'searches': 6,
                'trial_count': len(logs), 'search_seconds_total': search_total, 'pipeline_seconds': time.perf_counter() - started,
                'saved_native_bundles': 30, 'source_path': str(source), 'training_input_hashes': input_hashes, 'code_hashes': code_hashes,
                'software': {n: importlib.metadata.version(n) for n in ['optuna', 'lightgbm', 'catboost', 'scikit-learn', 'numpy', 'pandas', 'joblib']},
                'validation_periods': sorted(frames['validation'].hedef_donemi.unique()), 'test_periods': sorted(frames['test'].hedef_donemi.unique()),
                'checks': {}}
    manifest['artifact_hashes'] = {str(p.relative_to(out)): sha(p) for p in sorted(out.rglob('*')) if p.is_file()}
    save(out / 'manifest.json', manifest)
    report = {'manifest': manifest, 'metrics': metrics, 'total_metrics': totals, 'monthly_metrics': monthly,
              'model_metadata': metadata, 'global_selection': decision, 'search_updates': updates}
    save(out / 'sonuclar/rapor_verisi.json', report)
    from .verify import verify
    manifest['checks'] = verify(out); save(out / 'manifest.json', manifest)
    report['manifest'] = manifest; save(out / 'sonuclar/rapor_verisi.json', report)
    from .report import report_run
    report_run(out)
    save(out.parent / 'latest.json', {'path': str(out), 'run_id': out.name})
    print('COMPLETE Optuna: ' + str(out), flush=True)
    return out
