"""Native estimators and portable inference; no FLAML wrappers."""
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
import model_v4_protokol as protocol

ALGORITHMS = ('lightgbm', 'random_forest', 'catboost')
NAMES = {'lightgbm': 'LightGBM', 'random_forest': 'Random Forest', 'catboost': 'CatBoost'}
BASELINES = ('ay_sonu_koru', 'son_ayi_koru', 'egitim_ortalamasi')
INITIAL = {
    'lightgbm': {'n_estimators': 100, 'num_leaves': 15, 'min_child_samples': 20, 'learning_rate': .08, 'reg_lambda': 1.},
    'random_forest': {'n_estimators': 100, 'max_depth': 6, 'min_samples_leaf': 3, 'max_features': .8},
    'catboost': {'iterations': 150, 'depth': 4, 'learning_rate': .08, 'l2_leaf_reg': 6.},
}


def parameters(trial, algorithm):
    if algorithm == 'lightgbm':
        return {'n_estimators': trial.suggest_int('n_estimators', 40, 300),
                'num_leaves': trial.suggest_int('num_leaves', 7, 63),
                'min_child_samples': trial.suggest_int('min_child_samples', 10, 50),
                'learning_rate': trial.suggest_float('learning_rate', .02, .2, log=True),
                'reg_lambda': trial.suggest_float('reg_lambda', .01, 10., log=True)}
    if algorithm == 'random_forest':
        return {'n_estimators': trial.suggest_int('n_estimators', 40, 180),
                'max_depth': trial.suggest_int('max_depth', 3, 10),
                'min_samples_leaf': trial.suggest_int('min_samples_leaf', 2, 12),
                'max_features': trial.suggest_float('max_features', .5, 1.)}
    if algorithm == 'catboost':
        return {'iterations': trial.suggest_int('iterations', 40, 300),
                'depth': trial.suggest_int('depth', 3, 6),
                'learning_rate': trial.suggest_float('learning_rate', .02, .2, log=True),
                'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1., 20., log=True)}
    raise ValueError('Unsupported algorithm: ' + str(algorithm))


def design(bundle, frame):
    missing = sorted(set(bundle['features']) - set(frame))
    if missing:
        raise ValueError('Missing prepared model fields: ' + ', '.join(missing))
    x = frame[bundle['features']].copy()
    for col, median in bundle['numeric_fill_values'].items():
        x[col] = pd.to_numeric(x[col], errors='raise').fillna(median)
        if not np.isfinite(x[col].to_numpy(float)).all():
            raise ValueError('Nonfinite numeric feature: ' + col)
    for col, levels in bundle['categories'].items():
        values = x[col].astype('string').fillna('__BILINMIYOR__')
        values = values.where(values.isin(levels), '__BILINMIYOR__')
        x[col] = pd.Categorical(values, categories=levels)
        if bundle['encoding'] == 'codes':
            x[col] = x[col].cat.codes
    return x


def fit_bundle(algorithm, params, frame, target, group, settings):
    columns = protocol.features(target, 'hareketli')
    categories, medians = {}, {}
    for col in columns:
        if pd.api.types.is_numeric_dtype(frame[col]):
            median = float(frame[col].median())
            if not np.isfinite(median):
                raise ValueError('No finite training median: ' + col)
            medians[col] = median
        else:
            categories[col] = sorted(set(frame[col].dropna().astype(str)) - {'__BILINMIYOR__'}) + ['__BILINMIYOR__']
    bundle = {'format_version': 1, 'source': 'optuna', 'kind': 'model', 'target': target, 'group': group,
              'learner': algorithm, 'features': columns, 'categories': categories,
              'numeric_fill_values': medians, 'encoding': 'codes' if algorithm == 'random_forest' else 'native',
              'anchor_feature': protocol.anchor_field(target, 'hareketli'), 'parameters': dict(params),
              'training_label_end': str(frame.hedef_donemi.max()), 'training_rows': len(frame)}
    common = {'random_state': settings['seed'], 'n_jobs': settings['threads']}
    if algorithm == 'lightgbm':
        model = LGBMRegressor(**params, **common, objective='regression', verbosity=-1, deterministic=True, force_col_wise=True)
    elif algorithm == 'random_forest':
        model = RandomForestRegressor(**params, **common)
    elif algorithm == 'catboost':
        model = CatBoostRegressor(**params, random_seed=settings['seed'], thread_count=settings['threads'],
                                  loss_function='RMSE', allow_writing_files=False, verbose=False)
    else:
        raise ValueError(algorithm)
    x = design(bundle, frame)
    y = frame['y_' + target + '_tl'].to_numpy(float) - frame[bundle['anchor_feature']].to_numpy(float)
    kwargs = {'cat_features': list(categories)} if algorithm == 'catboost' else {}
    model.fit(x, y, **kwargs)
    bundle['model'] = model
    return bundle


def predict_bundle(bundle, frame):
    x = design(bundle, frame)
    kwargs = {'thread_count': 2} if bundle['learner'] == 'catboost' else {}
    residual = np.asarray(bundle['model'].predict(x, **kwargs), float)
    return np.maximum(0., frame[bundle['anchor_feature']].to_numpy(float) + residual)


def export(path, bundle, frame):
    joblib.dump(bundle, path, compress=3)
    expected = predict_bundle(bundle, frame)
    np.testing.assert_allclose(expected, predict_bundle(joblib.load(path), frame), rtol=0, atol=1e-6)
    return expected


def predict_saved(path, frame):
    bundle = joblib.load(path)
    selected = frame[frame['buyuk_sehir_grubu'].eq(bundle['group'])]
    if selected.empty:
        raise ValueError('No rows for model group: ' + bundle['group'])
    result = selected[['sube_id', 'ozellik_donemi', 'hedef_donemi']].copy()
    result['tahmin_aylik_ortalama_tl'] = predict_bundle(bundle, selected)
    return result


def tree_count(bundle):
    model = bundle['model']
    if bundle['learner'] == 'catboost':
        return int(model.tree_count_)
    if bundle['learner'] == 'lightgbm':
        return int(model.n_estimators_)
    return len(model.estimators_)


def baseline(name, frame, train, target):
    if name == 'ay_sonu_koru':
        return frame[target + '_ay_sonu_bakiye_tl'].to_numpy(float)
    if name == 'son_ayi_koru':
        return frame[target + '_bakiye_t'].to_numpy(float)
    if name == 'egitim_ortalamasi':
        return np.repeat(train['y_' + target + '_tl'].mean(), len(frame))
    raise ValueError(name)
