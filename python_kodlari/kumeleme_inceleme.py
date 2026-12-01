"""Descriptive clustering audit. Never changes the frozen selection policy."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score

from kumeleme.models import fit_geometry, normalize, gower

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def threshold_sensitivity(candidates, floors, current_floor):
    """Vary only the regional floor; preserve bank, stability and size gates."""
    rows = []
    for floor in floors:
        eligible = [c for c in candidates if c['applicable'] and c['score'] is not None
                    and all(g['passed'] for g in c['gates'] if g['name'] != 'worst_group_silhouette')
                    and c['metrics'].get('worst_group_silhouette') is not None
                    and c['metrics']['worst_group_silhouette'] >= floor]
        eligible.sort(key=lambda c: (-c['score'], c['bank_clusters'], c['feature_count'], c['candidate_id']))
        rows.append({'regional_floor': floor, 'current_policy': floor == current_floor,
                     'eligible_count': len(eligible), 'highest_score_candidate': eligible[0]['candidate_id'] if eligible else None,
                     'changes_active_policy': False})
    return rows


def random_label_comparison(distances, labels, permutations, seed):
    """The same branch permutation across months preserves temporal dependence."""
    observed = float(np.mean([silhouette_score(d, y, metric='precomputed') for d, y in zip(distances, labels)]))
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(permutations):
        order = rng.permutation(len(labels[0]))
        null.append(float(np.mean([silhouette_score(d, y[order], metric='precomputed') for d, y in zip(distances, labels)])))
    return {'observed': observed, 'random_label_mean': float(np.mean(null)),
            'random_label_p95': float(np.quantile(null, .95)),
            'observed_above_random_p95': observed > float(np.quantile(null, .95))}


def feature_audit(panel, schema, reference):
    rows = []
    fields = {f['name']: f for f in schema['fields']}
    geometries = {}
    for group, block in panel[panel.__period.eq(reference)].groupby('__group', sort=True):
        block = block.sort_values('__branch'); geometry = fit_geometry(block, schema)
        geometries[group] = geometry
        num, cat = normalize(block, geometry); mask = np.triu_indices(len(block), 1)
        local = []
        for name in schema['features']:
            if name in geometry['numeric']:
                x = num[:, geometry['numeric'].index(name)]; component = np.abs(x[:, None] - x[None, :])
            else:
                x = cat[:, geometry['categorical'].index(name)]; component = (x[:, None] != x[None, :]).astype(float)
            local.append({'group': group, 'feature': name, 'family': fields[name].get('family', 'other'),
                          'mean_pairwise_component': float(component[mask].mean()),
                          'distinct_values': int(block[name].nunique()),
                          'raw_iqr': float(block[name].quantile(.75) - block[name].quantile(.25)) if fields[name]['dtype'] == 'numeric' else None})
        total = sum(x['mean_pairwise_component'] for x in local)
        for row in local:
            row['distance_share'] = row['mean_pairwise_component'] / total if total else 0.
        rows.extend(local)
    return rows, geometries


def verify(directory):
    directory = Path(directory); manifest = read(directory / 'manifest.json')
    for name, digest in manifest['artifact_hashes'].items():
        assert sha(directory / name) == digest, name
    for path, digest in manifest['source_hashes'].items():
        assert sha(path) == digest, path
    report = read(directory / 'report.json')
    assert sha(__file__) == manifest['code_sha256']
    assert report['changes_active_policy'] is False and report['evaluation_used'] is False
    assert report['threshold_sensitivity'] == threshold_sensitivity(read(Path(manifest['selection_path']) / 'candidate_scores.json'),
            report['settings']['regional_floors'], report['current_regional_floor'])
    candidates = read(Path(manifest['selection_path']) / 'candidate_scores.json')
    current = next(r for r in report['threshold_sensitivity'] if r['current_policy'])
    assert current['eligible_count'] == sum(c['qualified'] for c in candidates)
    assert len(report['null_comparisons']) == sum(len(c['group_quality']) for c in candidates)
    for group in {r['group'] for r in report['feature_geometry']}:
        assert np.isclose(sum(r['distance_share'] for r in report['feature_geometry'] if r['group'] == group), 1)
    return {'source_hashes': True, 'policy_unchanged': True, 'validation_only': True,
            'current_floor_matches_frozen_eligibility': True, 'every_candidate_geography_audited': True}


def run(selection, config_path, output=None):
    selection = Path(selection).resolve(); sm = read(selection / 'manifest.json')
    if not sm['checks'] or not all(sm['checks'].values()):
        raise ValueError('Verified selection required')
    for name, digest in sm['artifact_hashes'].items():
        if sha(selection / name) != digest: raise ValueError(f'Selection changed: {name}')
    grid = Path(sm['source_grid_path']); gm = read(grid / 'manifest.json')
    if sha(grid / 'manifest.json') != sm['source_grid_manifest_sha256']: raise ValueError('Source grid changed')
    settings = read(config_path); permutations = settings['permutations']
    if not isinstance(permutations, int) or permutations < 20: raise ValueError('At least 20 permutations required')
    config = read(selection / 'config.json'); periods = config['validation_periods']
    floor = config['thresholds']['worst_group_silhouette']
    if floor not in settings['regional_floors'] or any(not 0 <= x <= 1 for x in settings['regional_floors']):
        raise ValueError('Sensitivity grid must include current regional floor')
    plan = read(grid / 'grid_plan.json'); cases = {c['case_id']: c for c in plan['cases']}
    first = grid / plan['cases'][0]['relative_path']
    for path in [grid / 'input/parent_schema.json', first / 'input/panel.csv']:
        if sha(path) != gm['artifact_hashes'][str(path.relative_to(grid))]: raise ValueError('Audit input changed')
    parent = read(grid / 'input/parent_schema.json')
    types = {f['name']: str for f in parent['fields'] if f['dtype'] == 'categorical'}
    panel = pd.read_csv(first / 'input/panel.csv', dtype={'__branch': str, '__period': str, '__group': str, **types})
    # Deliberately drop all evaluation-month rows before any audit calculation.
    panel = panel[panel.__period.isin([gm['reference_period']] + periods)].copy()
    features, geometries = feature_audit(panel, parent, gm['reference_period'])
    matrices = {}; blocks = {}
    for group, geometry in geometries.items():
        for period in periods:
            block = panel[panel.__group.eq(group) & panel.__period.eq(period)].sort_values('__branch')
            if period != periods[0] and block.__branch.tolist() != blocks[group, periods[0]].__branch.tolist():
                raise ValueError('Random-label audit requires the same branch universe across validation months')
            blocks[group, period] = block
            num, cat = normalize(block, geometry); matrices[group, period] = gower(num, cat, num, cat)
    candidates = read(selection / 'candidate_scores.json'); cache = {}; comparisons = []; assignments = {}
    for candidate in candidates:
        case = cases[candidate['case_id']]
        if case['case_id'] not in assignments:
            path = grid / case['relative_path'] / 'assignments.json'
            # Source artifacts are authenticated by the completed grid manifest.
            if sha(path) != gm['artifact_hashes'][str(path.relative_to(grid))]: raise ValueError('Assignments changed')
            assignments[case['case_id']] = read(path)
        for quality in candidate['group_quality']:
            group = quality['group']; labels = []
            for period in periods:
                values = [r for r in assignments[case['case_id']] if r['method'] == candidate['method'] and r['mode'] == 'frozen' and r['__group'] == group and r['__period'] == period]
                lookup = {r['__branch']: r['cluster'] for r in values}
                ids = blocks[group, period].__branch.tolist()
                if len(values) != len(ids) or set(lookup) != set(ids): raise ValueError('Incomplete audit coverage')
                labels.append(np.asarray([lookup[b] for b in ids], dtype=int))
            key = (group, *(tuple(y.tolist()) for y in labels))
            if key not in cache:
                cache[key] = random_label_comparison([matrices[group, p] for p in periods], labels, permutations, settings['seed'])
            result = cache[key]
            if not np.isclose(result['observed'], quality['silhouette'], atol=1e-12, rtol=0): raise ValueError('Silhouette reproduction failed')
            comparisons.append({'candidate_id': candidate['candidate_id'], 'group': group, **result})
    profiles = []
    for spec in plan.get('feature_profiles', []):
        case = next(c for c in plan['cases'] if c['feature_profile']['id'] == spec['id'])
        fields = {f['name']: f for f in parent['fields']}
        profiles.append({'id': spec['id'], 'label': spec['label'], 'feature_count': case['feature_count'],
                         'features': case['features'], 'family_counts': dict(Counter(fields[n].get('family', 'other') for n in case['features']))})
    design_summary = []
    for total in sorted({c['bank_clusters'] for c in candidates}):
        group = [c for c in candidates if c['bank_clusters'] == total]
        eligible = sorted((c for c in group if c['qualified']), key=lambda c: (-c['score'], c['feature_count'], c['candidate_id']))
        design_summary.append({'bank_clusters': total, 'candidate_count': len(group),
                               'qualified_count': len(eligible), 'best_qualified': eligible[0]['candidate_id'] if eligible else None})
    report = {'settings': settings, 'reference_period': gm['reference_period'], 'validation_periods': periods,
              'evaluation_used': False, 'changes_active_policy': False, 'current_regional_floor': floor,
              'grid_run_id': gm['run_id'], 'selection_run_id': sm['run_id'], 'candidate_count': len(candidates),
              'scenario_count': len(plan['cases']), 'bank_cluster_counts': sorted({c['bank_clusters'] for c in plan['cases']}),
              'allocation_count': len({tuple(sorted(c['k_by_group'].items())) for c in plan['cases']}),
              'selected_candidate': read(selection / 'decision.json')['selected'],
              'feature_profiles': profiles, 'feature_geometry': features, 'design_summary': design_summary,
              'threshold_sensitivity': threshold_sensitivity(candidates, settings['regional_floors'], floor),
              'null_comparisons': comparisons, 'unique_partition_comparisons': len(cache),
              'interpretation': 'Rastgele etiket karşılaştırması yalnız referanstır; doğal kümeleri veya 0,10 eşiğinin doğruluğunu kanıtlamaz. İş açısından emsal uygunluğu uzman incelemesi ve yeni dönemlerle değerlendirilmelidir. DEA boyut kontrolü kalite kanıtı değildir.'}
    signature = hashlib.sha256((sha(selection / 'manifest.json') + sha(config_path) + sha(__file__)).encode()).hexdigest()[:12]
    out = Path(output).resolve() if output else ROOT / 'outputs/kumeleme_inceleme' / f'{sm["as_of"]}_{signature}'
    out.mkdir(parents=True, exist_ok=False)
    save(out / 'report.json', report)
    for name in ['feature_geometry', 'threshold_sensitivity', 'null_comparisons']:
        pd.DataFrame(report[name]).to_csv(out / (name + '.csv'), index=False, encoding='utf-8-sig', float_format='%.17g')
    text = '# Küme kalitesi incelemesi\n\n'
    text += f'{len(candidates)} aday; referans {gm["reference_period"]}, doğrulama {periods}. Aktif bölgesel eşik {floor:.2f} korunur. Değerlendirme ayları kullanılmaz.\n\n'
    text += 'Alan katkısı, tam Gower mesafesinin ortalama ikili fark içindeki payıdır; üretim önemi veya nedensel katkı değildir. Aile başına iki alan seçimi bir denemedir; ailelere eşit mesafe ağırlığı vermez.\n\n'
    text += '| Bölgesel eşik | Diğer bütün koşulları da geçen aday |\n|---|---:|\n'
    for row in report['threshold_sensitivity']: text += f'| {row["regional_floor"]:.3f} | {row["eligible_count"]} |\n'
    text += '\nBu tablo yalnız bölgesel eşiği değiştirir; banka silhouette, ARI, yakınsama, kapsam ve boyut koşulları korunur. En yüksek puanlı aday karşıolgusal bir özet olup mevcut model değiştirme marjını uygulayan yeni bir karar değildir.\n\n'
    text += f'Her bölgesel atama için {permutations} rastgele etiketleme, küme boyutlarını ve aylar arası aynı şube permütasyonunu korur. Optimize edilmiş kümelerin rastgele etiketlerden iyi olması tek başına işte kullanılabilirlik kanıtı değildir; p95 bir politika eşiği olarak kullanılmaz.\n\n{report["interpretation"]}\n\nDEA ve hedef dağıtımı bu incelemede çalıştırılmaz.\n'
    (out / 'SONUCLAR.md').write_text(text, encoding='utf-8')
    manifest = {'run_id': out.name, 'selection_path': str(selection), 'source_hashes': {
        str(selection / 'manifest.json'): sha(selection / 'manifest.json'), str(grid / 'manifest.json'): sha(grid / 'manifest.json')},
        'code_sha256': sha(__file__), 'artifact_hashes': {p.name: sha(p) for p in out.iterdir()}, 'checks': {}}
    save(out / 'manifest.json', manifest); manifest['checks'] = verify(out); save(out / 'manifest.json', manifest)
    with zipfile.ZipFile(out.with_suffix('.zip'), 'w', zipfile.ZIP_DEFLATED) as archive:
        for p in out.iterdir(): archive.write(p, p.name)
    save(out.parent / 'latest.json', {'run_id': out.name, 'path': str(out)})
    print(json.dumps({'path': str(out), 'checks': manifest['checks'], 'sensitivity': report['threshold_sensitivity']}, ensure_ascii=False))
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('run'); p.add_argument('--selection'); p.add_argument('--config', default=str(ROOT / 'python_kodlari/ayarlar/kumeleme_inceleme.json')); p.add_argument('--output')
    p = sub.add_parser('verify'); p.add_argument('--run', required=True)
    args = parser.parse_args()
    if args.command == 'run': run(args.selection or read(ROOT / 'outputs/otomatik_kumeleme/latest.json')['path'], args.config, args.output)
    else: print(verify(args.run))
