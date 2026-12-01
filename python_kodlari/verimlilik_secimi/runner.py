"""Frozen common efficiency-method choice and an independently auditable record."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import time
import zipfile

import numpy as np
import pandas as pd
from kumeleme_secimi.coverage import assert_spec_covered
from verimlilik.study import prepare, read, save, sha, table
from .models import METHODS, UnsupportedMethod, specs, solve
from .diagnostics import stress, profile_stability, aggregate
from .selection import validate_policy, assess, choose

ROOT = Path(__file__).resolve().parents[2]
SOURCES = [
    {'title': 'Tone: A slacks-based measure of efficiency (2001)', 'url': 'https://doi.org/10.1016/S0377-2217(99)00407-5'},
    {'title': 'Cazals, Florens, Simar: Nonparametric frontier estimation (2002)', 'url': 'https://doi.org/10.1016/S0304-4076(01)00080-X'},
    {'title': 'Banker, Charnes, Cooper: Technical and scale inefficiencies (1984)', 'url': 'https://doi.org/10.1287/mnsc.30.9.1078'},
    {'title': 'SciPy HiGHS', 'url': 'https://docs.scipy.org/doc/scipy/reference/optimize.linprog-highs.html'},
]


def materialize(panel, spec, base, required, detailed=True):
    inputs = [f['name'] for f in base['inputs']]; outputs = [f['name'] for f in base['outputs']]
    scores, potentials, peers, clusters = [], [], [], []
    if panel.empty or panel.duplicated('__branch').any() or panel.__period.nunique() != 1:
        raise ValueError('Complete, unique one-month branch population required')
    sizes = panel.groupby('cluster_id').size()
    if int(sizes.min()) < required: raise ValueError('A cluster is too small; no branches were removed')
    for cluster, block in panel.groupby('cluster_id', sort=True):
        block = block.sort_values('__branch'); ids = block.__branch.tolist()
        X, Y = block[inputs].to_numpy(float), block[outputs].to_numpy(float)
        results = solve(spec, X, Y, detailed=detailed)
        for i, (branch, result) in enumerate(zip(ids, results)):
            context = {'candidate_id': spec['id'], 'branch': branch, 'group': str(block.__group.iloc[0]),
                       'cluster_id': cluster, 'period': str(block.__period.iloc[0])}
            scores.append({**context, **result})
            if not detailed: continue
            for j, name in enumerate(outputs):
                actual = float(Y[i, j]); target = result['output_projection'][j]; gap = target - actual
                potentials.append({**context, 'indicator': name, 'actual': actual, 'frontier_projection': target,
                                   'gap_amount': gap, 'gap_ratio': gap/actual if actual > 0 else None,
                                   'radial_projection': result['radial_projection'][j] if result['radial_projection'] is not None else None,
                                   'output_slack': result['output_slack'][j] if result['output_slack'] is not None else None,
                                   'is_budget_target': False, 'negative_gap_allowed': spec['method'] == 'order_m'})
            peers.extend({**context, 'peer_branch': peer, 'weight': float(weight),
                          'weight_kind': 'order_statistic_probability' if spec['method'] == 'order_m' else 'DEA_lambda'}
                         for peer, weight in zip(ids, result['reference_weights']) if weight > 0)
        clusters.append({'cluster_id': cluster, 'group': str(block.__group.iloc[0]), 'n': len(block), 'required_n': required,
                         'mean_efficiency': float(np.mean([r['efficiency'] for r in results])),
                         'at_frontier': sum(abs(r['efficiency']-1) <= 1e-7 for r in results),
                         'above_partial_frontier': sum(r['efficiency'] > 1+1e-7 for r in results) if spec['method'] == 'order_m' else 0})
    if len(scores) != len(panel) or {r['branch'] for r in scores} != set(panel.__branch):
        raise RuntimeError('Incomplete efficiency coverage')
    return {'scores': scores, 'potentials': potentials, 'peers': peers, 'clusters': clusters}


def public_case(case):
    value = deepcopy(case)
    for row in value['scores']:
        for key in ['score_weights', 'reference_weights', 'input_projection', 'output_projection', 'radial_projection',
                    'input_slack', 'output_slack', 'reference_output_mean']:
            row.pop(key, None)
    return value


def run(selection_path, config_path, output=None):
    started = time.perf_counter(); selection_path = Path(selection_path).resolve(); config_path = Path(config_path).resolve()
    config = read(config_path); base = read(config_path.parent / config['base_config'])
    source = (config_path.parent / base['input']['path']).resolve()
    sm = read(selection_path / 'manifest.json'); cluster_decision = read(selection_path / 'decision.json')
    if not sm['checks'] or not all(sm['checks'].values()) or not cluster_decision['selected'] or not sm['full_coverage_verified']:
        raise ValueError('A verified, full-coverage primary clustering selection is required')
    for name, digest in sm['artifact_hashes'].items():
        if sha(selection_path/name) != digest: raise ValueError('Selection artifact changed: '+name)
    contract = read(selection_path/'dea_coverage_contract.json'); assert_spec_covered(contract, base)
    required = contract['required_min_cluster_size']; assignments = read(selection_path/'primary_assignments.json')
    reference = sm['reference_period']; available = sorted({r['__period'] for r in assignments})
    validate_policy(config, reference, available, sm['as_of']); alternatives = specs(config)
    code_paths = list(Path(__file__).parent.glob('*.py')) + [Path(__file__).parents[1]/'otomatik_dea.py', Path(__file__).parents[1]/'verimlilik/solver.py']
    code_hashes = {str(p.relative_to(Path(__file__).parents[1])): sha(p) for p in code_paths}
    signature = hashlib.sha256(json.dumps({'config': config, 'base': base, 'code': code_hashes,
        'source': sha(source), 'selection': sha(selection_path/'manifest.json')}, sort_keys=True).encode()).hexdigest()[:12]
    out = Path(output).resolve() if output else ROOT/'outputs/otomatik_dea'/f'{sm["as_of"]}_{signature}'
    out.mkdir(parents=True, exist_ok=False); (out/'input').mkdir(); (out/'cases').mkdir()
    shutil.copy2(source, out/'input/source_panel.csv')
    for name in ['manifest.json', 'primary_assignments.json', 'dea_coverage_contract.json']:
        shutil.copy2(selection_path/name, out/'input'/('selection_'+name if name == 'manifest.json' else name))
    save(out/'config.json', config); save(out/'base_config.json', base); save(out/'sources.json', SOURCES)
    selection_periods = [reference]+config['validation_periods']; panels = {}
    for period in selection_periods:
        panel = prepare(source, base, assignments, period)
        if len(panel) != sm['source_branch_count'] or int(panel.groupby('cluster_id').size().min()) < required:
            raise ValueError('No branch can be excluded from efficiency method comparison')
        panels[period] = panel
        panel.to_csv(out/'input'/f'panel_{period}.csv', index=False, encoding='utf-8-sig', float_format='%.17g')
    candidates, local_records, peer_records, temporal_records, case_index = [], [], [], [], []
    saved = {}; errors = {}
    def store_case(spec, period, result):
        folder = out/'cases'/spec['id']/period; folder.mkdir(parents=True)
        save(folder/'result.json', result)
        case_index.append({'candidate_id': spec['id'], 'period': period, 'path': str(folder.relative_to(out)),
                           'branches': len(result['scores']), 'result_sha256': sha(folder/'result.json')})
        saved[spec['id'], period] = result
    for spec in alternatives:
        print('EFFICIENCY candidate:', spec['id'], flush=True)
        rows_by_period = {}; local = []; peers = []; temporal = []
        try:
            for period in selection_periods:
                result = materialize(panels[period], spec, base, required); rows_by_period[period] = result['scores']
                store_case(spec, period, result)
            for pos, period in enumerate(config['validation_periods']):
                a, b = stress(spec, panels[period], rows_by_period[period], base, config, period); local += a; peers += b
                previous = selection_periods[pos]
                temporal += profile_stability(rows_by_period[previous], rows_by_period[period], panels[previous], panels[period], base, config, period)
            metrics, clusters = aggregate(rows_by_period, local, peers, temporal, config['validation_periods'], config['score_rounding_decimals'])
            candidate = assess(spec, metrics, clusters, True, config)
        except (UnsupportedMethod, RuntimeError) as exc:
            errors[spec['id']] = str(exc); candidate = assess(spec, {}, [], False, config, str(exc))
            local, peers, temporal = [], [], []
        candidates.append(candidate); local_records += local; peer_records += peers; temporal_records += temporal
        print('EFFICIENCY decision evidence:', spec['id'], candidate['score'], candidate['qualified'], flush=True)
    decision = choose(candidates, config)
    decision.update(reference_period=reference, validation_periods=config['validation_periods'], evaluation_periods=config['evaluation_periods'],
                    scope='one_efficiency_method_and_parameter_for_all_indicators_and_clusters', weights=config['weights'],
                    evaluation_used_for_selection=False, score_is_accuracy=False, mean_efficiency_used_for_selection=False,
                    reused_historical_synthetic_periods=True)
    peer_gate_records = [dict(candidate_id=c['candidate_id'], required=c['peer_sensitivity']['required'],
                              severity=c['peer_sensitivity']['severity'], **row)
                         for c in candidates for row in c['peer_sensitivity']['cases']]
    save(out/'peer_sensitivity_gate.json', peer_gate_records)
    table(out/'peer_sensitivity_gate.csv', peer_gate_records,
          columns=['candidate_id','required','severity','cluster_id','period','maximum_absolute_score_change','limit','evidence_complete','passed'])
    # Persist and hash the decision before preparing or solving any evaluation month.
    save(out/'decision.json', decision); decision_hash = sha(out/'decision.json'); save(out/'candidate_scores.json', candidates)
    for name, records in [('local_stress', local_records), ('peer_removal', peer_records), ('temporal', temporal_records)]:
        save(out/(name+'.json'), records); table(out/(name+'.csv'), records)
    results = {}; evaluation_errors = {}; activation = []
    for period in config['evaluation_periods']:
        panel = prepare(source, base, assignments, period); panels[period] = panel
        if len(panel) != sm['source_branch_count']: raise ValueError('Latest source branch universe changed; activation is blocked')
        panel.to_csv(out/'input'/f'panel_{period}.csv', index=False, encoding='utf-8-sig', float_format='%.17g')
        for spec in alternatives:
            if spec['id'] in errors: continue
            try:
                result = materialize(panel, spec, base, required); store_case(spec, period, result)
                if period == sm['as_of']: results[spec['id']] = public_case(result)
            except (UnsupportedMethod, RuntimeError) as exc:
                evaluation_errors[spec['id']+'/'+period] = str(exc)
        winner = decision['selected']
        activation.append({'period': period, 'selected_candidate': winner['id'] if winner else None,
                           'full_coverage': bool(winner and (winner['id'], period) in saved and len(saved[winner['id'], period]['scores']) == sm['source_branch_count'])})
    if sha(out/'decision.json') != decision_hash: raise RuntimeError('Evaluation modified the frozen decision')
    ready = bool(decision['selected'] and all(a['full_coverage'] for a in activation))
    chosen = results.get(decision['selected']['id']) if ready else None
    for name, columns in [('scores', ['candidate_id','branch','group','cluster_id','period','efficiency','expansion_index','position']),
                           ('potentials', ['candidate_id','branch','group','cluster_id','period','indicator','actual','frontier_projection','gap_amount','gap_ratio']),
                           ('peers', ['candidate_id','branch','group','cluster_id','period','peer_branch','weight','weight_kind'])]:
        context = {k: decision[k] for k in ['usage_mode','provisional','validated_for_real_use']}
        rows = [dict(r, **context) for r in chosen[name]] if chosen else []
        save(out/('selected_'+name+'.json'), rows); table(out/('selected_'+name+'.csv'), rows, columns=columns+list(context) if not rows else None)
    flat = []
    for c in candidates:
        latest = results.get(c['candidate_id'])
        flat.append({'candidate_id': c['candidate_id'], 'label': c['spec']['label'], 'qualified': c['qualified'], 'score': c['score'],
                     **c['metrics'], 'failed_gates': '; '.join(c['reasons']),
                     'warnings': '; '.join(c['warnings']), 'usage_mode': c['usage_mode'],
                     'peer_gate_required': c['peer_sensitivity']['required'],
                     'peer_gate_passed': c['peer_sensitivity']['passed'],
                     'maximum_peer_score_change': c['peer_sensitivity']['maximum_absolute_score_change'],
                     'peer_gate_limit': c['peer_sensitivity']['limit'],
                     'peer_gate_failed_cases': c['peer_sensitivity']['failed_case_count'],
                     'latest_mean_efficiency_descriptive_only': float(np.mean([r['efficiency'] for r in latest['scores']])) if latest else None})
    table(out/'candidate_scores.csv', flat); save(out/'activation.json', activation); save(out/'case_index.json', case_index)
    save(out/'errors.json', {'selection': errors, 'evaluation': evaluation_errors})
    review = []
    for c in candidates:
        for cluster in c['cluster_metrics']:
            for month in cluster['months']:
                review.append({'candidate_id': c['candidate_id'], 'cluster_id': cluster['cluster_id'], 'period': month['period'],
                               'local_score_p95': month['local_score']['p95'], 'peer_score_max': month['peer_score']['max'],
                               'local_review': month['local_score']['p95'] > config['review_thresholds']['local_score_p95'],
                               'peer_review': month['peer_score']['max'] > config['review_thresholds']['peer_score_max']})
    save(out/'review_flags.json', review); table(out/'review_flags.csv', review)
    from .report import write_report
    write_report(out, config, base, decision, candidates, review)
    code = out/'code'; (code/'verimlilik_secimi').mkdir(parents=True); (code/'verimlilik').mkdir(); (code/'kumeleme_secimi').mkdir()
    for p in Path(__file__).parent.glob('*.py'): shutil.copy2(p, code/'verimlilik_secimi'/p.name)
    for name in ['__init__.py','study.py','solver.py']: shutil.copy2(Path(__file__).parents[1]/'verimlilik'/name, code/'verimlilik'/name)
    for name in ['__init__.py','coverage.py']: shutil.copy2(Path(__file__).parents[1]/'kumeleme_secimi'/name, code/'kumeleme_secimi'/name)
    shutil.copy2(Path(__file__).parents[1]/'otomatik_dea.py', code/'otomatik_dea.py')
    shutil.copy2(Path(__file__).parents[1]/'requirements_dea.txt', out/'requirements.txt')
    manifest = {'run_id': out.name, 'as_of': sm['as_of'], 'source_selection_run_id': sm['run_id'],
                'source_selection_path': str(selection_path), 'source_selection_manifest_sha256': sha(selection_path/'manifest.json'),
                'source_data_path': str(source), 'source_data_sha256': sha(source), 'source_branch_count': sm['source_branch_count'],
                'required_cluster_size': required, 'active': ready, 'review_required': decision['review_required'],
                'usage_mode': decision['usage_mode'], 'provisional': decision['provisional'],
                'development_ready': bool(ready and decision['provisional']), 'validated_for_real_use': False,
                'selected_candidate_id': decision['selected']['id'] if decision['selected'] else None,
                'decision_sha256_before_evaluation': decision_hash, 'code_hashes': code_hashes,
                'selection_diagnostics_periods': config['validation_periods'], 'evaluation_used_for_selection': False,
                'method_families': list(METHODS), 'candidate_count': len(alternatives), 'common_method_for_all_outputs': True,
                'elapsed_seconds': time.perf_counter()-started, 'target_allocation_executed': False, 'checks': {}}
    manifest['artifact_hashes'] = {str(p.relative_to(out)): sha(p) for p in sorted(out.rglob('*')) if p.is_file()}
    save(out/'manifest.json', manifest)
    from .verify import verify
    manifest['checks'] = verify(out); save(out/'manifest.json', manifest)
    report = {'manifest': manifest, 'config': config, 'base_config': base, 'methods': METHODS, 'decision': decision,
              'candidates': candidates, 'results': results, 'review_flags': review, 'peer_sensitivity_gate': peer_gate_records, 'activation': activation,
              'input_rows': panels[sm['as_of']].to_dict('records'), 'sources': SOURCES}
    save(out/'report.json', report)
    with zipfile.ZipFile(out.with_suffix('.zip'), 'w', zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(out.rglob('*')):
            if p.is_file(): archive.write(p, p.relative_to(out))
    with zipfile.ZipFile(out.with_suffix('.zip')) as archive:
        if archive.testzip() is not None: raise RuntimeError('Corrupt method selection package')
    save(out.parent/'latest.json', {'run_id': out.name, 'path': str(out)})
    print(json.dumps({'path': str(out), 'decision': decision, 'active': ready, 'checks': manifest['checks']}, ensure_ascii=False), flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__); subs = parser.add_subparsers(dest='command', required=True)
    p = subs.add_parser('run'); p.add_argument('--selection'); p.add_argument('--config', default=str(ROOT/'python_kodlari/ayarlar/dea_karsilastirma.json')); p.add_argument('--output')
    p = subs.add_parser('verify'); p.add_argument('--run', required=True)
    args = parser.parse_args()
    if args.command == 'run': run(args.selection or read(ROOT/'outputs/otomatik_kumeleme/latest.json')['path'], args.config, args.output)
    else:
        from .verify import verify
        print(json.dumps(verify(args.run), ensure_ascii=False))
