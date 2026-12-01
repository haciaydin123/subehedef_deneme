"""A policy-based method choice, not a statistical proof of true efficiency."""
import math


def usage_mode(config):
    """Legacy policies remain blocking; development must be explicit."""
    mode = config.get('usage_mode', 'validation')
    if mode not in ('development', 'validation'):
        raise ValueError('usage_mode must be development or validation')
    return mode


def validate_policy(config, reference, available, as_of):
    usage_mode(config)
    val = config['validation_periods']; evaluation = config['evaluation_periods']
    if not val or not evaluation or len(set(val+evaluation)) != len(val+evaluation): raise ValueError('Distinct validation/evaluation months required')
    if sorted(val) != val or sorted(evaluation) != evaluation or reference >= min(val) or max(val) >= min(evaluation):
        raise ValueError('Require reference < validation < evaluation')
    if not set([reference]+val+evaluation) <= set(available) or max(evaluation) != as_of:
        raise ValueError('Declared periods must cover the latest frozen assignment month')
    keys = {'temporal_stability', 'local_stability', 'peer_stability', 'discrimination'}
    if set(config['weights']) != keys or any(not math.isfinite(w) or w < 0 for w in config['weights'].values()) or not math.isclose(sum(config['weights'].values()), 1.):
        raise ValueError('Nonnegative declared weights summing to one required')
    if type(config['perturbation_repeats']) is not int or config['perturbation_repeats'] < 2 or not 0 < config['relative_perturbation'] < .1:
        raise ValueError('Invalid perturbation design')
    if not 0 <= config['stable_profile_relative_change'] < 1 or not 0 < config['maximum_tie_share_per_cluster'] <= 1:
        raise ValueError('Invalid discrimination/stable profile policy')
    for key in ['minimum_temporal_pairs_per_cluster', 'minimum_unique_scores_per_cluster', 'score_rounding_decimals']:
        if type(config[key]) is not int or config[key] < 1: raise ValueError('Positive integer '+key+' required')
    if not math.isfinite(config['minimum_gain']) or config['minimum_gain'] < 0: raise ValueError('Invalid switch margin')
    limit = config['review_thresholds']['peer_score_max']
    if isinstance(limit, bool) or not isinstance(limit, (int, float)) or not math.isfinite(limit) or limit < 0:
        raise ValueError('A finite nonnegative peer score change limit is required')


def peer_sensitivity_check(clusters, config):
    """Keep worst-case evidence; development reports threshold failures as warnings.

    The limit is an absolute difference in efficiency scores, not a relative
    percentage. Peer removals are stress scenarios and never change assignments.
    """
    limit = config['review_thresholds']['peer_score_max']
    cases = []
    for cluster in clusters:
        for period in config['validation_periods']:
            matches = [m for m in cluster.get('months', []) if m['period'] == period]
            evidence = matches[0].get('peer_score', {}) if len(matches) == 1 else {}
            value = evidence.get('max')
            valid = (isinstance(value, (int, float)) and not isinstance(value, bool)
                     and math.isfinite(value) and value >= 0 and evidence.get('n', 0) > 0)
            cases.append({'cluster_id': cluster['cluster_id'], 'period': period,
                          'maximum_absolute_score_change': value if valid else None,
                          'limit': limit, 'evidence_complete': valid,
                          'passed': bool(valid and value <= limit)})
    values = [r['maximum_absolute_score_change'] for r in cases if r['evidence_complete']]
    complete = bool(cases) and all(r['evidence_complete'] for r in cases)
    required = usage_mode(config) == 'validation'
    passed = bool(cases) and all(r['passed'] for r in cases)
    return {'required': required, 'severity': 'blocking' if required else 'warning',
            'evidence_complete': complete, 'warning': bool(complete and not required and not passed),
            'limit': limit, 'scope': 'every_validation_cluster_month',
            'passed': passed,
            'maximum_absolute_score_change': max(values) if values else None,
            'failed_case_count': sum(not r['passed'] for r in cases), 'cases': cases}


def assess(spec, metrics, clusters, full_coverage, config, error=None):
    peer_check = peer_sensitivity_check(clusters, config)
    complete_metrics = all(isinstance(metrics.get(k), (int, float)) and not isinstance(metrics[k], bool)
                           and math.isfinite(metrics[k]) for k in config['weights'])
    gates = [
        {'name': 'all_branches_and_periods', 'passed': bool(full_coverage)},
        {'name': 'valid_model_and_complete_diagnostics', 'passed': error is None and bool(clusters) and complete_metrics},
        {'name': 'complete_peer_sensitivity_evidence', 'passed': peer_check['evidence_complete']},
        {'name': 'minimum_distinct_scores_in_every_cluster', 'passed': bool(clusters) and all(r['minimum_unique_scores'] >= config['minimum_unique_scores_per_cluster'] for r in clusters)},
        {'name': 'maximum_tie_share_in_every_cluster', 'passed': bool(clusters) and all(r['maximum_tie_share'] <= config['maximum_tie_share_per_cluster'] for r in clusters)},
        {'name': 'stable_temporal_pairs_in_every_cluster', 'passed': bool(clusters) and all(r['stable_temporal_pairs'] >= config['minimum_temporal_pairs_per_cluster'] for r in clusters)},
    ]
    if peer_check['required']:
        gates.append({'name': 'peer_score_change_in_every_cluster_month', 'passed': peer_check['passed']})
    score = sum(config['weights'][k]*metrics[k] for k in config['weights']) if complete_metrics else None
    return {'candidate_id': spec['id'], 'spec': spec, 'qualified': all(g['passed'] for g in gates), 'score': score,
            'metrics': metrics, 'cluster_metrics': clusters, 'gates': gates, 'peer_sensitivity': peer_check,
            'reasons': ([error] if error else [])+[g['name'] for g in gates if not g['passed']],
            'warnings': ['peer_score_change_in_every_cluster_month'] if peer_check['warning'] else [],
            'usage_mode': usage_mode(config),
            'score_is_accuracy': False, 'mean_efficiency_used_for_selection': False}


def choose(candidates, config):
    mode = usage_mode(config)
    context = {'usage_mode': mode, 'provisional': mode == 'development', 'validated_for_real_use': False}
    eligible = sorted((c for c in candidates if c['qualified'] and c['score'] is not None), key=lambda c: (-c['score'], c['candidate_id']))
    if not eligible:
        return {**context, 'status': 'review_required', 'selected': None, 'qualified_count': 0,
                'review_required': True, 'reason': 'no_method_passed_required_conditions'}
    best = eligible[0]; winner = best; reason = 'highest_qualified_diagnostic_score'
    current = next((c for c in eligible if c['candidate_id'] == config.get('incumbent')), None)
    if current and best['score'] - current['score'] < config['minimum_gain']:
        winner = current; reason = 'qualified_incumbent_within_switch_margin'
    return {**context, 'status': 'development_selected' if mode == 'development' else 'selected',
            'selected': winner['spec'], 'score': winner['score'], 'review_required': False,
            'warnings': winner['warnings'], 'review_recommended': bool(winner['warnings']),
            'best_candidate_id': best['candidate_id'], 'qualified_count': len(eligible), 'reason': reason}
