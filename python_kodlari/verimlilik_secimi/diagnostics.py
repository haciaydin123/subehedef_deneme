"""Same named perturbations, exact leave-one-peer checks and stable-profile ranks."""
import hashlib
import numpy as np
from scipy.stats import rankdata
from .models import solve
from verimlilik.solver import minimum_units


def ranks(values, decimals=6):
    values = np.asarray(values, float)
    return (rankdata(np.round(values, decimals), method='average') - 1) / (len(values) - 1) if len(values) > 1 else np.zeros(len(values))


def changes(values):
    v = np.abs(np.asarray(values, float))
    return {'n': len(v), 'mean': float(v.mean()) if len(v) else None,
            'p95': float(np.quantile(v, .95)) if len(v) else None, 'max': float(v.max()) if len(v) else None}


def noise(config, period, cluster, repeat, shape):
    seed = int(hashlib.sha256(f'{config["seed"]}/{period}/{cluster}/{repeat}'.encode()).hexdigest()[:16], 16)
    return np.random.default_rng(seed).uniform(-config['relative_perturbation'], config['relative_perturbation'], shape)


def stress(spec, panel, rows, base, config, period):
    inputs = [f['name'] for f in base['inputs']]; outputs = [f['name'] for f in base['outputs']]
    local, peers = [], []
    lookup = {r['branch']: r for r in rows}
    for cluster, block in panel.groupby('cluster_id', sort=True):
        block = block.sort_values('__branch'); ids = block.__branch.tolist()
        X, Y = block[inputs].to_numpy(float), block[outputs].to_numpy(float)
        if len(ids)-1 < minimum_units(X.shape[1], Y.shape[1]):
            raise RuntimeError('Tek emsal deneyi boyut ön kontrolünü sağlayamıyor; küme atlanmadı.')
        values = np.asarray([lookup[b]['efficiency'] for b in ids]); rank = ranks(values, config['score_rounding_decimals'])
        support = np.asarray([lookup[b]['score_weights'] for b in ids])
        for repeat in range(config['perturbation_repeats']):
            combined = np.c_[X, Y]; perturbed = combined * (1 + noise(config, period, cluster, repeat, combined.shape))
            after = np.asarray([r['efficiency'] for r in solve(spec, perturbed[:, :X.shape[1]], perturbed[:, X.shape[1]:], detailed=False)])
            new_rank = ranks(after, config['score_rounding_decimals'])
            local.extend({'candidate_id': spec['id'], 'period': period, 'cluster_id': cluster, 'repeat': repeat,
                          'branch': branch, 'baseline': float(old), 'after': float(new),
                          'score_change': float(new-old), 'rank_change': float(new_rank[i]-rank[i])}
                         for i, (branch, old, new) in enumerate(zip(ids, values, after)))
        for removed in range(len(ids)):
            keep = np.flatnonzero(np.arange(len(ids)) != removed)
            after = values[keep].copy(); reused = np.zeros(len(keep), dtype=bool)
            if spec['method'] != 'order_m':
                # A feasible optimal basis with a zero removed coefficient remains optimal
                # after deleting that column. This shortcut is not valid for order-m.
                reused = support[keep, removed] == 0
                needed = np.flatnonzero(~reused)
            else:
                needed = np.arange(len(keep))
            if len(needed):
                computed = solve(spec, X[keep], Y[keep], detailed=False, targets=needed)
                after[needed] = [r['efficiency'] for r in computed]
            old_rank = ranks(values[keep], config['score_rounding_decimals']); new_rank = ranks(after, config['score_rounding_decimals'])
            peers.extend({'candidate_id': spec['id'], 'period': period, 'cluster_id': cluster, 'removed_peer': ids[removed],
                          'branch': ids[i], 'baseline': float(values[i]), 'after': float(after[j]),
                          'score_change': float(after[j]-values[i]), 'rank_change': float(new_rank[j]-old_rank[j]),
                          'reused_zero_coefficient_optimum': bool(reused[j])}
                         for j, i in enumerate(keep))
    return local, peers


def profile_stability(previous, current, old_panel, new_panel, base, config, period):
    names = [f['name'] for f in base['inputs'] + base['outputs']]
    before = {r['branch']: r for r in previous}; after = {r['branch']: r for r in current}
    rank_before = {}; rank_after = {}
    for rows, target in [(previous, rank_before), (current, rank_after)]:
        for cluster in sorted({r['cluster_id'] for r in rows}):
            block = sorted((r for r in rows if r['cluster_id'] == cluster), key=lambda r: r['branch'])
            target.update(zip((r['branch'] for r in block), ranks([r['efficiency'] for r in block], config['score_rounding_decimals'])))
    old_panel = old_panel.set_index('__branch'); new_panel = new_panel.set_index('__branch'); records = []
    if set(before) != set(after): raise ValueError('Temporal diagnostics require complete identical branch universes')
    for branch in sorted(before):
        old = old_panel.loc[branch, names].to_numpy(float); new = new_panel.loc[branch, names].to_numpy(float)
        zero_change = bool(((old == 0) & (new > 0)).any())
        relative = float(np.max(np.abs(new[old > 0] / old[old > 0] - 1))) if (old > 0).any() else 0.
        stayer = before[branch]['cluster_id'] == after[branch]['cluster_id']
        records.append({'candidate_id': after[branch]['candidate_id'], 'period': period, 'branch': branch,
                        'cluster_id': after[branch]['cluster_id'], 'cluster_stayer': stayer,
                        'stable_measured_profile': not zero_change and relative <= config['stable_profile_relative_change'],
                        'max_relative_change': None if zero_change else relative,
                        'score_change': after[branch]['efficiency']-before[branch]['efficiency'],
                        'rank_change': float(rank_after[branch]-rank_before[branch])})
    return records


def aggregate(rows_by_period, local, peers, temporal, periods, decimals):
    """Equal cluster weights and equal validation-month weights, no level reward."""
    records = []
    clusters = sorted({r['cluster_id'] for p in periods for r in rows_by_period[p]})
    for cluster in clusters:
        months = []
        for period in periods:
            values = [r['efficiency'] for r in rows_by_period[period] if r['cluster_id'] == cluster]
            _, counts = np.unique(np.round(values, decimals), return_counts=True)
            l = [r for r in local if r['period'] == period and r['cluster_id'] == cluster]
            q = [r for r in peers if r['period'] == period and r['cluster_id'] == cluster]
            t = [r for r in temporal if r['period'] == period and r['cluster_id'] == cluster and r['cluster_stayer'] and r['stable_measured_profile']]
            months.append({'period': period, 'n': len(values), 'unique_scores': len(counts),
                           'largest_tie_share': float(max(counts)/len(values)),
                           'local_rank': changes([r['rank_change'] for r in l]), 'local_score': changes([r['score_change'] for r in l]),
                           'peer_rank': changes([r['rank_change'] for r in q]), 'peer_score': changes([r['score_change'] for r in q]),
                           'temporal_rank': changes([r['rank_change'] for r in t]), 'temporal_score': changes([r['score_change'] for r in t])})
        stable_pairs = sum(m['temporal_rank']['n'] for m in months)
        temporal_values = [m['temporal_rank']['mean'] for m in months if m['temporal_rank']['mean'] is not None]
        records.append({'cluster_id': cluster, 'months': months, 'stable_temporal_pairs': stable_pairs,
                        'minimum_unique_scores': min(m['unique_scores'] for m in months),
                        'maximum_tie_share': max(m['largest_tie_share'] for m in months),
                        'temporal_stability': 1-float(np.mean(temporal_values)) if len(temporal_values) == len(periods) else None,
                        'local_stability': 1-float(np.mean([m['local_rank']['p95'] for m in months])),
                        'peer_stability': 1-float(np.mean([m['peer_rank']['max'] for m in months])),
                        'discrimination': 1-float(np.mean([m['largest_tie_share'] for m in months]))})
    metrics = {key: float(np.mean([r[key] for r in records])) if all(r[key] is not None for r in records) else None
               for key in ['temporal_stability', 'local_stability', 'peer_stability', 'discrimination']}
    return metrics, records
