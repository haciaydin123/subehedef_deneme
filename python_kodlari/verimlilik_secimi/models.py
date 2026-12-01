"""Output radial DEA, direct output SBM and empirical conditional order-m FDH.

Order-m is the exact empirical expectation of a sample maximum, not a renamed
bootstrap CCR model. Its reciprocal score can exceed one and is never clipped.
"""
import numpy as np
from scipy.optimize import linprog
from verimlilik.solver import validate, scales, radial

METHODS = {
    'ccr': {'label': 'CCR / CRS-DEA', 'family': 'ccr', 'returns': 'CRS', 'kind': 'radial',
            'meaning': 'Üç çıktının ortak radyal artış katsayısı; ikinci aşamada ek boşluklar.'},
    'bcc': {'label': 'BCC / VRS-DEA', 'family': 'bcc', 'returns': 'VRS', 'kind': 'radial',
            'meaning': 'Değişken ölçek getirisi altında ortak radyal artış; ikinci aşamada ek boşluklar.'},
    'sbm': {'label': 'Çıktı odaklı SBM / CRS', 'family': 'sbm', 'returns': 'CRS', 'kind': 'nonradial',
            'meaning': 'Ürün bazındaki oransal çıktı boşluklarının ortalamasını doğrudan skora katar; ortak radyal katsayı değildir.'},
    'order_m': {'label': 'Order-m / koşullu FDH', 'family': 'order_m', 'returns': 'FDH', 'kind': 'partial_frontier',
                'meaning': 'Girdisi hedef şubeyi aşmayan emsallerden yerine koyarak m çekimin en büyük radyal katsayısının beklenen değeri. Skor 1’i aşabilir.'},
}
OPTIONS = {'primal_feasibility_tolerance': 1e-8, 'dual_feasibility_tolerance': 1e-8}


class UnsupportedMethod(ValueError):
    pass


def specs(config):
    values = []
    if config['methods'] != ['ccr', 'bcc', 'sbm', 'order_m']:
        raise ValueError('The declared four method families are required')
    for method in config['methods']:
        if method == 'order_m':
            sizes = config['order_m_sizes']
            if not sizes or len(set(sizes)) != len(sizes) or any(type(m) is not int or m < 1 for m in sizes):
                raise ValueError('Unique positive integer order-m sizes required')
            values.extend({'id': f'order_m_{m}', 'method': method, 'm': m,
                           'label': f'Order-m / koşullu FDH · m={m}'} for m in sizes)
        else:
            values.append({'id': method, 'method': method, 'label': METHODS[method]['label']})
    return values


def _order_target(X, Y, index, m):
    eligible = np.all(X <= X[index] + 1e-12 * np.maximum(1., X[index]), axis=1)
    pool = np.flatnonzero(eligible)
    positive = Y[index] > 0
    ratios = np.min(Y[pool][:, positive] / Y[index, positive], axis=1)
    # Equal treatment of tied radial ratios keeps probabilities invariant to row order.
    values, inverse, counts = np.unique(ratios, return_inverse=True, return_counts=True)
    right = np.cumsum(counts) / len(pool); left = (np.cumsum(counts) - counts) / len(pool)
    masses = right ** m - left ** m
    probabilities = masses[inverse] / counts[inverse]
    weights = np.zeros(len(X)); weights[pool] = probabilities
    expansion = float(np.dot(ratios, probabilities))
    if not np.isfinite(expansion) or expansion <= 0 or not np.isclose(weights.sum(), 1., atol=1e-12):
        raise RuntimeError('Invalid empirical order-m expectation')
    return expansion, weights, len(pool)


def solve(spec, X, Y, detailed=True, targets=None):
    X, Y = validate(X, Y)
    method = spec['method']; n, a, b = len(X), X.shape[1], Y.shape[1]
    if method not in METHODS: raise ValueError('Unknown method')
    if method == 'sbm' and (Y <= 0).any():
        raise UnsupportedMethod('Çıktı odaklı SBM bütün ürünlerde pozitif gerçekleşme gerektirir; şube atılmadı, epsilon eklenmedi.')
    xs, ys = scales(X), scales(Y); xn, yn = X / xs, Y / ys
    targets = list(range(n)) if targets is None else list(targets)
    results = []
    for i in targets:
        if not 0 <= i < n: raise ValueError('Target absent from reference set')
        if method == 'order_m':
            expansion, weights, reference_n = _order_target(xn, yn, i, spec['m'])
            row = {'efficiency': 1 / expansion, 'expansion_index': expansion,
                   'score_weights': weights.tolist(), 'conditional_reference_n': reference_n}
            if detailed:
                row.update(output_projection=(expansion * Y[i]).tolist(), input_projection=(weights @ X).tolist(),
                           reference_output_mean=(weights @ Y).tolist(), reference_weights=weights.tolist(),
                           output_slack=None, radial_projection=None, input_slack=None,
                           position='above_partial_frontier' if expansion < 1 - 1e-7 else 'on_partial_frontier' if abs(expansion - 1) <= 1e-7 else 'below_partial_frontier')
        elif method == 'sbm':
            objective = (yn / yn[i]).mean(axis=1)
            result = linprog(-objective, A_ub=np.r_[xn.T, -yn.T], b_ub=np.r_[xn[i], -yn[i]],
                             bounds=(0, None), method='highs', options=OPTIONS)
            if not result.success: raise RuntimeError('SBM: ' + result.message)
            weights = result.x; expansion = float(-result.fun)
            row = {'efficiency': 1 / expansion, 'expansion_index': expansion, 'score_weights': weights.tolist()}
            if detailed:
                projection = weights @ Y
                row.update(output_projection=projection.tolist(), input_projection=(weights @ X).tolist(),
                           reference_weights=weights.tolist(), output_slack=(projection - Y[i]).tolist(),
                           input_slack=(X[i] - weights @ X).tolist(), radial_projection=None,
                           position='output_efficient' if abs(expansion - 1) <= 1e-7 else 'output_shortfall')
        else:
            returns = METHODS[method]['returns']; result = radial(xn, yn, i, returns=returns)
            expansion = result['phi']; row = {'efficiency': 1 / expansion, 'expansion_index': expansion,
                                              'score_weights': result['lambda'].tolist()}
            if detailed:
                A = np.zeros((a + b, n + a + b)); A[:a, :n] = xn.T; A[:a, n:n+a] = np.eye(a)
                A[a:, :n] = yn.T; A[a:, n+a:] = -np.eye(b)
                rhs = np.r_[xn[i], expansion * yn[i]]
                if returns == 'VRS':
                    A = np.r_[A, np.r_[np.ones(n), np.zeros(a+b)][None, :]]; rhs = np.r_[rhs, 1.]
                phase2 = linprog(np.r_[np.zeros(n), -np.ones(a+b)], A_eq=A, b_eq=rhs,
                                 bounds=(0, None), method='highs', options=OPTIONS)
                if not phase2.success: raise RuntimeError('DEA phase II: ' + phase2.message)
                weights = phase2.x[:n]; projection = weights @ Y
                row.update(output_projection=projection.tolist(), input_projection=(weights @ X).tolist(),
                           reference_weights=weights.tolist(), output_slack=(projection - expansion * Y[i]).tolist(),
                           input_slack=(X[i] - weights @ X).tolist(), radial_projection=(expansion * Y[i]).tolist(),
                           position='strongly_efficient' if abs(expansion - 1) <= 1e-7 and np.sum(phase2.x[n:]) <= 1e-7
                           else 'radially_efficient_with_slack' if abs(expansion - 1) <= 1e-7 else 'output_shortfall')
        if not np.isfinite(row['efficiency']) or row['efficiency'] <= 0:
            raise RuntimeError('Invalid efficiency value')
        if method != 'order_m' and row['efficiency'] > 1 + 2e-7:
            raise RuntimeError('Full frontier efficiency exceeds one')
        results.append(row)
    return results


def independent_expansion(spec, X, Y, index):
    """Readback with different LPs; order-m uses a tail-sum expectation."""
    X, Y = validate(X, Y); method = spec['method']; n, a, b = len(X), X.shape[1], Y.shape[1]
    xn, yn = X / scales(X), Y / scales(Y)
    if method == 'order_m':
        pool = np.all(xn <= xn[index] + 1e-12 * np.maximum(1., xn[index]), axis=1)
        q = np.sort(np.min(yn[pool][:, yn[index] > 0] / yn[index, yn[index] > 0], axis=1))
        # E[max] = q_1 + sum (q_j-q_{j-1}) P(max >= q_j).
        return float(q[0] + np.dot(np.diff(q), 1 - (np.arange(1, len(q)) / len(q)) ** spec['m']))
    if method == 'sbm':
        objective = np.r_[np.zeros(n+a), -1 / (b * yn[index])]
        A = np.zeros((a+b, n+a+b)); A[:a, :n] = xn.T; A[:a, n:n+a] = np.eye(a)
        A[a:, :n] = yn.T; A[a:, n+a:] = -np.eye(b)
        result = linprog(objective, A_eq=A, b_eq=np.r_[xn[index], yn[index]],
                         bounds=(0, None), method='highs-ds', options=OPTIONS)
        if not result.success: raise RuntimeError(result.message)
        return float(1 - result.fun)
    vrs = method == 'bcc'
    objective = np.r_[np.zeros(b), xn[index], 1.] if vrs else np.r_[np.zeros(b), xn[index]]
    A = np.c_[yn, -xn, -np.ones(n)] if vrs else np.c_[yn, -xn]
    eq = np.r_[yn[index], np.zeros(a+int(vrs))][None, :]
    result = linprog(objective, A_ub=A, b_ub=np.zeros(n), A_eq=eq, b_eq=[1.],
                     bounds=[(0, None)]*(a+b) + ([(None, None)] if vrs else []),
                     method='highs-ds', options=OPTIONS)
    if not result.success: raise RuntimeError(result.message)
    return float(result.fun)
