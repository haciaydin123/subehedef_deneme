"""Portable readback: independent optima, complete cohorts and frozen policy."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from verimlilik.solver import scales
from verimlilik.study import prepare, read, sha
from .models import specs, solve, independent_expansion, OPTIONS
from .diagnostics import aggregate, noise, profile_stability
from .selection import assess, choose


def verify(directory):
    directory = Path(directory); manifest = read(directory/'manifest.json'); tolerance = 4e-7
    for name, digest in manifest['artifact_hashes'].items():
        path = (directory/name).resolve()
        assert path.is_relative_to(directory.resolve()) and sha(path) == digest, name
    assert sha(directory/'decision.json') == manifest['decision_sha256_before_evaluation']
    for name, digest in manifest['code_hashes'].items(): assert sha(directory/'code'/name) == digest, name
    assert sha(directory/'input/source_panel.csv') == manifest['source_data_sha256']
    assert sha(directory/'input/selection_manifest.json') == manifest['source_selection_manifest_sha256']
    config = read(directory/'config.json'); base = read(directory/'base_config.json'); decision = read(directory/'decision.json')
    candidates = read(directory/'candidate_scores.json'); index = read(directory/'case_index.json'); definitions = {s['id']: s for s in specs(config)}
    assignments = read(directory/'input/primary_assignments.json'); panels = {}; cases = {}
    assert len(candidates) == manifest['candidate_count'] == len(definitions)
    for item in index:
        period = item['period']; cid = item['candidate_id']; spec = definitions[cid]
        if period not in panels:
            panel = prepare(directory/'input/source_panel.csv', base, assignments, period); panels[period] = panel
            recorded = pd.read_csv(directory/'input'/f'panel_{period}.csv', dtype={'__branch':str,'__group':str,'__period':str}, float_precision='round_trip')
            assert panel[['__branch','cluster_id']].to_dict('records') == recorded[['__branch','cluster_id']].to_dict('records')
            for field in base['inputs']+base['outputs']:
                np.testing.assert_allclose(panel[field['name']], recorded[field['name']], rtol=1e-12, atol=1e-8)
        panel = panels[period]; result = read(directory/item['path']/'result.json'); cases[cid,period] = result
        assert sha(directory/item['path']/'result.json') == item['result_sha256']
        assert len(result['scores']) == panel.__branch.nunique() == manifest['source_branch_count']
        assert {r['branch'] for r in result['scores']} == set(panel.__branch)
        for cluster, block in panel.groupby('cluster_id', sort=True):
            block = block.sort_values('__branch'); ids = block.__branch.tolist(); lookup = {r['branch']:r for r in result['scores']}
            X = block[[f['name'] for f in base['inputs']]].to_numpy(float); Y = block[[f['name'] for f in base['outputs']]].to_numpy(float)
            xs,ys = scales(X),scales(Y); xn,yn = X/xs,Y/ys
            assert len(ids) >= manifest['required_cluster_size']
            for i, branch in enumerate(ids):
                row = lookup[branch]; expected = independent_expansion(spec,X,Y,i)
                assert row['candidate_id']==cid and row['period']==period and row['cluster_id']==cluster and row['group']==str(block.__group.iloc[0])
                np.testing.assert_allclose([row['expansion_index'],row['efficiency']], [expected,1/expected], atol=tolerance, rtol=tolerance)
                weights = np.asarray(row['reference_weights']); score_weights = np.asarray(row['score_weights'])
                assert len(weights) == len(score_weights) == len(ids) and (weights >= -tolerance).all()
                projection = np.asarray(row['output_projection'])
                if spec['method'] == 'order_m':
                    eligible = np.all(xn <= xn[i]+1e-12*np.maximum(1.,xn[i]),axis=1)
                    assert np.all(weights[~eligible] == 0) and row['conditional_reference_n'] == int(eligible.sum())
                    np.testing.assert_allclose(weights.sum(),1.,atol=1e-12)
                    ratios = np.min(yn[:,yn[i]>0]/yn[i,yn[i]>0],axis=1)
                    np.testing.assert_allclose(weights@ratios,expected,atol=tolerance,rtol=tolerance)
                    np.testing.assert_allclose(projection,expected*Y[i],atol=1e-4,rtol=tolerance)
                else:
                    assert row['efficiency'] <= 1+tolerance
                    assert np.all(weights@xn <= xn[i]+tolerance)
                    np.testing.assert_allclose(projection,weights@Y,rtol=tolerance,atol=1e-4)
                    assert np.all(weights@yn >= yn[i]-tolerance)
                    if spec['method'] == 'bcc': np.testing.assert_allclose(weights.sum(),1.,atol=tolerance)
                    if spec['method'] in ['ccr','bcc']:
                        assert np.all(score_weights@xn <= xn[i]+tolerance) and np.all(score_weights@yn >= expected*yn[i]-tolerance)
                        if spec['method'] == 'bcc': np.testing.assert_allclose(score_weights.sum(),1.,atol=tolerance)
                        A = np.r_[xn.T,-yn.T]; rhs = np.r_[xn[i],-expected*yn[i]]
                        q = linprog(xn.sum(axis=1)-yn.sum(axis=1), A_ub=A,b_ub=rhs,
                                    A_eq=np.ones((1,len(X))) if spec['method']=='bcc' else None,
                                    b_eq=[1.] if spec['method']=='bcc' else None,bounds=(0,None),method='highs-ds',options=OPTIONS)
                        assert q.success
                        slack = np.sum(np.asarray(row['input_slack'])/xs)+np.sum(np.asarray(row['output_slack'])/ys)
                        np.testing.assert_allclose(slack,xn[i].sum()-expected*yn[i].sum()-q.fun,atol=1e-6,rtol=tolerance)
                    else:
                        np.testing.assert_allclose(np.mean(projection/Y[i]),expected,rtol=tolerance,atol=tolerance)
                actual_peers = [r for r in result['peers'] if r['branch']==branch]
                assert [(r['peer_branch'],r['weight']) for r in actual_peers] == [(peer,float(w)) for peer,w in zip(ids,weights) if w>0]
                assert all(r['cluster_id']==cluster and r['candidate_id']==cid for r in actual_peers)
                for j,field in enumerate(base['outputs']):
                    p = next(p for p in result['potentials'] if p['branch']==branch and p['indicator']==field['name'])
                    np.testing.assert_allclose([p['actual'],p['frontier_projection'],p['gap_amount']],[Y[i,j],projection[j],projection[j]-Y[i,j]],atol=1e-4,rtol=tolerance)
                    assert not p['is_budget_target'] and p['negative_gap_allowed']==(spec['method']=='order_m')
    local = read(directory/'local_stress.json'); peers = read(directory/'peer_removal.json'); temporal = read(directory/'temporal.json')
    assert all(r['period'] in config['validation_periods'] for r in local+peers+temporal)
    assert not set(config['validation_periods']) & set(config['evaluation_periods'])
    for candidate in candidates:
        cid = candidate['candidate_id']; spec = definitions[cid]
        if not candidate['cluster_metrics']:
            assert not candidate['qualified'] and candidate['score'] is None; continue
        rows = {p:cases[cid,p]['scores'] for p in config['validation_periods']}
        l=[r for r in local if r['candidate_id']==cid];q=[r for r in peers if r['candidate_id']==cid];t=[r for r in temporal if r['candidate_id']==cid]
        expected_temporal=[];sequence=[decision['reference_period']]+config['validation_periods']
        for previous,current in zip(sequence,sequence[1:]):
            expected_temporal+=profile_stability(cases[cid,previous]['scores'],cases[cid,current]['scores'],panels[previous],panels[current],base,config,current)
        assert t==expected_temporal
        metrics,clusters = aggregate(rows,l,q,t,config['validation_periods'],config['score_rounding_decimals'])
        assert assess(spec,metrics,clusters,True,config) == candidate
        for period in config['validation_periods']:
            panel = panels[period]; lookup={r['branch']:r for r in rows[period]}
            for cluster,block in panel.groupby('cluster_id',sort=True):
                block=block.sort_values('__branch');ids=block.__branch.tolist();X=block[[f['name'] for f in base['inputs']]].to_numpy(float);Y=block[[f['name'] for f in base['outputs']]].to_numpy(float)
                local_block=[r for r in l if r['period']==period and r['cluster_id']==cluster]
                peer_block=[r for r in q if r['period']==period and r['cluster_id']==cluster]
                assert len(local_block)==len(ids)*config['perturbation_repeats'] and len(peer_block)==len(ids)*(len(ids)-1)
                assert len({(r['repeat'],r['branch']) for r in local_block})==len(local_block)
                assert len({(r['removed_peer'],r['branch']) for r in peer_block})==len(peer_block)
                for record in local_block+peer_block:
                    np.testing.assert_allclose(record['baseline'],lookup[record['branch']]['efficiency'],rtol=0,atol=1e-12)
                    np.testing.assert_allclose(record['score_change'],record['after']-record['baseline'],rtol=0,atol=1e-12)
                changed=np.c_[X,Y]*(1+noise(config,period,cluster,0,(len(X),X.shape[1]+Y.shape[1])))
                for i,branch in enumerate(ids):
                    expected=1/independent_expansion(spec,changed[:,:X.shape[1]],changed[:,X.shape[1]:],i)
                    got=next(r for r in local_block if r['repeat']==0 and r['branch']==branch)
                    np.testing.assert_allclose(got['after'],expected,rtol=tolerance,atol=tolerance)
                worst=max(peer_block,key=lambda r:abs(r['score_change']));keep=[i for i,b in enumerate(ids) if b!=worst['removed_peer']]
                for j,i in enumerate(keep):
                    got=next(r for r in peer_block if r['removed_peer']==worst['removed_peer'] and r['branch']==ids[i])
                    expected=1/independent_expansion(spec,X[keep],Y[keep],j)
                    np.testing.assert_allclose(got['after'],expected,rtol=tolerance,atol=tolerance)
                for record in peer_block:
                    if record['reused_zero_coefficient_optimum']:
                        assert spec['method']!='order_m' and lookup[record['branch']]['score_weights'][ids.index(record['removed_peer'])]==0
                        assert record['after']==record['baseline']
                # An independent property check on actual data, not a score-level reward.
                if period==config['validation_periods'][0]:
                    scaled=solve(spec,X*np.power(10.,np.arange(X.shape[1])+2),Y*np.power(10.,np.arange(Y.shape[1])-3),detailed=False)
                    np.testing.assert_allclose([r['efficiency'] for r in scaled],[lookup[b]['efficiency'] for b in ids],rtol=tolerance,atol=tolerance)
    expected = choose(candidates,config)
    assert all(decision[k]==v for k,v in expected.items())
    assert decision['review_required']==manifest['review_required']==expected['review_required']
    assert all(decision[k]==manifest[k]==expected[k] for k in ['usage_mode','provisional','validated_for_real_use'])
    gate_rows=[dict(candidate_id=c['candidate_id'],required=c['peer_sensitivity']['required'],
                    severity=c['peer_sensitivity']['severity'],**r) for c in candidates for r in c['peer_sensitivity']['cases']]
    assert read(directory/'peer_sensitivity_gate.json')==gate_rows
    for candidate in candidates:
        gate=candidate['peer_sensitivity']
        assert gate['required']==(decision['usage_mode']=='validation')
        assert gate['limit']==config['review_thresholds']['peer_score_max']
        for row in gate['cases']:
            raw=[abs(r['score_change']) for r in peers if r['candidate_id']==candidate['candidate_id']
                 and r['cluster_id']==row['cluster_id'] and r['period']==row['period']]
            assert raw and row['evidence_complete']
            np.testing.assert_allclose(row['maximum_absolute_score_change'],max(raw),rtol=0,atol=1e-12)
            assert row['passed']==(max(raw)<=row['limit'])
        assert not candidate['qualified'] or (gate['evidence_complete'] and (not gate['required'] or gate['passed']))
        assert candidate['warnings']==(['peer_score_change_in_every_cluster_month'] if gate['warning'] else [])
        assert gate['warning']==bool(gate['evidence_complete'] and not gate['required'] and not gate['passed'])
    assert all(not c['mean_efficiency_used_for_selection'] and not c['score_is_accuracy'] for c in candidates)
    assert not decision['evaluation_used_for_selection'] and not manifest['evaluation_used_for_selection']
    activation=read(directory/'activation.json')
    expected_activation=[{'period':p,'selected_candidate':decision['selected']['id'] if decision['selected'] else None,
                          'full_coverage':bool(decision['selected'] and (decision['selected']['id'],p) in cases and len(cases[decision['selected']['id'],p]['scores'])==manifest['source_branch_count'])}
                         for p in config['evaluation_periods']]
    assert activation==expected_activation
    ready=bool(decision['selected'] and all(a['full_coverage'] for a in activation))
    assert manifest['active']==ready and not manifest['target_allocation_executed']
    assert manifest['development_ready']==bool(ready and decision['provisional'])
    if ready:
        chosen=cases[decision['selected']['id'],manifest['as_of']]
        from .runner import public_case
        context={k:decision[k] for k in ['usage_mode','provisional','validated_for_real_use']}
        assert read(directory/'selected_scores.json')==[dict(r,**context) for r in public_case(chosen)['scores']]
        assert {r['candidate_id'] for r in read(directory/'selected_scores.json')}=={decision['selected']['id']}
        for name in ['potentials','peers']: assert read(directory/('selected_'+name+'.json'))==[dict(r,**context) for r in chosen[name]]
    else:
        for name in ['scores','potentials','peers']: assert read(directory/('selected_'+name+'.json'))==[]
        assert decision['selected'] is None or not all(a['full_coverage'] for a in activation)
    return {'artifact_hashes_and_portable_sources':True,'independent_all_case_optima':True,
            'independent_radial_phase_two_and_projections':True,'exact_order_m_tail_expectation':True,
            'same_source_fields_and_full_branch_universe':True,'first_perturbation_and_worst_peer_independent_checks':True,
            'zero_coefficient_reuse_is_valid':True,'unit_invariance_on_actual_data':True,
            'diagnostic_aggregation_and_policy_readback':True,'frozen_decision_before_evaluation':True,
            'one_method_for_all_indicators_and_clusters':True,'peer_sensitivity_policy_and_warnings':True,
            'explicit_development_provisional_outputs':True,
            'blocked_selection_preserves_all_clustered_branches':True,'allocation_not_executed':True}
