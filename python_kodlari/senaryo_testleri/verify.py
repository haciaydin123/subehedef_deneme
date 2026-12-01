"""Independent readback of statuses, invariants, native decisions and isolation."""
import json
from pathlib import Path
import pandas as pd
from dinamik_secim.schema import digest
from .contracts import validate_panel


def verify(out):
    out=Path(out);m=json.loads((out/'manifest.json').read_text());settings=json.loads((out/'settings.json').read_text())
    records=json.loads((out/'results.json').read_text());definitions={c['id']:c for c in settings['cases']}
    assert len(records)==m['case_count']==len(definitions)
    for name,sha in m['artifact_hashes'].items():
        p=(out/name).resolve();assert p.is_relative_to(out.resolve()) and digest(p)==sha,name
    for name,sha in m['code_hashes'].items():assert digest(out/'code'/name)==sha,name
    for r in records:
        folder=out/'cases'/r['case_id'];case=definitions[r['case_id']]
        assert json.loads((folder/'result.json').read_text())==r
        assert case['branches']==r['branch_count'] and r['validated_for_real_use'] is False
        metadata=json.loads((folder/'input/metadata.json').read_text())
        raw=pd.read_csv(folder/'input/raw_panel.csv',dtype={'sube_id':str,'donem':str,'branch_code':str,'month_id':str})
        canonical=raw.rename(columns={v:k for k,v in metadata['column_mapping'].items()})
        ledger=pd.read_csv(folder/'input/ledger.csv',dtype={'sube_id':str,'donem':str})
        from .contracts import InputContractError
        error=None
        try:validate_panel(canonical,ledger,metadata['expected_branch_ids'])
        except InputContractError as exc:error=exc.code
        if r['pipeline_status']=='input_rejected':
            assert error==r['error_code'] and r['behavior_passed']==(error==case['expected'])
            assert not (folder/'pipeline').exists();continue
        assert error is None
        if r['pipeline_status']=='pipeline_error':
            assert not r['behavior_passed'] and (folder/'traceback.txt').exists();continue
        pipeline=folder/'pipeline';stages=json.loads((pipeline/'stages.json').read_text())
        assert [s['stage'] for s in stages if s['status']=='completed']==r['completed_stages']
        for stage in stages:
            assert stage['status'] in {'completed','quality_stop'} and (pipeline/stage['path']).is_dir()
            if stage['status']=='quality_stop':assert stage['message'].startswith('Full DEA coverage failed')
        forecast=pipeline/'stages/forecast_models/run'
        if forecast.exists():
            fm=json.loads((forecast/'ortak_model_secimi.json').read_text());assert fm['selected_learner']==r['forecast_family']
            assert len(list((forecast/'modeller').glob('*.joblib')))==30
            model_metadata=[json.loads(p.read_text()) for p in (forecast/'modeller').glob('*__metadata.json')]
            assert len(model_metadata)==6 and {v['best_learner'] for v in model_metadata}=={fm['selected_learner']}
            assert fm['selection_uses_validation_only']
            predictions=pd.read_csv(forecast/'sonuclar/ocak2027_tahminleri.csv')
            assert len(predictions[predictions.model.eq('secilen_sistem')])==3*r['branch_count']
        base=json.loads((out/'base_policies.json').read_text())
        cc=json.loads((pipeline/'configs/otomatik_kumeleme.json').read_text())
        ec=json.loads((pipeline/'configs/dea_karsilastirma.json').read_text())
        assert cc['thresholds']==base['otomatik_kumeleme.json']['thresholds']
        assert ec['weights']==base['dea_karsilastirma.json']['weights'] and ec['review_thresholds']==base['dea_karsilastirma.json']['review_thresholds']
        if r['pipeline_status']=='quality_stop':
            if r['reason']=='no_qualified_clustering_method':
                decision=json.loads((pipeline/'stages/cluster_selection/run/decision.json').read_text());assert not decision['selected']
            elif r['reason']=='no_informative_feature_set':assert not json.loads((pipeline/'stages/feature_selection/run/selected_schema.json').read_text())['features']
            elif r['reason']=='insufficient_group_capacity_for_two_clusters':
                from kumeleme_secimi.coverage import build_contract
                contract=build_contract(base['dea_v4.json'],base['dea_girdi_kontrol.json'],cc['thresholds']['min_cluster_size'])
                assert (canonical.groupby('buyuk_sehir_grubu').sube_id.nunique()<2*contract['required_min_cluster_size']).any()
            elif r['reason']=='no_active_efficiency_method':assert not json.loads((pipeline/'stages/efficiency_selection/run/manifest.json').read_text())['active']
            elif r['reason']=='incomplete_cluster_coverage_guard':
                decision=json.loads((pipeline/'stages/cluster_selection/run/decision.json').read_text())['selected'];assert decision
                case_path=pipeline/'stages/clustering_grid/run/cases'/decision['case_id']
                assignments=json.loads((case_path/'assignments.json').read_text())
                assignments=[a for a in assignments if a['method']==decision['method'] and a['mode']=='frozen']
                from collections import Counter
                counts=Counter((a['__period'],a['__group'],a['cluster']) for a in assignments)
                from kumeleme_secimi.coverage import build_contract
                floor=build_contract(base['dea_v4.json'],base['dea_girdi_kontrol.json'],cc['thresholds']['min_cluster_size'])['required_min_cluster_size']
                assert any(counts[(p,g,k)]<floor for p in {a['__period'] for a in assignments} for g,num in decision['k_by_group'].items() for k in range(num))
                assert not (pipeline/'stages/efficiency_selection').exists()
            else:raise AssertionError('Unknown quality stop')
        elif r['pipeline_status']=='completed':
            selection=pipeline/'stages/cluster_selection/run'
            assignment=pd.read_csv(selection/'primary_latest.csv');assert set(assignment.__branch)==set(metadata['expected_branch_ids'])
            dea=pipeline/'stages/efficiency_selection/run';scores=pd.read_csv(dea/'selected_scores.csv')
            assert len(scores)==r['covered_branches']==r['branch_count'] and set(scores.branch)==set(metadata['expected_branch_ids'])
            assert scores.candidate_id.nunique()==1 and scores.candidate_id.iloc[0]==r['dea_method']
            if case['kind']=='zero_balance':
                candidates=json.loads((dea/'candidate_scores.json').read_text());sbm=next(c for c in candidates if c['candidate_id']=='sbm')
                assert not sbm['qualified'] and sbm['score'] is None and r['dea_method']!='sbm'
        else:raise AssertionError('Unknown pipeline status')
        expected=r['pipeline_status'] in {'completed','quality_stop'} if case['expected']=='valid' else case['expected']=='capacity_stop' and r['reason']=='insufficient_group_capacity_for_two_clusters'
        assert r['behavior_passed']==expected
    assert m['behavior_pass_count']==sum(r['behavior_passed'] for r in records)
    for check in json.loads((out/'metamorphic_checks.json').read_text()):
        assert check['passed'] and digest(out/'cases/generated_control/canonical/sube_model_girdileri_aylik.csv')==digest(out/'cases/schema_renamed/canonical/sube_model_girdileri_aylik.csv')
    return {'artifact_and_frozen_code_integrity':True,'independent_input_and_ledger_contracts':True,
            'expected_rejection_and_quality_stop_evidence':True,'shared_native_model_decisions_and_full_coverage':True,
            'quality_thresholds_and_weights_unchanged':True,'behavior_separate_from_model_quality':True,
            'explicit_mapping_metamorphic_check':True,'no_real_use_validation_claim':True}
