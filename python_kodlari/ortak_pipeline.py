"""Reusable orchestration of existing bank models, with isolated output roots.

This module contains no alternative model math. Scenario tests and future data
adapters call the same training, selection, clustering and efficiency modules.
"""
from copy import deepcopy
from pathlib import Path
import json
import time
from dinamik_secim.schema import write_json

ROOT=Path(__file__).resolve().parents[1]


def run_scoped(frame, config=None, output=None, profile=None, branch_universe=None):
    """Güncel HP/GST/GST2 akışı; sorgu/DataFrame girişi ortak iş modüllerine gider."""
    from kirilimli_kumeleme.runner import DEFAULT, run_frame
    return run_frame(frame, config or DEFAULT, output, profile, branch_universe)


def configurations(source,destination,seed,profile,branches):
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=False)
    values={p.name:json.loads(p.read_text()) for p in (ROOT/'python_kodlari/ayarlar').glob('*.json')}
    panel=str((Path(source)/'sube_model_girdileri_aylik.csv').resolve())
    for c in values.values():
        if 'input' in c and 'path' in c['input']:c['input']['path']=panel
    dynamic=values['dinamik_v4.json']
    for name,dtype in [('dijital_temas_skoru','numeric'),('kanal_profili','categorical')]:
        dynamic['fields'].append({'name':name,'source':name,'label':name,'role':'candidate','dtype':dtype,
            'known_by_period_end':True,'availability_lag_months':0,'required':False,'family':'iliski_aktivite','priority':50})
    dynamic['selection']['seed']=seed;values['optuna_v4.json']['seed']=seed;values['kumeleme.json']['seed']=seed
    if profile not in {'technical','full'}:raise ValueError('Unknown run profile')
    if profile=='technical':
        # A declared computation profile, identical within each size tier. Quality
        # thresholds and model families are never adjusted against outcomes.
        values['optuna_v4.json'].update(trials_per_cell=3,budget_seconds_per_cell=20)
        dynamic['selection']['permutation_repeats']=2
        dynamic['selection']['catboost']['iterations']=90
        grid=values['kumeleme.json'];grid.update(feature_selection_ratios=[.25,.5],include_family_balanced=False,
            bank_cluster_counts=[4],starts=1,subsample_repeats=2,seed_repeats=2)
        grid['forest']['n_estimators']=64
        if branches>=600:
            # The bank's original 900-branch design uses totals 20/30. Retain the
            # same size/quality gates; this is a separately labelled scale run.
            grid.update(feature_selection_ratios=[.25],bank_cluster_counts=[20,30],allocation_strategy='proportional')
        values['dea_karsilastirma.json']['perturbation_repeats']=2
    for name,c in values.items():write_json(destination/name,c)
    return values


def run(source,out,seed,profile='technical'):
    source=Path(source).resolve();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    audit=json.loads((source/'input_audit.json').read_text());branches=audit['branch_count']
    stages=[];summary={'pipeline_status':None,'reason':None,'branch_count':branches,'covered_branches':0,
        'forecast_family':None,'selected_features':None,'clustering_method':None,'clusters':None,'dea_method':None,
        'warnings':[],'profile':profile,'provisional':True,'validated_for_real_use':False}
    cfg=configurations(source,out/'configs',seed,profile,branches)

    def stage(name,fn):
        target=out/'stages'/name/'run';target.parent.mkdir(parents=True)
        started=time.perf_counter();print('STAGE',name,flush=True)
        try:
            result=fn(target)
        except Exception as exc:
            stages.append({'stage':name,'status':'error','elapsed_seconds':time.perf_counter()-started,
                           'path':str(target.relative_to(out)),'exception_type':type(exc).__name__,'message':str(exc)})
            write_json(out/'stages.json',stages);raise
        stages.append({'stage':name,'status':'completed','elapsed_seconds':time.perf_counter()-started,'path':str(target.relative_to(out))})
        write_json(out/'stages.json',stages)
        return Path(result) if result is not None else target

    def finish(status,reason=None):
        summary.update(pipeline_status=status,reason=reason,completed_stages=[s['stage'] for s in stages if s['status']=='completed'],stages=stages)
        write_json(out/'result.json',summary);return summary

    from v4_egitim_seti_hazirla import run as prepare_training
    training=stage('training_data',lambda target:prepare_training(source,target))
    from optuna_automl.runner import run as train_models
    models=stage('forecast_models',lambda target:train_models(training,out/'configs/optuna_v4.json',target))
    fm=json.loads((models/'ortak_model_secimi.json').read_text());summary['forecast_family']=fm['selected_learner']
    import pandas as pd
    metrics=pd.read_csv(models/'sonuclar/toplam_metrikler.csv')
    summary['forecast_test_wape']={r.gosterge:float(r.wape) for r in metrics[metrics.model.eq('secilen_sistem')&metrics.split.eq('TEST')].itertuples()}
    from dinamik_secim.runner import run as select_features
    features=stage('feature_selection',lambda target:select_features(out/'configs/dinamik_v4.json',out=target))
    schema=json.loads((features/'selected_schema.json').read_text());summary['selected_features']=len(schema['features'])
    if not schema['features']:return finish('quality_stop','no_informative_feature_set')
    from kumeleme_secimi.coverage import build_contract
    contract=build_contract(cfg['dea_v4.json'],cfg['dea_girdi_kontrol.json'],cfg['otomatik_kumeleme.json']['thresholds']['min_cluster_size'])
    counts=pd.read_csv(features/'cluster_input_latest.csv').groupby('__group').size()
    if (counts<2*contract['required_min_cluster_size']).any():return finish('quality_stop','insufficient_group_capacity_for_two_clusters')
    from kumeleme.parameter_grid import run_grid
    grid=stage('clustering_grid',lambda target:run_grid(features,out/'configs/kumeleme.json',target))
    from kumeleme_secimi.runner import run as select_clusters
    try:
        clusters=stage('cluster_selection',lambda target:select_clusters(grid,out/'configs/otomatik_kumeleme.json',target))
    except ValueError as exc:
        if not str(exc).startswith('Full DEA coverage failed'):raise
        # This existing operational guard can reject an evaluation month after
        # a valid earlier decision. It is a controlled stop, never a reason to
        # select another candidate on evaluation data or discard branches.
        stages[-1]['status']='quality_stop';write_json(out/'stages.json',stages)
        return finish('quality_stop','incomplete_cluster_coverage_guard')
    cd=json.loads((clusters/'decision.json').read_text());cm=json.loads((clusters/'manifest.json').read_text())
    if not cd['selected']:return finish('quality_stop','no_qualified_clustering_method')
    summary.update(clustering_method=cd['selected']['method'],clusters=cd['selected']['bank_clusters'])
    assignments=pd.read_csv(clusters/'primary_latest.csv');summary['covered_branches']=len(assignments)
    assert len(assignments)==branches and cm['full_coverage_verified']
    from verimlilik_secimi.runner import run as select_efficiency
    efficiency=stage('efficiency_selection',lambda target:select_efficiency(clusters,out/'configs/dea_karsilastirma.json',target))
    ed=json.loads((efficiency/'decision.json').read_text());em=json.loads((efficiency/'manifest.json').read_text())
    summary['warnings']=ed.get('warnings',[])
    if not ed['selected'] or not em['active']:return finish('quality_stop','no_active_efficiency_method')
    scores=pd.read_csv(efficiency/'selected_scores.csv')
    assert len(scores)==branches and scores.candidate_id.nunique()==1
    summary.update(dea_method=ed['selected']['id'],provisional=ed['provisional'],covered_branches=len(scores))
    return finish('completed')
