"""Reproducible scenario execution with protected main runs and explicit stops."""
import argparse
from contextlib import redirect_stdout,redirect_stderr
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shutil
import time
import traceback
import zipfile
import numpy as np
import pandas as pd
from dinamik_secim.schema import write_json,write_csv,digest
from .contracts import canonicalize,InputContractError,TARGETS
from .data import create_case

ROOT=Path(__file__).resolve().parents[2]
MAIN_STAGES=['optuna_automl','dinamik_feature_selection','kumeleme_karsilastirma','otomatik_kumeleme','otomatik_dea']


def protected_state(root=ROOT):
    paths=[root/'outputs'/s/'latest.json' for s in MAIN_STAGES]
    pointers={str(p.relative_to(root)):digest(p) if p.exists() else None for p in paths}
    for p in paths:
        if p.exists():
            q=Path(json.loads(p.read_text())['path'])/'manifest.json'
            if q.exists():pointers[str(q.relative_to(root))]=digest(q)
    return pointers


def code_sources():
    files=[]
    for folder in ['senaryo_testleri','optuna_automl','dinamik_secim','kumeleme','kumeleme_secimi','verimlilik','verimlilik_secimi']:
        files+=list((ROOT/'python_kodlari'/folder).glob('*.py'))
    files+=[ROOT/'python_kodlari'/n for n in ['ortak_pipeline.py','v4_egitim_seti_hazirla.py','model_v4_protokol.py','pipeline.py','optuna_pipeline.py','optuna_tahmin.py','senaryo_karsilastir.py']]
    return {str(p.relative_to(ROOT/'python_kodlari')):digest(p) for p in sorted(files)}


def run_case(case,source,out,profile):
    started=time.perf_counter();out=Path(out);out.mkdir(parents=True,exist_ok=False)
    result={'case_id':case['id'],'family':case['family'],'kind':case['kind'],'seed':case['seed'],'branch_count':case['branches'],
        'expected':case['expected'],'profile':profile,'pipeline_status':None,'behavior_passed':False,'quality_status':'not_evaluated',
        'reason':None,'error_code':None,'completed_stages':[],'covered_branches':0,'warnings':[],
        'forecast_family':None,'clustering_method':None,'dea_method':None,'selected_features':None,'clusters':None,
        'provisional':True,'validated_for_real_use':False}
    with (out/'execution.log').open('w',encoding='utf-8') as log,redirect_stdout(log),redirect_stderr(log):
        try:
            metadata=create_case(case,source,out/'input')
            audit=canonicalize(out/'input',out/'canonical',metadata['column_mapping'],metadata['expected_branch_ids'])
            result['input_audit']=audit
            if case['kind']=='zero_balance':
                from verimlilik_secimi.models import solve,UnsupportedMethod
                panel=pd.read_csv(out/'canonical/sube_model_girdileri_aylik.csv')
                panel=panel[panel.donem.eq(panel.donem.max())]
                try:solve({'method':'sbm'},panel[['musteri_gun']].to_numpy(float),panel[list(TARGETS.values())].to_numpy(float),detailed=False)
                except UnsupportedMethod:result['isolated_sbm_zero_probe']='passed'
                else:raise AssertionError('Zero-output SBM capability probe did not reject the model')
            from ortak_pipeline import run as run_pipeline
            pipeline=run_pipeline(out/'canonical',out/'pipeline',case['seed'],profile)
            result.update(pipeline)
            status=result['pipeline_status']
            if case['expected']=='valid':result['behavior_passed']=status in {'completed','quality_stop'}
            elif case['expected']=='capacity_stop':result['behavior_passed']=status=='quality_stop' and result['reason']=='insufficient_group_capacity_for_two_clusters'
            result['quality_status']='model_not_selected' if status=='quality_stop' else 'selected_with_warnings' if result['warnings'] else 'selected_under_test_policy'
        except InputContractError as exc:
            result.update(pipeline_status='input_rejected',reason=str(exc),error_code=exc.code,behavior_passed=case['expected']==exc.code)
        except Exception as exc:
            result.update(pipeline_status='pipeline_error',reason=str(exc),error_code=type(exc).__name__)
            (out/'traceback.txt').write_text(traceback.format_exc())
    result['elapsed_seconds']=time.perf_counter()-started
    write_json(out/'result.json',result)
    return result


def validate_config(config):
    if config.get('version')!=1 or config['profile'] not in {'technical','full'}:raise ValueError('Invalid scenario policy')
    cases=config['cases'];ids=[c['id'] for c in cases]
    if not cases or len(ids)!=len(set(ids)):raise ValueError('Unique nonempty scenario IDs required')
    for c in cases:
        if not c['id'].replace('_','').isalnum() or not isinstance(c['seed'],int) or c['branches']<4:raise ValueError('Invalid scenario definition')


def run(config_path,output=None,case_ids=None,profile=None):
    config_path=Path(config_path).resolve();config=json.loads(config_path.read_text())
    if profile:config['profile']=profile
    validate_config(config)
    if case_ids:
        if not set(case_ids)<={c['id'] for c in config['cases']}:raise ValueError('Unknown requested case')
        config['cases']=[c for c in config['cases'] if c['id'] in case_ids]
    source=(config_path.parent/config['source']).resolve();protected=protected_state()
    codes=code_sources();base_policies={p.name:json.loads(p.read_text()) for p in (ROOT/'python_kodlari/ayarlar').glob('*.json') if p.name!='senaryo_testleri.json'}
    signature=hashlib.sha256(json.dumps([config,codes,digest(source/'sube_model_girdileri_aylik.csv')],sort_keys=True).encode()).hexdigest()[:10]
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')
    out=Path(output).resolve() if output else ROOT/'outputs/senaryo_testleri'/f'{stamp}_{signature}'
    out.mkdir(parents=True,exist_ok=False);(out/'cases').mkdir();(out/'code').mkdir()
    write_json(out/'settings.json',config);write_json(out/'protected_main_runs.json',protected);write_json(out/'base_policies.json',base_policies)
    for name in codes:
        p=out/'code'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/'python_kodlari'/name,p)
    results=[];started=time.perf_counter()
    for index,case in enumerate(config['cases'],1):
        print(f'SCENARIO {index}/{len(config["cases"])}: {case["id"]}, n={case["branches"]}',flush=True)
        result=run_case(case,source,out/'cases'/case['id'],config['profile']);results.append(result)
        write_json(out/'results.json',results)
        print('RESULT',case['id'],result['pipeline_status'],'behavior=',result['behavior_passed'],f'{result["elapsed_seconds"]:.1f}s',flush=True)
    if protected_state()!=protected:raise RuntimeError('Protected main pointers or manifests changed during scenario suite')
    # Paired mapping check uses identical independent data/seed, not equal model
    # winners as a generalization metric.
    metamorphic=[]
    byid={r['case_id']:r for r in results}
    if {'generated_control','schema_renamed'}<=set(byid):
        a=out/'cases/generated_control/canonical/sube_model_girdileri_aylik.csv'
        b=out/'cases/schema_renamed/canonical/sube_model_girdileri_aylik.csv'
        metamorphic.append({'check':'explicit_mapping_restores_identical_canonical_panel','passed':a.exists() and b.exists() and digest(a)==digest(b)})
    write_json(out/'metamorphic_checks.json',metamorphic)
    flat=[{k:v for k,v in r.items() if not isinstance(v,(dict,list))}|{'warnings':'; '.join(r['warnings']),'completed_stages':'; '.join(r['completed_stages'])} for r in results]
    write_csv(out/'results.csv',pd.DataFrame(flat))
    manifest={'run_id':out.name,'profile':config['profile'],'scope':'branch_month_integration_scenarios',
        'full_search_profile':config['profile']=='full','validated_for_real_use':False,'source_path':str(source),
        'source_sha256':digest(source/'sube_model_girdileri_aylik.csv'),'code_hashes':codes,
        'case_count':len(results),'behavior_pass_count':sum(r['behavior_passed'] for r in results),
        'completed_pipeline_count':sum(r['pipeline_status']=='completed' for r in results),
        'quality_stop_count':sum(r['pipeline_status']=='quality_stop' for r in results),
        'input_rejected_count':sum(r['pipeline_status']=='input_rejected' for r in results),
        'pipeline_error_count':sum(r['pipeline_status']=='pipeline_error' for r in results),
        'main_runs_unchanged':True,'seconds':time.perf_counter()-started,'checks':{}}
    # Preserve evidence fingerprints without embedding all model bundles in the dashboard.
    manifest['artifact_hashes']={str(p.relative_to(out)):digest(p) for p in sorted(out.rglob('*')) if p.is_file() and p.suffix!='.zip' and '__pycache__' not in p.parts}
    write_json(out/'manifest.json',manifest)
    from .verify import verify
    manifest['checks']=verify(out);write_json(out/'manifest.json',manifest)
    report={'manifest':manifest,'settings':config,'results':results,'metamorphic_checks':metamorphic,
        'notes':['Teknik profil sınırlı arama bütçesiyle aynı gerçek model modüllerini çalıştırır; tam arama başarısı iddiası değildir.',
                 'Davranış testi ile model kalite sonucu ayrıdır. Her senaryoda aynı kazanan beklenmez.',
                 'Üretilen veriler müşteri kimliği içermeyen şube düzeyinde toplu olay fikstürleridir. Gerçek veri temsiliyeti kanıtlanmış değildir.']}
    write_json(out/'report.json',report)
    from .report import report_run
    report_run(out)
    write_json(out.parent/'latest.json',{'run_id':out.name,'path':str(out)})
    print(json.dumps({'path':str(out),'cases':len(results),'behavior_passed':manifest['behavior_pass_count'],
                      'completed':manifest['completed_pipeline_count'],'quality_stops':manifest['quality_stop_count'],'errors':manifest['pipeline_error_count']},ensure_ascii=False),flush=True)
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__);subs=parser.add_subparsers(dest='command',required=True)
    p=subs.add_parser('run');p.add_argument('--config',default=str(ROOT/'python_kodlari/ayarlar/senaryo_testleri.json'));p.add_argument('--output');p.add_argument('--cases',nargs='+');p.add_argument('--profile',choices=['technical','full'])
    p=subs.add_parser('verify');p.add_argument('--run',required=True)
    args=parser.parse_args()
    if args.command=='run':run(args.config,args.output,args.cases,args.profile)
    else:
        from .verify import verify
        print(json.dumps(verify(args.run),ensure_ascii=False))
