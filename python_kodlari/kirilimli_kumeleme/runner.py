"""İl ayrımı × HP × GST × GST2 hücrelerinde ortak iş modüllerini bağımsız çalıştır."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import shutil
from statistics import mean
import tempfile
import uuid
import pandas as pd

from dinamik_secim.runner import run as select_features
from dinamik_secim.schema import digest,write_json,write_csv
from kumeleme.parameter_grid import run_grid
from kumeleme_secimi.runner import run as select_clusters, infer
from .data import validate_panel

ROOT=Path(__file__).resolve().parents[2]
DEFAULT=ROOT/'python_kodlari/ayarlar/hp_gst_gst2.json'


def read(path):return json.loads(Path(path).read_text())


def policies(config,profile=None):
    config=Path(config).resolve();policy=read(config)
    version=policy.get('version')
    expected={'hp','gst','gst2'} if version==1 else {'il_ayrimi','hp','gst','gst2'}
    if version not in {1,2} or set(policy['dimensions'])!=expected:raise ValueError('Geçerli il ayrımı/HP/GST/GST2 sözlüğü gerekli.')
    if version==2:
        if policy['dimensions']['il_ayrimi']!=policy['keys']['group']:raise ValueError('İl ayrımı ile coğrafi grup alanı eşleşmeli.')
        business=policy.get('business_scope',{})
        if set(business)!={'column','value'} or not all(isinstance(v,str) and v for v in business.values()):raise ValueError('Tek bireysel iş birimi kapsamı gerekli.')
        for name in ['scope_cluster_counts','technical_scope_cluster_counts']:
            ks=policy.get(name,[])
            if not ks or len(ks)!=len(set(ks)) or any(type(k) is not int or k<2 for k in ks):raise ValueError('Bağımsız kırılım için geçerli küme adayları gerekli.')
        if not set(policy['technical_scope_cluster_counts'])<=set(policy['scope_cluster_counts']):raise ValueError('Teknik küme adayları tam aramanın alt kümesi olmalı.')
        if policy.get('common_method_weighting')!='reference_branch_count':raise ValueError('Ortak yöntem için referans şube ağırlıkları gerekli.')
    profile=profile or policy['profile']
    if profile not in {'full','technical'}:raise ValueError('Geçersiz hesap profili.')
    values={name:read(config.parent/policy[key]) for name,key in [('feature','feature_config'),('grid','grid_config'),('selection','selection_config')]}
    selector=values['selection'];selection_parent=(config.parent/policy['selection_config']).resolve().parent
    base=read(selection_parent/selector['dea_coverage']['base_config'])
    audit=read(selection_parent/selector['dea_coverage']['input_audit_config'])
    values.update(base=base,audit=audit)
    selector['thresholds']['min_cluster_size']=max(selector['thresholds']['min_cluster_size'],values['grid']['min_cluster_size'])
    if version==2:values['grid']['bank_cluster_counts']=list(policy['scope_cluster_counts'])
    if profile=='technical':
        values['feature']['selection']['catboost']['iterations']=90
        values['feature']['selection']['permutation_repeats']=2
        values['grid'].update(feature_selection_ratios=[.25,.5],include_family_balanced=False,
            bank_cluster_counts=[4],starts=1,seed_repeats=2,subsample_repeats=2)
        values['grid']['forest']['n_estimators']=64
        if version==2:values['grid']['bank_cluster_counts']=list(policy['technical_scope_cluster_counts'])
    return policy,values,profile


def cell_configs(folder,panel_path,policy,values):
    folder.mkdir(parents=True)
    v=deepcopy(values);d=v['feature'];old_targets=sum(f['role']=='target' for f in d['fields'])
    d['input'].update(path=str(panel_path),grain='branch_month',keys=deepcopy(policy['keys']))
    d['fields']=[f for f in d['fields'] if f['role']!='target']
    for field in d['fields']:
        if field['source'] in policy['dimensions'].values():field['role']='excluded'
    d['fields'].append({'name':'scope_output','source':policy['value_column'],'dtype':'numeric','role':'target','required':True,'label':'Kırılım ürününün aylık ortalaması'})
    # Hücrede tek ürün hedefi var: 3 hedefte en az 2 kuralının tek hedef karşılığı 1'dir.
    import math
    d['selection']['min_informative_targets']=max(1,math.ceil(d['selection'].get('min_informative_targets',1)/max(1,old_targets)))
    v['base']['input']=deepcopy(d['input'])
    v['base']['outputs']=[{'name':'scope_output','source':policy['value_column'],'unit':'TL'}]
    v['audit']['base_config']='dea_base.json'
    v['selection']['dea_coverage'].update(base_config='dea_base.json',input_audit_config='dea_audit.json')
    if policy['version']==2:
        from kumeleme_secimi.coverage import build_contract
        contract=build_contract(v['base'],v['audit'],v['selection']['thresholds']['min_cluster_size'])
        minimum=max(v['grid']['min_cluster_size'],contract['required_min_cluster_size'])
        v['grid']['min_cluster_size']=v['selection']['thresholds']['min_cluster_size']=minimum
    names={'feature':'features.json','grid':'grid.json','selection':'selection.json','base':'dea_base.json','audit':'dea_audit.json'}
    for key,name in names.items():write_json(folder/name,v[key])
    return names


def common_decision(records,methods,weighting=None):
    """Yalnız hücrelerin doğrulama kararları; değerlendirme ayı seçimde kullanılmaz."""
    if weighting not in {None,'reference_branch_count'}:raise ValueError('Geçersiz ortak yöntem ağırlığı.')
    scores=[]
    for method in methods:
        decisions=[r.get('methods',{}).get(method,{}).get('decision',{}) for r in records]
        winners=[d.get('selected') for d in decisions]
        qualified=bool(records) and all(w is not None for w in winners)
        weights=[r.get('reference_branches') for r in records] if weighting else [1]*len(records)
        if qualified and any(type(w) is not int or w<=0 for w in weights):raise ValueError('Referans şube ağırlığı eksik/geçersiz.')
        scores.append({'method':method,'qualified':qualified,
            'score':sum(w['score']*n for w,n in zip(winners,weights))/sum(weights) if qualified and weighting else mean(w['score'] for w in winners) if qualified else None,
            'qualified_scopes':sum(w is not None for w in winners),'scope_count':len(records)})
    good=sorted((s for s in scores if s['qualified']),key=lambda s:(-s['score'],s['method']))
    result={'selected_method':good[0]['method'] if good else None,'status':'selected' if good else 'review_required',
        'methods':scores,'evaluation_used_for_selection':False,
        'policy':'one_method_family_all_scopes_separate_feature_sets_counts_and_fits'}
    if weighting:result['weighting']=weighting
    return result


def scope_grid_plan(features,grid):
    """Tek coğrafyada k adaylarını yalnız referans kapasitesiyle sınırla."""
    schema=read(Path(features)/'selected_schema.json')
    panel=pd.read_csv(Path(features)/'cluster_input_panel.csv',usecols=['__branch','__period','__group'],dtype=str)
    reference=grid.get('reference_period') or schema['selection_end']
    rows=panel[panel.__period.eq(reference)]
    if rows.empty or rows.__group.nunique()!=1 or rows.__branch.duplicated().any():raise ValueError('Bağımsız kırılımda tek coğrafi referans evreni gerekli.')
    count=len(rows);capacity=min(count-1,count//grid['min_cluster_size'])
    requested=grid['bank_cluster_counts'];allowed=[k for k in requested if k<=capacity]
    return {'reference_period':reference,'reference_branches':count,'min_cluster_size':grid['min_cluster_size'],
            'capacity_upper_bound':capacity,'requested_counts':requested,'allowed_counts':allowed,
            'capacity_excluded_counts':[k for k in requested if k not in allowed]}


def tag_rows(frame,record,status):
    frame=frame.copy()
    for key,value in record['values'].items():frame[key]=value
    frame['scope_id']=record['scope_id'];frame['assignment_status']=status
    frame['cluster_id']=frame['scope_id']+'::'+frame['cluster_id'].astype(str)
    return frame


def _run_scope(pos,scope,scope_count,frame,policy,values,out):
    preview=[]
    sid=scope['scope_id'];directory=out/'scopes'/sid;directory.mkdir(parents=True)
    block=frame.copy()
    for key,col in policy['dimensions'].items():block=block[block[col].eq(scope['values'][key])]
    write_csv(directory/'source.csv',block)
    names=cell_configs(directory/'configs',(directory/'source.csv').resolve(),policy,values)
    record={**scope,'state':'started','methods':{}}
    print('SCOPE',pos,'/',scope_count,json.dumps(scope['values'],ensure_ascii=False),flush=True)
    if block[policy['value_column']].eq(0).all():
        record.update(state='zero_output_review_required',reason='Ürün gerçekleşmesi bütün dönemlerde sıfır; önem hesabı tanımsız.')
        return record, []
    try:
        features=select_features(directory/'configs'/names['feature'],out=directory/'features')
    except ValueError as exc:
        if not str(exc).startswith(('Target has zero absolute total','No eligible candidates after quality controls')):raise
        record.update(state='feature_review_required',reason=str(exc))
        return record, []
    schema=read(features/'selected_schema.json');record['selected_feature_count']=len(schema['features'])
    record['selected_features']=schema['features']
    if not schema['features']:
        record['state']='feature_review_required';return record, []
    if policy['version']==2:
        grid_config=read(directory/'configs'/names['grid'])
        plan=scope_grid_plan(features,grid_config)
        record['reference_branches']=plan['reference_branches']
        record['cluster_count_plan']=plan
        write_json(directory/'cluster_count_plan.json',plan)
        if not plan['allowed_counts']:
            record.update(state='insufficient_scope_capacity_review_required',
                          reason='Mevcut asgari küme boyutuyla bu coğrafyada iki veya daha fazla küme kurulamıyor.')
            return record, []
        grid_config['bank_cluster_counts']=plan['allowed_counts']
        write_json(directory/'configs'/names['grid'],grid_config)
    # Geçici tam gridin bütün modelleri doğrulanır. Yalnız kalıcı karar/model
    # kayıtları tutulur; 12 hücrenin tekrarlı grid arşivleri diskte birikmez.
    with tempfile.TemporaryDirectory(prefix='scoped_grid_',dir=out) as temp:
        grid=run_grid(features,directory/'configs'/names['grid'],Path(temp)/'grid',package=False)
        gm=read(grid/'manifest.json');selector=read(directory/'configs'/names['selection'])
        monitor=gm['monitoring_periods']
        if len(monitor)<2:raise ValueError('Doğrulama ve ayrı değerlendirme ayı gerekli.')
        selector['validation_periods']=monitor[:-1];selector['evaluation_periods']=monitor[-1:]
        write_json(directory/'grid_manifest.json',gm)
        write_json(directory/'grid_plan.json',read(grid/'grid_plan.json'))
        for method in gm['methods']:
            selector['required_method']=method
            cp=directory/'configs'/('select_'+method+'.json');write_json(cp,selector)
            destination=directory/'selections'/method
            try:
                native=select_clusters(grid,cp,destination)
                record['methods'][method]={'path':str(native.relative_to(out)),
                    'decision':read(native/'decision.json'),'operational_coverage':True}
            except ValueError as exc:
                if not str(exc).startswith('Full DEA coverage failed'):raise
                record['methods'][method]={'path':str(destination.relative_to(out)),
                    'decision':read(destination/'decision.json'),'operational_coverage':False,'reason':str(exc)}
            # Seçim olmasa da aynı önceden belirlenmiş yöntemle teşhis ataması
            # üretilebilir. Bu kayıtlar onaylı küme veya DEA girdisi sayılmaz.
            if method==policy['preview_method']:
                candidates=read(destination/'candidate_scores.json')
                pool=[c for c in candidates if c['method']==method and c['applicable'] and c['score'] is not None]
                if pool:
                    best=sorted(pool,key=lambda c:(-c['score'],c['bank_clusters'],c['feature_count'],c['candidate_id']))[0]
                    plan=read(grid/'grid_plan.json');case=next(c for c in plan['cases'] if c['case_id']==best['case_id'])
                    raw=pd.DataFrame(read(grid/case['relative_path']/'assignments.json'))
                    raw=raw[raw.method.eq(method)&raw['mode'].eq('frozen')]
                    preview.append(tag_rows(raw,record,'diagnostic_not_approved'))
                    record['preview_case']=best['case_id']
        record['state']='grid_completed'
    gc.collect()
    if preview:write_csv(directory/'diagnostic_assignments.csv',pd.concat(preview,ignore_index=True))
    return record, preview


def run_frame(frame,config=DEFAULT,output=None,profile=None,branch_universe=None):
    """Sorgu sonucu DataFrame'i için giriş noktası; veri alma teknolojisinden bağımsız."""
    policy,values,profile=policies(config,profile)
    if branch_universe is None:
        master=(Path(config).resolve().parent/policy['branch_master']).resolve()
        branch_universe=pd.read_csv(master,encoding='utf-8-sig',dtype=str)
    frame,scopes=validate_panel(frame,policy,branch_universe)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')
    parent=ROOT/'outputs/hp_gst_gst2_kumeleme'
    out=Path(output).resolve() if output else parent/(stamp+'_'+uuid.uuid4().hex[:8])
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/'input_panel.csv',frame);write_csv(out/'branch_universe.csv',branch_universe)
    write_json(out/'policy.json',{**policy,'profile':profile})
    write_json(out/'base_policies.json',values)
    write_json(out/'scope_universe.json',scopes)
    records=[];preview=[]
    workers=min(int(policy.get('workers',3)),len(scopes))
    if workers<1:raise ValueError('En az bir işçi gerekli.')
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(_run_scope,pos,scope,len(scopes),frame,policy,values,out) for pos,scope in enumerate(scopes,1)]
        for future in as_completed(futures):
            record,diagnostics=future.result();records.append(record);preview.extend(diagnostics)
            records.sort(key=lambda r:r['scope_id'])
            write_json(out/'scope_results.json',records)
    # Karar ve arşiv sırası işçi bitiş sırasına bağlı değildir.
    records.sort(key=lambda r:r['scope_id'])
    weighting=policy.get('common_method_weighting') if policy['version']==2 else None
    decision=common_decision(records,values['grid']['methods'],weighting)
    write_json(out/'decision.json',decision)  # Değerlendirme kapsamının engeli kararı değiştirmez.
    assignments=[];selected=decision['selected_method']
    active=bool(selected) and all(r['methods'][selected]['operational_coverage'] for r in records)
    if active:
        for r in records:
            native=out/r['methods'][selected]['path']
            assignments.append(tag_rows(pd.read_csv(native/'primary_assignments.csv',dtype={'__branch':str,'__period':str}),r,'qualified'))
    columns=['__branch','__period','__group','method','mode','cluster','cluster_id','model_id',*policy['dimensions'],'scope_id','assignment_status']
    full=pd.concat(assignments,ignore_index=True) if assignments else pd.DataFrame(columns=columns)
    diagnostics=pd.concat(preview,ignore_index=True) if preview else pd.DataFrame(columns=columns)
    as_of=frame[policy['keys']['period']].max()
    write_csv(out/'primary_assignments.csv',full);write_csv(out/'primary_latest.csv',full[full.__period.eq(as_of)])
    write_csv(out/'diagnostic_assignments.csv',diagnostics)
    write_csv(out/'diagnostic_latest.csv',diagnostics[diagnostics.__period.eq(as_of)])
    source_latest=frame[frame[policy['keys']['period']].eq(as_of)]
    coverage=[]
    for r in records:
        mask=pd.Series(True,index=source_latest.index)
        for key,col in policy['dimensions'].items():mask &= source_latest[col].eq(r['values'][key])
        coverage.append({'scope_id':r['scope_id'],**r['values'],'source_branches':int(mask.sum()),
            'qualified_assignments':int((full.scope_id.eq(r['scope_id'])&full.__period.eq(as_of)).sum()),
            'diagnostic_assignments':int((diagnostics.scope_id.eq(r['scope_id'])&diagnostics.__period.eq(as_of)).sum()),
            'state':r['state']})
    write_csv(out/'coverage.csv',pd.DataFrame(coverage))
    code=out/'code';code.mkdir()
    for directory in ['kirilimli_kumeleme','dinamik_secim','kumeleme','kumeleme_secimi']:
        shutil.copytree(ROOT/'python_kodlari'/directory,code/directory,ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(ROOT/'python_kodlari/hp_gst_gst2_kumeleme.py',code/'hp_gst_gst2_kumeleme.py')
    manifest={'version':policy['version'],'run_id':out.name,'as_of':as_of,'profile':profile,'scope_dimensions':list(policy['dimensions']),
        'scope_count':len(scopes),'branch_count':frame[policy['keys']['branch']].nunique(),
        'source_latest_rows':len(source_latest),'primary_latest_rows':int(full.__period.eq(as_of).sum()),
        'diagnostic_latest_rows':int(diagnostics.__period.eq(as_of).sum()),'active':active,
        'selected_method':selected,'source_data_sha256':digest(out/'input_panel.csv'),
        'dea_executed':False,'target_allocation_executed':False,'validated_for_real_use':False,'checks':{}}
    if policy['version']==2:
        manifest.update(geographic_parameter_selection='independent',business_scope=policy['business_scope'],
                        common_method_weighting=policy['common_method_weighting'])
    manifest['artifact_hashes']={str(p.relative_to(out)):digest(p) for p in out.rglob('*') if p.is_file() and p.suffix!='.zip'}
    write_json(out/'manifest.json',manifest)
    manifest['checks']=verify(out);write_json(out/'manifest.json',manifest)
    report={'manifest':manifest,'decision':decision,'scopes':records,'coverage':coverage}
    write_json(out/'report.json',report)
    write_json(out.parent/'latest.json',{'run_id':out.name,'path':str(out),'active':active})
    return out


def verify(out):
    out=Path(out);m=read(out/'manifest.json');policy=read(out/'policy.json')
    for name,digest_value in m['artifact_hashes'].items():
        path=(out/name).resolve()
        if not path.is_relative_to(out.resolve()) or digest(path)!=digest_value:raise ValueError('Kırılımlı koşu dosyası değişmiş: '+name)
    frame,scopes=validate_panel(pd.read_csv(out/'input_panel.csv',dtype={k:str for k in list(policy['dimensions'].values())+list(policy['keys'].values())}),policy,pd.read_csv(out/'branch_universe.csv',dtype=str))
    records=read(out/'scope_results.json')
    if scopes!=read(out/'scope_universe.json') or len(records)!=len(scopes):raise ValueError('Bir kırılım eksik veya kaynak değişmiş.')
    if m['version']!=policy['version'] or m['scope_dimensions']!=list(policy['dimensions']):raise ValueError('Koşu kapsam sürümü farklı.')
    if {r['scope_id'] for r in records}!={s['scope_id'] for s in scopes}:raise ValueError('Kaynak kırılımlarından biri karar kayıtlarında yok.')
    weighting=policy.get('common_method_weighting') if policy['version']==2 else None
    decision=common_decision(records,read(out/'base_policies.json')['grid']['methods'],weighting)
    if decision!=read(out/'decision.json'):raise ValueError('Ortak yöntem kararı doğrulama kayıtlarıyla eşleşmiyor.')
    qualified=pd.read_csv(out/'primary_assignments.csv',dtype=str)
    for r in records:
        raw=pd.read_csv(out/'scopes'/r['scope_id']/'source.csv',dtype=str)
        for key,col in policy['dimensions'].items():
            if set(raw[col])!={r['values'][key]}:raise ValueError('Kırılımlar eğitimde karışmış.')
        if policy['version']==2:
            if raw[policy['keys']['group']].nunique()!=1:raise ValueError('Coğrafyalar aynı eğitim hücresinde karışmış.')
            directory=out/'scopes'/r['scope_id']
            if (directory/'cluster_count_plan.json').exists():
                grid=read(directory/'configs/grid.json')
                expected_plan=scope_grid_plan(directory/'features',{**grid,'bank_cluster_counts':r['cluster_count_plan']['requested_counts']})
                if expected_plan!=r['cluster_count_plan'] or expected_plan!=read(directory/'cluster_count_plan.json'):raise ValueError('Yerel küme adayları kaynak kapasitesiyle eşleşmiyor.')
                if r['reference_branches']!=expected_plan['reference_branches']:raise ValueError('Yanlış referans şube ağırlığı.')
                if r['methods'] and grid['bank_cluster_counts']!=expected_plan['allowed_counts']:raise ValueError('Yerel küme adayları değiştirilmiş.')
        if m['active']:
            native=out/r['methods'][decision['selected_method']]['path']
            from kumeleme_secimi.verify import verify as verify_native
            verify_native(native)
            rows=qualified[qualified.scope_id.eq(r['scope_id'])]
            if set(rows.method)!={decision['selected_method']}:raise ValueError('Kırılımlarda yöntem ailesi farklı.')
            for period in rows.__period.unique():
                expected=raw[raw[policy['keys']['period']].eq(period)]
                actual=rows[rows.__period.eq(period)]
                if set(expected[policy['keys']['branch']])!=set(actual.__branch) or actual.__branch.duplicated().any():raise ValueError('Kırılımda şube kaybı var.')
    if not m['active'] and len(qualified):raise ValueError('Onaysız sonuç ana küme olarak sunuldu.')
    checks={'all_scopes_retained':True,'scope_keys_never_pooled':True,'validation_only_common_family_selection':True,
            'native_selected_models_verified':True,'no_unqualified_activation':True,'no_dea_or_allocation':True}
    if policy['version']==2:checks.update(independent_geography_parameters=True,retail_only=True,reference_capacity_grid_verified=True)
    return checks
