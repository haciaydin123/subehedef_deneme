"""Orijinal veri hazırlama sırasını sürümlü yerel aşamalarla uygula.

01 demografi / 02 çalışan / 05a kaynaklar -> 05b ana matris -> 06 grid.
04 ürün/dönem incelemesi bağımsızdır; ana matrise sahte veri beslemez.
SQL/DDL veritabanına yazılmaz. Bankanın sorguları ve bağlantıları ayrıca sağlanır.
"""
from datetime import datetime,timezone
from decimal import Decimal,localcontext
import hashlib
import json
from pathlib import Path
import shutil
import uuid

import pandas as pd
from kirilimli_kumeleme.data import validate_panel
from .contracts import months,binds,validate_source,exact_keys

ROOT=Path(__file__).resolve().parents[2]
DEFAULT=ROOT/'python_kodlari/ayarlar/orijinal_veri_akisi.json'
PARENT=ROOT/'outputs/jupyter/orijinal_akis'
EXTRACT_STAGES={'01_demografik','02_calisan','04_donemsellik','05a_ara_kaynaklar'}


class StaleStage(ValueError):
    """Çıktı geçerlidir fakat daha yeni kaynak aşaması vardır; güncel hesapta kullanılamaz."""


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def ident():return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]


def start(parameters,config=DEFAULT,output=None):
    """Bir iş ayı/aralığı için yeni çalışma aç; önceki çalışma veya karar ezilmez."""
    config=Path(config).resolve();policy=read(config);months(parameters)
    if policy.get('version')!=1 or policy.get('business_unit')!='BIREYSEL':
        raise ValueError('Bireysel veri akışı politikası gerekli.')
    folder=Path(output).resolve() if output else PARENT/ident()
    if folder.exists():raise FileExistsError('Yeni çalışma klasörü kullanın: '+str(folder))
    # SQL dosyaları ve model ayarları çalışma başında dondurulur. Bağlantı alınmaz.
    sql_dir=(config.parent/policy['sql_directory']).resolve()
    sources={}
    for name,spec in policy['sources'].items():
        query=sql_dir/spec['sql_file']
        if not query.is_file():raise FileNotFoundError(query)
        sources[name]=(spec,query.read_bytes())
    folder.mkdir(parents=True)
    (folder/'sql').mkdir();(folder/'configs').mkdir();(folder/'stages').mkdir()
    for name,(spec,content) in sources.items():(folder/'sql'/spec['sql_file']).write_bytes(content)
    for p in config.parent.glob('*.json'):(folder/'configs'/p.name).write_bytes(p.read_bytes())
    write(folder/'policy.json',policy);write(folder/'parameters.json',parameters)
    code=folder/'code/banka_veri_akisi';code.mkdir(parents=True)
    for p in Path(__file__).parent.glob('*.py'):(code/p.name).write_bytes(p.read_bytes())
    manifest={'version':1,'run_id':folder.name,'status':'initialized','business_unit':'BIREYSEL',
              'parameters':parameters,'real_bank_validated':False,
              'artifact_hashes':{str(p.relative_to(folder)):sha(p) for p in folder.rglob('*') if p.is_file()}}
    write(folder/'manifest.json',manifest)
    write(folder.parent/'latest.json',{'run_id':folder.name})
    return folder


def workflow(path=None):
    """Ayrı kernel'deki notebook aynı açık çalışma klasörünü seçebilir."""
    if path is None:
        pointer=PARENT/'latest.json'
        if not pointer.is_file():return None
        value=read(pointer)['run_id'];candidate=(PARENT/value).resolve()
        if candidate.parent!=PARENT.resolve():raise ValueError('Geçersiz çalışma işaretçisi.')
        path=candidate
    path=Path(path).resolve();manifest=read(path/'manifest.json')
    for name,digest in manifest['artifact_hashes'].items():
        target=(path/name).resolve()
        if not target.is_relative_to(path) or not target.is_file() or sha(target)!=digest:raise ValueError('Çalışma kaynak/ayar/kod sürümü değişmiş: '+name)
    return path


def stage_path(run,name,*,current=True):
    run=workflow(run);parent=run/'stages'/name;pointer=parent/'latest.json'
    if not pointer.is_file():raise FileNotFoundError('Önceki aşama tamamlanmalı: '+name)
    out=(parent/read(pointer)['run_id']).resolve()
    if out.parent!=parent.resolve():raise ValueError('Geçersiz aşama işaretçisi.')
    if not (out/'manifest.json').is_file():raise ValueError('Seçili aşamanın manifesti eksik: '+name)
    m=read(out/'manifest.json')
    if m['status']!='completed' or m['run_id']!=out.name:raise ValueError('Aşama tamamlanmadı/kimliği eşleşmiyor: '+name)
    for rel,digest in m['artifact_hashes'].items():
        p=(out/rel).resolve()
        if not p.is_relative_to(out) or not p.is_file() or sha(p)!=digest:raise ValueError('Aşama çıktısı değişmiş: '+rel)
    if current:
        for dep,reference in m['dependencies'].items():
            actual=stage_path(run,dep)
            if sha(actual/'manifest.json')!=reference['manifest_sha256']:
                raise StaleStage('Tarihsel aşama: '+name+'; güncellenen kaynak: '+dep)
    return out


def save_stage(run,name,frames,metadata,dependencies=()):
    """Her deneme yeni klasördür; yalnız tamamlanmış aşamanın işaretçisi ilerler."""
    run=workflow(run);refs={}
    for dep in dependencies:
        path=stage_path(run,dep);refs[dep]={'run_id':path.name,'manifest_sha256':sha(path/'manifest.json')}
    parent=run/'stages'/name;out=parent/ident();out.mkdir(parents=True)
    for filename,frame in frames.items():
        if Path(filename).name!=filename or not filename.endswith('.csv'):raise ValueError('Geçersiz tablo adı.')
        frame.to_csv(out/filename,index=False,encoding='utf-8-sig')
    write(out/'report.json',metadata)
    # Başlangıç snapshot'ına ek olarak bu aşamada gerçekten çalışan kodu da sakla.
    # Arada kod sürümü yenilenmişse geçmiş hesabın kodu kaybolmaz veya yanlış etiketlenmez.
    code=out/'code/banka_veri_akisi';code.mkdir(parents=True)
    for p in Path(__file__).parent.glob('*.py'):(code/p.name).write_bytes(p.read_bytes())
    m={'stage':name,'run_id':out.name,'status':'completed','workflow_run_id':run.name,'dependencies':refs,
       'code_hashes':{p.name:sha(p) for p in code.glob('*.py')},
       'artifact_hashes':{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()}}
    write(out/'manifest.json',m);write(parent/'latest.json',{'run_id':out.name})
    return out


def extract(run,stage,*,frames=None,reader=None):
    """Sorgu sonucu DataFrame veya OracleReader aynı sözleşmeyi kullanır.

    Doğrudan DataFrame bankada önceden çalıştırılmış sorgular içindir; kaynakta
    tarih/HP/alt ürün özetinin doğru üretildiğini bu adaptör kendiliğinden varsaymaz.
    Anahtar, dönem, iş birimi ve tutar kontrolleri her iki girişte de zorunludur.
    """
    run=workflow(run)
    if stage not in EXTRACT_STAGES:raise ValueError('Bilinmeyen kaynak aşaması.')
    policy=read(run/'policy.json');parameters=read(run/'parameters.json');values=binds(parameters)
    selected={n:s for n,s in policy['sources'].items() if s['stage']==stage}
    frames=frames or {}
    if set(frames)-set(selected):raise ValueError('Bu aşamaya ait olmayan kaynak verildi.')
    tables={};reports=[]
    for name,spec in selected.items():
        if not spec['enabled']:
            if frames.get(name) is not None:raise ValueError('Kapalı kaynak için veri verildi: '+name)
            reports.append({'source':name,'status':'disabled_by_policy'});continue
        supplied=frames.get(name)
        if supplied is not None:
            frame=supplied;mode='supplied_dataframe';query_hash=None
        else:
            if reader is None:raise ValueError('Oracle bağlantısı veya sorgu DataFrame’i gerekli: '+name)
            sql_path=run/'sql'/spec['sql_file']
            params={key:values[key] for key in spec['binds']}
            frame=reader.read(spec['connection'],sql_path.read_text(),params)
            mode='oracle_bound_query';query_hash=sha(sql_path)
        frame=validate_source(frame,spec,parameters);tables[name+'.csv']=frame
        reports.append({'source':name,'status':'loaded','mode':mode,'rows':len(frame),
                        'keys':spec['keys'],'connection_alias':spec['connection'],
                        'query_sha256':query_hash,'columns':list(frame.columns)})
    return save_stage(run,stage,tables,{'stage':stage,'sources':reports,'parameters':parameters})


def source(run,name):
    policy=read(Path(run)/'policy.json');spec=policy['sources'][name]
    if not spec['enabled']:return None
    path=stage_path(run,spec['stage'])/(name+'.csv')
    # Dizge okuma kimlik sıfırlarını ve parasal ondalık gösterimini korur.
    canonical={**spec,'column_mapping':{},'normalize_columns':None}
    return validate_source(pd.read_csv(path,dtype=str,encoding='utf-8-sig'),canonical,read(Path(run)/'parameters.json'))


def join_source(panel,extra,keys,label):
    """Oranları/ortalamaları tekrar ortalama: hayır. Anahtarlar zaten özet düzeydedir."""
    exact_keys(extra,panel[keys].drop_duplicates(),keys,label)
    if extra.duplicated(keys).any():raise ValueError(label+': many-to-one birleştirme mükerrer.')
    overlap=(set(extra)&set(panel))-set(keys)
    shared=overlap & {'is_birimi','buyuk_sehir_grubu'}
    for col in shared:
        check=panel[keys+[col]].merge(extra[keys+[col]],on=keys,validate='many_to_one',suffixes=('_base','_extra'))
        if not check[col+'_base'].eq(check[col+'_extra']).all():raise ValueError(label+': ortak kapsam alanı çelişiyor: '+col)
    collisions=overlap-shared
    if collisions:raise ValueError(label+': çakışan özellik alanı, sözlükte açık eşleştirme gerekli: '+str(sorted(collisions)))
    joined=panel.merge(extra.drop(columns=list(shared)),on=keys,how='left',validate='many_to_one',indicator=True)
    if len(joined)!=len(panel) or not joined['_merge'].eq('both').all():raise ValueError(label+': satır kaybı/çoğalması.')
    return joined.drop(columns='_merge')


def assemble(run):
    """5b: HP demografisi, gerçek alt ürün bakiyesi ve kaynakları ana matriste birleştir."""
    run=workflow(run);policy=read(run/'policy.json')
    master=source(run,'sube_evreni');catalog=source(run,'urun_evreni');panel=source(run,'gerceklesme')
    if master is None or catalog is None or panel is None:raise ValueError('Şube/ürün evreni ve gerçekleşme kapatılamaz.')
    keys=['sube_id','donem','hp','gst','gst2']
    expected=master[['sube_id','donem']].merge(catalog[['donem','hp','gst','gst2']],on='donem',how='inner')
    if expected.empty or expected.duplicated(keys).any():raise ValueError('Bağımsız beklenen ürün/şube kapsamı geçersiz.')
    exact_keys(panel,expected,keys,'Gerçekleşme')
    panel=join_source(panel,master,['sube_id','donem'],'Şube evreni')
    reports=[]
    for name in policy['merge_sources']:
        spec=policy['sources'][name];extra=source(run,name)
        if extra is None:
            reports.append({'source':name,'status':'disabled_by_policy'});continue
        panel=join_source(panel,extra,spec['keys'],name)
        reports.append({'source':name,'status':'joined','rows':len(extra),'keys':spec['keys']})
    model=read(run/'configs'/policy['model_config'])
    panel,scopes=validate_panel(panel,model,master)
    # Ürün kataloğu eksikse tek başına gözlenen ürünlere bakmak bunu yakalayamazdı.
    # Burada bağımsız katalog, bütün ürünün/HP'nin kaybolmasını da kesin durdurur.
    mapping={r['gst']:r['bank_field'] for r in policy['indicator_mapping']}
    if set(panel.gst)-set(mapping):raise ValueError('Banka göstergesine eşleşmeyen GST var.')
    # Anahtar üzerinden eşleştir; join/sıralama değişse de başka satırın tutarı alınmaz.
    # validate_panel öğrenme için sayısala çevirir; para mutabakatında kaynak ondalıkları korunur.
    raw=source(run,'gerceklesme')
    amounts=raw[keys].copy();amounts['amount']=raw.gerceklesme_ort_bakiye_tl.map(lambda v:Decimal(str(v)))
    actual=panel[keys].merge(amounts,on=keys,how='left',validate='one_to_one')
    actual['bank_field']=actual.gst.map(mapping)
    with localcontext() as context:
        context.prec=60
        totals=actual.groupby(['sube_id','donem','bank_field'],sort=True).amount.sum().unstack()
    needed=[r['bank_field'] for r in policy['indicator_mapping']]
    if set(needed)-set(totals) or totals[needed].isna().any().any():raise ValueError('Banka gösterge toplamı eksik.')
    bank=master.merge(totals.reset_index(),on=['sube_id','donem'],validate='one_to_one')
    control=source(run,'banka_kontrol')
    differences=[]
    if control is not None:
        exact_keys(control,bank,['sube_id','donem'],'Bağımsız banka kontrolü')
        check=bank.merge(control,on=['sube_id','donem'],suffixes=('_sum','_control'),validate='one_to_one')
        tolerance=Decimal(policy['reconciliation_tolerance_tl'])
        for field in needed:
            delta=[abs(Decimal(str(a))-Decimal(str(b))) for a,b in zip(check[field+'_sum'],check[field+'_control'])]
            differences.append({'field':field,'max_absolute_difference_tl':str(max(delta)),'tolerance_tl':str(tolerance)})
            if any(d>tolerance for d in delta):raise ValueError('HP/alt ürün toplamı bağımsız banka gerçekleşmesiyle eşleşmiyor: '+field)
    deps=sorted({s['stage'] for s in policy['sources'].values() if s['enabled'] and s['stage']!='04_donemsellik'})
    return save_stage(run,'05b_ana_matris',{'panel.csv':panel,'sube_evreni.csv':master,'banka_paneli.csv':bank},
                      {'rows':len(panel),'branches':panel.sube_id.nunique(),'scopes':len(scopes),
                       'joins':reports,'reconciliation':differences,
                       'independent_bank_reconciliation':control is not None,
                       'checks':{'exact_declared_product_scope':True,'all_branches_retained':True,
                                 'no_join_multiplication':True,'retail_only':True}},deps)


def cluster(run,*,profile='full'):
    """6: Birleşmiş matrisi mevcut ortak modele ver; model matematiği değişmez."""
    run=workflow(run);matrix=stage_path(run,'05b_ana_matris');policy=read(run/'policy.json')
    from ortak_pipeline import run_scoped
    parent=run/'stages/06_grid';parent.mkdir(exist_ok=True)
    # Native koşu kendi girdisini/kararını saklar; ana çalışma bu koşuya sürümlü referans tutar.
    native=run_scoped(pd.read_csv(matrix/'panel.csv',dtype=str),
                      config=run/'configs'/policy['model_config'],output=parent/('native_'+ident()),
                      profile=profile,branch_universe=pd.read_csv(matrix/'sube_evreni.csv',dtype=str))
    report=read(native/'report.json')
    return save_stage(run,'06_grid',{}, {'native_run':str(native.relative_to(run)),
                      'decision':report['decision'],'manifest':report['manifest']},['05b_ana_matris'])


def stage_status(run,name):
    if run is None:return {'stage':name,'status':'not_initialized'}
    try:
        path=stage_path(run,name)
        return {'stage':name,'status':'completed','path':str(path),'report':read(path/'report.json')}
    except FileNotFoundError:return {'stage':name,'status':'not_run'}
    except StaleStage as exc:return {'stage':name,'status':'historical','reason':str(exc)}


def downstream_readiness(run,name):
    """Eski DEA/hedef kayıtları yeni kırılımlara taşınmaz; eksik bağlantı açıkça durur."""
    if name not in {'07_dea','07bucuk_hedef'}:raise ValueError('Bilinmeyen sonraki aşama.')
    if run is None:return {'stage':name,'status':'not_initialized','ready':False}
    matrix=stage_status(run,'05b_ana_matris');grid=stage_status(run,'06_grid')
    ready=grid['status']=='completed' and grid['report']['manifest']['active']
    return {'stage':name,'status':'scoped_connector_pending','ready':False,
            'matrix_ready':matrix['status']=='completed','qualified_clustering_ready':bool(ready),
            'reason':'Yeni kırılımlı DEA/dağıtım bağlantısı henüz uygulanmadı. Tarihsel toplam-şube hesabı kullanılmaz.'}
