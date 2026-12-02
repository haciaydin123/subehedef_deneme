"""Kod teslimini veri/dashboard olmadan kontrol et; ana sonuçlara dokunma.

python notebooks/verify_integration.py --execute --kernel python3
Çalıştırma çıktıları .work/ altındaki geçici kopyada kalır, notebook'a yazılmaz.
Bu kontrol model kalite performansını ölçmez.
"""
import argparse
import ast
import json
from pathlib import Path
import tempfile

import nbformat
from package_integration import ROOT, delivery_files


def streams(book):
    return '\n'.join(o.get('text','') for c in book.cells if c.cell_type=='code'
                     for o in c.outputs if o.output_type=='stream')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--kernel',default='python3')
    args=parser.parse_args()
    files=delivery_files()
    books=[p for name,p in files if p.suffix=='.ipynb']
    assert len(books)==json.loads((ROOT/'notebooks/integration_manifest.json').read_text())['notebook_count']
    for _,p in files:
        if p.suffix=='.py':ast.parse(p.read_text(),filename=str(p))
    for p in books:
        b=nbformat.read(p,as_version=4)
        nbformat.validate(b)
        assert any('## Entegrasyon sözleşmesi' in c.source for c in b.cells)
        for c in b.cells:
            if c.cell_type=='code':
                ast.parse(c.source,filename=p.name)
                assert c.execution_count is None and not c.outputs
    proof={'source_files':len(files),'notebooks':len(books),'contracts_and_syntax':'passed',
           'data_included':False,'dashboard_included':False,'model_quality_evaluated':False}
    if not args.execute:
        print(json.dumps(proof,ensure_ascii=False,indent=2));return
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError
    work=ROOT/'.work';work.mkdir(exist_ok=True)
    target=Path(tempfile.mkdtemp(prefix='integration_verify_',dir=work))
    project=target/'project'
    for name,p in files:
        q=project/name;q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(p.read_bytes())
    executed=0

    def execute(filename,changes=None,label=None):
        nonlocal executed
        b=nbformat.read(project/'notebooks'/filename,as_version=4)
        for old,new in (changes or {}).items():
            matches=[c for c in b.cells if c.cell_type=='code' and old in c.source]
            assert len(matches)==1,(filename,old)
            matches[0].source=matches[0].source.replace(old,new)
        NotebookClient(b,timeout=600,kernel_name=args.kernel,
                       resources={'metadata':{'path':str(project/'notebooks'/Path(filename).parent)}}).execute()
        executed+=1
        out=target/((label or filename.removesuffix('.ipynb').replace('/','__'))+'.ipynb')
        nbformat.write(b,out)
        print('PASS:',label or filename,flush=True)
        return b

    # Kaynak kod tesliminin varsayılan açılışı hiçbir veri/model üretmemeli.
    for p in books:execute(str(p.relative_to(ROOT/'notebooks')))
    assert not (project/'outputs').exists()
    assert not (project/'model_dashboard').exists()

    # DataFrame, mevcut olmayan CSV yoluna üstün gelir. Birden fazla coğrafya/HP
    # gerçekten ayrı kalır; bu kontrol eğitim veya kalite başarısı iddia etmez.
    query='''pd.DataFrame([
    {"sube_id":bid,"buyuk_sehir_grubu":geo,"donem":month,"is_birimi":"BIREYSEL",
     "hp":hp,"gst":"TL_VADESIZ_ORT","gst2":"TL_VADESIZ",
     "gerceklesme_ort_bakiye_tl":100.0,"musteri_sayisi":10}
    for bid,geo in [("001","UC_BUYUK_IL"),("002","DIGER_ILLER")]
    for month in ["2026-11","2026-12"] for hp in ["HAVUZ","PORTFOY"]])'''
    master='pd.DataFrame({"sube_id":["001","002"],"buyuk_sehir_grubu":["UC_BUYUK_IL","DIGER_ILLER"]})'
    changes={'PANEL_DATAFRAME = None':'PANEL_DATAFRAME = '+query,
             'SUBE_EVRENI_DATAFRAME = None':'SUBE_EVRENI_DATAFRAME = '+master,
             'PANEL_DOSYASI = ROOT / "outputs/hp_gst_gst2_ornek/panel.csv"':'PANEL_DOSYASI = ROOT / "missing_panel.csv"',
             'SUBE_EVRENI = ROOT / "outputs/banka_test_verisi_v4/subeler.csv"':'SUBE_EVRENI = ROOT / "missing_branches.csv"'}
    b=execute('10_hp_gst_gst2_kumeleme.ipynb',changes,'query_dataframe_overrides_missing_csv')
    assert 'Kaynak satır: 8 | Kırılım: 4' in streams(b)
    assert not (project/'outputs').exists()
    # Karma iş birimi, çalıştırma bayrağı kapalı olsa da veri doğrulamasında reddedilir.
    broken=dict(changes)
    broken['PANEL_DATAFRAME = None']=('PANEL_DATAFRAME = '+query+'\nPANEL_DATAFRAME.loc[0,"is_birimi"]="TICARI"')
    try:
        execute('10_hp_gst_gst2_kumeleme.ipynb',broken,'reject_mixed_business')
    except CellExecutionError as exc:
        assert 'Pilot yalnız bireysel' in str(exc)
        executed+=1;print('PASS: expected_rejection_mixed_business',flush=True)
    else:raise AssertionError('Karma iş birimi reddedilmedi.')
    assert not (project/'outputs').exists()

    # 08'in sorgu/CLI köprüsü gerçek ortak banka hesabına gider. Küçük sayılar
    # bir performans deneyi değil, girdi/Decimal/kapsam bağlantısının kontrolüdür.
    wide='''pd.DataFrame([
        {"sube_id":bid,"buyuk_sehir_grubu":geo,"donem":"2026-12","is_birimi":"BIREYSEL",
         "tl_vadesiz_ort_bakiye_tl":"100.10","tl_vadeli_ort_bakiye_tl":"200.20","kredi_ort_bakiye_tl":"300.30"}
        for bid,geo in [("001","UC_BUYUK_IL"),("002","DIGER_ILLER")]])'''
    execute('08_banka_ust_hedefleri.ipynb',{
        'UST_HEDEFLERI_HESAPLA = False':'UST_HEDEFLERI_HESAPLA = True',
        'BANKA_PANEL_DATAFRAME = None':'BANKA_PANEL_DATAFRAME = '+wide,
        'BANKA_SUBE_EVRENI_DATAFRAME = None':'BANKA_SUBE_EVRENI_DATAFRAME = '+master},
        'bank_query_dataframes_common_calculation')
    parent=project/'outputs/jupyter/banka_ust_hedefleri'
    pointer=json.loads((parent/'latest.json').read_text())
    report=json.loads((parent/pointer['run_id']/'report.json').read_text())
    assert report['manifest']['branch_count']==2
    assert report['budgets'][0]['referans_aylik_ortalama_tl']=='200.20'
    assert report['budgets'][0]['hedef_aylik_ortalama_tl']=='230.23'
    assert all(report['manifest']['checks'].values())
    # Saf I/O yardımcısı özgün DataFrame'i değiştirmez; ikinci kayıt ilkini ezmez.
    helper=nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell('''
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
from jupyter_araclari import input_frame,stage_frame
import pandas as pd
from decimal import Decimal
df=pd.DataFrame({'sube_id':['001'],'tutar':[Decimal('123456789012345.67')]})
before=df.copy(deep=True)
copied=input_frame(df,None,label='Arayüz kontrolü',required=True)
copied.loc[0,'sube_id']='002'
assert df.equals(before)
p=stage_frame(df,label='Parasal sorgu')
q=stage_frame(df,label='Parasal sorgu')
assert p!=q and p.exists() and q.exists()
assert '123456789012345.67' in p.read_text()
assert '001' in p.read_text()
try:
    input_frame(None,None,label='Zorunlu kaynak',required=True)
except FileNotFoundError:
    pass
else:
    raise AssertionError('Eksik kaynak sessizce kabul edildi.')
print('PASS: dataframe_copy_decimal_identity_and_versioning')
''')])
    NotebookClient(helper,timeout=120,kernel_name=args.kernel,
                   resources={'metadata':{'path':str(project/'notebooks')}}).execute()
    executed+=1
    print(streams(helper),flush=True)
    # Yeni orijinal sıra: ayrı kernel'ler aynı çalışma kimliği üzerinden kaynak
    # aşamalarını ve ana matrisi devralır. Banka bağlantısı olmadan yalnız sorgu
    # sonucu arayüzü denenir; bu veri eğitim/kalite performansı için kullanılmaz.
    periods=['2026-11','2026-12']
    tables={n:[] for n in ['demografik','calisan','sube_evreni','urun_evreni',
            'gerceklesme','memzuc','kkb','maas','bolge_rekabet','banka_kontrol']}
    products=[('TL_VADESIZ_ORT','TL_VADESIZ'),('TL_VADELI_ORT','TL_VADELI'),('KREDI_ORT','KMH')]
    for month in periods:
        for hp in ['HAVUZ','PORTFOY']:
            for gst,gst2 in products:
                tables['urun_evreni'].append(dict(donem=month,hp=hp,gst=gst,gst2=gst2,is_birimi='BIREYSEL'))
        for bid,geo in [('001','UC_BUYUK_IL'),('002','DIGER_ILLER')]:
            base=dict(sube_id=bid,donem=month,is_birimi='BIREYSEL')
            tables['sube_evreni'].append(dict(base,buyuk_sehir_grubu=geo))
            tables['calisan'].append(dict(base,personel_fte='3.5'))
            tables['bolge_rekabet'].append(dict(base,rakip_sube_sayisi='2'))
            tables['banka_kontrol'].append(dict(base,tl_vadesiz_ort_bakiye_tl='200.20',tl_vadeli_ort_bakiye_tl='200.20',kredi_ort_bakiye_tl='200.20'))
            for hp in ['HAVUZ','PORTFOY']:
                row=dict(base,hp=hp)
                tables['demografik'].append(dict(row,musteri_sayisi='10',musteri_gun='300',ortalama_yas='40'))
                tables['memzuc'].append(dict(row,memzuc_limit_tl='1000.00',memzuc_risk_tl='100.00'))
                tables['kkb'].append(dict(row,kkb_skoru_ort='1500'))
                tables['maas'].append(dict(row,maas_musterisi_sayisi='3',maas_promosyon_tutari_tl='20.50'))
                for gst,gst2 in products:
                    tables['gerceklesme'].append(dict(row,gst=gst,gst2=gst2,gerceklesme_ort_bakiye_tl='100.10'))
    fixture=target/'source_query_fixture.json'
    fixture.write_text(json.dumps(tables))
    execute('orijinal_akis/00_baslangic.ipynb',{
        'YENI_CALISMA_AC = False':'YENI_CALISMA_AC = True',
        '"start_period": "2024-11"':'"start_period": "2026-11"'},'original_order_start')
    groups=[('01_demografik.ipynb',['demografik']),('02_calisan.ipynb',['calisan']),
            ('05a_ara_kaynaklar.ipynb',['sube_evreni','urun_evreni','gerceklesme','memzuc','kkb','maas','bolge_rekabet','banka_kontrol'])]
    for filename,names in groups:
        injected=('VERIYI_CEK = True\nimport json\n'
                  f'_fixtures=json.loads(Path({str(fixture)!r}).read_text())\n'
                  f'KAYNAK_DATAFRAMELERI={{n:pd.DataFrame(_fixtures[n]) for n in {names!r}}}')
        execute('orijinal_akis/'+filename,{'VERIYI_CEK = False':injected},'original_order_'+Path(filename).stem)
    execute('orijinal_akis/05b_ana_matris.ipynb',{'MATRISI_HAZIRLA = False':'MATRISI_HAZIRLA = True'},'original_order_matrix')
    work_parent=project/'outputs/jupyter/orijinal_akis'
    work_run=work_parent/json.loads((work_parent/'latest.json').read_text())['run_id']
    matrix_parent=work_run/'stages/05b_ana_matris'
    matrix=matrix_parent/json.loads((matrix_parent/'latest.json').read_text())['run_id']
    matrix_report=json.loads((matrix/'report.json').read_text())
    assert matrix_report['rows']==24 and matrix_report['branches']==2 and matrix_report['scopes']==12
    assert all(matrix_report['checks'].values()) and matrix_report['independent_bank_reconciliation']
    execute('orijinal_akis/06_grid_search.ipynb',label='original_order_grid_preview_no_training')
    for filename in ['07_dea.ipynb','07bucuk_hedef.ipynb']:
        b=execute('orijinal_akis/'+filename,label='original_order_'+Path(filename).stem+'_explicit_pending')
        # rich display yerine kaynak sözleşmesi de bu aşamaların hesap yapmadığını açıkça yazar.
        assert 'henüz' in b.cells[0].source
    assert not (work_run/'stages/06_grid').exists()
    proof.update(real_kernel='passed',executed_cases=executed,code_only_preview_no_writes=True,
                 dataframe_source='passed',mixed_business='expected_rejection',
                 common_bank_calculation='passed',original_order_dataframe_chain='passed',
                 downstream_scoped_connectors='explicit_pending',verification_directory=str(target))
    (target/'proof.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2))
    print(json.dumps(proof,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
