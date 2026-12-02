"""Yeni kaynak akışının kapsam, join, parasal hassasiyet ve sürüm kontrolleri."""
from copy import deepcopy
from decimal import Decimal
import importlib
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pandas as pd
from banka_veri_akisi.contracts import binds,validate_source
from banka_veri_akisi.oracle import OracleReader,read_statement
from banka_veri_akisi.runner import (ROOT,DEFAULT,start,extract,assemble,source,stage_path,
                                     stage_status,workflow,downstream_readiness,StaleStage,read)


def fixture():
    periods=['2026-11','2026-12'];branches=[('001','UC_BUYUK_IL'),('002','DIGER_ILLER')]
    masters=[];catalog=[];demographics=[];employees=[];products=[];memzuc=[];kkb=[];salary=[];regions=[];bank=[]
    definitions=[('TL_VADESIZ_ORT','TL_VADESIZ'),('TL_VADELI_ORT','TL_VADELI'),('KREDI_ORT','KMH')]
    for period in periods:
        for hp in ['HAVUZ','PORTFOY']:
            for gst,gst2 in definitions:catalog.append(dict(donem=period,hp=hp,gst=gst,gst2=gst2,is_birimi='BIREYSEL'))
        for bid,geo in branches:
            base=dict(sube_id=bid,donem=period,is_birimi='BIREYSEL')
            masters.append(dict(base,buyuk_sehir_grubu=geo))
            employees.append(dict(base,personel_fte='3.50'))
            regions.append(dict(base,rakip_sube_sayisi='2'))
            bank.append(dict(base,tl_vadesiz_ort_bakiye_tl='200.20',tl_vadeli_ort_bakiye_tl='200.20',kredi_ort_bakiye_tl='200.20'))
            for hp in ['HAVUZ','PORTFOY']:
                context=dict(base,hp=hp)
                demographics.append(dict(context,musteri_sayisi='10',musteri_gun='300',ortalama_yas='40'))
                memzuc.append(dict(context,memzuc_limit_tl='1000.00',memzuc_risk_tl='100.00'))
                kkb.append(dict(context,kkb_skoru_ort='1500'))
                salary.append(dict(context,maas_musterisi_sayisi='3',maas_promosyon_tutari_tl='20.50'))
                for gst,gst2 in definitions:
                    products.append(dict(context,gst=gst,gst2=gst2,gerceklesme_ort_bakiye_tl=Decimal('100.10')))
    return {name:pd.DataFrame(rows) for name,rows in [('sube_evreni',masters),('urun_evreni',catalog),
        ('demografik',demographics),('calisan',employees),('gerceklesme',products),('memzuc',memzuc),
        ('kkb',kkb),('maas',salary),('bolge_rekabet',regions),('banka_kontrol',bank)]}


class SourceWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.folder=Path(self.temp.name)
        self.run=start({'start_period':'2026-11','end_period':'2026-12'},output=self.folder/'run')
        self.tables=fixture();self.policy=read(self.run/'policy.json')

    def tearDown(self):self.temp.cleanup()

    def load(self,stage,tables=None):
        tables=self.tables if tables is None else tables
        frames={name:tables[name] for name,s in self.policy['sources'].items() if s['stage']==stage and s['enabled']}
        return extract(self.run,stage,frames=frames)

    def all_sources(self):
        for name in ['01_demografik','02_calisan','05a_ara_kaynaklar']:self.load(name)

    def test_three_source_stages_build_exact_matrix_and_decimal_bank_totals(self):
        self.all_sources();out=assemble(self.run)
        panel=pd.read_csv(out/'panel.csv',dtype=str);bank=pd.read_csv(out/'banka_paneli.csv',dtype=str)
        self.assertEqual(len(panel),24);self.assertEqual(panel.sube_id.nunique(),2)
        self.assertEqual(len(bank),4);self.assertEqual(set(bank.tl_vadesiz_ort_bakiye_tl),{'200.20'})
        self.assertEqual(read(out/'report.json')['scopes'],12)
        self.assertTrue(read(out/'report.json')['independent_bank_reconciliation'])
        self.assertTrue(all(read(out/'report.json')['checks'].values()))
        self.assertEqual(self.tables['gerceklesme'].iloc[0].gerceklesme_ort_bakiye_tl,Decimal('100.10'))

    def test_whole_product_missing_is_rejected_by_independent_catalog(self):
        self.tables['gerceklesme']=self.tables['gerceklesme'][self.tables['gerceklesme'].gst2.ne('KMH')]
        self.all_sources()
        with self.assertRaisesRegex(ValueError,'Gerçekleşme kapsamı'):assemble(self.run)

    def test_branch_missing_is_not_zero_filled(self):
        self.tables['gerceklesme']=self.tables['gerceklesme'][self.tables['gerceklesme'].sube_id.ne('002')]
        self.all_sources()
        with self.assertRaisesRegex(ValueError,'Gerçekleşme kapsamı'):assemble(self.run)

    def test_demographic_hp_missing_is_not_broadcast_from_other_hp(self):
        self.tables['demografik']=self.tables['demografik'].iloc[1:]
        self.all_sources()
        with self.assertRaisesRegex(ValueError,'demografik kapsamı'):assemble(self.run)

    def test_duplicate_source_key_is_hard_error(self):
        self.tables['demografik']=pd.concat([self.tables['demografik'],self.tables['demografik'].iloc[:1]])
        with self.assertRaisesRegex(ValueError,'mükerrer'):self.load('01_demografik')

    def test_mixed_business_is_rejected_before_filtering(self):
        self.tables['demografik'].loc[0,'is_birimi']='TICARI'
        with self.assertRaisesRegex(ValueError,'karma/ticari'):self.load('01_demografik')

    def test_missing_source_month_is_not_silently_repeated(self):
        self.tables['calisan']=self.tables['calisan'][self.tables['calisan'].donem.ne('2026-11')]
        with self.assertRaisesRegex(ValueError,'kesiti eksik'):self.load('02_calisan')

    def test_monetary_reconciliation_is_independent_of_product_order(self):
        self.tables['gerceklesme']=self.tables['gerceklesme'].sample(frac=1,random_state=7).reset_index(drop=True)
        self.all_sources();out=assemble(self.run)
        self.assertEqual(read(out/'report.json')['reconciliation'][0]['max_absolute_difference_tl'],'0.00')

    def test_bank_total_mismatch_stops_before_model(self):
        self.tables['banka_kontrol'].loc[0,'kredi_ort_bakiye_tl']='201.20'
        self.all_sources()
        with self.assertRaisesRegex(ValueError,'bağımsız banka'):assemble(self.run)

    def test_column_collision_is_not_silently_overwritten(self):
        self.tables['calisan']['ortalama_yas']='999'
        self.all_sources()
        with self.assertRaisesRegex(ValueError,'çakışan özellik'):assemble(self.run)

    def test_rerun_keeps_old_result_and_marks_dependent_matrix_historical(self):
        self.all_sources();old=assemble(self.run);before=(old/'panel.csv').read_bytes()
        self.load('01_demografik')
        self.assertEqual(stage_status(self.run,'05b_ana_matris')['status'],'historical')
        with self.assertRaises(StaleStage):stage_path(self.run,'05b_ana_matris')
        self.assertEqual((old/'panel.csv').read_bytes(),before)
        self.assertNotEqual(assemble(self.run),old)

    def test_corrupted_frozen_sql_is_hard_error_not_warning(self):
        (self.run/'sql/demografik.sql').write_text('SELECT 1 FROM dual')
        with self.assertRaisesRegex(ValueError,'sürümü değişmiş'):workflow(self.run)

    def test_missing_artifact_is_not_reported_as_not_run(self):
        out=self.load('01_demografik');(out/'demografik.csv').unlink()
        with self.assertRaisesRegex(ValueError,'çıktısı değişmiş'):stage_status(self.run,'01_demografik')

    def test_unconfigured_source_does_not_generate_fake_data(self):
        with self.assertRaisesRegex(ValueError,'bağlantısı veya sorgu'):extract(self.run,'01_demografik')
        self.assertEqual(stage_status(self.run,'01_demografik')['status'],'not_run')

    def test_downstream_does_not_reuse_historical_dea(self):
        value=downstream_readiness(self.run,'07_dea')
        self.assertFalse(value['ready']);self.assertEqual(value['status'],'scoped_connector_pending')

    def test_column_mapping_is_applied_once_to_canonical_persisted_source(self):
        config_dir=self.folder/'configs';config_dir.mkdir()
        for p in (ROOT/'python_kodlari/ayarlar').glob('*.json'):(config_dir/p.name).write_bytes(p.read_bytes())
        config=deepcopy(self.policy)
        config['sql_directory']=str(ROOT/'python_kodlari/sorgular/orijinal_akis')
        config['sources']['demografik']['column_mapping']={'customer_count':'musteri_sayisi'}
        path=config_dir/'orijinal_veri_akisi.json';path.write_text(json.dumps(config))
        run=start({'start_period':'2026-11','end_period':'2026-12'},path,self.folder/'mapped')
        frame=self.tables['demografik'].rename(columns={'musteri_sayisi':'customer_count'})
        extract(run,'01_demografik',frames={'demografik':frame})
        result=source(run,'demografik')
        self.assertIn('musteri_sayisi',result)
        self.assertIn('customer_count',frame)

    def test_undefined_geography_is_rejected(self):
        self.tables['sube_evreni'].loc[0,'buyuk_sehir_grubu']='YANLIS_GRUP'
        with self.assertRaisesRegex(ValueError,'tanımsız kapsam'):self.load('05a_ara_kaynaklar')

    def test_connection_values_cannot_be_written_as_business_parameters(self):
        with self.assertRaisesRegex(ValueError,'bağlantı bilgisi'):
            start({'start_period':'2026-11','end_period':'2026-12','dsn':'not-a-real-address'},output=self.folder/'bad_params')


class OracleProtocolTests(unittest.TestCase):
    def test_bound_dates_use_exclusive_following_month(self):
        values=binds({'start_period':'2028-02','end_period':'2028-02'})
        self.assertEqual(values['baslangic_tarihi'].isoformat(),'2028-02-01T00:00:00')
        self.assertEqual(values['bitis_tarihi_haric'].isoformat(),'2028-03-01T00:00:00')

    def test_sql_template_and_writes_are_rejected(self):
        for sql in ['-- SORGUNUZU_BURAYA_EKLEYIN','DROP TABLE x','SELECT 1 FROM dual; DELETE FROM x','BEGIN NULL; END;']:
            with self.subTest(sql=sql),self.assertRaises(ValueError):read_statement(sql)
        self.assertEqual(read_statement('SELECT :v FROM dual;'),'SELECT :v FROM dual')
        read_statement('WITH x AS (SELECT 1 a FROM dual) SELECT * FROM x')

    def test_both_driver_handlers_preserve_decimal_and_do_not_close_connection(self):
        for legacy in [False,True]:
            with self.subTest(legacy=legacy):
                class Cursor:
                    description=[('AMOUNT',),('BRANCH',)]
                    def __init__(self):self.calls=0;self.closed=False;self.received=None
                    def var(self,kind,**kw):self.variable=(kind,kw);return kind
                    def execute(self,sql,params):
                        self.received=(sql,params)
                        if legacy:self.outputtypehandler(self,'AMOUNT','NUMBER',None,10,2)
                        else:self.outputtypehandler(self,SimpleNamespace(type_code='NUMBER'))
                    def fetchmany(self,size):
                        self.calls+=1
                        return [(Decimal('123456789012345.67'),'001')] if self.calls==1 else []
                    def close(self):self.closed=True
                cursor=Cursor();connection=SimpleNamespace(cursor=lambda:cursor)
                driver='cx_Oracle' if legacy else 'oracledb'
                with patch('banka_veri_akisi.oracle.importlib.import_module',return_value=SimpleNamespace(DB_TYPE_NUMBER='NUMBER')):
                    frame=OracleReader({'psand':connection},driver_name=driver,arraysize=23).read('psand','SELECT :v FROM dual',{'v':7})
                self.assertEqual(frame.iloc[0].AMOUNT,Decimal('123456789012345.67'))
                self.assertEqual(frame.iloc[0].BRANCH,'001')
                self.assertEqual(cursor.received[1],{'v':7});self.assertTrue(cursor.closed)
                self.assertEqual(cursor.variable,(Decimal,{'arraysize':23}))


if __name__=='__main__':unittest.main()
