"""Canonical input mapping and independently checked branch-level ledgers."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from dinamik_secim.schema import digest, write_json, write_csv

TARGETS={'tl_vadesiz':'tl_vadesiz_ort_bakiye_tl','tl_vadeli':'tl_vadeli_ort_bakiye_tl','kredi':'kredi_ort_bakiye_tl'}


class InputContractError(ValueError):
    def __init__(self,code,message):
        self.code=code
        super().__init__(message)


def validate_panel(frame,ledger,expected_ids):
    from pipeline import STRUCTURAL,PROXIES
    from model_v4_protokol import EXTRAS
    computed={'takvim_ay_sin','takvim_ay_cos','zaman_indeksi','musteri_sayisi_degisim','musteri_gun_ay_sonu_orani'}
    required=(set(STRUCTURAL)|set(PROXIES)|set(EXTRAS))-computed
    required|={'sube_id','donem','buyuk_sehir_grubu','is_birimi'}|set(TARGETS.values())|{t+'_ay_sonu_bakiye_tl' for t in TARGETS}
    missing=required-set(frame)
    if missing:raise InputContractError('missing_required_field','Zorunlu alan eksik: '+', '.join(sorted(missing)))
    keys=['sube_id','donem','buyuk_sehir_grubu']
    if frame[keys].isna().any().any():raise InputContractError('missing_key','Anahtar alanı eksik')
    if frame.duplicated(['sube_id','donem']).any():raise InputContractError('duplicate_branch_month','Şube/ay kaydı yinelenmiş')
    if not frame.donem.astype(str).str.fullmatch(r'\d{4}-(0[1-9]|1[0-2])').all():raise InputContractError('invalid_period','Geçersiz dönem')
    periods=sorted(frame.donem.unique());sequence=pd.period_range(periods[0],periods[-1],freq='M').astype(str).tolist()
    if periods!=sequence:raise InputContractError('missing_month','Ay dizisi kesintili')
    for p,block in frame.groupby('donem'):
        if set(block.sube_id)!=set(expected_ids):raise InputContractError('incomplete_branch_coverage','Şube kapsamı eksik: '+p)
    if frame.groupby('sube_id').buyuk_sehir_grubu.nunique().gt(1).any():raise InputContractError('changing_geography','Şube coğrafi grubu değişmiş')
    if set(frame.buyuk_sehir_grubu)!={'UC_BUYUK_IL','DIGER_ILLER'}:raise InputContractError('unsupported_geography','Her iki tanımlı coğrafi grup gerekli')
    numeric=required-{'sube_id','donem','buyuk_sehir_grubu','is_birimi','ekonomik_yapi_sentetik'}
    for col in numeric:
        x=pd.to_numeric(frame[col],errors='coerce')
        if x.isna().any() or not np.isfinite(x).all():raise InputContractError('invalid_numeric','Sayısal alan geçersiz: '+col)
        if (x<0).any():raise InputContractError('negative_value','Negatif değer: '+col)
    l=ledger.copy();lk=['donem','sube_id','gosterge']
    if l.duplicated(lk).any() or len(l)!=len(frame)*len(TARGETS):raise InputContractError('ledger_coverage','Stok defteri kapsamı geçersiz')
    for target,col in TARGETS.items():
        q=frame.merge(l[l.gosterge.eq(target)],on=['donem','sube_id'],validate='one_to_one')
        if len(q)!=len(frame):raise InputContractError('ledger_coverage','Stok defterinde şube/ay eksik')
        calc=q.acilis_kurus+q.devir_haric_net_degisim_kurus+q.devir_net_degisim_kurus
        if not np.array_equal(calc.to_numpy(),q.kapanis_kurus.to_numpy()):raise InputContractError('stock_reconciliation','Açılış + hareketler kapanışla eşleşmiyor')
        if not np.allclose(pd.to_numeric(q[target+'_ay_sonu_bakiye_tl'])*100,q.kapanis_kurus,atol=.011,rtol=0):raise InputContractError('closing_mismatch','Kapanış alanı stok defteriyle eşleşmiyor')
        if {'olay_gunu','gun_sayisi'}<=set(l):
            event=q['olay_gunu_y'] if 'olay_gunu_y' in q else q['olay_gunu']
            weighted=(q.acilis_kurus*(event-1)+q.kapanis_kurus*(q.gun_sayisi-event+1))/q.gun_sayisi
            if not np.allclose(pd.to_numeric(q[col])*100,weighted,atol=.501,rtol=0):raise InputContractError('calendar_average','Ortalama bakiye takvim ağırlığıyla eşleşmiyor')
        if not np.allclose(l[l.gosterge.eq(target)].groupby('donem').devir_net_degisim_kurus.sum(),0,atol=0):raise InputContractError('unbalanced_transfer','Banka içi bakiye devri dengeli değil')
    for p,q in frame.groupby('donem'):
        if int(q.devir_giris_musteri_sayisi.sum())!=int(q.devir_cikis_musteri_sayisi.sum()):raise InputContractError('customer_transfer','Banka içi müşteri devirleri dengeli değil')
    if {'acilis_musteri_sayisi','olay_gunu'}<=set(frame):
        ordered=frame.sort_values(['sube_id','donem'])
        end=ordered.acilis_musteri_sayisi+ordered.yeni_musteri_sayisi-ordered.ayrilan_musteri_sayisi+ordered.devir_giris_musteri_sayisi-ordered.devir_cikis_musteri_sayisi
        if not np.array_equal(end,ordered.musteri_sayisi):raise InputContractError('customer_stock','Müşteri stok mutabakatı bozuk')
        days=pd.PeriodIndex(ordered.donem,freq='M').days_in_month.to_numpy()
        weighted=ordered.acilis_musteri_sayisi*(ordered.olay_gunu-1)+end*(days-ordered.olay_gunu+1)
        if not np.array_equal(weighted,ordered.musteri_gun):raise InputContractError('customer_days','Müşteri-gün takvim ağırlığı bozuk')
        previous=ordered.groupby('sube_id').musteri_sayisi.shift();keep=previous.notna()
        if not np.array_equal(previous[keep],ordered.loc[keep,'acilis_musteri_sayisi']):raise InputContractError('customer_continuity','Müşteri stokları aylar arası kesintili')
    ordered=l.sort_values(['sube_id','gosterge','donem']);previous=ordered.groupby(['sube_id','gosterge']).kapanis_kurus.shift();keep=previous.notna()
    if not np.array_equal(previous[keep],ordered.loc[keep,'acilis_kurus']):raise InputContractError('stock_continuity','Bakiye stokları aylar arası kesintili')
    return {'unique_complete_branch_months':True,'finite_nonnegative_required_values':True,'stock_and_transfer_reconciled':True,
            'branch_count':len(expected_ids),'period_count':len(periods),'rows':len(frame),
            'customer_days_independently_reconciled':True if 'acilis_musteri_sayisi' in frame else None}


def canonicalize(source,output,mapping,expected_ids):
    source=Path(source);output=Path(output);output.mkdir(parents=True,exist_ok=False)
    raw=pd.read_csv(source/'raw_panel.csv',dtype=str,encoding='utf-8-sig')
    if len(set(mapping.values()))!=len(mapping):raise InputContractError('ambiguous_mapping','Alan eşleştirmesi birebir olmalı')
    # Only explicitly mapped source names change. Unmapped fields stay quarantinable.
    reverse={v:k for k,v in mapping.items()}
    if any(k in raw and v!=k for k,v in mapping.items() if v in raw):raise InputContractError('ambiguous_mapping','Kaynak ve kanonik alan çakışıyor')
    frame=raw.rename(columns=reverse)
    for col in frame:
        if col not in {'sube_id','donem','buyuk_sehir_grubu','is_birimi','il','ilce_id','sube_segmenti','ekonomik_yapi_sentetik','yeni_bolge_tipi','kanal_profili'}:
            numeric=pd.to_numeric(frame[col],errors='coerce')
            # Unknown text fields must retain their values for schema review.
            # Required numeric fields are checked separately and still reject
            # malformed values instead of silently imputing them.
            if numeric.notna().sum()==frame[col].notna().sum():frame[col]=numeric
    ledger=pd.read_csv(source/'ledger.csv',dtype={'sube_id':str,'donem':str})
    audit=validate_panel(frame,ledger,expected_ids)
    write_csv(output/'sube_model_girdileri_aylik.csv',frame);write_csv(output/'sube_stok_mutabakat.csv',ledger)
    write_csv(output/'sube_aylik.csv',frame[['sube_id','donem']+list(TARGETS.values())])
    names=['sube_model_girdileri_aylik.csv','sube_stok_mutabakat.csv','sube_aylik.csv']
    write_json(output/'manifest.json',{'version':4,'kind':'scenario_branch_month_contract','checks':{k:v for k,v in audit.items() if isinstance(v,bool)},
        'csv_files':{n:{'sha256':digest(output/n)} for n in names},'raw_source_sha256':digest(source/'raw_panel.csv'),
        'explicit_column_mapping':mapping,'audit':audit})
    write_json(output/'input_audit.json',audit)
    return audit
