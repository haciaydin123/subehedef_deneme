"""Sorgudan gelen uzun paneli doğrula; örnek veride gerçek HP kayıtlarını birleştir."""
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd


def scope_id(values):
    return hashlib.sha256(json.dumps(list(values),ensure_ascii=False,separators=(',',':')).encode()).hexdigest()[:16]


def validate_panel(frame, policy, expected=None):
    """Bir sorgu DataFrame'i doğrudan kabul edilir. Kayıp satır sıfır sayılmaz."""
    columns=list(policy['dimensions'].values());keys=policy['keys'];value=policy['value_column']
    independent=policy.get('version',1)>=2
    overlaps=set(columns)&set(keys.values())
    allowed={keys['group']} if independent else set()
    if (len(columns)!=len(set(columns)) or len(set(keys.values()))!=len(keys)
        or overlaps!=allowed or value in set(columns)|set(keys.values())
        or (independent and policy['dimensions'].get('il_ayrimi')!=keys['group'])):
        raise ValueError('Kırılım/anahtar/gerçekleşme alanı eksik veya çakışıyor.')
    required=list(dict.fromkeys(columns+list(keys.values())))+[value]
    if set(required)-set(frame):raise ValueError('Kırılım/anahtar/gerçekleşme alanı eksik veya çakışıyor.')
    if independent:
        business=policy['business_scope'];col=business['column']
        if col not in frame or frame[col].isna().any() or not frame[col].astype(str).eq(business['value']).all():
            raise ValueError('Pilot yalnız bireysel iş birimini kabul eder; karma iş birimi verisi kullanılamaz.')
    frame=frame.copy()
    for name in required[:-1]:
        if frame[name].isna().any() or frame[name].astype(str).str.strip().eq('').any():raise ValueError('Boş kırılım/anahtar: '+name)
        frame[name]=frame[name].astype(str)
    dates=pd.PeriodIndex(frame[keys['period']],freq='M').astype(str)
    if list(dates)!=frame[keys['period']].tolist():raise ValueError('Dönem YYYY-MM olmalı.')
    # Aynı şube aynı ay/üründe iki coğrafyaya yazılamaz.
    grain=[policy['dimensions'][k] for k in ['hp','gst','gst2']]+[keys['period'],keys['branch']]
    if frame.empty or frame.duplicated(grain).any():raise ValueError('Boş panel veya mükerrer şube/dönem/HP/GST/GST2.')
    v=pd.to_numeric(frame[value],errors='raise')
    if v.isna().any() or not np.isfinite(v).all() or v.lt(0).any():raise ValueError('Geçersiz gerçekleşme.')
    frame[value]=v
    # Bütün kırılımlar aynı açık şube/dönem evrenini kapsar; eksik grup düşürülemez.
    universe=expected if expected is not None else frame[[keys['period'],keys['branch'],keys['group']]].drop_duplicates()
    if keys['period'] not in universe:
        universe=universe[[keys['branch'],keys['group']]].merge(pd.DataFrame({keys['period']:sorted(frame[keys['period']].unique())}),how='cross')
    if universe.duplicated([keys['period'],keys['branch']]).any():raise ValueError('Şube/dönem coğrafyası çelişiyor.')
    universe=universe.copy()
    for col in [keys['period'],keys['branch'],keys['group']]:
        if universe[col].isna().any() or universe[col].astype(str).str.strip().eq('').any():raise ValueError('Şube evreni anahtarı boş.')
        universe[col]=universe[col].astype(str)
    wanted=set(map(tuple,universe[[keys['period'],keys['branch'],keys['group']]].to_numpy()))
    if independent:
        products=frame[[policy['dimensions'][k] for k in ['hp','gst','gst2']]].drop_duplicates()
        expected_scopes={(g,*p) for g in universe[keys['group']].unique() for p in products.itertuples(index=False,name=None)}
        actual_scopes=set(frame[[policy['dimensions'][k] for k in ['il_ayrimi','hp','gst','gst2']]].itertuples(index=False,name=None))
        if expected_scopes!=actual_scopes:raise ValueError('Coğrafi kırılım eksik/fazla; hiçbir il ayrımı atlanamaz.')
    groups=[]
    for values,block in frame.groupby(columns,sort=True,dropna=False):
        if independent:
            geography=dict(zip(policy['dimensions'],values))['il_ayrimi']
            wanted=set(map(tuple,universe.loc[universe[keys['group']].eq(geography),[keys['period'],keys['branch'],keys['group']]].to_numpy()))
        actual=set(map(tuple,block[[keys['period'],keys['branch'],keys['group']]].to_numpy()))
        if actual!=wanted:raise ValueError(f'Kırılım kapsamı eksik/fazla: {values}; eksik={len(wanted-actual)}, fazla={len(actual-wanted)}')
        groups.append({'scope_id':scope_id(values),'values':dict(zip(policy['dimensions'],values)),
                       'rows':len(block),'branches':block[keys['branch']].nunique()})
    return frame,groups


def cents(series):
    result=[]
    for value in series:
        n=Decimal(str(value))
        if not n.is_finite() or n<0 or n!=n.quantize(Decimal('.01')):raise ValueError('Geçersiz kuruş tutarı.')
        result.append(int(n*100))
    return result


def synthetic_panel(source, policy):
    """Demo adaptörü: aylık ortalamalar müşteri-şube köprüsünden, profil mevcut HP'den.

    Sıfır gerçekleşme/üyelik yalnız eksiksiz müşteri kaynaklarından kanıtlanarak üretilir.
    Gerçek sorgu için bu adaptör gerekmez; validate_panel(DataFrame, policy) kullanılır.
    """
    source=Path(source)
    read=lambda name,**kw:pd.read_csv(source/name,encoding='utf-8-sig',dtype=str,**kw)
    bridge=read('musteri_sube_aylik.csv')
    profile_columns=['donem','musteri_id','sube_id','hp','ay_sonu_aktif','yas','aylik_gelir_tl','iliski_skoru',
        'mobil_aktif','maas_musterisi','emekli_maasi_musterisi','ana_banka_musterisi']
    monthly=read('musteri_aylik.csv',usecols=profile_columns)
    static=read('musteriler.csv')
    context=read('sube_model_girdileri_aylik.csv')
    ids=['donem','sube_id','hp'];customer=['donem','musteri_id']
    if monthly.duplicated(customer).any() or bridge.duplicated(customer+['sube_id']).any():raise ValueError('Müşteri kaynağı mükerrer.')
    joined=bridge[customer+['hp']].merge(monthly[customer+['hp']],on=customer,suffixes=('_b','_m'),validate='many_to_one',how='left')
    if joined.hp_m.isna().any() or not joined.hp_b.eq(joined.hp_m).all():raise ValueError('HP kayıtları eşleşmiyor.')
    products=policy['synthetic_products']
    if len({r['source'] for r in products})!=len(products) or len({(r['gst'],r['gst2']) for r in products})!=len(products):raise ValueError('Mükerrer ürün eşleştirmesi.')
    for col in ['aktif_gun_sayisi']+[p['source'] for p in products]:
        bridge[col]=pd.to_numeric(bridge[col],errors='raise') if col=='aktif_gun_sayisi' else cents(bridge[col])
    balances=bridge.groupby(ids,sort=True)[[p['source'] for p in products]+['aktif_gun_sayisi']].sum()
    exposure=bridge.groupby(ids).musteri_id.nunique().rename('ay_ici_hizmet_verilen_musteri_sayisi')
    members=monthly[monthly.ay_sonu_aktif.eq('1')].merge(static.drop(columns=['yas','sube_id','hp'],errors='ignore'),on='musteri_id',validate='many_to_one',suffixes=('','_static'))
    numeric=['yas','aylik_gelir_tl','iliski_skoru','mobil_aktif','maas_musterisi','emekli_maasi_musterisi','ana_banka_musterisi','bakmakla_yukumlu_kisi_sayisi','kaynak_pasif_ay_sayisi_12ay']
    for col in numeric:members[col]=pd.to_numeric(members[col],errors='raise')
    members['yas_35_alti_orani']=members.yas.lt(35).astype(float);members['yas_60_ustu_orani']=members.yas.ge(60).astype(float)
    for name,values,col in [('yuksek_egitim_orani',['LISANS','YUKSEK_LISANS','DOKTORA'],'egitim_duzeyi'),('egitim_bilinmiyor_orani',['BILINMIYOR'],'egitim_duzeyi'),('evli_orani',['EVLI'],'medeni_durum'),('kaynak_ust_gelir_orani',['80_120K_USD','GE_120K_USD'],'kaynak_gelir_grubu'),('kaynak_gelir_bilinmiyor_orani',['BILINMIYOR'],'kaynak_gelir_grubu')]:members[name]=members[col].isin(values).astype(float)
    mapping={'yas':'ortalama_yas','aylik_gelir_tl':'ortalama_aylik_gelir_tl','iliski_skoru':'ortalama_iliski_skoru','mobil_aktif':'mobil_aktif_orani','maas_musterisi':'maas_musterisi_orani','emekli_maasi_musterisi':'emekli_maasi_orani','ana_banka_musterisi':'ana_banka_orani','bakmakla_yukumlu_kisi_sayisi':'bakim_yukumlulugu_ort','kaynak_pasif_ay_sayisi_12ay':'kaynak_pasif_ay_ort'}
    derived=['yas_35_alti_orani','yas_60_ustu_orani','yuksek_egitim_orani','egitim_bilinmiyor_orani','evli_orani','kaynak_ust_gelir_orani','kaynak_gelir_bilinmiyor_orani']
    profiles=members.groupby(ids)[list(mapping)+derived].mean().rename(columns=mapping)
    profiles['yas_std']=members.groupby(ids).yas.std(ddof=0)
    profiles['musteri_sayisi']=members.groupby(ids).size()
    context_cols=['donem','sube_id','is_birimi','buyuk_sehir_grubu','personel_fte_sentetik','ekonomik_yapi_sentetik','sosyoekonomik_skor_sentetik','rakip_sube_sayisi_sentetik','nufus_sentetik']
    skeleton=context[context_cols].merge(pd.DataFrame({'hp':sorted(bridge.hp.unique())}),how='cross').set_index(ids)
    hp=skeleton.join(profiles).join(balances).join(exposure).reset_index()
    for col in ['musteri_sayisi','aktif_gun_sayisi','ay_ici_hizmet_verilen_musteri_sayisi']+[p['source'] for p in products]:hp[col]=hp[col].fillna(0)
    hp['musteri_gun']=hp.pop('aktif_gun_sayisi')
    # Verisi olmayan müşteri profilini yaş=0 gibi uydurma demografiyle doldurma.
    hp['hp_kitlesi_bos']=hp.musteri_sayisi.eq(0).astype(int)
    hp_totals=pd.read_csv(source/'sube_hp_aylik.csv',encoding='utf-8-sig',dtype={'donem':str,'sube_id':str,'hp':str}).set_index(ids)
    counts=hp.set_index(ids).musteri_sayisi.sort_index();expected_counts=hp_totals.musteri_sayisi.sort_index()
    if not counts.index.equals(expected_counts.index) or not np.array_equal(counts.to_numpy(float),expected_counts.to_numpy(float)):raise ValueError('HP müşteri sayısı mutabakatı bozuk.')
    blocks=[]
    for p in products:
        block=hp.drop(columns=[x['source'] for x in products]).copy()
        block['gst']=p['gst'];block['gst2']=p['gst2'];block[policy['value_column']]=hp[p['source']]/100
        blocks.append(block)
    panel=pd.concat(blocks,ignore_index=True)
    for gst,definition in pd.DataFrame(products).groupby('gst'):
        fields=definition.bank_field.unique()
        if len(fields)!=1:raise ValueError('Bir GST bir banka alanına eşleşmeli.')
        actual=panel[panel.gst.eq(gst)].groupby(['donem','sube_id'])[policy['value_column']].sum().round(2)
        expected=context.set_index(['donem','sube_id'])[fields[0]].astype(float).round(2)
        if not np.allclose(actual.sort_index(),expected.sort_index(),rtol=0,atol=.001):raise ValueError('Alt ürün/HP gerçekleşme toplamı banka kaynağıyla eşleşmiyor: '+gst)
    return validate_panel(panel,policy,context[['donem','sube_id','buyuk_sehir_grubu']])[0]
