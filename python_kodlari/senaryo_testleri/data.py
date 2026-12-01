"""Independent aggregate event scenarios; no fabricated model scores or labels.

Generated panels are branch-level integration fixtures, not a simulation of
individual customer identities. One simultaneous mid-month event per branch
gives exact customer-days and calendar-weighted balances. The original panel is
retained as an unmodified reference. Latent profile distributions are declared
before model fits; no generator parameter is optimized against quality gates.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from dinamik_secim.schema import write_csv,write_json,digest
from .contracts import TARGETS


def generated_panel(template,n,seed,kind='standard'):
    rng=np.random.default_rng(seed);periods=sorted(template.donem.unique())
    prototypes=template[template.donem.eq(periods[0])].reset_index(drop=True)
    sampled=prototypes.iloc[rng.integers(0,len(prototypes),n)].reset_index(drop=True)
    ids=[f'T{i+1:04d}' for i in range(n)]
    groups=np.array(['UC_BUYUK_IL' if i<int(n*.4) else 'DIGER_ILLER' for i in range(n)])
    latent=rng.integers(0,2,n)
    size=np.exp(rng.normal(0,.25,n))*np.where(latent,1.6,.7)
    if kind=='profile_skew':size*=np.exp(rng.normal(0,.65,n))
    counts=np.maximum(12,np.rint(sampled.musteri_sayisi.to_numpy()*size)).astype(int)
    wealth=np.exp(rng.normal(0,.18,n))*np.where(latent,1.4,.8)
    if kind=='tail':wealth[rng.choice(n,max(1,n//30),replace=False)]*=8
    stock=np.column_stack([np.maximum(1,np.rint(sampled[col].to_numpy()*size*wealth*100)).astype(np.int64) for col in TARGETS.values()])
    income=sampled.ortalama_aylik_gelir_tl.to_numpy()*np.where(latent,1.3,.8)*np.exp(rng.normal(0,.06,n))
    records=[];ledger=[]
    for t,period in enumerate(periods):
        days=pd.Period(period,freq='M').days_in_month;event=days//2
        opening=stock.copy();start=counts.copy()
        intensity=4 if kind=='monthly_events' else 1
        new=rng.poisson(np.maximum(.1,start*.009*intensity));lost=np.minimum(rng.poisson(start*.004*intensity),start//5)
        outgoing=np.minimum(rng.poisson(start*.012*intensity),start//5)
        perm=rng.permutation(n);dest=np.empty(n,int);dest[perm]=np.roll(perm,1)
        incoming=np.zeros(n,int);np.add.at(incoming,dest,outgoing)
        sent=np.rint(opening/np.maximum(start[:,None],1)*outgoing[:,None]).astype(np.int64)
        received=np.zeros_like(stock);np.add.at(received,dest,sent)
        transfer=received-sent
        # Acquisition/exit stocks plus organic and interbank changes form the
        # non-transfer ledger. Internal transfers conserve the bank total exactly.
        per_client=opening/np.maximum(start[:,None],1)
        customer_change=np.rint(per_client*(new-lost)[:,None]).astype(np.int64)
        rate=.008+.009*np.sin(2*np.pi*(t%12)/12)+rng.normal(0,.012,stock.shape)
        if kind=='monthly_events' and t>=20:rate+=rng.normal(0,.08,stock.shape)
        external=np.rint(opening*rng.normal(0,.008*intensity,stock.shape)).astype(np.int64)
        change=customer_change+np.rint(opening*rate).astype(np.int64)+external
        closing=np.maximum(0,opening+transfer+change)
        if kind=='zero_balance' and t>=20:closing[0,1]=0
        change=closing-opening-transfer
        counts=start+new-lost+incoming-outgoing
        average=np.round((opening*(event-1)+closing*(days-event+1))/days/100,2)
        customer_days=start*(event-1)+counts*(days-event+1)
        for i,bid in enumerate(ids):
            row=sampled.iloc[i].to_dict()
            row.update(sube_id=bid,donem=period,buyuk_sehir_grubu=groups[i],is_birimi='BIREYSEL',
                ilce_id=f'TEST_{bid}',il='İstanbul' if groups[i]=='UC_BUYUK_IL' else 'TEST_İL',
                acilis_musteri_sayisi=int(start[i]),olay_gunu=event,musteri_sayisi=int(counts[i]),
                musteri_gun=int(customer_days[i]),ay_ici_hizmet_verilen_musteri_sayisi=int(start[i]+new[i]+incoming[i]),
                yeni_musteri_sayisi=int(new[i]),ayrilan_musteri_sayisi=int(lost[i]),
                devir_giris_musteri_sayisi=int(incoming[i]),devir_cikis_musteri_sayisi=int(outgoing[i]),
                ortalama_aylik_gelir_tl=round(income[i]*np.exp(.003*t+rng.normal(0,.012)),2),
                personel_fte_sentetik=round(max(1,1+counts[i]/45),3),
                sosyoekonomik_skor_sentetik=round(float(np.clip(30+40*latent[i]+rng.normal(0,3),0,100)),3),
                nufus_sentetik=int(40000+latent[i]*220000+size[i]*25000),
                dijital_temas_skoru=round(float(np.clip(35+latent[i]*40+rng.normal(0,5),0,100)),3),
                kanal_profili='DIJITAL' if latent[i] else 'SUBE',yeni_bolge_tipi='ESLENMEMIS_KONTROL',
                diger_bankaya_kaynak_cikisi_tl=round(float(-np.minimum(external[i,:2],0).sum()/100),2),
                diger_bankadan_kaynak_girisi_tl=round(float(np.maximum(external[i,:2],0).sum()/100),2))
            for j,(target,col) in enumerate(TARGETS.items()):
                row[col]=float(average[i,j]);row[target+'_ay_sonu_bakiye_tl']=float(closing[i,j]/100)
                ledger.append({'donem':period,'sube_id':bid,'gosterge':target,'acilis_kurus':int(opening[i,j]),
                    'devir_haric_net_degisim_kurus':int(change[i,j]),'devir_net_degisim_kurus':int(transfer[i,j]),
                    'kapanis_kurus':int(closing[i,j]),'olay_gunu':event,'gun_sayisi':days})
            loan=int(round(row['kredi_ort_bakiye_tl']*100));pieces=[round(loan*x) for x in [.65,.2,.08]];pieces.append(loan-sum(pieces))
            for name,value in zip(['ihtiyac','konut','tasit','kmh'],pieces):row[name+('_ort_bakiye_tl' if name=='kmh' else '_kredi_ort_bakiye_tl')]=value/100
            for name,ratio,target in [('doviz_vadesiz',.04,'tl_vadesiz'),('altin_hesabi',.02,'tl_vadesiz'),('doviz_vadeli',.08,'tl_vadeli'),('fon',.15,'tl_vadeli'),('hisse',.04,'tl_vadeli'),('tahvil_bono',.02,'tl_vadeli')]:
                row[name+'_ort_bakiye_tl']=round(row[TARGETS[target]]*ratio,2)
            row['vadesiz_ort_bakiye_tl']=round(sum(row[x+'_ort_bakiye_tl'] for x in ['tl_vadesiz','doviz_vadesiz','altin_hesabi']),2)
            row['vadeli_ort_bakiye_tl']=round(row['tl_vadeli_ort_bakiye_tl']+row['doviz_vadeli_ort_bakiye_tl'],2)
            row['yatirim_ort_bakiye_tl']=round(sum(row[x+'_ort_bakiye_tl'] for x in ['fon','hisse','tahvil_bono']),2)
            row['toplam_varlik_ort_tl']=round(sum(row[x] for x in ['vadesiz_ort_bakiye_tl','vadeli_ort_bakiye_tl','yatirim_ort_bakiye_tl']),2)
            row['ortalama_varlik_tl']=row['toplam_varlik_ort_tl']/counts[i]
            share=float(np.clip(.025+row['ortalama_varlik_tl']/20000000,.02,.2))
            portfolio=int(round(counts[i]*share));row.update(portfoy_musteri_sayisi=portfolio,havuz_musteri_sayisi=int(counts[i]-portfolio),
                portfoy_musteri_orani=portfolio/counts[i],havuz_portfoy_orani=(counts[i]-portfolio)/portfolio if portfolio else 0.)
            pool=int(counts[i]-portfolio)
            row.update(segment_s1_orani=round(pool*.45)/counts[i],segment_s2_orani=round(pool*.35)/counts[i],
                       segment_s5_orani=round(portfolio*.15)/counts[i])
            records.append(row)
        stock=closing
    return pd.DataFrame(records),pd.DataFrame(ledger)


def create_case(case,source,out):
    source=Path(source);out=Path(out);out.mkdir(parents=True,exist_ok=False)
    base=pd.read_csv(source/'sube_model_girdileri_aylik.csv',dtype={'sube_id':str,'donem':str})
    if case['kind']=='reference':
        frame=base.copy();ledger=pd.read_csv(source/'sube_stok_mutabakat.csv',dtype={'sube_id':str,'donem':str})
    else:frame,ledger=generated_panel(base,case['branches'],case['seed'],case['kind'])
    expected=sorted(frame.sube_id.unique());mapping={}
    if case['kind']=='schema_renamed':
        mapping={'sube_id':'branch_code','donem':'month_id','buyuk_sehir_grubu':'region_group',
                 'ortalama_aylik_gelir_tl':'monthly_income','tl_vadesiz_ort_bakiye_tl':'demand_try',
                 'tl_vadeli_ort_bakiye_tl':'term_try','kredi_ort_bakiye_tl':'loans_try'}
        frame=frame.rename(columns=mapping)
    if case['kind']=='optional_missing':frame=frame.drop(columns=['dijital_temas_skoru','kanal_profili'])
    if case['kind']=='invalid_duplicate':frame=pd.concat([frame,frame.iloc[[0]]],ignore_index=True)
    if case['kind']=='invalid_missing_field':frame=frame.drop(columns=['tl_vadesiz_ort_bakiye_tl'])
    if case['kind']=='invalid_negative':frame.loc[0,'kredi_ort_bakiye_tl']=-1.
    if case['kind']=='invalid_missing_branch':frame=frame.drop(index=frame.index[-1])
    write_csv(out/'raw_panel.csv',frame);write_csv(out/'ledger.csv',ledger)
    metadata={'case':case,'expected_branch_ids':expected,'column_mapping':mapping,
              'factory':'original_reference' if case['kind']=='reference' else 'independent_branch_aggregate_midmonth_events',
              'individual_customer_simulation':False,'reference_input_sha256':digest(source/'sube_model_girdileri_aylik.csv')}
    write_json(out/'metadata.json',metadata)
    return metadata
