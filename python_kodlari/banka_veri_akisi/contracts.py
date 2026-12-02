"""Kaynak özetlerinin tane düzeyi, dönem ve bireysel kapsam kontrolleri."""
from decimal import Decimal,InvalidOperation
import pandas as pd


def months(parameters):
    if set(parameters)!={'start_period','end_period'}:
        raise ValueError('Yalnız start_period/end_period iş parametreleri kabul edilir; bağlantı bilgisi buraya verilmez.')
    start=parameters['start_period'];end=parameters['end_period']
    for value in [start,end]:
        if not isinstance(value,str) or str(pd.Period(value,freq='M'))!=value:
            raise ValueError('Dönemler YYYY-MM olmalı.')
    if start>end:raise ValueError('Başlangıç dönemi bitişten sonra.')
    return pd.period_range(start,end,freq='M').astype(str).tolist()


def binds(parameters):
    periods=months(parameters)
    return {'baslangic_tarihi':pd.Period(periods[0],freq='M').start_time.to_pydatetime(),
            'bitis_tarihi_haric':(pd.Period(periods[-1],freq='M')+1).start_time.to_pydatetime(),
            'baslangic_donemi':periods[0],'bitis_donemi':periods[-1]}


def validate_source(frame,spec,parameters):
    if not isinstance(frame,pd.DataFrame) or frame.empty:raise ValueError('Kaynak boş veya DataFrame değil.')
    frame=frame.copy(deep=True)
    if spec.get('normalize_columns')=='lower':frame.columns=[str(c).lower() for c in frame.columns]
    frame=frame.rename(columns=spec.get('column_mapping',{}),errors='raise')
    if not frame.columns.is_unique:raise ValueError('Alan eşleştirmesi mükerrer sütun üretiyor.')
    required=set(spec['keys'])|set(spec.get('required',[]))|{'is_birimi'}
    if required-set(frame):raise ValueError('Eksik kaynak alanı: '+', '.join(sorted(required-set(frame))))
    if frame.is_birimi.isna().any() or not frame.is_birimi.eq('BIREYSEL').all():
        raise ValueError('Pilot yalnız BIREYSEL kabul eder; karma/ticari kaynak sessizce filtrelenmez.')
    for name,allowed in spec.get('allowed_values',{}).items():
        if name not in frame or frame[name].isna().any() or not frame[name].isin(allowed).all():
            raise ValueError('Kaynakta tanımsız kapsam değeri: '+name)
    for key in spec['keys']:
        if frame[key].isna().any():raise ValueError('Boş kaynak anahtarı: '+key)
        frame[key]=frame[key].astype(str)
        if frame[key].str.strip().ne(frame[key]).any() or frame[key].eq('').any():raise ValueError('Geçersiz kaynak anahtarı: '+key)
    if frame.duplicated(spec['keys']).any():
        raise ValueError('Kaynak tane düzeyi mükerrer: '+', '.join(spec['keys']))
    if 'donem' in frame:
        expected=set(months(parameters));actual=set(frame.donem)
        if any(str(pd.Period(v,freq='M'))!=v for v in actual) or not actual<=expected:
            raise ValueError('Kaynak dönemi istenen ay aralığında değil.')
        # Her etkin kaynak bütün talep edilen aylara ilişkin açık bir kesit sunmalı.
        if actual!=expected:raise ValueError('Kaynağın dönem kesiti eksik; eksik ay sıfır sayılmaz.')
    for name in spec.get('nonnegative',[]):
        if name not in frame:raise ValueError('Sayısal kaynak alanı eksik: '+name)
        try:
            values=[Decimal(str(v)) for v in frame[name]]
        except (InvalidOperation,ValueError,TypeError) as exc:
            raise ValueError('Geçersiz sayısal kaynak: '+name) from exc
        if any(not v.is_finite() or v<0 for v in values):raise ValueError('Geçersiz/negatif kaynak: '+name)
    return frame


def exact_keys(actual,expected,keys,label):
    """Fazla/eksik kaydı süzme; satır kaybını ve join çoğalmasını kesin durdur."""
    a=set(actual[keys].itertuples(index=False,name=None));e=set(expected[keys].itertuples(index=False,name=None))
    if a!=e:raise ValueError(f'{label} kapsamı eşleşmiyor: eksik={len(e-a)}, fazla={len(a-e)}')
