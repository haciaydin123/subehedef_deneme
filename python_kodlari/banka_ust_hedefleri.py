"""Banka üst hedefleri: gerçekleşen aylık ortalama toplamı × (1 + artış oranı).

Model eğitmez, DEA skorunu büyümeye çevirmez, şube hedefi üretmez.
Standart Python kütüphanesi yeterlidir. run / verify komutlarını destekler.
"""
import argparse
import csv
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP, localcontext
import hashlib
import json
from pathlib import Path
import re
import shutil
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 'python_kodlari/ayarlar/banka_ust_hedefleri.json'
CENT = Decimal('0.01')
FIELDS = ['hedef_donem', 'referans_donem', 'gosterge_kodu', 'gosterge_adi',
          'veri_alani', 'referans_aylik_ortalama_tl', 'artis_orani',
          'hedef_aylik_ortalama_tl', 'artis_tutari_tl']
METHOD = """# Banka üst toplam hedefleri

1. Kaynak yalnız gerçekleşmiş şube-ay aylık ortalama bakiyeleridir. Ay sonu stok,
   model tahmini ve DEA projeksiyonu bu tutarlara karıştırılmaz.
2. İstenen iş birimi filtrelenir; referans ay varsayılan olarak bu kapsamdaki son
   gerçekleşme ayıdır. Hedef ay takip eden aydır. Açık ay seçimi de mümkündür.
3. Referans ayın aktif şube listesi ayrı dosyada verilir. Eksik, mükerrer, boş veya
   kapsam dışı şube, eksik alan, negatif/sonlu olmayan bakiye hesabı durdurur.
   Kaynakta satır bulunmaması sıfır bakiye diye yorumlanmaz. Şube sayısı sabit değildir.
4. Her gösterge için bütün kapsamdaki şubelerin aylık ortalaması toplanır.
   Aynı takvim ayının ortalamaları toplanır; aylara göre ortalama alınmaz.
5. Hedef = banka gerçekleşme toplamı × (1 + oran). Oran tahmin edilmez; bankanın
   karar girdisidir. Kaynak tutar en fazla iki ondalıklı TL olmalıdır. Decimal
   kullanılır; yalnız banka hedefi bir kez ROUND_HALF_UP ile kuruşa yuvarlanır.
   Artış tutarı = yuvarlanmış hedef − gerçekleşme. Bölge toplamları gerçekleşme
   mutabakatıdır; bölgelere/şubelere hedef dağıtımı değildir. Sıfır taban oranla sıfır kalır.
6. Her koşu kaynak, kapsam, ayar ve hesap kodunu saklar. Bağımsız kontrol kuruş
   toplamlarını tekrar hesaplar. Eski koşular ezilmez. Gerçek veri doğrulaması ve
   şube hedef dağıtımı bu adımda yapılmaz. Sentetik sonuçlar geliştirme örneğidir.

Kredi alanı KMH dahil toplam kredi aylık ortalamasıdır; kart borcu bu eşleştirmeye
dahil değildir. Gerçek veri eşleştirilirken bu iş tanımı ayrıca doğrulanmalıdır.
"""


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)):
            raise ValueError('Mükerrer sütun adı.')
        rows = list(reader)
    if not rows or any(None in r or any(v is None for v in r.values()) for r in rows):
        raise ValueError('Boş veya sütun sayısı bozuk CSV.')
    return fields, rows


def write_csv(path, rows, fields=None):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def month(value):
    if not isinstance(value, str) or not re.fullmatch(r'[0-9]{4}-(0[1-9]|1[0-2])', value) or value[:4] == '0000':
        raise ValueError(f'Ay YYYY-MM biçiminde olmalı: {value!r}')
    return value


def next_month(value):
    year, number = map(int, month(value).split('-'))
    return month(f'{year + (number == 12):04d}-{number % 12 + 1:02d}')


def decimal(value, label):
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ValueError(f'Geçersiz sayısal değer: {label}') from None
    if not number.is_finite() or abs(number) >= Decimal('1e24'):
        raise ValueError(f'Sonlu ve desteklenen aralıkta olmalı: {label}')
    return number


def money(value, label):
    number = decimal(value, label)
    if number < 0 or number != number.quantize(CENT):
        raise ValueError(f'Bakiye negatif olamaz ve en fazla iki ondalıklı olmalı: {label}')
    return number


def resolve_path(value):
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def calculate(policy, source=None, scope=None):
    """Saf hesap: dosyaları okur, sonuç yazmaz; gerçek veride aynı sözleşme kullanılır."""
    spec = policy['input']
    if policy.get('version') != 1 or spec.get('kind') != 'realized_monthly_average':
        raise ValueError('Kaynak gerçekleşmiş aylık ortalama olarak tanımlanmalı (version=1).')
    indicators = policy['indicators']
    for key in ['code', 'name', 'field']:
        values = [i[key] for i in indicators]
        if not values or any(not isinstance(v, str) or not v.strip() for v in values) or len(set(values)) != len(values):
            raise ValueError(f'Gösterge eşleştirmesi boş veya mükerrer: {key}')
    rates = {i['code']: decimal(i['growth_rate'], i['code']) for i in indicators}
    if any(v < -1 or v > 100 for v in rates.values()):
        raise ValueError('Oran -1 ile 100 arasında ondalık olarak verilmeli (0.15 = %15).')
    source = Path(source) if source else resolve_path(spec['path'])
    scope = Path(scope) if scope else resolve_path(policy['branch_scope']['path'])
    columns, rows = read_csv(source)
    keys = [spec[k] for k in ['period_column', 'branch_column', 'business_unit_column', 'group_column']]
    required = set(keys + [i['field'] for i in indicators])
    if required - set(columns):
        raise ValueError(f'Eksik kaynak alanları: {sorted(required - set(columns))}')
    rows = [r for r in rows if r[spec['business_unit_column']] == spec['business_unit']]
    if not rows:
        raise ValueError('İş birimi kapsamında gerçekleşme yok.')
    periods = sorted({month(r[spec['period_column']]) for r in rows})
    reference = periods[-1] if policy['reference_period'] == 'latest' else month(policy['reference_period'])
    target = next_month(reference) if policy['target_period'] == 'next' else month(policy['target_period'])
    if target != next_month(reference):
        raise ValueError('Aylık hedef referans ayın hemen sonrasındaki ay olmalı.')
    selected = sorted([r for r in rows if r[spec['period_column']] == reference], key=lambda r: r[spec['branch_column']])
    scope_columns, scope_rows = read_csv(scope)
    branch_column = policy['branch_scope']['branch_column']
    if branch_column not in scope_columns:
        raise ValueError('Aktif şube listesinde kimlik alanı eksik.')
    expected = [r[branch_column] for r in scope_rows]
    actual = [r[spec['branch_column']] for r in selected]
    for name, ids in [('kapsam', expected), ('gerçekleşme', actual)]:
        if not ids or any(not v or v != v.strip() for v in ids) or len(ids) != len(set(ids)):
            raise ValueError(f'Boş veya mükerrer şube: {name}')
    if set(actual) != set(expected):
        raise ValueError(f'Şube kapsamı eşleşmiyor; eksik={sorted(set(expected)-set(actual))}, fazla={sorted(set(actual)-set(expected))}')
    allowed = spec['allowed_groups']
    if not allowed or len(set(allowed)) != len(allowed) or any(r[spec['group_column']] not in allowed for r in selected):
        raise ValueError('Coğrafi grup boş veya tanımsız; şube kapsamdan çıkarılmadı.')
    budgets, reconciliation = [], []
    # Kuruş hassasiyeti büyük banka toplamlarında da korunur.
    with localcontext() as ctx:
        ctx.prec = 60
        for indicator in indicators:
            field = indicator['field']
            amounts = [money(r[field], f'{r[spec["branch_column"]]} / {field}') for r in selected]
            base = sum(amounts, Decimal(0))
            rate = rates[indicator['code']]
            budget = (base * (1 + rate)).quantize(CENT, rounding=ROUND_HALF_UP)
            budgets.append(dict(zip(FIELDS, [target, reference, indicator['code'], indicator['name'], field,
                f'{base:.2f}', str(rate), f'{budget:.2f}', f'{budget-base:.2f}'])))
            for group in sorted({r[spec['group_column']] for r in selected}):
                subtotal = sum((v for r, v in zip(selected, amounts) if r[spec['group_column']] == group), Decimal(0))
                reconciliation.append({'referans_donem': reference, 'grup': group,
                    'sube_sayisi': sum(r[spec['group_column']] == group for r in selected),
                    'gosterge_kodu': indicator['code'], 'gerceklesme_toplami_tl': f'{subtotal:.2f}'})
    audit_fields = list(dict.fromkeys(keys + [i['field'] for i in indicators]))
    audit = [{k: r[k] for k in audit_fields} for r in selected]
    return {'reference_period': reference, 'target_period': target, 'latest_source_period': periods[-1],
            'branch_count': len(actual), 'business_unit': spec['business_unit'],
            'budgets': budgets, 'reconciliation': reconciliation, 'branches': audit}


def verify(run):
    """Donmuş girdiler, hesap aritmetiği, bütün şubeler ve çıktı hashleri kontrol edilir."""
    run = Path(run).resolve()
    manifest = read_json(run / 'manifest.json')
    for name, digest in manifest['artifact_hashes'].items():
        path = (run / name).resolve()
        if not path.is_relative_to(run) or sha(path) != digest:
            raise ValueError(f'Dosya bütünlüğü bozuk: {name}')
    policy = read_json(run / 'config.json')
    result = calculate(policy, run / 'inputs/source.csv', run / 'inputs/branches.csv')
    if sha(run / 'inputs/source.csv') != manifest['source_sha256'] or sha(run / 'inputs/branches.csv') != manifest['scope_sha256']:
        raise ValueError('Kaynak sürümü değişmiş.')
    if sha(run / 'config.json') != manifest['config_sha256'] or sha(run / 'code/banka_ust_hedefleri.py') != manifest['code_sha256']:
        raise ValueError('Ayar veya hesap kodu sürümü değişmiş.')
    report = read_json(run / 'report.json')
    if report != {'manifest': manifest, **result} or not manifest['checks'] or not all(manifest['checks'].values()):
        raise ValueError('Rapor / manifest / yeniden hesaplanan sonuç eşleşmiyor.')
    if read_csv(run / 'banka_ust_hedefleri.csv')[1] != result['budgets']:
        raise ValueError('Hedef tablosu yeniden hesaplamayla eşleşmiyor.')
    # Decimal toplamadan ayrı, tam sayı kuruş toplamı ve kimlik sayısıyla mutabakat.
    for budget in result['budgets']:
        cents = sum(int(Decimal(r[budget['veri_alani']]) * 100) for r in result['branches'])
        base = Decimal(cents) / 100
        if base != Decimal(budget['referans_aylik_ortalama_tl']):
            raise ValueError('Bağımsız kuruş toplamı eşleşmiyor.')
        if sum(Decimal(r['gerceklesme_toplami_tl']) for r in result['reconciliation'] if r['gosterge_kodu'] == budget['gosterge_kodu']) != base:
            raise ValueError('Coğrafi gerçekleşme mutabakatı eşleşmiyor.')
    if manifest['branch_allocation_executed'] or manifest['validated_for_real_use']:
        raise ValueError('Bu aşama şube dağıtımı veya gerçek veri doğrulaması yapmaz.')
    for key in ['reference_period', 'target_period', 'branch_count', 'business_unit']:
        if manifest[key] != result[key]:
            raise ValueError(f'Manifest özeti eşleşmiyor: {key}')
    return {'status': 'passed', 'branch_count': result['branch_count'],
            'indicator_count': len(result['budgets']), 'branch_allocation_executed': False}


def run(config=DEFAULT_CONFIG, output=None, publish_latest=True):
    policy = read_json(config)
    result = calculate(policy)  # Geçersiz veri hiçbir koşu veya işaretçi yazmaz.
    source = resolve_path(policy['input']['path'])
    scope = resolve_path(policy['branch_scope']['path'])
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')
    parent = ROOT / 'outputs/banka_ust_hedefleri'
    destination = Path(output).resolve() if output else parent / f'{result["target_period"]}_{stamp}_{uuid.uuid4().hex[:8]}'
    destination.mkdir(parents=True, exist_ok=False)
    (destination / 'inputs').mkdir()
    (destination / 'code').mkdir()
    shutil.copyfile(source, destination / 'inputs/source.csv')
    shutil.copyfile(scope, destination / 'inputs/branches.csv')
    shutil.copyfile(__file__, destination / 'code/banka_ust_hedefleri.py')
    # İşlem sırasında kaynağın değişmesi de eski/yeni veriyi karıştırmamalı.
    frozen = calculate(policy, destination / 'inputs/source.csv', destination / 'inputs/branches.csv')
    if result != frozen:
        raise ValueError('Kaynak hesap sırasında değişti; son koşu işaretçisi güncellenmedi.')
    write_json(destination / 'config.json', policy)
    write_csv(destination / 'banka_ust_hedefleri.csv', result['budgets'], FIELDS)
    write_csv(destination / 'bolge_gerceklesme_mutabakati.csv', result['reconciliation'])
    write_csv(destination / 'kapsanan_subeler.csv', result['branches'])
    (destination / 'METODOLOJI.md').write_text(METHOD, encoding='utf-8')
    manifest = {'version': 1, 'run_id': destination.name, 'created_at': datetime.now(timezone.utc).isoformat(),
        **{k: result[k] for k in ['reference_period', 'target_period', 'latest_source_period', 'branch_count', 'business_unit']},
        'source_path': str(source), 'scope_path': str(scope),
        'source_sha256': sha(destination / 'inputs/source.csv'), 'scope_sha256': sha(destination / 'inputs/branches.csv'),
        'config_sha256': sha(destination / 'config.json'), 'code_sha256': sha(destination / 'code/banka_ust_hedefleri.py'),
        'measurement': 'monthly_average_balance', 'rounding': 'bank_total_ROUND_HALF_UP_0.01_TL',
        'branch_allocation_executed': False, 'validated_for_real_use': False,
        'checks': {k: True for k in ['full_branch_coverage', 'unique_branch_rows', 'valid_monthly_actuals',
            'only_requested_business_unit', 'geographic_reconciliation', 'exact_cent_totals', 'next_month_target']}}
    manifest['artifact_hashes'] = {str(p.relative_to(destination)): sha(p) for p in sorted(destination.rglob('*')) if p.is_file()}
    write_json(destination / 'manifest.json', manifest)
    write_json(destination / 'report.json', {'manifest': manifest, **result})
    verify(destination)
    with zipfile.ZipFile(destination.with_suffix('.zip'), 'x', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(destination.rglob('*')):
            if path.is_file():
                archive.write(path, path.relative_to(destination))
    if publish_latest:
        # Notebook denemesi yalnız kendi output üst klasörünün işaretçisini değiştirir.
        pointer = destination.parent / 'latest.json'
        temporary = pointer.with_name('latest.' + uuid.uuid4().hex[:8] + '.tmp')
        write_json(temporary, {'run_id': destination.name, 'path': str(destination)})
        temporary.replace(pointer)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    create = commands.add_parser('run')
    create.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    create.add_argument('--output', type=Path)
    check = commands.add_parser('verify')
    check.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'verify':
        print(json.dumps(verify(args.run), ensure_ascii=False))
    else:
        destination = run(args.config, args.output)
        print(json.dumps({'path': str(destination), **verify(destination)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
