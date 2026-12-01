"""DEA ürün farkını kısmen kapat, banka asgari hedefine yalnız yukarı ölçekle.

Şube sayısı, ay ve gösterge eşleştirmesi kaynak koşulardan okunur.
Yeni model eğitilmez. Python standart kütüphanesi yeterlidir.
"""
import argparse
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP, localcontext
from fractions import Fraction
from pathlib import Path
import shutil
import uuid
import zipfile

from banka_ust_hedefleri import (CENT, ROOT, decimal, read_csv, read_json,
    sha, verify as verify_bank, write_csv, write_json)

DEFAULT_CONFIG = ROOT / 'python_kodlari/ayarlar/hedef_paylastirma.json'
METHOD = """# Şube hedef paylaştırma politikası

Her ürün ve bütün şubeler için aynı kural kullanılır:

Ara hedef = gerçekleşen aylık ortalama + yaklaşma oranı × max(DEA ürün projeksiyonu − gerçekleşme, 0).
Varsayılan yaklaşma oranı %50'dir; kullanıcı tarafından seçilmiş banka politikasıdır.
Verimlilik skoru doğrudan büyüme oranı değildir. Ham negatif farklar kayıtta korunur;
paylaştırma hesabına yalnız pozitif fark girer. Order-m negatif farkı büyümeyi azaltmaz.

S = bütün şubelerin yuvarlanmamış ara hedef toplamı, T = bankanın ilgili ürün hedefi.
S < T ise bütün ara hedefler T/S ile artırılır; S >= T ise katsayı 1'dir.
S=T=0 ise bütün hedefler sıfırdır. S=0<T ise tanımsız oranla hedef üretilmez.
Banka hedefi asgari toplamdır; üzerinde dağıtım kullanıcı tarafından kabul edilmiştir.
DEA'da ürün farkı sıfır olan şube ara hedefini korur; yukarı ölçeklemede o da artar.

Hesaplar Decimal ve tam rasyonel sayılarla yapılır. Ara tutarlar yuvarlanmadan toplanır.
Yukarı ölçeklemede nihai toplam tam banka hedefine, korumada ham toplamın ROUND_HALF_UP
kuruş karşılığına eşitlenir. Şube tutarları önce kuruşa aşağı alınır; kalan kuruşlar
kesir kalanı en büyük şubelere dağıtılır. Eşitlikte şube kimliği sırası kullanılır.
Bu yalnız kuruş mutabakatıdır. Gerçekleşmeler kuruş hassasiyetindedir; nihai hedef
mevcut bakiyenin altına düşmez. Ara hedefin iki ondalıklı görünümü bilgi amaçlıdır;
ölçekleme tam ham değerlerle yapılır. Bölge tablosu yeni bir bölgesel hedef kuralı değildir.

Şube, ay, iş birimi, gösterge tanımı ve kaynak veri hash'i banka ile DEA arasında
eşleşmelidir. Eksik/mükerrer/fazla şube veya ürün, geçersiz çözücü kaydı, güncel
olmayan ya da aktif olmayan DEA kararı işlemi durdurur. Şube elenmez, eksik veri
sıfırla doldurulmaz. Kaynak koşular, ayar ve hesap kodu yeni koşuya dondurulur;
bağımsız doğrulama kuruş toplamlarını ve azalış bulunmadığını kontrol eder.

Bu ilk dağıtım teknik DEA farkına dayanır; ayrı bir müşteri/pazar fırsatı veya bir
ayda ulaşılabilir büyüme modeli değildir. DEA geliştirme modu, geçici karar ve emsal
hassasiyeti uyarıları korunur. Sentetik sonuçlar gerçek banka doğrulaması sayılmaz.
Önceki DEA ve bütçe koşularındaki 'dağıtım çalıştırılmadı' bilgileri, o aşamalar
üretildiğindeki durumu anlatır; geçmiş kayıtlar sonradan değiştirilmez.
"""


def latest(stage):
    parent = ROOT / 'outputs' / stage
    pointer = read_json(parent / 'latest.json')
    path = (parent / pointer['run_id']).resolve()
    if path == parent.resolve() or not path.is_relative_to(parent.resolve()) or not path.is_dir():
        raise ValueError(f'Geçersiz koşu işaretçisi: {stage}')
    return path


def check_hashes(run, manifest, required=()):
    hashes = manifest.get('artifact_hashes', {})
    if not hashes or set(required) - set(hashes):
        raise ValueError('Kaynak dosya hash kanıtı eksik.')
    for name, digest in hashes.items():
        path = (run / name).resolve()
        if not path.is_relative_to(run.resolve()) or not path.is_file() or sha(path) != digest:
            raise ValueError(f'Kaynak dosya bütünlüğü bozuk: {name}')


def validate_policy(policy):
    if (policy.get('version') != 1 or policy.get('bank_target_role') != 'minimum'
            or policy.get('scaling') != 'up_only'
            or policy.get('negative_gap_policy') != 'zero_for_allocation_preserve_raw'):
        raise ValueError('Yalnız kabul edilen asgari banka hedefi / yukarı ölçekleme politikası desteklenir.')
    fraction = decimal(policy['closure_fraction'], 'yaklaşma oranı')
    tolerance = decimal(policy['projection_tolerance_tl'], 'projeksiyon toleransı')
    if not 0 <= fraction <= 1 or not 0 <= tolerance <= CENT:
        raise ValueError('Yaklaşma oranı 0..1, sayısal tolerans 0..0.01 TL olmalı.')
    return fraction, tolerance


def csv_values(rows):
    return [{k: '' if v is None else str(v) for k, v in row.items()} for row in rows]


def text_number(value):
    if isinstance(value, Fraction):
        value = Decimal(value.numerator) / Decimal(value.denominator)
    return format(value, 'f')


def ratio(numerator, denominator):
    if denominator == 0:
        return '0' if numerator == 0 else None
    return text_number(numerator / denominator)


def allocate_cents(ideals, ids, total_cents):
    """En büyük kalanlarla tam kuruş mutabakatı; tam rasyonel hesap, sabit tie-break."""
    scaled = [amount * 100 for amount in ideals]
    floors = [amount.numerator // amount.denominator for amount in scaled]
    remaining = total_cents - sum(floors)
    if not 0 <= remaining <= len(ids):
        raise ValueError('Kuruş mutabakatı geçersiz.')
    order = sorted(range(len(ids)), key=lambda i: (-(scaled[i] - floors[i]), ids[i]))
    for i in order[:remaining]:
        floors[i] += 1
    return [Decimal(cents) / 100 for cents in floors]


def load_sources(bank_run, dea_run):
    bank_run, dea_run = Path(bank_run).resolve(), Path(dea_run).resolve()
    verify_bank(bank_run)
    bank = read_json(bank_run / 'report.json')
    bm = bank['manifest']
    dm = read_json(dea_run / 'manifest.json')
    check_hashes(dea_run, dm, ['decision.json', 'base_config.json', 'selected_potentials.csv', 'selected_scores.csv'])
    decision = read_json(dea_run / 'decision.json')
    if (not dm.get('checks') or not all(dm['checks'].values()) or not dm.get('active')
            or not dm.get('common_method_for_all_outputs') or not decision.get('selected')
            or decision['selected']['id'] != dm.get('selected_candidate_id')
            or dm.get('provisional') != decision.get('provisional')
            or dm.get('usage_mode') != decision.get('usage_mode')
            or dm.get('validated_for_real_use') != decision.get('validated_for_real_use')):
        raise ValueError('Aktif, tek ortak ve doğrulanmış DEA kaynak kararı gerekli.')
    if (dm['as_of'] != bm['reference_period'] or dm['source_data_sha256'] != bm['source_sha256']
            or dm['source_branch_count'] != bm['branch_count']):
        raise ValueError('Banka ve DEA kaynak ayı, veri sürümü veya şube sayısı eşleşmiyor.')
    base = read_json(dea_run / 'base_config.json')
    spec = read_json(bank_run / 'config.json')['input']
    if base['input'].get('filters', {}).get(spec['business_unit_column']) != [spec['business_unit']]:
        raise ValueError('DEA ile bankanın iş birimi kapsamı eşleşmiyor.')
    outputs = base['outputs']
    fields = [r['source'] for r in outputs]
    names = [r['name'] for r in outputs]
    if (len(fields) != len(set(fields)) or len(names) != len(set(names))
            or set(fields) != {r['veri_alani'] for r in bank['budgets']}
            or any(r.get('unit') != 'TL' for r in outputs)):
        raise ValueError('Banka / DEA gösterge tanımı ve TL birimi eşleşmiyor.')
    return bank, dm, decision, {r['source']: r['name'] for r in outputs}, spec


def calculate(policy, bank_run, dea_run):
    fraction, tolerance = validate_policy(policy)
    bank, dm, decision, mapping, spec = load_sources(bank_run, dea_run)
    branches = {r[spec['branch_column']]: r for r in bank['branches']}
    ids = sorted(branches)
    potentials = read_csv(Path(dea_run) / 'selected_potentials.csv')[1]
    scores = read_csv(Path(dea_run) / 'selected_scores.csv')[1]
    indexed, score_map = {}, {}
    for collection, output, key in [(potentials, indexed, lambda r: (r['branch'], r['indicator'])),
                                    (scores, score_map, lambda r: r['branch'])]:
        for row in collection:
            identity = key(row)
            if identity in output:
                raise ValueError('Mükerrer DEA şube / gösterge kaydı.')
            if (row['candidate_id'] != decision['selected']['id'] or row['period'] != dm['as_of']
                    or row['usage_mode'] != dm['usage_mode']
                    or row['provisional'] != str(dm['provisional'])
                    or row['validated_for_real_use'] != str(dm['validated_for_real_use'])):
                raise ValueError('DEA kayıtlarında yöntem / ay / kullanım politikası karışmış.')
            if row['branch'] not in branches or row['group'] != branches[row['branch']][spec['group_column']] or not row['cluster_id']:
                raise ValueError('DEA şube / coğrafya / küme kapsamı eşleşmiyor.')
            output[identity] = row
    if set(score_map) != set(ids) or set(indexed) != {(b, name) for b in ids for name in mapping.values()}:
        raise ValueError('DEA bütün şube ve ürünleri kapsamalı; eksik/fazla kayıt var.')
    for branch, score in score_map.items():
        if decimal(score['efficiency'], 'DEA skoru') < 0:
            raise ValueError('Negatif DEA skoru.')
    rows, summaries, geographic = [], [], []
    with localcontext() as ctx:
        ctx.prec = 60
        for budget in bank['budgets']:
            indicator = mapping[budget['veri_alani']]
            intermediate, details = [], []
            for branch in ids:
                source = branches[branch]
                p, score = indexed[(branch, indicator)], score_map[branch]
                if p['cluster_id'] != score['cluster_id'] or p.get('is_budget_target') != 'False':
                    raise ValueError('DEA ürün kaydı emsal projeksiyonu olmalı ve skorla aynı kümeye ait olmalı.')
                current = decimal(source[budget['veri_alani']], 'mevcut bakiye')
                actual = decimal(p['actual'], 'DEA gerçekleşmesi')
                projection = decimal(p['frontier_projection'], 'DEA projeksiyonu')
                raw_gap = decimal(p['gap_amount'], 'DEA ham farkı')
                if actual.quantize(CENT, rounding=ROUND_HALF_UP) != current or projection < 0:
                    raise ValueError('DEA gerçekleşmesi kaynak bakiyeyle eşleşmiyor veya projeksiyon negatif.')
                if abs(projection - actual - raw_gap) > tolerance:
                    raise ValueError('DEA ham farkı projeksiyon aritmetiğiyle eşleşmiyor.')
                if projection < current - tolerance and decision['selected']['method'] != 'order_m':
                    raise ValueError('Bu DEA yönteminde geçersiz negatif ürün projeksiyon farkı.')
                positive_gap = max(projection - current, Decimal(0))
                amount = current + fraction * positive_gap
                intermediate.append(amount)
                details.append((current, projection, raw_gap, positive_gap, p, score))
            total = sum(intermediate, Decimal(0))
            bank_target = decimal(budget['hedef_aylik_ortalama_tl'], 'banka hedefi')
            if total == 0 and bank_target > 0:
                raise ValueError('Sıfır ara toplam pozitif banka hedefine oranla ölçeklenemez.')
            upscale = total < bank_target
            factor = Fraction(bank_target) / Fraction(total) if upscale else Fraction(1)
            ideals = [Fraction(amount) * factor for amount in intermediate]
            expected_total = bank_target if upscale else total.quantize(CENT, rounding=ROUND_HALF_UP)
            final = allocate_cents(ideals, ids, int(expected_total * 100))
            part = []
            for branch, amount, ideal, target, detail in zip(ids, intermediate, ideals, final, details):
                current, projection, raw_gap, positive_gap, p, score = detail
                if target < current:
                    raise ValueError('Politika ihlali: nihai hedef mevcut bakiyenin altında.')
                row = {'hedef_donem': bank['target_period'], 'referans_donem': bank['reference_period'],
                    'sube_id': branch, 'sube_grubu': p['group'], 'kume_id': p['cluster_id'],
                    'gosterge_kodu': budget['gosterge_kodu'], 'gosterge_adi': budget['gosterge_adi'],
                    'dea_gosterge': indicator, 'veri_alani': budget['veri_alani'],
                    'dea_yontemi': decision['selected']['id'], 'dea_verimlilik_skoru': score['efficiency'],
                    'mevcut_aylik_ortalama_tl': f'{current:.2f}', 'dea_projeksiyon_tl': text_number(projection),
                    'dea_ham_fark_tl': text_number(raw_gap), 'pozitif_emsal_farki_tl': text_number(positive_gap),
                    'yaklasma_orani': str(fraction), 'ara_hedef_ham_tl': text_number(amount),
                    'ara_hedef_tl': f'{amount.quantize(CENT, rounding=ROUND_HALF_UP):.2f}',
                    'olcekleme_katsayisi': text_number(factor),
                    'yuvarlama_farki_tl': text_number(Fraction(target) - ideal),
                    'nihai_hedef_tl': f'{target:.2f}', 'artis_tutari_tl': f'{target-current:.2f}',
                    'buyume_orani': ratio(target-current, current),
                    'usage_mode': dm['usage_mode'], 'provisional': str(dm['provisional']),
                    'validated_for_real_use': 'False'}
                part.append(row)
            base_total = sum((d[0] for d in details), Decimal(0))
            final_total = sum(final, Decimal(0))
            if final_total != expected_total or final_total < bank_target or base_total != Decimal(budget['referans_aylik_ortalama_tl']):
                raise ValueError('Banka / kaynak toplam mutabakatı geçersiz.')
            summaries.append({'gosterge_kodu': budget['gosterge_kodu'], 'gosterge_adi': budget['gosterge_adi'],
                'mevcut_toplam_tl': f'{base_total:.2f}', 'banka_hedefi_tl': f'{bank_target:.2f}',
                'ara_hedef_toplami_ham_tl': text_number(total),
                'ara_hedef_toplami_tl': f'{total.quantize(CENT, rounding=ROUND_HALF_UP):.2f}',
                'olcekleme_katsayisi': text_number(factor), 'islem': 'upscaled' if upscale else 'kept',
                'nihai_toplam_tl': f'{final_total:.2f}', 'asim_tutari_tl': f'{final_total-bank_target:.2f}',
                'asim_orani': ratio(final_total-bank_target, bank_target),
                'buyume_orani': ratio(final_total-base_total, base_total), 'sube_sayisi': len(ids),
                'azalan_sube_sayisi': 0, 'artan_sube_sayisi': sum(t > d[0] for t, d in zip(final, details)),
                'ayni_kalan_sube_sayisi': sum(t == d[0] for t, d in zip(final, details))})
            for group in sorted({r['sube_grubu'] for r in part}):
                block = [r for r in part if r['sube_grubu'] == group]
                geographic.append({'gosterge_kodu': budget['gosterge_kodu'], 'sube_grubu': group,
                    'sube_sayisi': len(block),
                    'mevcut_toplam_tl': f'{sum(Decimal(r["mevcut_aylik_ortalama_tl"]) for r in block):.2f}',
                    'nihai_toplam_tl': f'{sum(Decimal(r["nihai_hedef_tl"]) for r in block):.2f}'})
            rows.extend(part)
    return {'reference_period': bank['reference_period'], 'target_period': bank['target_period'],
        'business_unit': bank['business_unit'], 'branch_count': len(ids), 'indicator_count': len(bank['budgets']),
        'rows': rows, 'summaries': summaries, 'geographic': geographic,
        'dea_decision': decision, 'warnings': decision.get('warnings', [])}


def verify(run):
    run = Path(run).resolve()
    manifest = read_json(run / 'manifest.json')
    check_hashes(run, manifest, ['config.json', 'sube_hedefleri.csv', 'banka_mutabakati.csv'])
    if (sha(run / 'inputs/bank/manifest.json') != manifest['bank_manifest_sha256']
            or sha(run / 'inputs/dea/manifest.json') != manifest['dea_manifest_sha256']
            or sha(run / 'code/hedef_paylastir.py') != manifest['code_sha256']):
        raise ValueError('Kaynak veya hesap kodu kimliği değişmiş.')
    result = calculate(read_json(run / 'config.json'), run / 'inputs/bank', run / 'inputs/dea')
    for key in ['reference_period', 'target_period', 'business_unit', 'branch_count', 'indicator_count']:
        if manifest[key] != result[key]:
            raise ValueError(f'Manifest / kaynak özeti eşleşmiyor: {key}')
    if (manifest['closure_fraction'] != read_json(run / 'config.json')['closure_fraction']
            or manifest['usage_mode'] != result['dea_decision']['usage_mode']
            or manifest['bank_target_role'] != 'minimum'
            or manifest['bank_run_id'] != read_json(run / 'inputs/bank/manifest.json')['run_id']
            or manifest['dea_run_id'] != read_json(run / 'inputs/dea/manifest.json')['run_id']
            or manifest['source_data_sha256'] != read_json(run / 'inputs/bank/manifest.json')['source_sha256']):
        raise ValueError('Manifest politika veya kaynak kimliği eşleşmiyor.')
    if read_json(run / 'report.json') != {'manifest': manifest, **result}:
        raise ValueError('Rapor yeniden hesaplamayla eşleşmiyor.')
    for name, key in [('sube_hedefleri.csv', 'rows'), ('banka_mutabakati.csv', 'summaries'), ('bolge_toplamlari.csv', 'geographic')]:
        if read_csv(run / name)[1] != csv_values(result[key]):
            raise ValueError(f'Yeniden hesaplama / CSV eşleşmiyor: {name}')
    # Tam sayı kuruş toplamı: her ürünün bütün şubeleri ve azalış kontrolü.
    for summary in result['summaries']:
        block = [r for r in result['rows'] if r['gosterge_kodu'] == summary['gosterge_kodu']]
        if len({r['sube_id'] for r in block}) != manifest['branch_count']:
            raise ValueError('Tam şube kapsamı bozuk.')
        cents = [int(Decimal(r['nihai_hedef_tl']) * 100) for r in block]
        if sum(cents) != int(Decimal(summary['nihai_toplam_tl']) * 100) or any(Decimal(r['artis_tutari_tl']) < 0 for r in block):
            raise ValueError('Bağımsız kuruş veya azalış kontrolü başarısız.')
    if (not manifest['checks'] or not all(manifest['checks'].values())
            or not manifest['branch_allocation_executed'] or manifest['validated_for_real_use']
            or manifest['row_count'] != len(result['rows']) or manifest['warnings'] != result['warnings']
            or manifest['provisional'] != result['dea_decision']['provisional']):
        raise ValueError('Kapsam veya geliştirme durumu manifestte eşleşmiyor.')
    return {'status': 'passed', 'branches': result['branch_count'], 'indicators': result['indicator_count'],
            'rows': len(result['rows']), 'decreasing_branches': 0, 'branch_allocation_executed': True}


def run(config=DEFAULT_CONFIG, bank=None, dea=None, output=None):
    policy = read_json(config)
    bank = Path(bank).resolve() if bank else latest('banka_ust_hedefleri')
    dea = Path(dea).resolve() if dea else latest('otomatik_dea')
    result = calculate(policy, bank, dea)
    parent = ROOT / 'outputs/hedef_paylastirma'
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')
    destination = Path(output).resolve() if output else parent / f'{result["target_period"]}_{stamp}_{uuid.uuid4().hex[:8]}'
    destination.mkdir(parents=True, exist_ok=False)
    shutil.copytree(bank, destination / 'inputs/bank')
    shutil.copytree(dea, destination / 'inputs/dea')
    (destination / 'code').mkdir()
    for name in ['hedef_paylastir.py', 'banka_ust_hedefleri.py']:
        shutil.copyfile(ROOT / 'python_kodlari' / name, destination / 'code' / name)
    frozen = calculate(policy, destination / 'inputs/bank', destination / 'inputs/dea')
    if result != frozen:
        raise ValueError('Hesap sırasında kaynak değişti; son koşu işaretçisi korunuyor.')
    write_json(destination / 'config.json', policy)
    for name, key in [('sube_hedefleri.csv', 'rows'), ('banka_mutabakati.csv', 'summaries'), ('bolge_toplamlari.csv', 'geographic')]:
        write_csv(destination / name, csv_values(result[key]))
    (destination / 'METODOLOJI.md').write_text(METHOD, encoding='utf-8')
    manifest = {'version': 1, 'run_id': destination.name, 'created_at': datetime.now(timezone.utc).isoformat(),
        **{k: result[k] for k in ['reference_period', 'target_period', 'business_unit', 'branch_count', 'indicator_count']},
        'row_count': len(result['rows']), 'bank_run_id': read_json(bank / 'manifest.json')['run_id'],
        'dea_run_id': read_json(dea / 'manifest.json')['run_id'],
        'bank_manifest_sha256': sha(destination / 'inputs/bank/manifest.json'),
        'dea_manifest_sha256': sha(destination / 'inputs/dea/manifest.json'),
        'source_data_sha256': read_json(bank / 'manifest.json')['source_sha256'],
        'code_sha256': sha(destination / 'code/hedef_paylastir.py'), 'closure_fraction': policy['closure_fraction'],
        'bank_target_role': 'minimum', 'branch_allocation_executed': True,
        'usage_mode': result['dea_decision']['usage_mode'], 'provisional': result['dea_decision']['provisional'],
        'validated_for_real_use': False, 'warnings': result['warnings'],
        'checks': {k: True for k in ['same_source_month_fields_and_scope', 'one_dea_method_for_all_indicators',
            'full_branch_coverage', 'nondecreasing_targets', 'upward_only_scaling', 'bank_minimum_met',
            'exact_cent_reconciliation', 'geographic_reconciliation', 'provisional_status_and_warnings_preserved']}}
    manifest['artifact_hashes'] = {str(p.relative_to(destination)): sha(p) for p in sorted(destination.rglob('*')) if p.is_file()}
    write_json(destination / 'manifest.json', manifest)
    write_json(destination / 'report.json', {'manifest': manifest, **result})
    verify(destination)
    with zipfile.ZipFile(str(destination) + '.zip', 'x', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(destination.rglob('*')):
            if path.is_file():
                archive.write(path, path.relative_to(destination))
    temporary = destination.parent / ('latest.' + uuid.uuid4().hex[:8] + '.tmp')
    write_json(temporary, {'run_id': destination.name, 'path': str(destination)})
    temporary.replace(destination.parent / 'latest.json')
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    create = commands.add_parser('run')
    create.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    create.add_argument('--bank', type=Path)
    create.add_argument('--dea', type=Path)
    create.add_argument('--output', type=Path)
    check = commands.add_parser('verify')
    check.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'verify':
        value = verify(args.run)
    else:
        path = run(args.config, args.bank, args.dea, args.output)
        value = {'path': str(path), **verify(path)}
    print(__import__('json').dumps(value, ensure_ascii=False))


if __name__ == '__main__':
    main()
