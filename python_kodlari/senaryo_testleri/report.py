"""Compact reports; full native model evidence stays in each isolated case."""
from pathlib import Path
import json
import zipfile


def report_run(out):
    out=Path(out);r=json.loads((out/'report.json').read_text());m=r['manifest']
    lines=['# Çoklu veri senaryosu testleri','',f"Profil: {m['profile']}. {m['case_count']} senaryo; {m['behavior_pass_count']} beklenen davranış; {m['completed_pipeline_count']} tam pipeline; {m['quality_stop_count']} kalite duruşu; {m['input_rejected_count']} veri reddi.",'']
    lines+=r['notes']+['','| Senaryo | Şube | Pipeline sonucu | Davranış kontrolü | Kalite sonucu | Sonraki adım / neden |','|---|---:|---|---|---|---|']
    for c in r['results']:lines.append(f"| {c['case_id']} | {c['branch_count']} | {c['pipeline_status']} | {c['behavior_passed']} | {c['quality_status']} | {c['reason'] or '—'} |")
    lines+=['','Ana koşular ve işaretçileri değiştirilmez. Şubeler koşulları geçirmek için elenmez. Geçersiz verinin gerekçeyle reddedilmesi beklenen davranıştır; başarılı model seçimi anlamına gelmez. Tam çalışma kayıtları cases/ altındadır. Özette olmayan aşamaların çalıştırıldığı iddia edilmez.','',
            'Ölçek koşusunda 900 şube için önceden beyan edilen 20/30 toplam küme tasarımı kullanılır. Teknik profil sınırlı aday/tekrar sayısıyla çalışır; full profili ana arama ayarlarını kullanır. Kalite eşikleri iki profilde de korunur.']
    (out/'SONUCLAR.md').write_text('\n'.join(lines)+'\n')
    # This is deliberately a summary/code bundle, not a claim to contain all
    # saved native bundles. Full cases are retained locally and reproducible.
    with zipfile.ZipFile(out.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as z:
        for name in ['report.json','manifest.json','settings.json','base_policies.json','results.json','results.csv','metamorphic_checks.json','protected_main_runs.json','SONUCLAR.md']:
            z.write(out/name,name)
        for p in (out/'code').rglob('*.py'):z.write(p,p.relative_to(out))
        z.writestr('PAKET_BILGISI.txt','Özet ve kaynak kod paketidir. Tam yerel model klasörleri dahil değildir. Yerel verify komutu tam çalışma klasörünü gerektirir. Yeniden çalıştırma projenin veri/config kaynaklarıyla yapılır. Gerçek veri doğrulaması değildir.\n')
