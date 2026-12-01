"""Human-readable definitions and policy limits, kept next to the exact records."""
from pathlib import Path


def write_report(out, config, base, decision, candidates, review):
    out = Path(out)
    development = decision['provisional']
    peer_rule = ('Geliştirme modunda emsal sınır aşımı uyarıdır; yöntem seçimini ve geliştirme akışını engellemez.'
                 if development else 'Doğrulama modunda emsal sınır aşımı zorunlu koşul ihlalidir; yöntem seçimini engeller.')
    lines = ['# Ortak verimlilik yöntemi seçimi', '',
             'Aynı kaynak, onaylı küme atamaları, girdi/çıktılar ve bütün şubeler kullanılır. Tek yöntem/parametre bütün göstergeler ve kümeler için ortaktır.', '',
             '| Aday | Bu politikada uygun | Tanısal puan | Eleme nedeni | Uyarı |', '|---|---|---:|---|---|']
    for c in candidates:
        score = f'{c["score"]:.6f}' if c['score'] is not None else '—'
        lines.append(f'| {c["spec"]["label"]} | {c["qualified"]} | {score} | {"; ".join(c["reasons"]) or "—"} | {"; ".join(c["warnings"]) or "—"} |')
    winner = decision['selected']
    lines += ['', ('Geçici geliştirme seçimi: ' if development else 'Seçim: ')+(winner['label'] if winner else 'İNCELEME GEREKLİ — uygun yöntem yok')+'.',
              peer_rule,
              f"Emsal inceleme sınırı: her doğrulama küme/ayında en büyük mutlak skor değişimi <= {config['review_thresholds']['peer_score_max']:g}.",
              'Gerçek kullanım için doğrulanmış değildir. Kapsam, eksiksiz tanı kanıtı ve çözüm geçerliliği her modda zorunludur. Şube atamaları ve tam kapsam korunur.',
              'Puan doğruluk yüzdesi veya gerçek verimliliğin istatistiksel kanıtı değildir. Yüksek ortalama verimlilik puana girmez.',
              'Ağırlıklar ve eleme kuralları config.json içindeki pilot politikadır; otomatik sistem bu tanıma göre karar verir.', '',
              'Ham skor inceleme işaretleri: '+str(sum(r['local_review'] or r['peer_review'] for r in review))+' aday/küme/ay kaydı.',
              f"Yerel ham skor p95 inceleme sınırı {config['review_thresholds']['local_score_p95']:g}; emsal ham skor sınırı {config['review_thresholds']['peer_score_max']:g}. Mod: {decision['usage_mode']}.",
              'Projeksiyonlar bütçe hedefi veya gelecek ay tahmini değildir. Hedef dağıtımı çalıştırılmaz.']
    (out/'SONUCLAR.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    text = f'''# Verimlilik yöntemleri ve ortak seçim protokolü

## Kapsam

Doğrulanmış ana kümeleme modelleri ve aynı ayın küme atamaları dondurulmuştur. Hiçbir şube, yöntemlerin kapsamını iyileştirmek için çıkarılmaz. Küme boyutları DEA kapsam sözleşmesinin alt sınırını sağlamalıdır; eksik ay/küme/şube varsa çalışma durur. Girdi/çıktı tanımları base_config.json sözlüğünden gelir. Girdi rolleri önem skorundan türetilmez. Aynı tek yöntem ve Order-m seçilirse aynı m, bütün göstergelerde ve kümelerde kullanılır.

## Modeller

CCR/CRS: max phi, X lambda <= x0, Y lambda >= phi y0, lambda >= 0. BCC/VRS ek olarak sum(lambda)=1 kullanır. İki modelde de skor 1/phi; ortak radyal optimum sabitlenerek normalize boşlukları maksimize eden ikinci LP çözülür. BCC için ikinci aşamada da VRS koşulu korunur.

Doğrudan çıktı odaklı SBM/CRS: max tau = 1 + mean_r(s_r^+/y_r0), X lambda + s^- = x0, Y lambda - s^+ = y0; negatif olmayan değişkenler. Skor 1/tau. Bu amaç, ürünlerin ortalama oransal genişlemesidir; ortak radyal phi değildir. İkinci aşamalı CCR zaten boşlukları raporlar; SBM bu boşlukları doğrudan skora katar. Bütün çıktılar her şubede pozitif olmalıdır. Bir sıfır varsa yöntem aday olarak kullanılamaz; şube atılmaz, yapay epsilon konulmaz.

Order-m, koşullu FDH kısmi sınırıdır; örneklemden tekrar tekrar CCR çözme yaklaşımı değildir. Hedef şube için girdileri x0'ı aşmayan emsaller alınır. Her emsalin radyal oranı r_j = min_{{r:y_r0>0}}(y_jr/y_r0). Bu havuzdan yerine koyarak m bağımsız çekimde max(r_j)'nin ampirik beklenen değeri bulunur. Sıralı oranlar r_(j), havuz boyutu N ise E[max] = sum_j r_(j) [(j/N)^m-((j-1)/N)^m]. Eşit oranların olasılıkları eşit paylaştırılır. Monte Carlo yaklaşımı yerine bu sonlu ampirik dağılımın tam beklentisi hesaplanır. m çekim büyüklüğüdür; gerçek emsal sayısı veya zaman penceresi değildir.

Order-m skoru 1/E[max]; skor 1'i aşabilir, kısmi sınır projeksiyonu gerçekleşmenin altında kalabilir. Bu değerler kırpılmaz ve pozitif büyüme hedefi diye sunulmaz. Olasılık ağırlıkları DEA lambda katsayıları değildir. Koşullu havuz sayısı ayrıca raporlanır; bütün kümeler yeterli olsa bile küçük koşullu havuzlar bulunabilir. Her hedef şube değerlendirilir, kaynak şube evreni değişmez.

## Zaman ayrımı

Referans sonrası seçim ayları {config['validation_periods']}. Ayrı tarihsel kontrol {config['evaluation_periods']}. Karar dosyası ve SHA256 değeri değerlendirme ayı hazırlanıp çözülmeden önce yazılır. Değerlendirme başarısızsa başka yöntem o aya bakılarak seçilmez; aktivasyon engellenir. Bütün bu sentetik aylar daha önce incelendi; dokunulmamış test veya geleceğe dönük doğruluk iddiası yoktur.

## Tanısal ölçüler

Her küme ayrı değerlendirilir. Küme ağırlıkları eşit, seçim aylarının ağırlıkları eşittir. Ham verimliliklerin tanımları farklı olduğundan yöntemler ortalama skor seviyesine göre karşılaştırılmaz. Skorlar {config['score_rounding_decimals']} ondalığa yuvarlanır, eşitlere ortalama sıra verilir ve sıra (rank-1)/(n-1) ile [0,1]'e getirilir.

1. Aylık kararlılık: yalnız aynı kümede kalan ve ölçülen girdi/çıktı profili en fazla %{config['stable_profile_relative_change']*100:g} değişen şubelerde ortalama mutlak sıra değişiminin 1 eksiği. Her kümede yeterli gözlem gerekir. Gerçek profil değişimi verimsizlik diye cezalandırılmaz; bu filtre ölçülmeyen bütün değişkenleri kontrol etmez.
2. Yerel kararlılık: aynı alanlara aynı rassal değişimler verilerek {config['perturbation_repeats']} kez ±%{config['relative_perturbation']*100:g} stres uygulanır. Mutlak sıra değişiminin p95 değerinin 1 eksiği kullanılır.
3. Emsal kararlılığı: her şube sırasıyla emsal kümesinden çıkarılır ve kalan bütün şubeler değerlendirilir. Önceki sıralar da aynı kalan şubelerde yeniden hesaplanır. En büyük mutlak sıra değişiminin 1 eksiği kullanılır. Gerçek şube listesi değiştirilmez; bu yalnız tanı deneyidir. CCR/BCC/SBM'de çıkarılan sütunun kayıtlı optimal ağırlığı sıfırsa aynı optimumun geçerli kaldığı doğrulanarak tekrar LP çözümü atlanır. Order-m'de bu kısayol kullanılmaz.
4. Ayırt etme: en büyük eşit-skor grubunun payının 1 eksiği. En az {config['minimum_unique_scores_per_cluster']} farklı skor, en büyük eşit grup payı en çok {config['maximum_tie_share_per_cluster']:.2f}, her kümede en az {config['minimum_temporal_pairs_per_cluster']} kararlı profil geçişi aranır. Bunlar politika tercihleridir; evrensel örneklem yeterliliği kanıtı değildir. Gerçekte bütün birimler eşit etkinse bu politika tahsis için ayırt edici yöntem bulamayabilir.

## Ortak pipeline ve kullanım politikası

Kullanım modu: {decision['usage_mode']}. {peer_rule} Sadece bu sentetik veri setinin eşiği geçmesi için model, küme sayısı veya eşik özel olarak ayarlanmaz. Amaç farklı veriler üzerinde aynı yapılandırılabilir pipeline ile yeniden öğrenme ve doğrulamadır; her veri setinde aynı kazananın çıkması beklenmez.

Her doğrulama ayındaki her kümede bütün emsal çıkarma senaryoları ve kalan bütün şubeler üzerinde max(abs(sonraki_skor - başlangıç_skoru)) ölçülür; inceleme sınırı {config['review_thresholds']['peer_score_max']:g} ve sınır dahildir. Bu, mutlak skor farkıdır; göreli yüzde değildir. Geliştirme modunda sınırı aşan kaydın passed=false değeri korunur; aday warnings listesinde bildirilir. Ölçümler ve emsal sıra kararlılığına verilen puan ağırlığı değiştirilmez. Eksik veya sonlu olmayan kanıt her modda engelleyicidir. Eşik config.json içindeki review_thresholds.peer_score_max alanından gelir. peer_sensitivity_gate.csv/json her küme/ayın ölçümünü, sınırını, geçti/kaldı değerini ve engelleyici/uyarı politikasını kaydeder.

Puan ağırlıkları: {config['weights']}. Yalnız bu modun bütün zorunlu koşullarını sağlayan adaylar puanla sıralanır. Mevcut yöntem hâlâ uygunsa {config['minimum_gain']} puanlık fark olmadan değiştirilmez. Eşitlikte aday kodu kullanılır. Geliştirme seçimi status=development_selected, provisional=true, validated_for_real_use=false ile kaydedilir. active=true yalnız mevcut politika ve tam kapsamla yerel hesapların hazır olmasıdır; gerçek kullanıma onay anlamına gelmez. Gerçek veri, temsil edici dönemler ve şube yapıları üzerinde ayrıca doğrulama gerekir. Doğrulama modunda emsal sınır aşımı puanla telafi edilemez. Hiçbir aday zorunlu koşulları sağlamazsa status=review_required, selected=null ve active=false olur; önceki yönteme otomatik dönülmez, ana sonuç dosyaları başlıklarıyla boş yazılır. Şubeler onaylı kümelerinde kalır. Kümeleme kalite koşulları bu ayarla değişmez.

Kararlı sıralama, ekonomik doğruluk veya doğru hedef dağıtımı kanıtı değildir. Bu puanlar birbiriyle ilişkili olabilir; birleşik puan istatistiksel test değildir. Yerel ham skor p95 sınırı {config['review_thresholds']['local_score_p95']:g} inceleme işareti olarak kalır. Ham skor ölçekleri yöntemler arasında aynı anlamı taşımaz; ortak mutlak sınır pilot politikasıdır, istatistiksel anlamlılık testi değildir.

## Doğrulama ve çıktı

Her şube/ay/modelin optimumu bağımsız LP veya Order-m için kuyruk toplamı eşitliğiyle yeniden kontrol edilir. CCR/BCC ikinci aşama optimumları ayrı lambda LP'siyle doğrulanır. Projeksiyonlar, küme dışından emsal alınmaması, kaynak dönüşümleri ve bütün şube kapsamı kontrol edilir. Her küme/yöntem/ay için ilk rassal deneme ve en büyük etkiye sahip emsal çıkarma örneği bağımsız formülasyonla doğrulanır; diğer denemelerin özetleri kayıtlarından yeniden hesaplanır. Her stres LP'sinin bağımsız yeniden çözümü iddia edilmez. Birim ölçekleme kontrolü de yapılır.

selected_scores/potentials/peers seçilen tek yöntemindir; usage_mode, provisional ve validated_for_real_use alanları dışa aktarımlarda da korunur. candidate_scores.csv karar ölçülerini ve uyarıları, case_index.json bütün aylık sonuçların konumunu, review_flags.csv inceleme işaretlerini, local_stress/peer_removal/temporal kayıtları tanı deneylerini içerir. Eski CCR ve müşteri/personel kontrolleri tarihsel veya ayrı başlangıç kıyası olarak korunur; yeni yöntemin girdi deneyi gibi yeniden adlandırılmaz.

Şube hedef dağıtımı bu aşamanın dışında kalır. Özellikle Order-m'nin negatif sınır farkları doğrudan banka büyüme bütçesine çevrilmez. Skorlar kendi emsal kümesi içinde göreli ölçülerdir; farklı kümeler arasında tek banka başarı sırası değildir.
'''
    (out/'METODOLOJI.md').write_text(text, encoding='utf-8')
