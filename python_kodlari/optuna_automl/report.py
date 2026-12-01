"""Measured Optuna reports and a portable native-model archive."""
from pathlib import Path
import zipfile
from .runner import read
from .models import NAMES


def report_run(directory):
    out = Path(directory); manifest = read(out / 'manifest.json'); decision = read(out / 'ortak_model_secimi.json')
    if not manifest['checks'] or not all(manifest['checks'].values()): raise ValueError('Verified output is required')
    lines = ['# Optuna — bütün göstergelerde tek algoritma', '', '**Ortak algoritma: ' + NAMES[decision['selected_learner']] + '.**', '',
             f"Altı çalışma, {manifest['trial_count']} tamamlanmış deneme. Üç algoritma bütün hücrelerde en az bir kez denenmiştir.", '',
             '| Algoritma | Doğrulama ortalama WAPE |', '| --- | ---: |']
    lines += [f"| {NAMES[r['learner']]} | %{r['mean_indicator_wape'] * 100:.4f} |" for r in decision['algorithm_scores']]
    lines += ['', 'Seçim yalnızca doğrulamada yapıldı. Ekim–Aralık 2026 daha önce incelenmiş tarihsel testtir.',
              'Gerçek banka başarısı veya FLAML’den daha iyi performans iddiası değildir. 30 native model paketi yeniden yüklenerek doğrulandı.']
    (out / 'SONUCLAR.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    method = '''# Optuna AutoML metodolojisi

Her gösterge × coğrafi grup için ayrı, TPE örnekleyicili Optuna çalışması yapılır.
LightGBM, Random Forest ve CatBoost native API’leri kullanılır; FLAML gerekmez.
Her algoritma bir başlangıç denemesiyle kapsanır. İlk üç tamamlanmış deneme
zorunludur; ardından kalan deneme sayısı ve hücre başına yumuşak süre bütçesi
uygulanır. Devam eden fit bütçe dolduğunda kesilmez. Süre ve deneme sayıları kaydedilir.

Her hücrede algoritma + ona bağlı hiperparametreler aranır. WAPE ile MAE,
sabit hücrede aynı sıralamayı verir. Her ailede en iyi doğrulama denemesi korunur.
Önce iki coğrafi grubun hataları ve gerçekleri birleştirilerek gösterge WAPE’si
hesaplanır; sonra üç gösterge eşit ağırlıkla ortalanır. En düşük değerli tek aile
bütün gösterge/gruplarda kullanılır. Parametre ve fitler hücre bazında ayrıdır.
Referanslar seçime giremez; ürün bazında farklı algoritma yönlendirmesi yoktur.

49 alanlı V4 hareket görünümü ve mevcut ay sonu stoku üzerine bakiye farkı
modellemesi korunur. Kategoriler ve sayısal medyanlar yalnızca ilgili fitin
eğitim verisinden öğrenilir. Random Forest kategorilerde kodlama, diğer iki
algoritma native kategorik alanlar kullanır. Sonuçlar sıfırın altında kesilir.

TRAIN / VALIDATION tarih sıralıdır. Aile seçimi tamamlanmadan TEST etiketleri
açılmaz. Seçimden sonra değerlendirme modeli TRAIN+VALIDATION, Ocak tahmin
modeli TRAIN+VALIDATION+TEST ile yeniden eğitilir. TEST daha önce incelenmiş
tarihsel kontroldür; el değmemiş test olarak sunulmaz.

Ay sonunu koru, son ay ortalamasını koru ve TRAIN ortalaması referansları
yalnızca karşılaştırmadır. Stok tahmininin yapısal feature selection, kümeleme
ve DEA aşamalarından ayrı amacı vardır. Hedef dağıtımı yapılmaz.

30 native paket, bütün tahminler, WAPE/MAE/RMSE/R²/toplam sapması, zaman
sınırları, en iyi denemeler ve ortak aile seçimi bağımsız yeniden hesaplanır.
'''
    (out / 'METODOLOJI.md').write_text(method, encoding='utf-8')
    archive = out.parent / (out.name + '.zip')
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as package:
        for path in sorted(out.rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts: package.write(path, path.relative_to(out))
    with zipfile.ZipFile(archive) as package:
        if package.testzip() is not None: raise ValueError('Optuna package corrupted')
    return archive
