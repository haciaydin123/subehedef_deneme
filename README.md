# Şube hedef dağıtım çalışması

Veri çekme için güncel sıra [Oracle kaynaklı orijinal akış](notebooks/orijinal_akis/00_baslangic.ipynb)
altındadır: demografi → çalışan → ara kaynaklar → ana matris → grid. Oracle
bağlantı/DataFrame arayüzü ve yerel kaynak sürümleme hazırdır; gerçek SELECT
sorguları ayrıca eşleştirilecektir. Yeni kırılımlı DEA/dağıtım bağlayıcısı henüz
uygulanmadı. Ayrıntılar [Jupyter rehberinde](notebooks/README.md).

Bireysel bankacılık için sentetik verilerle geliştirilen model ve metodoloji
prototipi. AutoML için Optuna, kümeleme için native `kmedoids.pam` kullanılır. Müşteri yapısına göre değişken seçimi, şube kümeleme yöntemlerinin
karşılaştırılması, ortak model seçimi ve küme içi DEA verimlilik analizi içerir.
Banka üst toplam hedefleri gerçekleşen aylık ortalamadan hesaplanır. Şube hedefleri
pozitif DEA ürün farkının %50'si eklenerek ve gerektiğinde yalnız yukarı ölçeklenerek dağıtılır.

Üç gösterge aylık ortalama TL vadesiz mevduat, TL vadeli mevduat ve kredi
bakiyesidir. İstanbul, Ankara ve İzmir bir coğrafi grup; diğer iller ikinci
gruptur. Pilot yalnız bireyseldir; ticari eklenmez. Güncel kümeleme
**il ayrımı × HP × GST × GST2 bazında bağımsızdır**. Tek ortak
yöntem ailesi seçilir; değişken seti, küme sayısı ve atamalar kırılım bazında belirlenir.

## Jupyter ile çalıştırma

**[00_baslangic.ipynb](notebooks/00_baslangic.ipynb)** ile başlayın. Güncel kırılımlı
akış **[10_hp_gst_gst2_kumeleme.ipynb](notebooks/10_hp_gst_gst2_kumeleme.ipynb)** içindedir. On bir notebook;
veri hazırlama, model karşılaştırma / Optuna, dinamik değişken seçimi, kümeleme,
DEA, yeni ay, senaryo testleri, banka üst hedefi ve şube paylaştırmasını açıklamalı hücrelerle sunar. İlk çalıştırmada hazır
sonuçlar incelenir; eğitimler ayar hücrelerinden açılır ve `outputs/jupyter/`
altına kaydedilir. Mevcut `.py` modülleri hesaplama kaynağı olarak korunur.

```bash
python -m pip install -r python_kodlari/requirements_jupyter.txt
python -m jupyter lab notebooks/00_baslangic.ipynb
```

Ayrıntılar ve kernel seçimi: [Jupyter rehberi](notebooks/README.md).

## Dashboard'u açma

Python 3 ve tarayıcı yeterlidir; dashboard modeli yeniden eğitmez. İndirme
arşivleri Git LFS ile saklanır. Klonlamadan önce Git LFS kurulu olmalıdır:

```bash
git lfs install
git clone https://github.com/haciaydin123/subehedef_deneme.git
cd subehedef_deneme
git lfs pull
python3 -m http.server 8765 --bind 127.0.0.1 --directory model_dashboard/dist
```

Tarayıcıdan <http://127.0.0.1:8765/> adresini açın. `dist/index.html` dosyası
doğrudan da açılabilir. GitHub'ın “Download ZIP” çıktısı LFS arşivlerini
içermeyebilir; indirme paketleri için `git lfs pull` kullanın.

## Güncel kapsam ve önceki sonuçlar

Kaynak uzun panel önce il ayrımı × HP × GST × GST2 kırılımlarına ayrılır; her kırılımda kendi
ürün geçmişiyle değişken seçimi ve tam grid yapılır. Mevcut kalite koşullarıyla
bütün kırılımlarda uygun senaryosu bulunan tek yöntem ailesi ortak seçilebilir.
Şube/kırılım elenmez; uygun ortak yöntem yoksa inceleme gereği raporlanır.
Örnek kaynak 26 ayda 62.400 satırdır. İki coğrafya, iki HP ve altı alt ürünle
24 bağımsız arama hücresi oluşur; hücreler 80 veya 120 şube içerir. Son ayda
200 fiziksel şubenin toplam 2.400 şube–ürün kaydı korunur. Sorgu sonucu
DataFrame doğrudan kabul edilir. [Metodoloji ve veri sözleşmesi](python_kodlari/kirilimli_kumeleme/README.md).

**Aşağıdaki Gower/DEA/hedef sonuçları önceki toplam-şube kapsamının tarihsel
kayıtlarıdır. Yeni kırılımlı kümeleme için DEA ve hedef dağıtımı henüz hesaplanmadı.**
Önceki HP/GST/GST2 tam koşusunun 12/12 sonucu da iki coğrafyanın parametrelerini
birlikte seçen sürüm 1'e aittir; bağımsız coğrafya seçiminin doğrulaması sayılmaz.
Dashboard bu geliştirmede yenilenmedi; güncel akış Jupyter 10 üzerinden izlenir.

Her coğrafi grupta Ekim–Kasım 2026 doğrulama dönemi ortalama silhouette değeri
için **0,10** pilot alt sınırı aranır. Genişletilmiş grid dört alan setini, toplam
4–8 kümeyi ve bütün kapasiteye uygun coğrafi dağılımları karşılaştırır: mevcut
200 şubede 56 senaryo / iki yöntemle 112 aday. Ana karar ve kapsam kanıtı dashboard
**Ana model seçimi** ekranındadır. Son koşuda 2 uygun aday içinden **Gower + K-Medoids**,
%25 alan seti (6 alan) ve toplam **4 küme** seçildi: her coğrafi grupta 2 küme.
Bütün kayıtlı aylarda 200/200 şube kapsandı; en küçük küme 19 şubedir.
Dört kümede CCR, BCC, çıktı odaklı SBM ve Order-m (m=5,10,20) karşılaştırıldı.
Varsayılan geliştirme modunda **çıktı odaklı SBM / CRS** geçici ortak yöntem
olarak seçilir. Emsal hassasiyeti sınır aşımı uyarı olarak raporlanır; altı adayın
ölçülen sınır ihlalleri gizlenmez. 200/200 şubenin dört kümedeki atamaları korunur.
Bu seçim gerçek kullanım için doğrulanmış değildir. Puan doğruluk yüzdesi değildir;
ortalama verimlilik seçim ölçütü değildir. Aynı ölçümler `validation` modunda
engelleyicidir. [Ortak pipeline çalışma ilkeleri](AGENTS.md).
CCR başlangıç kıyası ve CCR müşteri/personel kontrolleri ayrı görünümde korunur.
Çözücü SciPy / HiGHS’tır; Order-m ampirik beklentisi doğrudan hesaplanır.
Skorlar küme içinde görelidir. Şube hedef dağıtımı kullanıcı tarafından kabul edilen %50 yaklaşma ve yalnız yukarı ölçekleme politikasıyla hesaplanır.

Tam şube kapsamı zorunludur. Küme boyutları ana DEA ve tanımlı ek girdi
senaryolarına birlikte yeterli olmalıdır; mevcut ortak alt sınır 15 şubedir.
Eksik atama veya küçük küme varsa şube elemek yerine işlem durur.

0,10 ayarlanabilir bir pilot politika değeridir. Sentetik sonuçlar gerçek
banka performansı olarak yorumlanmaz. Aralık 2026 daha önce incelenmiş bir
tarihsel kontrol dönemidir; dokunulmamış test değildir.

## Kod ve örnek veri

- `python_kodlari/`: Python komutları, model modülleri, testler ve ayarlar.
- `notebooks/`: Jupyter `.ipynb` dosyaları ve ortak çalışma yardımcıları.
- `model_dashboard/dist/`: hazır HTML/CSS/JavaScript dashboard ve sonuç anlık görüntüsü.
- `model_dashboard/dist/downloads/`: raporlar, sözlükler ve Git LFS model arşivleri.
- `outputs/banka_test_verisi_v4/`: 200 şube × 26 aylık sentetik şube girdisi,
  şube/bölge tanımları, stok mutabakatı, veri manifesti ve örnek banka hedefleri.

Sanal ortamlar, önbellekler, müşteri düzeyindeki büyük ara tablolar ve bütün
tarihsel koşu klasörleri Git'e alınmaz. Hazır dashboard, Python eğitim ortamı
kurmadan incelenebilir. Kaynak veriden bütün tarihsel deneyleri yeniden üretmek
için ilgili veri ve model paketleri ayrıca gereklidir.

Python modelleri için önerilen ortam Python 3.12'dir:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r python_kodlari/requirements_kumeleme.txt
```

macOS'ta LightGBM için `libomp` gerekebilir. Şube düzeyindeki örnek girdiyle
güncel kırılımlı kümeleme çalıştırılabilir:

```bash
python python_kodlari/hp_gst_gst2_kumeleme.py run --input outputs/hp_gst_gst2_ornek/panel.csv --profile full
python python_kodlari/hp_gst_gst2_kumeleme.py verify --run KOSU_KLASORU
```

Önceki toplam-şube akışının yeniden üretim komutları:

```bash
python python_kodlari/dinamik_feature_selection.py run --config python_kodlari/ayarlar/dinamik_v4.json
python python_kodlari/kumeleme_karsilastir.py run --config python_kodlari/ayarlar/kumeleme.json
python python_kodlari/otomatik_kumeleme.py select --config python_kodlari/ayarlar/otomatik_kumeleme.json
python python_kodlari/kumeleme_inceleme.py run
python python_kodlari/otomatik_dea.py run --config python_kodlari/ayarlar/dea_karsilastirma.json
```

Son aşama uygun aday bulamazsa durmak beklenen davranıştır. DEA ancak doğrulanmış
ve uygun bir ana model varsa başlatılır. Dashboard'un veri hazırlama betiği bütün
tarihsel kaynak koşuları bekler; yalnızca örnek panelle çalıştırmak yerine
repodaki hazır anlık görüntü kullanılabilir.

## Kontroller

Dashboard kontrolü Node.js ile çalışır; harici npm paketi gerekmez. Önce LFS
dosyalarının indirildiğinden emin olun:

```bash
node model_dashboard/scripts/verify.mjs
PYTHONPATH=python_kodlari python -m unittest discover -s python_kodlari/tests -p 'test_kumeleme_secimi.py'
PYTHONPATH=python_kodlari python -m unittest discover -s python_kodlari/tests -p 'test_full_branch_coverage.py'
```

Ayrıntılı komutlar ve metodoloji için [Python rehberi](python_kodlari/README.md)
ve [dashboard rehberine](model_dashboard/README.md) bakın.

## Alan ve eşik incelemesi

Notebook 04 ve Ana model seçimi ekranı alan ailelerinin dağılımını, tam Gower mesafesinde katkılarını, bölgesel eşik duyarlılığını ve rastgele etiket referansını gösterir. İnceleme aktif kararı ve 0,10 eşiğini değiştirmez; yalnız referans/doğrulama aylarını kullanır. İş açısından emsal uygunluğu ve yeni dönem davranışı ayrıca değerlendirilmelidir.

## Otomatik verimlilik yöntemi seçimi

Jupyter 05 ve dashboard Verimlilik ekranı altı adayı aynı kaynak ve şube evreniyle karşılaştırır. Pilot puan %35 aylık sıra kararlılığı, %25 yerel sıra kararlılığı, %25 emsal sıra kararlılığı ve %15 ayırt etmedir. Kümeler ve seçim ayları eşit ağırlıklıdır. Parametreler `python_kodlari/ayarlar/dea_karsilastirma.json` içindedir. Ortalama skor, değerlendirme ayı ve büyüme bütçesi seçim puanına girmez. Karar değerlendirme ayı hesaplanmadan önce dondurulur. Order-m skorları 1’i aşabilir; negatif sınır farkları kırpılmaz. Bu seçim ekonomik doğruluk veya geleceğe dönük başarı kanıtı değildir. [Matematik ve kullanım](python_kodlari/verimlilik_secimi/README.md).

Kullanım politikası `usage_mode` ile seçilir. Varsayılan `development` modunda emsal hassasiyeti sınır aşımı uyarıdır; yöntem seçimi ve geliştirme akışı devam eder. Geçici seçim `development_selected`, `provisional=true`, `validated_for_real_use=false` ile kaydedilir. Ölçülen başarısız kontroller ve emsal kararlılığının puan ağırlığı korunur. `validation` modunda aynı sınır aşımı yöntemi eler; uygun aday kalmazsa `review_required` olur. Sınır `review_thresholds.peer_score_max` alanındadır (0,10 mutlak skor farkı; göreli yüzde değildir). Tam şube kapsamı, eksiksiz tanı kanıtı ve matematiksel geçerlilik her iki modda da zorunludur. `active=true` yalnız yerel hesapların mevcut politika altında hazır olduğunu belirtir; gerçek kullanıma onay değildir. Gerçek veride ayrıca doğrulama gerekir. Kümeleme kalite koşulları değişmez. `peer_sensitivity_gate.csv/json` ölçümleri ve uyarı/engelleme politikasını birlikte kaydeder. Ortak pipeline ilkeleri proje kökündeki `AGENTS.md` dosyasındadır.

Çoklu veri senaryosu testleri `python python_kodlari/senaryo_karsilastir.py run` ile başlatılır. 16 önceden tanımlı koşu ortak `ortak_pipeline.py` üzerinden aynı model modüllerini kullanır. Geçerli veride yeniden eğitim yapılır; beklenen davranış ile model kalite sonucu ayrı raporlanır. Ana model koşuları korunur. Jupyter 07 ve dashboard Senaryo testleri ekranı sonuçları gösterir. Teknik profil sınırlı hesap bütçesidir; gerçek veri doğrulaması değildir. Tam kapsam ve kalite eşikleri korunur. Ayrıntılar `python_kodlari/senaryo_testleri/README.md` dosyasındadır.
