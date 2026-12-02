# Oracle ile orijinal iş sırasına göre kullanım

**Güncel başlangıç:** [orijinal_akis/00_baslangic.ipynb](orijinal_akis/00_baslangic.ipynb).
Yeni veri çekme akışı aynı klasördeki açıklamalı notebooklara ayrıldı:

| Sıra | Notebook | İş |
| --- | --- | --- |
| 00 | Başlangıç | Dönem, dondurulmuş sorgu/ayar/kod ve yeni çalışma |
| 01 | Demografik | Gerçek HP kitlesinin müşteri özetini sorgudan al |
| 02 | Çalışan | Çalışan/görev kapasitesi özetini sorgudan al |
| 04 | Dönemsellik | Bağımsız ürün/dönem incelemesi; ana matrisi beslemez |
| 05a | Ara kaynaklar | Gerçekleşme, memzuç, KKB, maaş, rekabet ve bağımsız evrenleri al |
| 05b | Ana matris | Kaynakları çoğalmadan birleştir; tam şube/ürün kapsamı ve banka toplamını doğrula |
| 06 | Grid search | Birleşmiş matrisi mevcut bağımsız hücre seçimi/kümelemesine ver |
| 07 | DEA hazırlığı | Yeni kırılımlı DEA bağlayıcısının eksik olduğunu ve önkoşulları gösterir |
| 07buçuk | Hedef hazırlığı | Yeni DEA/dağıtım bağlantısının eksik olduğunu gösterir |

01/02/05a sorguları bankanın mevcut SELECT'lerinden uyarlanacaktır. Dosyalar
`python_kodlari/sorgular/orijinal_akis/` altındadır; halen **doldurulmamış şablondur**.
Tablo, kolon ve join bilgileri tahmin edilmedi. Sürücü mevcut `oracledb` veya
`cx_Oracle` bağlantısını kullanır; bağlantı/kimlik bilgisi dosyaya yazılmaz.
Yeni oracledb kurulumu gereken ortam için `requirements_oracle.txt` ayrıdır.

Sorgularda Oracle `:baslangic_tarihi` / `:bitis_tarihi_haric` bind değerleri
kullanılır; tarih/değerler SQL'e formatlanmaz. NUMBER alanları cursor'a özel
Decimal işleyicisiyle alınır. Kaynak SELECT'ini önceden çalıştırdıysanız aynı
DataFrame arayüzü kullanılabilir. Sürücünün bind/Decimal davranışları:
[Oracle resmi belgesi](https://python-oracledb.readthedocs.io/en/stable/user_guide/sql_execution.html).
Canlı banka bağlantısı/sorgusu bu geliştirmede denenmedi.

Kaynak sözleşmeleri `ayarlar/orijinal_veri_akisi.json` içindedir. Her kaynak için
anahtarlar, alan eşleştirmesi, bağlantı takma adı ve açık enabled durumu bulunur.
Demografi varsayılan şube × ay × HP; çalışan şube × ay; gerçekleşme şube × ay × HP × GST × GST2'dir.
Bankanın eski segment satırlarını bu özet düzeylerine getirirken sayım/toplam ile
oran/ortalamaların doğru ağırlıklandırılması sorguda netleştirilecektir; adaptör
bu işlemi sessizce yapmaz. Bireysel kapsam her kaynakta doğrulanır.

`sube_evreni`, `urun_evreni` ve `banka_kontrol` bağımsız sorgulardır. Kayıp bir
ürünü/şubeyi gözlenen verinin kendisinden türetip gizlemeyin. Bütün kaynaklar talep
edilen aylara ilişkin kesit sunmalıdır. Gerçek sıfırlar kaynakta açık satırla gelir.
Join anahtarları tekildir; çoğalma, eksik/fazla anahtar, karma iş birimi ve banka
mutabakatı hataları kesin duruştur. 0,01 TL mutabakat toleransı açık politika
parametresidir; müşteri/şube çıkarmaya izin vermez.

Her çalışma ve yeniden çekim benzersiz klasöre kaydedilir. Üst kaynak yenilenince
bağlı eski matris/grid tarihsel olur; yeni hesapta kullanılması engellenir.
Kod, sorgu, ayar ve veri hash'leri aynı çalışma kaydındadır. 05a'da bankaya DDL
veya drop/create gönderilmez; ara çıktılar yerelde sürümlenir.

**Model tercihlerimiz korunur:** yalnız bireysel, bağımsız il × HP × GST × GST2,
ortak yöntem ailesi, mevcut kalite eşikleri ve %50 / yalnız yukarı hedef politikası.
07 ve 07buçuk için yeni kırılımlı hesaplayıcı henüz bağlanmadı; eski DEA/hedefler
bu akışın sonucu değildir. Bu düzenleme veri alma–ana matris–grid girişini hazırlar.

Aşağıdaki eski rehber, önceden hazırlanmış bir panelden çalışan kısa giriş ve
önceki toplam-şube deneylerini açıklar. Yeni veri çekme için yukarıdaki sırayı kullanın.

---

# Jupyter ile adım adım entegrasyon

Bu teslim notebooklar, çağırdıkları ortak Python modülleri, JSON ayarları ve
bağımlılık dosyalarıdır. Yeni veri, eğitilmiş model, hazır sonuç veya dashboard
bu teslimle gönderilmez. İş hesapları `python_kodlari/` içinde tek yerde kalır.
Notebooklar bu hesapların girdi, ayar, çalıştırma ve sonuç inceleme arayüzüdür.

## Başlangıç

Proje kökünde aşağıdaki komutları kendi Jupyter ortamınızda çalıştırın:

```bash
python -m pip install -r python_kodlari/requirements_jupyter.txt
python -m ipykernel install --user --name hedef --display-name "Hedef (Python)"
python -m jupyter lab notebooks/00_baslangic.ipynb
```

Önce **00**, güncel kırılımlı model için ardından **10** açılır. Notebookları
repo kökünden veya `notebooks/` klasöründen açabilirsiniz. Dizin yapısını koruyun;
yalnız `.ipynb` dosyasını başka yere kopyalamak yeterli değildir. Optuna ve native
`kmedoids.pam` kullanılır; FLAML ve kmodes bu teslimin bağımlılığı değildir.

Hücreleri yukarıdan aşağı çalıştırın. İşlem bayrakları varsayılan `False`:
kurulum, eğitim, atama ve sonuç yazma kendiliğinden başlamaz. Veri veya geçmiş
sonuç yoksa gösterim hücresi açıklama yazar. Bu durum başarılı model sonucu
sayılmaz. Çalıştırma istendiğinde eksik veri, yanlış kapsam ve matematiksel hata
kesin duruştur. Seçilmiş bir koşunun eksik dosyası başka koşudan tamamlanmaz.

## Güncel çalışma sırası

1. **Ortam:** 00 içindeki paket/sürüm kontrolünü yapın.
2. **Kaynak:** Uzun paneli ve ondan bağımsız beklenen şube evrenini sorgudan alın.
3. **Sözleşme:** 10 içindeki iki DataFrame alanına tabloları bağlayın; kapsam
   doğrulamasını çalıştırın. Sorgular ve bağlantı ayrıntıları bankanın ortamında kalır.
4. **Alan ve zaman tanımı:** `hp_gst_gst2.json` sütun eşleştirmelerini,
   `dinamik_v4.json` alan sözlüğünü ve dönem sınırlarını gözden geçirin.
5. **Hesap:** 10 içinde `KIRILIMLI_KUMELEMEYI_CALISTIR=True` yapın. `full` tam
   tanımlı grid; `technical` kısa hesap profilidir. Kalite eşikleri iki profilde de korunur.
6. **İnceleme:** Kaynak/onaylı/teşhis kapsamı, seçilen ortak aile, hücrelerin alan
   setleri, yerel k adayları ve başarısız koşulları inceleyin. `active=false`
   atamalar teşhistir; sonraki iş aşamasına onaylı küme diye verilmez.
7. **Sonraki bağlantı:** Yeni kırılımlı kümelerle DEA ve hedef dağıtımı henüz
   bağlanmadı. 05/09'daki eski sonuçları bu hücrelerin sonucu olarak kullanmayın.

İş birimi yalnız **BIREYSEL**. Coğrafya İstanbul–Ankara–İzmir / diğer illerdir.
Her **il ayrımı × HP × GST × GST2** hücresi kendi geçmişiyle alan, seçim oranı,
küme sayısı ve atamalarını belirler. Yöntem ailesi ortaktır; aile puanı referans
şube sayılarıyla ağırlıklandırılır. Seçimde yalnız tanımlı geçmiş/doğrulama
ayları kullanılır. Yeni kaynak ve uygun geçmişte yeniden eğitim gerekir.
Örnekteki 24 hücre/200 şube sabit gereklilik değildir; kaynak kapsamından gelir.

## Sorgu sonucunu bağlama

10 numaralı notebook'un ayar hücresindeki alanları doldurun:

```python
# Bankanın bağlantısı ve SQL'i kendi ortamınızda çalıştırılır.
# Aşağıdaki değişkenler sorgunun döndürdüğü pandas DataFrame'leridir.
PANEL_DATAFRAME = uzun_panel_df
SUBE_EVRENI_DATAFRAME = bagimsiz_sube_evreni_df
```

DataFrame verilirse o kaynak için dosya okunmaz. `None` bırakılırsa ayar
hücresindeki CSV yolu denenir. Veri üretilmez, eksik bakiye sıfır yapılmaz ve
karma iş birimi sessizce filtrelenmez. `input_frame` çağıranın tablosunu kopyalar;
asıl birleştirileceğine veya hangi müşterinin hangi HP'de olduğuna karar vermez.

| Uzun panel alanı (varsayılan ad) | Beklenti |
| --- | --- |
| `sube_id` | Dizge kimlik; baştaki sıfırları sorguda koruyun |
| `donem` | `YYYY-MM`, gerçekleşmenin ait olduğu ay |
| `buyuk_sehir_grubu` | Şube evreniyle aynı iki coğrafi grup |
| `is_birimi` | Bütün satırlarda `BIREYSEL` |
| `hp` | Banka segmentasyonundan çıkan havuz/portföy üyeliği |
| `gst`, `gst2` | Gösterge ve alt ürün; bankanın ürün taksonomisi |
| `gerceklesme_ort_bakiye_tl` | İlgili HP/alt ürün için aylık ortalama TL bakiye; sonlu ve negatif olmayan |
| Aday özellikler | İlgili HP müşteri kitlesine ait demografiler/kapasite; sözlükte tanımlı tür ve zaman erişilebilirliği |

Tek fiziksel anahtar **şube × ay × HP × GST × GST2**'dir. Bir şube aynı ay/ürün
kaydında iki coğrafyaya yazılamaz. Coğrafi kırılım bağımsız aramanın boyutudur.
Beklenen evren en az `sube_id` ve coğrafyayı içerir. Şube açılışı/kapanışı veya
aylık coğrafya değişimi varsa `donem` de sağlayın; sabit liste verilirse bütün
kaynak aylarda aynı şubelerin beklendiği kabul edilir. Evreni panelin kendisinden
üretmeyin: kayıp şubeyi bu yolla tespit edemezsiniz. Ürün kataloğunun tümünün
sorguya alındığını ayrıca kaynakta mutabık hale getirin.

Aylık ortalama ile ay sonu stok bakiyesini karıştırmayın. HP demografilerini
ilgili kitleden, ürün gerçekleşmesini ilgili alt üründen hazırlayın. Toplam
şube bakiyesini sabit havuz/portföy oranıyla bölmek gerçek kırılım değildir.
Gerçekten boş bir HP kaydı kaynakta kanıtlanmış sıfır bakiye/müşteri sayısıyla
sunulur; bulunmayan satır boş HP kabul edilmez.

SQL bağlantı/parolalarını veya gerçek veri çıktılarını Git'e eklemeyin.
Parasal SQL Decimal değerlerini korumak için `pd.read_sql_query(...,
coerce_float=False)` kullanılabilir. Kimlikleri ve tarihleri kaynağında doğru
türle hazırlayın. Burada SQL sürücüsü/bağlantı kütüphanesi seçilmez.

## Notebookların kapsamı ve giriş noktaları

Her notebook'un başında ayrıca girdi, çıktı, sonraki adım ve çalıştırma sözleşmesi bulunur.

| Notebook | Kaynak bağlama / rol | Kapsam |
| --- | --- | --- |
| 00 Başlangıç | Kurulum, sürümler, sıra ve karar durumu | Güncel giriş rehberi |
| 01 Veri/eğitim | `PANEL_DATAFRAME`: inceleme; V4 eğitim hazırlığı doğrulanmış manifest/mutabakat dosyalarını da ister | Eski toplam-şube protokolü |
| 02 Modeller/Optuna | 01'in hazırladığı veri klasörü; `TAHMIN_DATAFRAME`: kayıtlı modele yeni tahmin | Toplam-şube tahmin deneyi |
| 03 Değişken seçimi | `VERI_DATAFRAME`; JSON alan sözlüğü | Eski toplam-şube seçimi |
| 04 Grid/model seçimi | 03'ün donmuş şeması ve aynı kaynak | Eski birleşik coğrafya parametre kararı |
| 05 DEA | Kaynağıyla eşleşen onaylı eski kümeleme klasörü | Tarihsel; yeni hücrelerin DEA'sı değil |
| 06 Yeni ay | `YENI_VERI_DATAFRAME`; onaylı donmuş eski model/şema | Eski kapsam uygulaması; dashboard ayrı |
| 07 Senaryolar | Doğrulanmış V4 kaynak klasörü, senaryo politikası | Toplam-şube sentetik davranış/kalite deneyi |
| 08 Banka hedefi | `BANKA_PANEL_DATAFRAME`, `BANKA_SUBE_EVRENI_DATAFRAME` | Şube/ay geniş kaynak; üst toplam hesabı |
| 09 Paylaştırma | Eşleşen banka ve DEA koşu klasörleri | Tarihsel dağıtım politikasını inceleme |
| 10 Bağımsız hücreler | `PANEL_DATAFRAME`, `SUBE_EVRENI_DATAFRAME` | Güncel il × HP × GST × GST2 akışı |

10 içinde `run_scoped` ortak modülü çağırır. İzlemek için:
`ortak_pipeline.run_scoped` → `kirilimli_kumeleme.runner.run_frame` → her hücrede
`dinamik_secim.runner.run` → `kumeleme.parameter_grid.run_grid` →
`kumeleme_secimi.runner.run` → bütün hücreler için ortak aile kararı.
Her hücrenin ara sonuçları kendi `scopes/` klasöründedir. Notebook'a model
formüllerini yeniden kopyalamadan bu modülleri kendi orkestrasyonunuza bağlayabilirsiniz.

08'deki banka paneli **geniş şube × ay** verisidir. 10'un uzun HP/ürün paneli
buraya doğrudan verilmez; aynı tutar birden fazla kez toplanabilir. Kabul edilen
hedef oranları vadesiz %15, vadeli %10 ve kredi %5'tir; ayarlar değiştirilebilir.
09'da pozitif DEA ürün farkının %50'si kapatılır ve gerekiyorsa yalnız yukarı
ölçeklenir. Banka hedefi asgari toplamdır; aşım kabul edilir. Bu politika
müşteri/pazar fırsatı ölçümü veya bir ayda kesin büyüme tahmini değildir.

## Alan, zaman ve sonuç sürümü

- Sütun isimleri ve anahtarlar: `ayarlar/hp_gst_gst2.json`.
- Alan türü, rolü, gecikmesi ve kullanılabilirlik: `ayarlar/dinamik_v4.json`.
  Aday alanı sözlüğe tanıtın; gelecekte bilinen bilgi ve hedef türevlerini girdi yapmayın.
- Zaman pencereleri: dinamik seçim sözlüğü ve kümeleme değerlendirme ayarları.
  Yeni veri için eğitim/doğrulama/değerlendirme sınırlarını birlikte kontrol edin.
- Grid ve kalite: `kumeleme.json`, `otomatik_kumeleme.json` ve yerel k aday listesi.
  Adaylar referans kapasitesiyle sınırlanır; kalite eşiği veri geçsin diye gevşetilmez.
- Yeni koşular: `outputs/jupyter/` altında benzersiz klasörler. CLI'ye DataFrame
  aktarımı gereken aşamalarda `stage_frame` girdiyi ayrı yerel CSV'ye dondurur.
  Burada şube süzme, bakiye yuvarlama veya iş hesabı yapılmaz.
- Karar, veri/politika/kod sürümü ve tanı kanıtları birlikte saklanır. Önceki
  12 hücreli koşu ve eski DEA/hedefler yeni 24 hücreli doğrulama sayılmaz.
- DEA development uyarısı gerçek kullanım onayı değildir. Sentetik veya teknik
  test başarısı gerçek banka başarısı anlamına gelmez.

## Teslimi kontrol etme ve küçük ZIP oluşturma

```bash
python notebooks/verify_notebooks.py
python notebooks/verify_integration.py --execute --kernel python3
python notebooks/package_integration.py
```

`verify_integration.py` yalnız `integration_manifest.json` içindeki kodları temiz
bir klasöre alır. Veri/dashboard olmadan 11 notebook'un açılmasını ve sorgu
DataFrame arayüzünü kontrol eder. Model kalite başarısı ölçmez. Mevcut veri ve
hazır kaynaklarla daha geniş kontrol için eski `verify_notebooks.py --execute`
akışı da korunur; bu kaynaklar küçük teslimin içinde değildir.

Küçük ZIP yalnız manifestte listelenen kod/notebook/ayar/bağımlılıkları içerir;
her üretim benzersiz dosya adıdır. Büyük tarihsel model paketini üreten eski
`package_jupyter.py` bu küçük teslim için kullanılmaz. Notebook çıktıları,
mutlak bilgisayar yolları ve bağlantı bilgileri commit edilmez.
