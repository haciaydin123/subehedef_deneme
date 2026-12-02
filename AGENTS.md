# Proje çalışma ilkeleri

Bu projenin amacı, farklı banka verilerine uygulanabilen ortak ve yapılandırılabilir bir pipeline geliştirmektir. Gelecek geliştirmelerde aşağıdaki kullanıcı tercihlerini koru:

- Tek bir sentetik veri setinin eşikleri geçmesi için algoritmayı, değişkenleri, küme sayısını veya eşikleri özel olarak ayarlama. Değişiklikleri iş anlamı, matematiksel doğruluk ve farklı veri senaryolarındaki davranışla gerekçelendir.
- Ortak pipeline, aynı dondurulmuş modelin her veride başarılı olacağı anlamına gelmez. Her veri kaynağı ve uygun geçmiş dönem üzerinde modeller yeniden eğitilir, yöntem seçilir ve doğrulanır. Seçim yalnız tanımlı geçmiş/doğrulama dönemlerini kullanır.
- Bütün göstergeler için tek ortak tahmin algoritması ailesi ve tek ortak DEA yöntemi/parametresi seçilir. Kümeleme il ayrımı × HP × GST × GST2 bazında bağımsız yürütülür: her coğrafyada değişken seçimi, değişken oranı, küme sayısı ve atamalar ayrı belirlenir. Yöntem ailesi bütün hücreler için ortaktır; aile puanı referans şube sayılarıyla ağırlıklandırılır. Bu ağırlık yerel parametre kararlarını birbirine bağlamaz.
- Bütün şubeler kapsanır. Kalite puanını yükseltmek veya bir koşulu geçirmek için müşteri/şube/küme çıkarılmaz. Emsal çıkarma yalnız stres testidir; gerçek atamaları değiştirmez.
- Geliştirme ve doğrulama politikalarını açıkça ayır. DEA karşılaştırmasında `usage_mode=development`, emsal hassasiyeti sınır aşımını uyarı olarak raporlar; bu aşımı gizleme veya başarılı test diye etiketleme. Geçici geliştirme seçimi gerçek kullanım için doğrulanmış sayılmaz.
- Veri kapsamı, alan/zaman eşleştirmeleri, tanı kanıtlarının eksiksizliği ve matematiksel çözüm geçerliliği geliştirme modunda da zorunludur. Eksik/yanlış veriyi veya çözücü hatasını uyarıya indirgeme.
- Kullanıcı açıkça başka bir kapsam istemedikçe mevcut kümeleme kalite koşullarını koru. DEA için yapılan geliştirme modu değişikliği başka aşamaların eşiklerini otomatik gevşetmez.
- Gerçek veriyle çalışmaya geçerken temsil edici farklı dönemler ve şube yapıları üzerinde ayrıca doğrulama gerekir. Sentetik verideki başarı, gerçek banka başarısının kanıtı değildir.
- Yeni koşular eski sonuçları ezmez. Politika, veri ve kod sürümü kararla birlikte kaydedilir. Dashboard, Jupyter ve indirilebilir paketler seçimin geçici/güncel/tarihsel durumunu tutarlı gösterir.
- Jupyter kullanımı desteklenir; iş hesaplamaları ortak Python modüllerinde kalır. Notebook ve dashboard için ayrı hesaplama mantıkları üretme.
- Kullanıcı yeni ve açık bir push talimatı vermedikçe GitHub'a push yapma; çalışma yerelde tutulur.

- Çoklu veri testleri `senaryo_karsilastir.py` ve `ortak_pipeline.py` üzerinden ortak iş modüllerini çağırır. Beklenen kontrollü ret/duruş ile model kalite başarısını ayrı göster. Teknik profili tam arama veya gerçek banka başarısı diye sunma. Ana kararları senaryo koşularıyla otomatik değiştirme.

- Pilot yalnız bireyseldir; ticari iş birimi eklenmez. İş birimi bağımsız arama boyutu değildir. Kaynakta bireysel kapsamı doğrulanır; karma/ticari veri sessizce filtrelenmez. İl ayrımı mevcut İstanbul–Ankara–İzmir / diğer iller gruplamasıdır.
- Aktif analiz birimi şube × dönem × il ayrımı × HP × GST × GST2'dir. Havuz/portföy demografileri ilgili müşteri kitlesinden, ürün gerçekleşmeleri ilgili alt üründen hazırlanır. Toplam şube verisini havuz/portföy oranıyla bölerek gerçek kırılım gibi sunma. Kaynak sorguları kullanıcıyla ayrıca netleştirilecektir; hazırlanan uzun panel/DataFrame arayüzü sorgudan bağımsız kalır.
- İl ayrımı/HP/GST/GST2 hücreleri arasında eğitim, değişken seçimi, medoidler ve şube kimlikleri karıştırılmaz. Her ürün/HP için şube evrenindeki bütün coğrafyalar ve ilgili şubeler aranır. Kayıp coğrafya veya şube tamamlanmış veri gibi gösterilmez. Yerel k adayları yalnız tanımlı aday listesi ve referans kapasitesiyle sınırlandırılır; kalite eşikleri gevşetilmez.
- Birleşik coğrafya kararına ait eski 12 hücreli koşular ve 12/12 sonucu yeni 24 hücreli seçim için doğrulama sayılmaz. Önceki DEA/hedef sonuçları da yeni kümelerle eşleşmiş gibi sunulmaz. Notebook, karar özeti ve paket kapsam/sürüm farkını tarihsel olarak gösterir.

- Veri çekme/entegrasyon sırası orijinal akışa göre `notebooks/orijinal_akis/` altındadır: 01 demografi → 02 çalışan → 05a ara kaynaklar → 05b ana matris → 06 grid. 04 bağımsız ürün/dönem incelemesidir. Veri alma iş modülü `banka_veri_akisi`dir; hazır uzun panel arayüzü korunur.
- Bankanın veritabanı Oracle'dır; mevcut `oracledb` veya `cx_Oracle` bağlantısı kullanılır. Bağlantı nesneleri bellekte kalır; iş parametrelerine veya sürümlü kayda parola/DSN eklenmez. Sorgular bind parametreleriyle SELECT olarak okunur. Gerçek kaynak tablo/join bilgisi henüz netleşmedi; doldurulmamış SQL şablonları çalışır sorgu diye sunulmaz.
- 05b, bağımsız aylık şube/HP-ürün evrenleriyle kapsamı, many-to-one joinleri ve bağımsız banka gerçekleşmesiyle mutabakatı doğrular. Bir ürünün tamamı kaybolduğunda gözlenen veriden yeni ürün evreni türetilmez. Kaynak segment özetleri ve oranların HP'ye ağırlıklandırılması sorgu sözleşmesinde ayrıca netleştirilir; adaptör sessizce yeniden toplulaştırmaz.
- 07/07buçuk notebookları yeni kırılımlı DEA/dağıtım bağlayıcısının henüz eksik olduğunu açıkça gösterir; hazır hesap gibi sunulmaz. Yeni veri çekme düzeni mevcut model/kalite/dağıtım politikalarını kendiliğinden değiştirmez.

## Kabul edilen şube hedef paylaştırma politikası

- Kullanıcı, ürün bazındaki pozitif DEA emsal bakiye farkının %50'sinin kapatılmasını kabul etti. Ara hedef = mevcut aylık ortalama bakiye + 0,50 × max(DEA ürün projeksiyonu − mevcut aylık ortalama bakiye, 0). %50 bir banka politika parametresidir; sentetik veriye göre öğrenilmiş optimum değildir. Verimlilik skoru doğrudan büyüme oranına çevrilmez.
- Her gösterge için ara hedefler bütün şubelerde toplanır. Bu toplam banka hedefinin altındaysa bütün ara hedefler banka hedefi / ara hedef toplamı katsayısıyla artırılır. Toplam banka hedefine eşit veya üzerindeyse ara hedefler korunur; aşağı ölçekleme yapılmaz. Banka hedefi, kullanıcının açık kabulüyle asgari toplamdır; şube hedefleri toplamının bunu aşması kabul edilmiştir.
- DEA'da pozitif ürün farkı bulunmayan şubenin ara hedefi mevcut bakiyesidir; banka toplamına doğru yukarı ölçekleme gerektiğinde o da artış alır. Bütün şubeler kapsanır. Banka hedefi, dağıtılan toplam, aşım tutarı ve aşım oranı ayrı gösterilir. Kaynak ayı, gösterge tanımı ve şube kapsamı DEA ile banka üst hedefi arasında eşleşmelidir.
- Bu ilk politika DEA'nın teknik emsal farkına dayanır. Ayrı müşteri/pazar fırsatı veya bir ayda ulaşılabilir potansiyel modeli kurulmuş gibi sunma. DEA'nın geçici geliştirme durumu ve mevcut tanı uyarıları dağıtım raporunda korunur. Yeni hesaplar eski koşuları ezmez; GitHub'a push yapılmaz.
