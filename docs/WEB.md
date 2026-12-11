# Yerel web arayüzü

Yükleme kuyruğu, formdaki Nemotron seçeneği açıkken Parse, denetim ve Omni
düzeltme aşamalarını yürütür. Gerekirse grafiğin yanında bir kırpma isteği yapar.
**İnceleme** sekmesi şüpheli sayfaları, kaynak görüntüleri ve önerileri gösterir.
Öneriyi düzenleyiciye alabilir, metni doğrudan değiştirebilir ve kalan sayfaya
geçebilirsiniz. Onaylar yerelde saklanır. Bekleyen sayfalar kapandığında aynı
sekmeden son belgeyi oluşturabilirsiniz.
Sayfa geçmişinde onay zamanı ile önceki ve sonraki metin görünür. Kaynak
görüntüsü olan gerçekten boş sayfalar, boş sayfa seçeneğiyle onaylanabilir.
Yeni web onayları, sayfa tarayıcıda görünür ve odaktayken geçen yaklaşık
süreyi kaydeder. `pdf2rag review-summary <çalıştırma-dizini>` süre kaydı olan
onayların sayısını, toplam ve medyan süreyi özetler. Eski onaylar ölçüm dışı kalır.

Önceden çıkarılmış bir belgeyi eklemek için `pdf2rag review-init <document_id>`
kullanın. Özel çıktı yolu kullandıysanız `review-init` ve `serve` komutlarına
aynı `--output` değerini verin.
Yeni yüklemeleri aynı yerde tutup önceki çalıştırmaları da açmak için
`serve` komutuna bir veya daha fazla `--review-root <dizin>` ekleyin.
Yeni OCR adaylarını önceden açılmış inceleme dosyasına almak için
`review-init --refresh` kullanın. Onaylı sayfalar ve düzenlenmiş metin korunur.

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[web]"
.\.venv\Scripts\pdf2rag.exe serve
```

Tarayıcıda [localhost:8765](http://127.0.0.1:8765/) adresini açın. NVIDIA API
anahtarını girin, PDF’leri seçin ve kuyruğa ekleyin. Aynı anda bir iş, iş içinde
bir dosya ve bir sayfa isteği çalışır. Dosyalar formdaki sırayı korur.

Her PDF fiziksel sayfa aralıklarına ayrılır. Varsayılan bölüm 20 sayfadır.
Bölümler sıralı işlenir ve tek belge manifestinde listelenir. Her sayfa görseli
ayrı istektir. Render piksel sınırı veya NVIDIA’nın 413 yanıtı durumunda sayfa
aynı DPI’da bölgelere ayrılır. Bölge görüntüleri ve ham yanıtları saklanır.
Bölünmüş sayfalar okuma sırası ve kesim çizgisindeki içerik için incelemeye düşer.

Tarayıcı PDF’leri 8 MiB’lık parçalar halinde yükler. Sunucu her dosyayı
sırayla geçici diske yazar ve yalnızca bütün parçalar tamamlanınca işler.
Yükleme başına en fazla 16 dosya ve 4 GiB kabul edilir.
Girdi dosyalarının geçici kopyaları iş bitince temizlenir. Sonuç dosyaları
`data/output` altında saklanır. Arayüz kuyruğu sunucu belleğindedir.
Aynı PDF ve görüntü ayarları yeniden yüklenirse doğrulanmış ham yanıtlar
yeniden kullanılır.

İş kartında sayfa durumları ve denetim bulgusu sayısı görünür. Markdown,
yapılandırılmış JSON, manifest, denetim ve temiz JSON ayrı ayrı indirilebilir.
RAG adayları iş kartından JSONL olarak indirilebilir. İnsan onayı tamamlanan
RAG çıktısı İnceleme sekmesindeki son dosyalarda yer alır.

## Drive’dan temiz Markdown

Dosya kaynağında **Google Drive** seçin. Paylaşılmış PDF bağlantılarını girin
veya Google hesabına bağlanıp PDF’leri seçin. Sunucu dosyaları Drive’dan geçici
olarak okuyup aynı iş kuyruğuna alır. İş kartındaki **Temiz Markdown indir**
bağlantısı çıktı dosyası hazır olduğunda görünür. Kaynak PDF kullanıcıdan
ayrıca indirme veya yeniden yükleme istemez. İş kartında ham Markdown da bulunur.
Seçim özeti, farklı liste sayfalarındaki işaretli PDF’leri birlikte gösterir.
Özel dosyalar doğal Drive adıyla gösterilir. PDF türü medya aktarımından önce
Drive metadata alanıyla, aktarım sırasında da PDF imzasıyla kontrol edilir.

Google hesabından özel PDF seçmek için ilk kurulumda Drive API’yi etkinleştirin,
Google OAuth web istemcisine yerel uygulama adresini izinli JavaScript kaynağı
olarak ekleyin ve istemci kimliğini `PDF2RAG_GOOGLE_CLIENT_ID` ortam değişkenine
veya arayüzdeki Google bağlantı ayarlarına girin. Uygulama salt okuma izni
ister. Eldeki geçici erişim belirteci ayarlardan da girilebilir. Sunucuda
`NVIDIA_API_KEY` tanımlıysa yeni işler formda yeniden anahtar istemez.
Yerel kurulumda aynı istemci kimliğini yeniden girmemek için
`pdf2rag google-oauth-config <istemci-kimliği>` komutunu kullanın. Komut yalnız
herkese açık istemci kimliğini Git dışındaki çıktı dizinine yazar. Sayfayı
yenileyince ayar yüklenir. Google Cloud’da izinli JavaScript kaynakları arasına
`http://localhost` ve `http://localhost:8765` adreslerini ekleyin. Ardından
Google hesabına `http://localhost:8765/` adresinden bağlanın.
[Google OAuth kurulumu](https://developers.google.com/identity/oauth2/web/guides/use-token-model) ·
[Drive dosya indirme sözleşmesi](https://developers.google.com/workspace/drive/api/guides/manage-downloads)

Temiz Markdown, basılı sayfa numaralarını, alt bilgileri ve tanınan yayıncı
işaretlerini ayıklar. Gerçek bölüm başlıkları, listeler ve tablolar korunur.
Nemotron’un biçim önerileri, sözlük eşleşmeleri ve karşılık gelen kaynak PDF
kutusundaki metin katmanıyla birebir doğrulanan değişiklikler otomatik uygulanır.
Belirsiz değişiklikler ve eksik metin adayları İnceleme sekmesinde kalır.

İş kartı ve İnceleme sekmesi Koruma JSON, Kaynaklı RAG JSON ve Kaynaklı RAG
Markdown indirmelerini de sunar. Koruma JSON dışarıda bırakılan metni ve
karar gerekçesini saklar. RAG dosyası görsel okuma sırasını yalnızca bütün
blok kimliklerini kapsayan bir öneri geldiğinde kullanır. İnceleme bekleyen
metinler ve eksik aday sayıları RAG JSON'da görünür.

Anahtar formda maskelenir ve iş için geçici olarak bellekte tutulur.
Sunucu loopback adresine bağlanır. Yalnızca seçilen PDF sayfalarının görüntüleri
NVIDIA’nın resmi hosted uç noktasına gider. Hasta ve diğer kişilerin
tanımlayıcı verilerini yüklemeden önce ayıklayın.
