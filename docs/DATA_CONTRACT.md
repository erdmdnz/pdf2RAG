# Veri sözleşmesi 1.0

Dosyaların tamamı `<output>/<document_id>/<run_id>/` altındadır. Uygulamanın JSON
belgeleri UTF-8 ve `schema_version: "1.0"` taşır. Sağlayıcı gövdeleri kendi
biçiminde, HTTP içerik kodlaması çözüldükten sonraki baytlarla saklanır.
Şemalar `pdf2rag.models` içindeki Pydantic modellerinden
`model_json_schema()` ile alınabilir.

| Dosya | Sözleşme |
| --- | --- |
| `source/metadata.json` | `SourceDocument`. SHA-256, dosya adı, boyut, sayfa sayısı, UTC zaman, profil, model kimliği ve API yol sürümü. |
| `manifest.json` | `Manifest`. Kaynak metadata, çalıştırma kimliği, ayar özeti hash’i ve seçili fiziksel sayfaların durum ve dosya yolları. |
| `rendered/page_NNNN.png` | Sağlayıcıya gönderilen RGB PNG. |
| `raw/page_NNNN.json` | Başarı veya hata durumunda sağlayıcıdan alınan JSON gövdesi. Geçersiz JSON ve boş gövdeler `.body` uzantısıyla saklanır. |
| `parsed/page_NNNN.json` | `ParsedPage`. Görsel ve ham yanıt hash’leri, sayfa boyutları, DPI, rotasyon, durum, token kullanımı, süre, ham içerik, bloklar ve uyarılar. |
| `markdown/page_NNNN.md` | Görsel sunum için blok metni ve HTML yorumunda sayfa numarası ile çıkarım durumu. |
| `document.full.md` | Dışa aktarılabilen fiziksel sayfaların sıralı birleşimi. |
| `document.structured.json` | `StructuredDocument`. Kaynak metadata ve dışa aktarılabilen sayfaların sıralı listesi. |
| `extraction_report.json` | `AuditReport`. Bütünlük bulguları, sayfa sayımları ve isteğe bağlı gömülü metin karşılaştırması. |
| `document.cleaned.json` | `CleanDocument`. Temiz metin, bölüm yolları ve blok kaynakları. |

`document_id` orijinal PDF’nin 64 karakterli küçük harf SHA-256 özetidir.
`processing_options_hash`, `Settings.model_dump_json()` çıktısının UTF-8 SHA-256
özetidir. `run_id`, UTC zaman damgası ve UUID içerir. Sayfa numarası fiziksel,
1 tabanlıdır. Dosya adları en az dört basamaklıdır. Kaynak PDF kullanıcının
orijinal konumunda kalır ve hash üzerinden eşleştirilir.

`DocumentBlock` kimliği belge hash’i, fiziksel sayfa ve 1 tabanlı blok sırasından
oluşur ve çalıştırma kapsamında yorumlanır. `source_span` ham model metninde
başlangıç dahil, bitiş hariç Python Unicode karakter indisleridir. Sınıf
eşlemesi bulunmadığında `unknown` ve modele ait sınıf etiketi birlikte saklanır.
Ham metin ile normalize edilmiş metin Sprint 1’de eşittir. Ayırt edilemeyen
parçaların metni ve tam sayfa token dizisi korunur.

Koordinatlar rotasyonu uygulanmış görüntüye göre normalize `[0, 1]` düzlemindedir.
Orijin sol üsttedir. Piksel karşılığı için x görüntü genişliğiyle, y yüksekliğiyle
çarpılır. Sayfa genişliği ve yüksekliği rotasyon sonrası PDF noktası cinsindendir.
Geçersiz kutuların koordinat alanı boş bırakılır ve kaynak tokenlar saklanır.

`page_batches` fiziksel sayfa gruplarının sırasını verir. `regions` her başarılı
görüntünün tam sayfaya göre sınırlarını, görsel ve yanıt hash’lerini, çıktıları
ve `raw_content` içindeki karakter aralığını içerir. Tek görüntülü sayfada kimlik
`full` olur. Bölünmüş sayfalarda üst düzey dosya referansları ilk bölgeye aittir.
Üst düzey görüntü boyutları tam sayfanın teorik piksel boyutudur. Blok kutuları
tam sayfa düzlemine dönüştürülür. `region_id` bölgenin ham JSON’una geri bağlar.
`raw_attempt_paths` sınır hatası dahil arşivlenen yanıtları sırayla listeler.
`cached_regions` ilgili sayfada doğrulanmış checkpoint’ten kullanılan bölge
sayısıdır. `.checkpoints` belge dizinindeki yeniden oluşturulabilir çalışma
verisidir. Kimlik, işleme ayarları, fiziksel sayfa/bölge ve görsel hash’inden türetilir.
Önceden görülmüş 413 yanıtı, resume sırasında aynı görsel için bölme kararını
yeniden uygulamayı sağlar.

Sayfa durumları `PENDING → RENDERED → REQUESTING → API_COMPLETED` akışını izler.
Sayfa çıktısı yazıldığında `EXPORTED` veya `NEEDS_REVIEW` kullanılır. Taşıma,
yanıt şeması ve yerel yazma hatalarında `FAILED` kaydedilir. Birleşik çıktılara
inceleme gerektiren sayfalar durum alanıyla katılır. İşlenen sayfa seçimi,
manifestteki fiziksel sayfa anahtarlarından okunur.

Şema kıran değişikliklerde ana sürümü artır. Eklemeli alanlarda uyumluluğu
koru ve sürümü belgele. Geçmiş ham dosyaların gövdeleri yeniden serileştirilmez.

Temiz belge, bağımsız `normalization_version` taşır. Metin bloklarının
başındaki ve sonundaki satır sonları dışında içerik korunur. Kenar öğeleri
`margin` rolüyle kalır. Bölüm yolları başlık blok kimliklerinden oluşur ve
eksik sayfa aralığında kesilir. `origin.raw_content_span` doğrudan
ilgili ham yanıtın `content` alanındaki karakter aralığıdır.

## Düzeltme ve RAG aktarımı

`refinement/<id>/corrections.json` Omni çalışmasının modelini, politika sürümünü,
sayfa durumunu, ham yanıtın yolunu ve hash’ini tutar. Düzeltmelerde özgün parça,
öneri ve karar vardır. Pilot sözlüğündeki tekil yazım eşleşmeleri uygulanabilir.
`repaired_outer_brace`, model `stop` bildirdikten sonra yalnızca son JSON
kapanış ayracı eklenerek öneri zarfının yeniden ayrıştırıldığını gösterir. Ham
yanıt değişmeden saklanır. Token sınırına takılan yanıtlar bu yolla onarılmaz.
Eksik blok adayları sayfa koordinatlarına bağlıdır ve JSONL’ye otomatik eklenmez.
Bu aşamada birden fazla bölgeye ayrılmış sayfalar desteklenmez.
`--recover-chart-neighbor` ilk geçiş eksik blok bulamazsa uygun bir grafiğin
sağındaki bölgeyi tek ek Nemotron Parse isteğiyle okur. `recovery` alanı görseli, yanıtı ve tam
sayfadaki kırpma sınırlarını kaydeder.

Omni zarfı mevcut `edits`, `missing` ve `uncertain` dizilerini korur.
`classifications` mevcut blok kimliğini, içerik kategorisini, gerekçeyi,
inceleme işaretini, varsa başlık düzeyini ve paragraf birleştirme önerisini taşır.
`reading_order` her blok kimliğini tam bir kez içermelidir. Eksik veya yinelenen
kimliklerde Parse sırası kullanılır ve sayfa incelemeye işaretlenir. Önceki
Omni yanıtları ve `corrections.json` kayıtları ek alanlar olmadan okunabilir.

- `document.preservation.json` bütün Parse bloklarını ham ve düzeltilmiş metin,
  özgün sıra, koordinat, metin aralığı, kategori, gerekçe ve RAG kararıyla saklar.
  Eksik metin adayları, belirsizlikler, sınıflandırılmamış kimlikler, reddedilen
  öneriler ve ham dosya başvuruları sayfa bazında kaydedilir.
- `document.rag.json` ve `document.rag.md` seçilen blokları okuma sırasında
  sunar. JSON fiziksel sayfayı ve blok koordinatlarını, Markdown ise çalıştırma
  dizinindeki sayfa görseline göreli bağlantıyı taşır. Markdown dosyası tek
  başına taşınırsa görsel bağlantıları için kaynak klasör de gerekir.

Dışlama için modelin etiketiyle birlikte uygulamanın tanıyabildiği yerel
kanıt aranır. Örneğin basılı sayfa numarası için kenar konumu, dolaşım için
içindekiler biçimi, kaynakça için başlık veya DOI gibi açık bir işaret gerekir.
Açık reklam ve marka örüntüleri de bu kapsamda değerlendirilir. Çelişen,
sınıflandırılmayan veya belirsiz metin inceleme işaretiyle tutulur. Klinik
şekil etiketleri, tablolar ve formüller dışlama önerilerine karşı korunur.
Sayısal, klinik veya bilimsel anlamı değiştirebilecek öneriler ve modelin
görüntüden çıkardığı yeni metin adayları incelemeye ayrılır. RAG çıktısı
sayfanın inceleme durumunu JSON'da açıkça taşır.

`chunks.jsonl` fiziksel sayfa bazında başlık yolları ve her parçanın
`sources` kayıtlarını taşır. Kaynak kayıtları ana çalıştırma dizinine göre
çözümlenir. Parça kimliği belge, çalıştırma, bloklar, metin ve politika sürümüne
bağlıdır. `needs_review` ve `unverified` kayıtları uygulama tarafından insan
onaylı olarak etiketlenmez. Arama katmanı bu durumu indeksleme sırasında filtreleyebilir.

Parse'ın `header` olarak sınıflandırdığı, sayfanın üst beşinde kalan kısa
bölüm başlıkları yalnız o sayfanın `section_path` alanının başına eklenir.
Harf veya numarayla başlayan alt bölüm başlığı varsa o kullanılır. Aksi halde
numaralı `BÖLÜM` başlığı kullanılabilir. Bu başlıklar gövde metnine eklenmez.
Her eklenen başlığın `sources` kaydı `role: page_header` taşır ve ham yanıt,
blok kimliği ve kutu koordinatlarıyla kaynaklanır. Başlık yolu değişen
parçalar yeniden indekslenir.

`review.json` inceleme çalışma kopyasıdır. `final/<revision>/` altında son
Markdown, son JSON ve kanonik `chunks.jsonl` bulunur. Sayfa düzenleyicisinde
eklenen içeriğin kaynak izi fiziksel sayfa ve görüntü düzeyindedir. Kullanıcı
tarafından onaylanan sayfalar `verified`, uyarısız OCR sayfaları `unverified`
olarak taşınır. `rag-export` çerçeve biçimlerine çevirirken kaynak alanlarını
metadata olarak aktarır. İndeks her belge için son içe aktarılan tek sürümü tutar.

`claim-check <claims.json> <chunks.jsonl>` her iddianın `citations` listesindeki
`chunk_id` ve `quote` çiftini kanonik metinde arar. `--verified-only`, yalnız
onaylı parçalara izin verir. Birebir alıntı eşleşmesi iddianın doğrulanması için
incelemeye sunulan bir bulgudur. Klinik onay insan incelemesinde kaydedilir.

`training-export <questions.jsonl> <chunks.jsonl> <yeni-dizin>` için her satır
`record_id`, `question`, `claims`, `decision`, `reviewer` ve saat dilimli
`reviewed_at` taşır. `claims` öğeleri `text` ve `citations` içerir. Çağrı yalnız
`approved` kayıtları dışa aktarır ve alıntılarını onaylı parçalarda doğrular.
Bekleyen satırda inceleme kimliği ve zaman alanı boş kalabilir.
`question-review <girdi.jsonl> <chunks.jsonl> <yeni.jsonl> <record_id>`
komutunda `--reviewer` ve `--decision` verilerek inceleme kaydı oluşturulur.
`question-audit <questions.jsonl> <evidence.jsonl> <yeni-rapor.json>` bekleyen
ve incelenmiş kayıtların alıntılarını, fiziksel sayfasını ve dayanak durumunu
listeler. Alıntı metinde bulunup parça onaysızsa `unverified_chunk` yazılır.
Denetim adayın kararını değiştirmez.
İsteğe bağlı `source_group`, aynı yayının varyantlarını bağlar. Kaynak belgesi,
grup veya normalize soru ortaklığı geçişli olarak aynı bölüme atanır.
En az üç bağımsız grup gerekir. Çıktı sohbet biçimli `train.jsonl`,
`validation.jsonl`, `test.jsonl` ve denetim `manifest.json` dosyalarını içerir.

`judgment-check <judgments.jsonl> <source.pdf>...` değerlendirme kayıtlarının
belge hash'ini ve fiziksel sayfa aralığını denetler. Bu kontrol kaynak
etiketlerinin içerik açısından doğru olup olmadığını ölçmez.
