# Kalite politikası

Sprint 1, taşıma ve JSON şema hatalarını, boş içeriği, `stop` dışındaki bitiş
nedenlerini, ayrıştırılamayan parçaları ve geçersiz kutuları bildirir.
Başarılı export durumu, çıktı dosyalarının yazıldığını gösterir. Modelin metni
kaynak PDF ile karşılaştırılarak onaylanmış sayılmaz.

Gömülü kelime konumları, Parse’ın metin kutularıyla da karşılaştırılır.
Şekil ve grafik bölgeleri metin olarak sayılmaz. Düşük kapsama ve dışarıda kalan
kelime kümeleri inceleme sekmesinde bölge olarak gösterilir. Bu ölçüm yazım
doğruluğu veya tamlık yüzdesi değildir. `recover` komutu seçilen bölgeleri
yeniden okur ve sonuçları inceleme adayı olarak kaydeder.

Gömülü metin katmanı bulunmayan taramalarda `pdf2rag scan-audit <document_id>`
yerel Tesseract ile bağımsız sözcük konumları çıkarır. `tur+eng` varsayılandır.
`scan-coverage.json` yalnızca sayımları, kutuları ve kontrol durumunu taşır.
Yeterli yerel OCR referansı olmayan sayfalar ayrı işaretlenir. Kutu örtüşmesi
metin doğruluğu veya CER/WER ölçümü olarak yorumlanmaz.
`recover --scan-coverage` bu kutulardan seçilmiş bölgeleri ikinci bir Parse
geçişinde işler. Kurtarılan metin yalnızca inceleme adayıdır.

İki belgeyi karşılaştırırken `pdf2rag benchmark <run> <refinement_dir> <report>`
ile önceki özeti oluşturun. İkinci çalıştırmada `--first <summary>` ve mevcut
retrieval ölçümleri için `--metrics-1b`, `--metrics-8b` verilebilir. Her belgenin
kendi sorguları olduğunda farklar eşleştirilmiş bir model testi sayılmaz.

Aynı belge için `pdf2rag review-eval-export <run> <baseline> <destination>`
onaylanan sayfaları önceki JSONL ile birleştirir. Onaysız sayfaların metni,
kimlikleri ve kaynak referansları korunur. Yeni dosyada aynı inceleme revizyonu
tüm parçalara yazılır. Karşılaştırmada aynı sorgu ve kesme değeri kullanılır.

Yoğun arama bir sayfayı kaçırdığında kaynak metnin varlığını, parça
başlıklarını ve sıralamayı ayrı kontrol edin. Kaynakta belgelenen, sayfaya
özgü bir üst başlık varsa inceleme metninde başlık hiyerarşisini koruyun.

Uzun CLI karşılaştırmalarında `refine --workers 4` sınırlı sayıda Omni isteğini
eşzamanlı çalıştırabilir. Varsayılan bir istektir. Rapor fiziksel sayfa sırasını
korur ve her yanıt ayrı arşivlenir. Yerel kırpma işleri sırayla yürütülür.

Dozlar, olumsuzluk ifadeleri, yüzdeler, kimyasal ve matematiksel gösterimler,
tablolar ve satır içi işaretleme modelin verdiği haliyle saklanır. Belge sırası
sağlayıcının çıktı sırasından alınır. Kaynak ve ham yanıtlar değişmeden kalır.

Sprint 3 denetimi, seçilmiş eksik sayfaları, dosya ve şema hatalarını, çok kısa
çıktıları, tekrarları, ayrıştırılamayan tabloları ve olası okuma sırası sıçramalarını
raporlar. `audit --pdf` kaynak kimliğini doğrular ve gömülü metni çıkarımla
boşluklar birleştirildikten sonra karşılaştırır. Model Markdown imleri ve PDF
yerel metin sırası fark üretebilir. Rapor yalnızca sayım, fark durumu ve uyarı
kodlarını içerir. CER/WER yalnızca
güvenilir bir referansla hesaplanacak. `confidence` ancak sağlayıcı gerçek
güven skoru ilettiğinde kullanılacak.
