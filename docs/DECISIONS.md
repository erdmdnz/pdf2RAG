# Mimari karar kayıtları

## ADR 001 · Hosted native Parse ve PyMuPDF

**Tarih** 2026-12-10

**Karar.** Host edilen native multipart API’ye, PyMuPDF ile render edilmiş tek
RGB PNG gönderilir. DPI varsayılanı 150’dir.

**Gerekçe.** NVIDIA’nın hosted örneğine uyar ve Windows’ta GPU kurulumu gerektirmez.

**Alternatifler.** Yerel inference, JPEG sıkıştırma, Pillow ile ikinci görüntü
dönüşümü ve 300 DPI varsayılanı değerlendirildi.

**Sonuçlar.** Modelin OCR kalitesi ve kota davranışı hosted servise bağlıdır.
PyMuPDF’nin AGPL ve ticari lisans seçenekleri dağıtım tasarımı yapılırken
değerlendirilmelidir. Projeye dağıtım lisansı atanmadı.
[PyMuPDF lisans bilgisi](https://pymupdf.readthedocs.io/en/latest/about.html#license)

## ADR 002 · Belge kimliği ve çalıştırma geçmişi

**Tarih** 2026-12-10

**Karar.** SHA-256 belge dizini altında ayrı çalıştırma dizini kullanılır.
Her dosya atomik yazılır ve durum JSON manifestte saklanır.

**Gerekçe.** Aynı PDF tekrar işlendiğinde önceki ham yanıt ve ayarlar izlenebilir.

**Alternatifler.** Belge dizinindeki sabit dosyaların güncellenmesi veya SQLite
tabanlı iş deposu değerlendirildi.

**Sonuçlar.** Bir çalıştırma tamamlanmadan kesilirse yazılmış artefaktlar kalır.
Yeniden kullanım mantığı Sprint 2 kapsamındadır.

## ADR 003 · Kayıpsız temel öğe adaptörü

**Tarih** 2026-12-10

**Karar.** Sağlayıcının öğe dizisindeki sınıf ve koordinat sınırları ayrıştırılır.
Blok metni ve tamamı saklanan model çıktısı üzerinden kaynak izlenir.

**Gerekçe.** Gerekli bağımlılıklar sınırlı kalırken metin ve tokenlar korunur.

**Alternatifler.** NVIDIA yardımcılarını ilk günden paketlemek, yalnızca ham
Markdown saklamak ve tablo işaretlemesini ilk sürümde dönüştürmek değerlendirildi.

**Sonuçlar.** Tablo dönüşümü ve yardımcıların gerçek hosted fixture üzerinde
karşılaştırılması Sprint 2’ye kalır.
