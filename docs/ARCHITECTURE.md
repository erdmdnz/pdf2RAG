# Mimari

```mermaid
flowchart LR
    PDF[Kaynak PDF] --> I[ingestion]
    I --> N[providers.nvidia_parse]
    N --> R[Ham yanıt]
    R --> P[parsing]
    P --> S[ParsedPage JSON]
    S --> E[exporters]
    E --> O[Markdown ve birleşik JSON]
```

`cli` kullanıcı girdisini ve çıkış kodlarını yönetir. `config` süreç ortamını
doğrular. `ingestion` kaynak baytlarını hash’ler ve aynı baytlardan PDF’yi açar.
PyMuPDF, seçili CropBox ve PDF rotasyonunu uygulayarak RGB PNG üretir.

`providers.nvidia_parse` HTTP isteğini hazırlar, timeout uygular, HTTP ve gövde
hatalarını sınıflandırır. `runner` manifest durumlarını kaydeder ve doğrulanmadan
önce yanıt gövdesini arşivler. `parsing` NVIDIA öğe dizisini sağlayıcıdan bağımsız
bloklara taşır. `exporters` yerel Pydantic kayıtlarından çıktı üretir.
`storage` dosyayı aynı dizindeki geçici dosyaya yazar, diske aktarır ve atomik
olarak hedefe taşır. Atomiklik tek dosya düzeyindedir.

Bir çalıştırma seçilen sayfaları gruplar halinde sırayla işler. Belge kimliği dosya içeriğine,
çalıştırma kimliği UTC zamanına ve UUID’ye dayanır. Bu sayede farklı
çalıştırmalar aynı ham veya türetilmiş dosyaların üzerine yazmaz. Bir kesinti
manifestte bekleyen veya yarım bir durum bırakabilir. Resume, aynı belge, profil
ve piksel verisi için ham checkpoint’i hash ve şema üzerinden doğrular, sonra
export dosyalarını ayrı bir çalıştırmada üretir.

Yerel `web` modülü tarayıcıdan gelen dosya parçalarını geçici diskte birleştirir.
Tek bir işleyici hazır belgeleri sıralı olarak `runner` üzerinden işler. API
boyut sınırı veya render piksel sınırı aşılırsa `regions` sayfayı aynı DPI’da
böler. `audit` yerel artefaktları denetler. `normalization` sürümlü, kaynak
aralıklı semantik çıktı üretir.

Yeni sağlayıcılar kendi HTTP ve ayrıştırma modüllerini, mevcut blok ve sayfa
şemalarını kullanabilir. Çıkarım modülleri retrieval veya cevap üretme
katmanlarına bağımlı değildir.
