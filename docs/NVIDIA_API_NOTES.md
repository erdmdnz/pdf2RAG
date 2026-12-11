# NVIDIA Nemotron 3.5 Parse API

## Akademik OCR için Omni JSON yanıtı

Barındırılan Nemotron 3 Nano Omni uç noktasının yayımlanan istek
sözleşmesinde `response_format` veya `json_schema` alanı belgelenmiyor.
İstem tek bir JSON nesnesi istiyor. Uygulama yinelenen JSON anahtarlarını
reddediyor, zarfı ve öğeleri doğruluyor ve ham yanıtı önce arşivliyor.
Sınıra ulaşan, tamamlanmayan, zaman aşımına uğrayan veya zarfı geçersiz olan
işler web ve `refine` komutunda sayfa başına bir ek istek alır.
Doğrulama bu değişiklikte mock isteklerle yapıldı.
[NVIDIA Omni API başvurusu](https://docs.api.nvidia.com/nim/reference/nvidia-nemotron-3-nano-omni-30b-a3b-reasoning-infer)

Belge inceleme tarihi 2026-12-10.

## Hosted sözleşme

- `POST https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-parse/parse`.
- Bearer kimlik doğrulaması ve `Accept: application/json`.
- `multipart/form-data` içindeki zorunlu `document` parçası, tek PNG veya JPEG
  sayfa görseli taşır. Belirtilen ortam türleri `image/png`, `image/jpeg` ve
  `image/jpg`. PDF istemci tarafında render edilir.
- 100 MiB sınırı başlık ve ayraçlarıyla multipart gövdesine uygulanır. İstemci
  kodlanmış gövdenin uzunluğunu denetler.
- İsteğe bağlı `options` parçası `application/json` olarak gönderilir.
  Hosted örneğinde `options.decoding.max_output_tokens` kullanılır. Modeli
  URL seçer. İstek gövdesine `model` alanı eklenmez.
- Başarılı JSON, model çıktısını `content`, bitiş nedenini `finish_reason`,
  üretim tokenlarını `usage.output_tokens` alanında döndürür. Hosted referansı
  `stop` ve `length` değerlerini listeler. İstemci bütün `stop` dışı değerleri
  incelemeye işaretler. Hosted servis yapı sürümü ve kota bilgisi bilinmiyor.
- Hosted referansı 400, 404, 413, 415, 422, 500, 503 ve 504 hatalarını belgeler.
  İstemci ayrıca 401, 403, 429, 502, timeout ve ağ hatalarını sınıflandırır.

[Hosted API referansı](https://build.nvidia.com/nvidia/nemotron-3.5-parse/apireference)

## Self-hosted NIM ve model

NIM rehberi, her kenar için en az 17 piksel, 1664×2048 model giriş alanı ve
varsayılan 9000 çıktı tokenı (düşürülebilir aralık 1–9000) belirtir. 300 DPI
PDF örneğidir. Proje 150 DPI ile başlar ve çözünürlüğü kullanıcı ayarlar.
NIM, 9000 token sonrasında devam mekanizması belgelemiyor.

Self-hosted `options.decoding` ayrıca `repetition_penalty`, `temperature`,
`repetition_detection` ve `prompt` kabul eder. `prompt` alanları
`predict_bbox`, `predict_classes`, `output_format` ve `predict_text_in_pic`
şeklindedir. Tekrar algılama `min_pattern_size`, `max_pattern_size`,
`min_count` alanlarını kullanır ve `repetition` sonucuyla kesebilir.
NIM, 503 için `Retry-After` belgelemektedir. Hosted profilinde Sprint 1
yalnızca hosted örneğinin gösterdiği token ayarını gönderir.

[NIM kullanım rehberi](https://docs.nvidia.com/nim/ingestion/parse/latest/use-the-api.html)
ve [NVIDIA model referansı](https://docs.api.nvidia.com/nim/reference/nvidia-nemotron-3_5-parse)

## Post-processing

Hosted ve NIM örnekleri aynı koordinat-öğe biçimini gösteriyor. NVIDIA’nın
`postprocess_document` ve `PostprocessOptions` yardımcıları, var olan bir
tahminden blok, piksel kutusu ve Markdown üretebilir. `postprocess_text`
tablo metninden HTML, LaTeX, CSV ve JSON gibi biçimleri üretebilir.
Hiyerarşik JSON ve HTML hücre birleştirmelerini koruyabilir. NVIDIA’nın
örnek çalışma ortamı Beautiful Soup, Pillow, NumPy ve httpx listeler.
İncelenen yardımcı belge revizyonu `73acd66`. `postprocessing.py` uyumluluk
modülü (`dca5b2d`) OpenMDW 1.1 lisansını işaretler. Model kartında OpenMDW 1.1,
tokenizer için NVIDIA referansında CC BY 4.0 belirtilir.

Yerel karşılaştırmada resmî `postprocess_document` revizyonu `b2df0e5`,
sunum sezgileri kapalıyken sentetik paragraf ve tablo için blok sınıfı, sırası,
metni, kutuları ve birleştirilmiş hücreleri aynı şekilde çıkardı. Karşılaştırma
ayrı dizinde yapıldı. Projenin çalışma bağımlılıklarına NVIDIA kaynak kodu
eklenmedi. Çıktı sınırında kesilen HTTP 200 yanıtları arşivlenir ve sayfa incelemeye ayrılır.

[Model kartı](https://huggingface.co/nvidia/Nemotron-3.5-Parse)
, [post-processing rehberi](https://huggingface.co/nvidia/Nemotron-3.5-Parse/blob/main/docs/postprocessing.md)
ve [karşılaştırılan NVIDIA yardımcıları](https://huggingface.co/nvidia/Nemotron-3.5-Parse/tree/b2df0e5fcedd292f502e92255d5d3db5b8070685/nemotron_parse)

## Omni ve embedding

Omni, `POST /v1/chat/completions` çağrısında kullanıcı mesajına metin ve PNG
`image_url` ekler. Yanıtın bitiş nedeni ve öneri şeması ayrıca doğrulanır.
Embedding, `POST /v1/embeddings` çağrısında indeks metni için `passage`, arama
ifadesi için `query` kullanır. 1B ve 8B ayrı indekslere yazılır.

[Omni API](https://build.nvidia.com/nvidia/nemotron-3-nano-omni-30b-a3b-reasoning/apireference),
[Embed 1B API](https://build.nvidia.com/nvidia/nemotron-3_5-embed-1b/apireference)
ve [Embed 8B API](https://build.nvidia.com/nvidia/nemotron-3_5-embed-8b/apireference).

## İsteğe bağlı sağlayıcılar

`rag-index --embeddings --embedding-model bge-m3` ve
`rag-eval --compare --embedding-model bge-m3` yerel Ollama kullanır. Metin
`127.0.0.1:11434/api/embed` adresine dizi olarak gönderilir ve kırpma kapatılır.
Ollama'da `bge-m3` modelinin kurulu olması gerekir.
[Ollama embedding sözleşmesi](https://docs.ollama.com/api/embed).

`rag-answer <evidence.jsonl> <soru> --provider <ollama|nvidia|openai> --model <model>`
yalnızca seçilen kanıt paketini gönderir. Üç profil Chat Completions kullanır.
`rag-search --evidence-output <yeni.jsonl>` bulunan kanıt parçalarını bu biçimde yazar.
`openai` profili `--endpoint` ile uyumlu sunucu seçebilir. Özel uç noktanın
anahtarı `PDF2RAG_COMPLETIONS_KEY`, varsayılan OpenAI anahtarı `OPENAI_API_KEY`
değişkeninden okunur. NVIDIA mevcut `NVIDIA_API_KEY` değişkenini kullanır.
Ollama yerel bağlantıda anahtar istemez. Sonuç taslak olarak işaretlenir ve
alıntılar gönderilen kanıtla karşılaştırılır.
[NVIDIA NIM API](https://docs.nvidia.com/nim/large-language-models/latest/api-reference.html),
[Ollama uyumluluğu](https://github.com/ollama/ollama/blob/main/docs/api/openai-compatibility.mdx),
[OpenAI Chat Completions](https://developers.openai.com/api/reference/python/resources/chat/subresources/completions/methods/create).
