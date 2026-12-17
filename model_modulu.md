# Model modülü (src/qc_twin/model)

Hazır AF3AD modeli (PO3AD + AF3AD, Anomaly-ShapeNet kategori modelleri) ile tek ürünlük anomali skoru.

## Arayüz

```python
from qc_twin.model.urun_skorla import urun_skorla, karar_ver
skor, nokta_skorlari = urun_skorla(nokta_bulutu, kategori)
karar = karar_ver(skor, kategori)   # "kabul" | "kalite_sorumlusu" | "ret"
```

| | Açıklama |
|---|---|
| `nokta_bulutu` | (N, 3) dizi ya da `.npy` / `.pcd` yolu. Yalnızca x, y, z. Önerilen: ~40 000 nokta, ürünün tam yüzeyi. Normalizasyon fonksiyonun içinde yapılır (birim küreye zaten normalize edilmiş girdi de olur). |
| `kategori` | `"bottle0"`, `"jar0"`, `"cup0"`, `"bowl0"` |
| `skor` | float. Nokta skorlarının ortalaması. Büyük = kusurlu. |
| `nokta_skorlari` | (N,) dizi, girdiyle aynı sırada. Her noktanın modelce tahmin edilen sapması (|offset| toplamı). Kusur haritası bundan çizilir. |

Karar kuralı (`configs/thresholds.json`, JAD kararı):
`skor < alt` → kabul · `alt ≤ skor < ust` → kalite sorumlusu (insan kontrolü) · `skor ≥ ust` → ret.
Recall için alt eşik temkinli (düşük) tutulur: kusurlu ürün en kötü ihtimalle insana gider, kabul edilmez.

Kusur haritası: `qc_twin.model.kusur_haritasi` — `renklendir(nokta_skorlari, kategori)` (N, 3) RGB verir
(gri → sarı → kırmızı, ölçek kategori eşiğinden, ürünler arasında sabit); `kusur_haritasi_ciz(...)` PNG,
`pcd_kaydet(...)` renkli PCD üretir.

İç adımlar (AF3AD test adımıyla aynı): CenterShift (x, y kutu merkezi; z tabanı 0) → NormalizeCoord
(ağırlık merkezi 0, en uzak nokta 1) → MinkowskiEngine voksel (0,03) → MinkUNet34C + offset başı →
nokta başına sapma. Model kategori başına bir kez yüklenir, sonra GPU'da kalır.

Ortam: NVIDIA GPU, CUDA 12.8, PyTorch 2.9.1 (cu128), MinkowskiEngine 0.5.4. Kurulum: `notebooks/03_model_uyarlama_esik.ipynb`.

## Sonuçlar (Colab T4, 17 Aralık 2026)

Veri seti (Anomaly-ShapeNet test örnekleri, `urun_skorla` ile; 9 Aralık değerlendirmesiyle birebir aynı skorlar):

| Kategori | O-AUROC | Sağlam max | Kusurlu min | Ort. süre |
|---|---|---|---|---|
| bottle0 | 1,000 | 1,5156e-4 | 2,0548e-4 | 68 ms |
| jar0 | 1,000 | 1,4374e-4 | 1,4851e-4 | 76 ms |
| cup0 | 1,000 | 1,7874e-4 | 1,8545e-4 | 108 ms |
| bowl0 | 0,996 | 1,7787e-4 | 1,5965e-4 | 85 ms |

Newton taramaları (bottle0, 6 ürün, 40 000 nokta):

| Ürün | Gerçek | Skor | Veri seti eşiğiyle | Newton eşiğiyle | Süre |
|---|---|---|---|---|---|
| 0 | sağlam | 1,6438e-4 | kalite sorumlusu | kabul | 54 ms |
| 1 | kusurlu | 1,4969e-3 | ret | ret | 78 ms |
| 2 | sağlam | 2,1374e-4 | ret | kabul | 79 ms |
| 3 | kusurlu | 1,2117e-3 | ret | ret | 84 ms |
| 4 | sağlam | 1,7253e-4 | kalite sorumlusu | kabul | 79 ms |
| 5 | kusurlu | 1,0240e-3 | ret | ret | 94 ms |

Newton O-AUROC 1,000. Veri seti eşikleriyle 3/6 doğru (kusurluların hepsi ret; sağlamlardan ikisi kalite
sorumlusuna, biri gereksiz yere ret); Newton'a göre ayarlanan bottle0 eşikleriyle (alt 3,0e-4, üst 9,0e-4) 6/6 doğru.
Süre ürün başına en fazla 108 ms (hedef ≤ 1 sn).

Eşikler: bottle0 Newton taramalarına göre; jar0, cup0, bowl0 şimdilik veri seti skorlarından
(alt = sağlamların en yükseği ile kusurluların en düşüğünden küçük olanı, üst = büyük olanı).
Newton'da bu kategorilerin taramaları gelince yeniden ayarlanacak.

Sonraki tarama turu (Eren): sağlamlar eğitimde olmayan şişeler (test setindeki positive'ler), kusurlular
bulge + concavity, `kusur_turu` sütunu, isteğe bağlı gürültü; tek açıdan tarama ayrı deney ("neden çok
açılı istasyon" sorusunun kanıtı). Eşikler, özellikle jar0 ve cup0, bu turdan sonra birlikte gözden geçirilecek.

Sınırlar: Newton testindeki 3 sağlam ürün aynı şekil (bottle0_template0, modelin eğitim örneği),
3 kusurlu ürün de aynı şekil (bottle0_bulge0). Taramalar mesh yüzeyinden örnekleme; gizlenme ve
gürültü yok. Bu sonuç hattın uçtan uca çalıştığını gösterir, genel başarıyı göstermez.
