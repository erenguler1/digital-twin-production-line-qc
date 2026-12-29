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

## Newton v1 taramaları (38 ürün, 19 Aralık 2026)

Cem'in test ürünleri: her kategoride eğitimde olmayan 3 sağlam; kusurlar bulge / concavity / scratch.
Defter: `notebooks/04_newton_v1_deneyleri.ipynb`. Eşikler bu taramalardan hesaplandı (aşağıdaki kural).

| Kategori | Ürün (kusurlu) | O-AUROC | Sağlam max | Kusurlu min | Kabul / Kalite sor. / Ret | Kaçan kusurlu | Ort. süre |
|---|---|---|---|---|---|---|---|
| bottle0 | 9 (6) | 1,000 | 1,696e-4 | 2,694e-4 | 3 / 0 / 6 | 0 | 78 ms |
| bowl0 | 11 (8) | 0,958 | 1,616e-4 | 1,582e-4 | 0 / 4 / 7 | 0 | 132 ms |
| cup0 | 9 (6) | 1,000 | 3,689e-4 | 4,165e-4 | 3 / 1 / 5 | 0 | 158 ms |
| jar0 | 9 (6) | 0,944 | 1,942e-4 | 1,789e-4 | 0 / 4 / 5 | 0 | 113 ms |

Kusur türüne göre (sağlamlara karşı O-AUROC): bulge ve concavity her kategoride 1,000; istisnalar
jar0 bulge 0,889 (jar0_bulge3, skor 1,79e-4, sağlamların arasında) ve bowl0 scratch 0,833 (bowl0_scratch1,
skor 1,58e-4). Bu iki ürün kalite sorumlusuna gidiyor, hiçbir kusurlu kabul edilmiyor.

Toplam: 26 kusurlunun 23'ü otomatik ret, 3'ü kalite sorumlusu, 0'ı kabul. 12 sağlamın 6'sı kabul
(bottle0, cup0), 6'sı kalite sorumlusu (jar0 ve bowl0'ın tamamı). Ürün başına model süresi en fazla
465 ms (ilk çağrı), ortalaması 78–158 ms; hedef ≤ 1 sn.

Eşik kuralı (recall odaklı, `scripts/model_degerlendir.py` → `esik_hesapla`):
`alt = min(sağlam_max × 1,2 ; kusurlu_min × 0,9)`, `ust = max(sağlam_max × 1,2 ; kusurlu_min)`.
Hiçbir kusurlu "kabul" almaz; sağlamlara taramadan taramaya oynama için %20 pay bırakılır; çakışma
bölgesi kalite sorumlusuna gider.

| Kategori | alt | ust |
|---|---|---|
| bottle0 | 2,036e-4 | 2,694e-4 |
| bowl0 | 1,424e-4 | 1,940e-4 |
| cup0 | 3,749e-4 | 4,427e-4 |
| jar0 | 1,610e-4 | 2,331e-4 |

Sınırlar ve yorum:
- Eşikler ve sonuçlar aynı 38 taramadan; her kategoride yalnızca 3 sağlam var. Sonuç iyimserdir; tek açı ve
  gürültü deneyleri (eşikleri görmemiş veri) dayanıklılığın asıl ölçüsü olacak.
- jar0 ve bowl0'da sağlam ve kusurlu skorlar çakışıyor; recall'u korumak için bu kategorilerde sağlamların
  hepsi kalite sorumlusuna gidiyor. Yük kabul edilemezse alt eşik yükseltilebilir, ama o zaman jar0_bulge3 ve
  bowl0_scratch1 gibi ürünler kabul edilir.
- Küçük yüzey kusurlarında (scratch) ortalama skor zayıf; nokta skorlarının en yükseği ayırıyor (bowl0 sağlamlarda
  ≤ 0,9e-3, scratch'lerde ≥ 1,46e-3). Ortalama yerine en yüksek k noktanın ortalaması sonraki iyileştirme adayı.
- `sure_dosya_dahil_s` (~1 sn) Colab'da Drive'dan dosya okuma süresidir; hatta nokta bulutu bellekten gelir.

## Dayanıklılık deneyleri: gürültü ve tek açı (19 Aralık 2026)

v1'in 38 ürününden türetilen taramalar (aynı ürün, aynı duruş; değişen tek şey test edilen faktör;
üreten betik `scripts/deney_taramalari.py`). Gürültü σ normalize birim küreye göre (ürün boyutunda
~0,5 / 1 / 2 mm). Tek açı: tek kamera, bandın dış tarafından 30° yukarıdan; görünmeyen noktalar Katz HPR
ile ayıklandı (~%37 nokta kalıyor, ortalama 15 bin). Eşikler v1'den, değiştirilmeden kullanıldı.

O-AUROC:

| Kategori | v1 (ideal) | σ 0,005 (~0,5 mm) | σ 0,01 (~1 mm) | σ 0,02 (~2 mm) | Tek açı |
|---|---|---|---|---|---|
| bottle0 | 1,000 | 0,722 | 0,833 | 0,667 | 0,833 |
| bowl0 | 0,958 | 0,917 | 0,875 | 0,750 | 0,583 |
| cup0 | 1,000 | 0,833 | 0,944 | 0,889 | 0,333 |
| jar0 | 0,944 | 0,944 | 0,889 | 0,444 | 0,333 |
| **Ortalama** | **0,976** | **0,854** | **0,885** | **0,688** | **0,521** |

Bulgular:
1. **Tek açı:** Ortalama O-AUROC 0,52, yani rastgele tahmin düzeyinde; cup0 ve jar0'da 0,33. Ürünün bir
   yüzü görünmeyince model eksik yüzeyi de kusur sanıyor. Çok açılı tarama istasyonu bu sonuçla
   zorunlu hale geliyor.
2. **Gürültü:** Ayırma gücü gürültüyle düşüyor; ~0,5–1 mm'de ortalama 0,85–0,89 (hedef 0,80'in üstünde),
   ~2 mm'de 0,69 (altında). σ 0,005 ile 0,01 arasındaki ters sıra kategori başına 9 ürünlük örneklemin
   oynaklığından.
3. **Eşikler taşınmıyor:** Skorların büyüklüğü gürültüyle birlikte büyüyor (sağlamların en yüksek skoru
   ~0,5 mm'de 1,6–7,5 kat, ~2 mm'de 29–152 kat). v1 eşikleriyle bu deneylerdeki 38 ürünün tamamı "ret"
   aldı (kaçan kusurlu 0, ama sağlamların hepsi gereksiz ret). Eşikler, istasyonun gerçek tarayıcı
   gürültüsünde sağlam ürünlerle yeniden kalibre edilmeli.
4. **Kusur türü:** Gürültü arttıkça önce küçük kusurlar kayboluyor: bowl0 scratch 0,83 → 0,67 → 0,50 → 0,33.

Sonuç ve rapor kararları (Eren ile, 19 Aralık):
- **İstasyon gereksinimi:** çok açılı tarama + tarama gürültüsü ≤ ~1 mm.
- **Tek açı:** tam yüzeyle eğitilmiş model tek açılı veriye taşınamıyor; çok açılı istasyon kararının kanıtı.
- **Kalibrasyon adımı:** tarama düzeni (tarayıcı, açı, gürültü) değişirse eşikler sağlam ürünlerle yeniden
  kalibre edilir (`scripts/model_degerlendir.py --esik-kaynagi newton --esik-yaz configs/thresholds.json`).
  Eşiklerin taşınmaması da bir bulgu.
- Hat ve video v1 skorlarıyla (`data/newton_scans_v1/skorlar.csv`) çalışır.
- Kategori başına 3 sağlam olduğu için AUROC oynak; gürültü 5 tohumla yeniden üretilip ortalama ± sapma
  verilecek (`notebooks/05_gurultu_tohum_filtre.ipynb`).
- Gürültü azaltma denendi (aşağıda, 20 Aralık). PatchCore gelecek çalışma.

## Tohumlu gürültü ve gürültü azaltma (20 Aralık 2026)

Gürültü v1'den defterde üretildi (Eren'in `gurultulu(pts, sigma, tohum)`, tohum 0–4; her σ için 5 tekrar).
Gürültü azaltma skordan önce uygulanır (`ON_FILTRE`, hatta varsayılan kapalı):
`knn:16` (16 komşu ortalaması), `duzlem:32` / `duzlem:64` (32 / 64 komşuya oturtulan yerel düzleme izdüşüm).
Eşikler her ayarda v1'den. Defter: `notebooks/05_gurultu_tohum_filtre.ipynb`; ham sonuç `docs/gurultu_filtre_auroc.csv`.

Ortalama O-AUROC (4 kategori), 5 tohum ortalaması ± standart sapma:

| Deney | Filtresiz | knn:16 | duzlem:32 | duzlem:64 |
|---|---|---|---|---|
| İdeal (v1) | 0,976 | 0,924 | 0,972 | **1,000** |
| σ 0,005 (~0,5 mm) | 0,876 ± 0,039 | 0,901 ± 0,015 | 0,964 ± 0,008 | **0,977 ± 0,018** |
| σ 0,01 (~1 mm) | 0,837 ± 0,028 | 0,875 ± 0,050 | **0,904 ± 0,012** | 0,901 ± 0,017 |
| σ 0,02 (~2 mm) | 0,592 ± 0,085 | 0,752 ± 0,048 | 0,722 ± 0,075 | **0,816 ± 0,055** |
| Tek açı | 0,521 | 0,545 | 0,528 | **0,611** |

![O-AUROC: gürültü, tek açı ve gürültü azaltma](gurultu_filtre_auroc.png)

Bulgular:
1. Tohumlarla gürültü etkisi düzenli: filtresiz 0,98 → 0,88 → 0,84 → 0,59. Tek tohumlu denemede görülen ters sıra
   (σ 0,005 < σ 0,01) örneklem oynaklığıymış.
2. **Yerel düzleme izdüşüm (duzlem:64) en iyi ayar:** ideal taramada kayıp yok (1,000), ~2 mm gürültüde
   O-AUROC'u 0,59'dan 0,82'ye çıkarıyor (hedefin üstü). ~1 mm'ye kadar 0,90–0,98.
3. Basit komşu ortalaması (knn:16) küçük kusurları da yumuşatıyor; ideal taramada 0,98 → 0,92'ye düşürüyor.
4. Gürültü azaltma tek açıyı kurtarmıyor (en iyi 0,61): sorun gürültü değil, görünmeyen yüzey. Çok açılı istasyon
   kararı geçerli.
5. Zayıf kategori bottle0: ~1 mm'de her ayarda ~0,70.

Rapor için: istasyon gereksinimi çok açılı tarama; gürültü ≤ ~1 mm (filtresiz) ya da ≤ ~2 mm (duzlem:64 ön
işlemesiyle). Filtre açılırsa eşikler aynı filtreyle yeniden kalibre edilmeli. Hat ve video filtresiz v1
skorlarıyla çalışır; filtre hatta varsayılan olarak kapalıdır (Eren ile, 24 Aralık).

**Hat hızı ve süre (filtrenin kapalı olmasının gerekçesi):** Final hatta ürünler tarayıcıdan ~1,08 sn'de bir geçiyor
(`kararlar.csv`, `zaman_s`). Filtresiz skorlama ürün başına ~0,08–0,16 sn ile bu aralığa rahatça sığıyor.
duzlem:64 filtresi CPU'da tek başına ~0,7 sn sürüyor (k-d ağacı ve yerel düzlem hesabı); skorlama ~0,9 sn'ye çıkar
ve zaman payını büyük ölçüde tüketir. Filtre açılacaksa filtre GPU'da ya da paralel çalıştırılmalı veya bant yavaşlatılmalı.

### Önceki deney (16–17 Aralık, 6 prototip taraması)

O deneydeki eşikler (artık geçersiz): bottle0 Newton taramalarına göre; jar0, cup0, bowl0 veri seti skorlarından
(alt = sağlamların en yükseği ile kusurluların en düşüğünden küçük olanı, üst = büyük olanı).
Newton'da bu kategorilerin taramaları gelince yeniden ayarlanacak.

Sonraki tarama turu (Eren): sağlamlar eğitimde olmayan şişeler (test setindeki positive'ler), kusurlular
bulge + concavity, `kusur_turu` sütunu, isteğe bağlı gürültü; tek açıdan tarama ayrı deney ("neden çok
açılı istasyon" sorusunun kanıtı). Eşikler, özellikle jar0 ve cup0, bu turdan sonra birlikte gözden geçirilecek.

Sınırlar: Newton testindeki 3 sağlam ürün aynı şekil (bottle0_template0, modelin eğitim örneği),
3 kusurlu ürün de aynı şekil (bottle0_bulge0). Taramalar mesh yüzeyinden örnekleme; gizlenme ve
gürültü yok. Bu sonuç hattın uçtan uca çalıştığını gösterir, genel başarıyı göstermez.
