# Sistem Test ve Doğrulama Raporu

**Proje:** Üretim Hattı Kalite Kontrolü için Dijital İkiz Yaklaşımı (A Digital Twin Approach for Production Line Quality Control)
**Ders:** 152117011 Tasarım Süreçleri, ESOGÜ Bilgisayar Mühendisliği, Grup B
**Analiz, test ve raporlama:** Muhammed Yıldırım · **Tarih:** 29 Aralık 2026

## 1. Özet

- 38 ürünlük hat testinde **26 kusurlu ürünün hiçbiri kabul edilmedi** (23 ret, 3 kalite sorumlusu).
- Robot istasyonu **38/38 ürünü kararına uygun bölgeye** götürdü; hat hızı **17,2 ürün/dk**.
- İdeal ve yaklaşık 1 mm'ye kadar gürültülü taramada **ortalama** O-AUROC hedefi (≥ 0,80) sağlandı.
- **Tek açılı tarama yetersiz:** en iyi ayarda ortalama O-AUROC 0,61.
- Bu sonuçlar iyimserdir: eşikler, test edilen 38 ürünün kendi skorlarından hesaplandı (bkz. Bölüm 7).

## 2. Test kapsamı ve yöntem

| Katman | Nasıl doğrulandı | Kanıt |
| --- | --- | --- |
| Eşikler ve karar kuralı | Otomatik test | `configs/thresholds.json`, `karar_ver` |
| 38 ürünlük hat testi kayıtları | Otomatik test (kayıtlı sonuçlar) | `data/newton_scans_v1/kararlar.csv`, `skorlar.csv` |
| Dayanıklılık hedefi | Otomatik test (kayıtlı sonuçlar) | `docs/gurultu_filtre_auroc.csv` |
| Model çıkarımı (GPU) | Colab T4 ölçümü, otomatik test yok | `docs/model_modulu.md` |
| Newton simülasyonu | Simülasyon koşusunun kaydı, otomatik test yok | `scripts/entegrasyon.py`, `kararlar.csv` |
| Kalite sorumlusu paneli | Otomatik test yok | `app/panel/sablon.html` |

Otomatik testler `tests/test_system.py` dosyasındadır; GPU ve Newton gerektirmez:

```bash
pip install pytest numpy
python -m pytest tests -v
```

**Sonuç (29 Aralık 2026):** 37 testin 37'si geçti. Testler modeli ve simülasyonu yeniden çalıştırmaz; kayıtlı çıktıların tutarlılığını doğrular.

| Test grubu | Doğrulanan |
| --- | --- |
| Eşik dosyası | 4 kategori var; `0 < alt < ust` |
| Karar sınırları | `skor < alt` kabul; `alt ≤ skor < ust` kalite sorumlusu; `skor ≥ ust` ret; geçersiz (NaN) skor kabul edilmiyor; eşik yoksa kalite sorumlusu |
| Parti bölme | Partide en fazla 6 ürün, 3 ret, 3 kalite sorumlusu; 38 ürünün her biri bir kez dağıtılıyor |
| Kod tutarlılığı | `entegrasyon.py` içindeki karar kuralı ve yedek eşikler model modülü ve eşik dosyasıyla aynı |
| Kayıt bütünlüğü | 38 tekil ürün; kaçan kusur 0; ayıklama 38/38; `skor_kaynagi = model_v1` |
| Yeniden üretilebilirlik | Kararlar skor + eşikten, eşikler de `esik_hesapla` kuralıyla v1 skorlarından yeniden elde ediliyor |
| Dayanıklılık | İdeal, σ 0,005 ve σ 0,01 koşullarında dört filtre ayarında ortalama O-AUROC ≥ 0,80 |

## 3. Final hat testi (38 ürün)

Test seti: 4 kategori (bottle0, jar0, cup0, bowl0), 12 sağlam ve 26 kusurlu ürün, ürün başına 40.000 noktalık tarama.

### 3.1 Karar dağılımı

| Gerçek durum | Kabul | Kalite sorumlusu | Ret | Toplam |
| --- | --- | --- | --- | --- |
| Sağlam | 6 | 6 | 0 | 12 |
| Kusurlu | **0** | 3 | 23 | 26 |
| **Toplam** | **6 (%15,8)** | **9 (%23,7)** | **23 (%60,5)** | **38** |

- Otomatik sonuçlanan (kabul + ret): 29/38 (%76,3). İnsan kontrolüne giden: 9/38 (%23,7).
- Sağlam ürünlerin yarısı (6/12) kalite sorumlusuna gidiyor; hiçbiri doğrudan ret almıyor.

### 3.2 Kategori bazında

| Kategori | Ürün (kusurlu) | Kabul | Kalite sor. | Ret | O-AUROC (filtresiz) |
| --- | --- | --- | --- | --- | --- |
| bottle0 | 9 (6) | 3 | 0 | 6 | 1,000 |
| bowl0 | 11 (8) | 0 | 4 | 7 | 0,958 |
| cup0 | 9 (6) | 3 | 1 | 5 | 1,000 |
| jar0 | 9 (6) | 0 | 4 | 5 | 0,944 |

jar0 ve bowl0'da sağlam ve kusurlu skorlar çakıştığı için bu iki kategorideki sağlam ürünlerin tamamı kalite sorumlusuna gidiyor.

### 3.3 Kusur türü bazında

| Kusur türü | Ürün | Ret | Kalite sorumlusu | Kabul |
| --- | --- | --- | --- | --- |
| bulge | 12 | 11 | 1 (`jar0_bulge3`) | 0 |
| concavity | 12 | 11 | 1 (`cup0_concavity2`) | 0 |
| scratch | 2 | 1 | 1 (`bowl0_scratch1`) | 0 |

### 3.4 Hız ve darboğaz

| Ölçüm | Değer | Kaynak |
| --- | --- | --- |
| Hat süresi (İstasyon 2, 38 ürün) | 132,7 s | `final_video.py` |
| Hat hızı | 17,2 ürün/dk | `README.md`, `final_video.py` |
| Robotun aldığı ürün | 32/38 (ret + kalite) | `kararlar.csv` |
| Toplam bant duruşu | 70,9 s (sürenin yaklaşık %53'ü) | `kararlar.csv`, `bant_durus_s` toplamı |
| Robotun aldığı ürün başına ortalama duruş | 2,22 s | 70,9 / 32 |
| Tarama kapısından geçiş aralığı (İstasyon 1, parti içi) | yaklaşık 1,08 s | `kararlar.csv`, `zaman_s` |
| Model süresi, ürün başına | ortalama 78–158 ms, en fazla 465 ms (ilk çağrı) | `docs/model_modulu.md` |

**Darboğaz robot koldur.** Model süresi tarama aralığının çok altında kalırken, bant sürenin yarısından fazlasında robotu bekliyor. Bu test setinde ürünlerin %84'ü robota gittiği için etki büyüktür; kusur oranı daha düşük bir hatta duruş sayısı azalır (bu durum ayrıca ölçülmedi).

İki istasyon ayrı simüle edildi; 17,2 ürün/dk uçtan uca tek bir canlı koşunun değil, İstasyon 2 parti sürelerinin toplamına dayanır.

## 4. Dayanıklılık deneyleri

Aynı 38 üründen, tek bir etken değiştirilerek türetilen taramalar. Gürültü σ, birim küreye normalize buluta göredir (ürün boyutunda yaklaşık 0,5 / 1 / 2 mm). Gürültü koşulları 5 tohum ortalaması ± standart sapma; ideal ve tek açı tek koşudur.

### 4.1 Ortalama O-AUROC (4 kategori)

| Koşul | Filtresiz | knn:16 | duzlem:32 | duzlem:64 |
| --- | --- | --- | --- | --- |
| İdeal | 0,976 | 0,924 | 0,972 | 1,000 |
| σ 0,005 (~0,5 mm) | 0,876 ± 0,039 | 0,901 ± 0,015 | 0,964 ± 0,008 | 0,977 ± 0,018 |
| σ 0,01 (~1 mm) | 0,837 ± 0,028 | 0,875 ± 0,050 | 0,904 ± 0,012 | 0,901 ± 0,017 |
| σ 0,02 (~2 mm) | **0,592** ± 0,085 | **0,752** ± 0,048 | **0,722** ± 0,075 | 0,816 ± 0,055 |
| Tek açı | **0,521** | **0,545** | **0,528** | **0,611** |

Kalın değerler 0,80 hedefinin altındadır.

### 4.2 `duzlem:64` filtresinin etkisi

- 2 mm gürültüde ortalama O-AUROC 0,592'den 0,816'ya çıkıyor; pay dardır (standart sapma 0,055).
- İdeal taramada kayıp yok (1,000).
- Her kategoride yeterli değil: bottle0 1 mm'de 0,689, cup0 2 mm'de 0,611.
- CPU'da tek başına yaklaşık 0,7 s sürüyor (`docs/model_modulu.md`). **Hatta varsayılan olarak kapalıdır.**
- Açılırsa eşikler aynı filtreyle yeniden kalibre edilmelidir.

### 4.3 Kategori ortalaması tek tek hedefi garanti etmiyor

bottle0, 1 mm gürültüde dört ayarın hiçbirinde 0,80'e ulaşmıyor (0,689–0,722). Filtresiz 0,5 mm'de de 0,744'tür. "≤ 1 mm'de hedef sağlanıyor" ifadesi yalnızca **dört kategorinin ortalaması** için geçerlidir.

### 4.4 Tek açılı tarama neden yetersiz?

- Tek kamera yüzeyin arka tarafını göremiyor; noktaların yaklaşık %37'si kalıyor.
- Model tam yüzey taramasıyla çalışacak şekilde hazırlanmış; eksik yüzeyi de sapma olarak değerlendiriyor (`docs/model_modulu.md` yorumu).
- Filtresiz sonuçlar: bottle0 0,833, bowl0 0,583, cup0 0,333, jar0 0,333.
- Filtre kurtarmıyor, çünkü sorun gürültü değil eksik yüzey.
- **Sonuç:** tarama istasyonu çok açılı olmalıdır.

### 4.5 Eşikler gürültülü taramaya taşınmıyor

`docs/model_modulu.md` kaydına göre v1 eşikleri gürültülü ve tek açılı deneylere değiştirilmeden uygulandığında 38 ürünün tamamı ret almıştır (kaçan kusur 0, ancak bütün sağlamlar gereksiz ret). O-AUROC yalnızca ayırma gücünü ölçer; **hattın gürültülü taramada doğru karar verdiğini göstermez.** Bu bulgu otomatik testlerin kapsamında değildir.

## 5. Model sonuçları (analiz fazı, veri seti)

Anomaly-ShapeNet test örneklerinde hazır AF3AD modelleri: ortalama O-AUROC 0,999, ortalama P-AUROC 0,968 (Analiz Fazı Raporu, Tablo 21). Newton taramalarında nokta bazlı gerçek etiket yoktur; sağlam referanstan 2 mm'den fazla sapan noktalar kusurlu sayıldığında ortalama P-AUROC 0,971'dir (25/26 üründe ≥ 0,85, `scripts/nokta_auroc.py`).

## 6. Gereksinim izlenebilirliği (Analiz Raporu, Tablo 32)

| No | Gereksinim (kısa) | Durum | Açıklama |
| --- | --- | --- | --- |
| İG-1 | Her ürünü 3B tara | Karşılandı | 38 ürün Newton hattında kapıdan geçerken 40.000 noktalık bulut alındı (`newton_hat.ipynb`); final video bu kayıtları kullanır |
| İG-2 | 0–1 arası skor ve nokta skor haritası | Kısmen | Nokta skor haritası panelde; skor 0–1 ölçeğinde değil, ortalama sapma (~1e-4 – 1e-3) |
| İG-3 | Yalnız sağlam örnek + yapay kusurla öğrenme | Hazır modelle | Projede eğitim yapılmadı, yayımlanmış AF3AD modelleri kullanıldı |
| İG-4 | Eşiği aşan ürün otomatik ayrılsın | Karşılandı | Üç bölgeli karara genişletildi |
| İG-5 | Ayrılan ürünler insan onayına | Karşılandı | Panelde doğrulama formu var; otomatik testi yok |
| İG-6 | Karar ve doğrulama sonucu kaydı | Kısmen | Skor ve karar `kararlar.csv`'de; doğrulama sonucu panelden ayrı CSV olarak iniyor |
| İG-7 | Vardiya raporu | Karşılandı | Paneldeki "Vardiya raporu" sekmesi; otomatik testi yok |
| İG-8 | Türü ve büyüklüğü bilinen kusurlu ürünler | Kısmen | Kusur türü kayıtlı, büyüklüğü kayıtlı değil |
| İG-9 | P-AUROC ≥ 0,85 | Karşılandı | Veri setinde 0,968; Newton taramalarında yaklaşık etiketle 0,971 |
| İG-9 | Doğru ayıklama ≥ %90 | Karşılandı | 38/38 (karara uygun bölge) |
| İG-9 | Karar süresi ≤ 1 s | Model için karşılandı | ≤ 465 ms (ön işleme dahil); tarama süresi dahil değil |

## 7. Bilinen sınırlar

1. **Eşikler ve test aynı veri:** eşikler bu 38 taramadan hesaplandı; "0 kaçan kusur" bağımsız bir test sonucu değildir.
2. **Küçük örneklem:** kategori başına yalnızca 3 sağlam, toplamda 2 scratch örneği var.
3. **"38/38" ayıklama doğruluğudur:** ürünün karara uygun bölgeye gittiğini ölçer, kararın doğruluğunu değil.
4. **Canlı kapalı döngü yok:** skorlar Colab'da önceden hesaplanıp dosyadan okunuyor.
5. **İdeal tarama:** noktalar mesh yüzeyinden örnekleniyor; gizlenme ve sensör gürültüsü yalnızca ayrı deneylerde var.
6. **Basitleştirilmiş kavrama:** vakum, ürünün kol ucuna kinematik olarak bağlanmasıyla modelleniyor; gerçek tutma başarısı ölçülmedi.
7. **Küçük yüzey kusurları:** ortalama skor scratch türünde zayıf.
8. **Güvenli durum eksik:** model yüklenemediğinde ürünü "kontrol edilemedi" olarak ayıran bir akış yok.
9. **Hat hızı:** 17,2 ürün/dk, ETİ Makine görüşmesinde aktarılan yaklaşık 6 ürün/s hızın çok altında.
10. **Simülasyon:** gerçek kamera, sensör ve fabrika ortamında doğrulama yapılmadı (kapsam dışı).

## 8. Önerilen sonraki adımlar

- Eşikleri, eşik hesabında kullanılmamış yeni sağlam ve kusurlu ürünlerle sınamak.
- Gürültülü taramada eşikleri yeniden kalibre edip karar dağılımını ölçmek.
- Tarama, ön işleme ve çıkarımı tek koşuda bağlayıp toplam süreyi ölçmek.
- Robot çevrim süresini kısaltmak ya da daha hızlı bir ayıklayıcıyı (itici) karşılaştırmak.
- scratch gibi küçük kusurlar için en yüksek k noktanın ortalamasını skor olarak denemek.