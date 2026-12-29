# A Digital Twin Approach for Production Line Quality Control

A virtual quality-control line built on the [Newton](https://github.com/newton-physics/newton) physics engine, where a 3D anomaly detection model inspects every product on a moving conveyor and a robot arm sorts out the ones that are not accepted.

[![Newton line: 3D scan station and robot sorting](prototypes/newton-line/medya/final_video.webp)](prototypes/newton-line/medya/final_video.mp4)

*Click for the full HD video. Green: accept, orange: human review, red: reject. The decisions come from the real model scores.*

> **Status:** Completed (December 2026).
> Course project for *Design Processes* (Tasarım Süreçleri), Computer Engineering, Eskişehir Osmangazi University.

## Why

Final inspection on many production lines still relies on a human operator. As lines get faster and defects get smaller, manual inspection becomes slow and inconsistent: attention drops over a shift, two operators can judge the same part differently, only samples can be checked at high speed, and rejected parts are rarely logged.

Installing an automated inspection system on a real line is expensive, and nobody knows in advance which defects it will catch. A digital twin lets us measure that in simulation first.

## How it works

```mermaid
flowchart LR
    subgraph M["Model (Colab T4 GPU)"]
        C["Pretrained AF3AD<br/>one model per category"] --> S["Anomaly score"]
        S --> G{"Two thresholds<br/>per category"}
    end
    subgraph L["Newton digital twin line"]
        D["Product<br/>(OBJ mesh)"] --> F["Station 1<br/>3D scan, 40,000 points"]
        R["Station 2<br/>robot arm"]
    end
    F -- point cloud --> C
    G -- decision --> R
    R -- accept --> H["Belt exit"]
    R -- human review --> Q["Review zone"]
    R -- reject --> X["Reject zone"]
    Q --> P["Quality inspector panel"]
    X --> P
```

1. **Scan.** Products pass a scan gate in Newton and a 40,000-point cloud is captured for each one.
2. **Score and decide.** A pretrained AF3AD model returns an anomaly score. Two category-specific thresholds turn it into accept, human review or reject.
3. **Sort.** A Franka robot arm with an emulated vacuum gripper picks the products that were not accepted; accepted products stay on the belt.
4. **Verify.** A quality inspector reviews the sorted products on a web panel that shows where the defect is.

The stations are simulated separately and exchange data through files, so scores are computed on Colab in advance; there is no live closed loop yet.

## Scope

| In scope | Out of scope |
| --- | --- |
| 3D anomaly detection model with Anomaly-ShapeNet and AF3AD | Installation in a real factory, hardware purchase |
| Newton line with conveyor, 3D scan station and sorter | Data collection with real cameras or sensors |
| Automatic sorting in simulation, human review panel | Certification and live production |
| Four product categories: bottle, bowl, cup, jar | Repairing defects (detection and sorting only) |

## Evaluation

- **Model:** point-level and object-level AUROC on Anomaly-ShapeNet
- **Line:** correct sorting rate, missed-defect rate, decision time per product

Results of the final run (38 products: 12 healthy, 26 defective):

| Metric | Result |
| --- | --- |
| Defective products accepted | 0 / 26 (23 rejected, 3 sent to human review) |
| Healthy products | 6 accepted, 6 sent to human review, 0 rejected |
| Products delivered to the zone matching their decision | 38 / 38 |
| Object-level AUROC on Newton scans (mean) | 0.976 |
| Point-level AUROC on Newton scans (mean, approximate geometric labels) | 0.971 |
| Decision time per product | 78–158 ms on average, 465 ms at most |
| Sorting speed | 17.2 products/min |

Thresholds were derived from the same 38 scans, so these results are optimistic. With noisy or single-view scans the model gets weaker and the thresholds must be recalibrated. Details: `docs/test_raporu.md` (Turkish).

## Tech stack

| Component | Tool |
| --- | --- |
| Physics simulation | Newton (on NVIDIA Warp) |
| Anomaly detection | AF3AD pretrained models (PO3AD, MinkUNet34C backbone) |
| Deep learning | PyTorch |
| Data | Anomaly-ShapeNet (OBJ meshes + PCD point clouds) |
| Compute | Google Colab, NVIDIA T4 GPU (model); CPU is enough for the line |
| Panel | Single-file HTML and JavaScript, works offline |
| Language | Python |

## Repository structure

```
.
├── src/qc_twin/model/          # scoring, decision and defect map (urun_skorla.py, kusur_haritasi.py)
├── prototypes/newton-line/     # Newton line: scan station, sorting station, final video
├── app/panel/                  # quality inspector panel (open kalite_paneli.html)
├── scripts/                    # integration, experiments, panel generation
├── notebooks/                  # Colab notebooks: model evaluation, thresholds, noise experiments
├── configs/thresholds.json     # accept / review / reject thresholds per category
├── data/                       # test products, scans, scores and decisions (see data/README.md)
├── tests/                      # system tests (python -m pytest tests)
└── docs/                       # model module notes, test report, figures
```

## Getting started

Model scoring needs an NVIDIA GPU (we use Google Colab T4). The Newton line, the tests and the panel also run on a CPU.

```bash
git clone https://github.com/erenguler1/digital-twin-production-line-qc.git
cd digital-twin-production-line-qc
pip install -r requirements.txt
```

Dataset setup is described in [`data/README.md`](data/README.md). Simulation uses Newton 1.9.0 (`requirements.txt`); the model environment is set up in `notebooks/03_model_uyarlama_esik.ipynb`.

## Final demo: iki istasyonlu hat
İstasyon 1'de ürünler dairesel bantta 3B tarama kapısından geçer. Kapıda 40.000 noktalık bulut alınır, AF3AD modeli skor üretir ve eşiklere göre karar verilir: yeşil kabul, turuncu kalite sorumlusu, kırmızı ret. İstasyon 2'de Franka kol, vakumlu tutucuyla ret ve kalite ürünlerini ayırır. Kabul ürünleri bantta devam eder, bant da robot ürünü alırken durur (dur-kalk). Kararlar gerçektir: `data/newton_scans_v1/kararlar.csv`, skor_kaynagi = model_v1.

Sonuç (38 test ürünü): 38 ürünün hepsi kararına uygun bölgeye gitti (robot 32 ürünü ayırdı, kabul edilen 6 ürün bantta devam etti), hiçbir kusurlu ürün kabul edilmedi, hat 17,2 ürün/dk çalıştı.

Tam HD video: [`final_video.mp4`](prototypes/newton-line/medya/final_video.mp4). Yeniden üretmek için `python prototypes/newton-line/final_video.py` çalıştırılır.

## Kalite sorumlusu paneli
Ret ve kalite sorumlusu kararı verilen ürünlerin doğrulandığı ekran (analizdeki işlem 7 ve 8).

![Kalite sorumlusu paneli](app/panel/ekran.png)

Dört sekmesi vardır:

- **Ürünler:** skor ve eşiğe göre konumu, sistem kararı, döndürülebilir 3B tarama, kusur haritası, sağlam referansla karşılaştırma ve doğrulama formu. Kalite sorumlusu ürünü "kusurlu" ya da "yanlış alarm" olarak işaretler; kayıtlar CSV olarak indirilir.
- **Hat zaman çizelgesi:** tarama, robot ayıklama ve bant duruşlarının oynatılabilir kaydı.
- **Dayanıklılık:** gürültülü ve tek açılı taramalar ile bu koşullardaki O-AUROC sonuçları.
- **Vardiya raporu:** ret oranı, kusur türü dağılımı, kategori bazlı skor ve eşik grafiği.

Ürünlerin gerçek etiketi varsayılan olarak gizlidir, "Test modu" düğmesiyle açılır. `app/panel/kalite_paneli.html` dosyası çift tıklanınca tarayıcıda açılır ve internet gerektirmez. Yeniden üretmek için `python scripts/panel_olustur.py` çalıştırılır.

Kusur haritası, taramanın sağlam bir ürünün yüzeyinden ne kadar saptığını gösterir (`scripts/referans_farki.py`, ICP ile hizalama). Model çıktısı değildir ve karara etkisi yoktur; kalite sorumlusunun kusurun yerini görmesi içindir. Panelde ikinci harita olarak modelin nokta skorları ("Model sapması") seçilebilir. Küçük kusurlar için "kusura yakınlaş" düğmesi (Z) o bölgeyi taramanın sık noktalarıyla büyütür.

## Newton Hat Prototipi (RAD)
6 ürün (3 sağlam, 3 kusurlu şişe) dairesel bantta taşınıyor; sanal 3B tarayıcıdan geçerken her ürünün 40.000 noktalık tam yüzey bulutu (.pcd + .npy, data/newton_scans/) kaydediliyor.

![Newton hat prototipi](prototypes/newton-line/hat_prototipi.gif)

![Taranan nokta bulutları](prototypes/newton-line/taranan_nokta_bulutlari.png)

*Görsel ilk denemeden kalmadır (2.048 nokta); final taramalarda ürün başına 40.000 nokta vardır.*

## Team

| Member | Role |
| --- | --- |
| Eren Güler | Project manager, simulation (Newton line, model–simulation integration) |
| Cem Bakan | Data (dataset, category selection, point cloud preprocessing) |
| Hakan Dal | Model development (method selection, adaptation, thresholds, AUROC evaluation) |
| Muhammed Yıldırım | Analysis, testing and reporting |

Advisor: Dr. Yıldıray Anagün

## References

1. W. Li et al., "Towards Scalable 3D Anomaly Detection and Localization: A Benchmark via 3D Anomaly Synthesis and A Self-Supervised Learning Network," CVPR 2024. Dataset: [Anomaly-ShapeNet](https://github.com/Chopper-233/Anomaly-ShapeNet) (CC BY 4.0)
2. A. Balapour, F. Hach, "Anomaly Factory 3D: A Modular Framework for Diverse Pseudo-Anomaly Synthesis in Unsupervised 3D Anomaly Detection," ECCV 2026. Code: [AF3AD](https://github.com/vpc-ccg/AF3AD) (MIT)
3. J. Liu et al., "Real3D-AD: A Dataset of Point Cloud Anomaly Detection," NeurIPS 2023 Datasets and Benchmarks
4. [Newton Physics](https://github.com/newton-physics/newton) (Apache 2.0)
