# A Digital Twin Approach for Production Line Quality Control

A virtual quality-control line built on the [Newton](https://github.com/newton-physics/newton) physics engine, where a 3D anomaly detection model inspects every product on a moving conveyor and diverts defective ones to a reject bin.

> **Status:** Completed (December 2026).
> Course project for *Design Processes* (Tasarım Süreçleri), Computer Engineering, Eskişehir Osmangazi University.

## Why

Final inspection on many production lines still relies on a human operator. As lines get faster and defects get smaller, manual inspection becomes slow and inconsistent: attention drops over a shift, two operators can judge the same part differently, only samples can be checked at high speed, and rejected parts are rarely logged.

Installing an automated inspection system on a real line is expensive, and nobody knows in advance which defects it will catch. A digital twin lets us measure that in simulation first.

## How it works

```mermaid
flowchart LR
    subgraph M["Model development (Colab T4 GPU)"]
        A["Anomaly-ShapeNet<br/>normal samples"] --> B["AF3AD<br/>synthetic defects"]
        B --> C["3D anomaly<br/>detection model"]
    end
    subgraph L["Newton digital twin line"]
        D["Product<br/>(OBJ mesh)"] --> E["Conveyor belt"]
        E --> F["3D scan station<br/>(point cloud)"]
        F --> G{"Anomaly score<br/>> threshold?"}
        G -- no --> H["Shipping"]
        G -- yes --> I["Sorter → reject bin"]
    end
    C -. anomaly score .-> G
```

1. **Model development.** AF3AD adds synthetic defects to normal Anomaly-ShapeNet samples, and a 3D anomaly detection model is trained on them. The authors' released pretrained models are tried first.
2. **Digital twin line.** Product meshes move along a conveyor in Newton. At the scan station a point cloud is captured, the model returns an anomaly score, and a robot arm or pusher sends products above the threshold to the reject bin.
3. **Controlled testing.** The same AF3AD defect generator is applied to products sent down the line, so every defect's type and size is known. This lets us measure exactly which defects the model catches and which it misses.

## Scope

| In scope | Out of scope |
| --- | --- |
| 3D anomaly detection model with Anomaly-ShapeNet and AF3AD | Installation in a real factory, hardware purchase |
| Newton line with conveyor, 3D scan station and sorter | Data collection with real cameras or sensors |
| Automatic sorting of defective products in simulation | Certification and live production |
| Selected product categories (e.g., bottle, cup, bowl, vase) | Repairing defects (detection and sorting only) |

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
| Anomaly detection | AF3AD (pretrained models first; PatchCore as fallback) |
| Deep learning | PyTorch |
| Data | Anomaly-ShapeNet (OBJ meshes + PCD point clouds) |
| Compute | Google Colab, NVIDIA T4 GPU |
| Language | Python |

## Repository structure

```
.
├── src/qc_twin/
│   ├── data/        # dataset download, category selection, point cloud preprocessing
│   ├── defects/     # AF3AD defect generation for training and for the line
│   ├── model/       # anomaly detection model: loading, training, evaluation
│   ├── sim/         # Newton scene: conveyor, scan station, sorter
│   └── pipeline/    # model–simulation integration
├── prototypes/      # early feasibility prototypes (see their READMEs)
├── notebooks/       # Colab notebooks (Newton and training need an NVIDIA GPU)
├── configs/         # experiment and simulation settings
├── scripts/         # command-line entry points
├── tests/           # system tests (python -m pytest tests)
├── docs/            # design notes and phase summaries
├── data/            # local datasets (not tracked, see data/README.md)
└── results/         # metrics, logs, simulation recordings (not tracked)
```

## Getting started

Newton requires an NVIDIA GPU. The team runs simulation and training on Google Colab (T4); laptops are used for coding, preprocessing and visualization.

```bash
git clone https://github.com/erenguler1/digital-twin-production-line-qc.git
cd digital-twin-production-line-qc
pip install -r requirements.txt
```

Dataset setup is described in [`data/README.md`](data/README.md). Simulation uses Newton 1.9.0 (`requirements.txt`); the model environment is set up in `notebooks/03_model_uyarlama_esik.ipynb`.

## Final demo: iki istasyonlu hat
İstasyon 1'de ürünler dairesel bantta 3B tarama kapısından geçer. Kapıda 40.000 noktalık bulut alınır, AF3AD modeli skor üretir ve eşiklere göre karar verilir: yeşil kabul, turuncu kalite sorumlusu, kırmızı ret. İstasyon 2'de Franka kol, vakumlu tutucuyla ret ve kalite ürünlerini ayırır. Kabul ürünleri bantta devam eder, bant da robot ürünü alırken durur (dur-kalk). Kararlar gerçektir: `data/newton_scans_v1/kararlar.csv`, skor_kaynagi = model_v1.

Sonuç (38 test ürünü): 38/38 ürün doğru bölgeye gitti, kaçan kusur yok, hat 17,2 ürün/dk çalıştı.

![Final demo](prototypes/newton-line/medya/final_video.gif)

Video: `prototypes/newton-line/medya/final_video.mp4`. Yeniden üretmek için `python prototypes/newton-line/final_video.py` çalıştırılır.

## Kalite sorumlusu paneli
Ret ve kalite sorumlusu kararı verilen ürünlerin doğrulandığı ekran (analizdeki işlem 7 ve 8). Dört sekmesi vardır:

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

**İstasyon 2: robot kol ile ayıklama (ara sürüm).** Franka kol, vakumlu tutucuyla ürünleri banttan alıyor: ret ürünleri kırmızı, kalite sorumlusu ürünleri turuncu bölgeye. Kabul ürünleri bant çıkışına devam ediyor. Bant, robot ürünü alırken duruyor (dur-kalk).

![İstasyon 2 ayıklama](prototypes/newton-line/medya/ayiklama_v3.gif)

## Team

| Member | Role |
| --- | --- |
| Eren Güler | Project manager, simulation (Newton line, model–simulation integration) |
| Cem Bakan | Data (dataset, category selection, point cloud preprocessing) |
| Hakan Dal | Model development (method selection, training, AUROC evaluation) |
| Muhammed Yıldırım | Analysis, testing and reporting |

Advisor: Dr. Yıldıray Anagün

## References

1. W. Li et al., "Towards Scalable 3D Anomaly Detection and Localization: A Benchmark via 3D Anomaly Synthesis and A Self-Supervised Learning Network," CVPR 2024. Dataset: [Anomaly-ShapeNet](https://github.com/Chopper-233/Anomaly-ShapeNet) (CC BY 4.0)
2. A. Balapour, F. Hach, "Anomaly Factory 3D: A Modular Framework for Diverse Pseudo-Anomaly Synthesis in Unsupervised 3D Anomaly Detection," ECCV 2026. Code: [AF3AD](https://github.com/vpc-ccg/AF3AD) (MIT)
3. J. Liu et al., "Real3D-AD: A Dataset of Point Cloud Anomaly Detection," NeurIPS 2023 Datasets and Benchmarks
4. [Newton Physics](https://github.com/newton-physics/newton) (Apache 2.0)
