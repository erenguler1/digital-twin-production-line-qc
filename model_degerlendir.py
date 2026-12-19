"""Model uyarlama: veri setinde eşik hesabı + Newton taramalarında deneme + kusur haritaları.

Örnek (Colab, repo kökünden):
    python scripts/model_degerlendir.py \
        --veri-seti /content/data/AnomalyShapeNet/dataset \
        --newton data/newton_scans \
        --cikti results/model_uyarlama \
        --esik-yaz configs/thresholds.json

Adımlar
1. Veri seti: her kategorinin test örneklerini urun_skorla ile skorlar, O-AUROC'u ve
   sağlamların en yüksek / kusurluların en düşük skorunu bulur, eşikleri hesaplar
   (alt = ikisinin küçüğü, ust = büyüğü; arası -> kalite sorumlusu).
2. Newton: kararlar.csv'deki her ürünü skorlar, kararı verir, O-AUROC hesaplar,
   kusur haritasını (PNG + renkli PCD) kaydeder.
3. Süre: her ürün için urun_skorla süresi (ilk çağrıdaki model yüklemesi hariç).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))

from qc_twin.model import urun_skorla as us          # noqa: E402
from qc_twin.model import kusur_haritasi as kh       # noqa: E402


def auroc(etiket, skor):
    from sklearn.metrics import roc_auc_score
    etiket = np.asarray(etiket)
    return float(roc_auc_score(etiket, skor)) if 0 < etiket.sum() < len(etiket) else float("nan")


def veri_seti_degerlendir(taban: Path, kategori: str):
    dosyalar = sorted((taban / "pcd" / kategori / "test").glob("*.pcd"))
    if not dosyalar:
        raise FileNotFoundError(f"{taban}/pcd/{kategori}/test içinde .pcd yok")
    satirlar = []
    for f in dosyalar:
        # AF3AD'nin test yükleyicisiyle aynı: sağlamlar .pcd'den, kusurlular GT/<ad>.txt'den (x,y,z,etiket)
        etiket = 0 if "positive" in f.stem else 1
        kaynak = f if etiket == 0 else np.loadtxt(taban / "pcd" / kategori / "GT" / f"{f.stem}.txt", delimiter=",")[:, :3]
        skor, _ = us.urun_skorla(kaynak, kategori)
        satirlar.append({"kategori": kategori, "dosya": f.name, "etiket": etiket,
                         "skor": skor, "sure_s": us.SON_SURE_S})
    et = np.array([r["etiket"] for r in satirlar])
    sk = np.array([r["skor"] for r in satirlar])
    nmax, amin = float(sk[et == 0].max()), float(sk[et == 1].min())
    ozet = {"kategori": kategori, "ornek": len(et), "kusurlu": int(et.sum()),
            "o_auroc": auroc(et, sk), "saglam_max": nmax, "kusurlu_min": amin,
            "saglam_ort": float(sk[et == 0].mean()), "kusurlu_ort": float(sk[et == 1].mean()),
            "alt": min(nmax, amin), "ust": max(nmax, amin),
            "sure_ort_s": float(np.mean([r["sure_s"] for r in satirlar])),
            "sure_max_s": float(np.max([r["sure_s"] for r in satirlar]))}
    return satirlar, ozet


def newton_degerlendir(klasor: Path, esikler, cikti: Path):
    harita_dir = cikti / "kusur_haritalari"
    harita_dir.mkdir(parents=True, exist_ok=True)
    satirlar = []
    with open(klasor / "kararlar.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            ad = Path(r["dosya"]).stem
            yol = klasor / f"{ad}.npy"
            if not yol.exists():
                yol = klasor / f"{ad}.pcd"
            kat = r["kategori"]
            t0 = time.perf_counter()
            skor, nokta = us.urun_skorla(yol, kat)
            toplam = time.perf_counter() - t0
            karar = us.karar_ver(skor, kat, esikler)
            etiket = 0 if r["etiket"] == "saglam" else 1
            kh.kusur_haritasi_ciz(yol, nokta, kat, harita_dir / f"{ad}.png", esikler=esikler,
                                  baslik=f"{ad}  |  skor {skor:.3e}  |  karar: {karar}")
            kh.pcd_kaydet(yol, kh.renklendir(nokta, kat, esikler), harita_dir / f"{ad}_renkli.pcd")
            import matplotlib.pyplot as plt
            plt.close("all")
            satirlar.append({"urun": int(r["urun"]), "kategori": kat, "etiket": r["etiket"], "skor": skor,
                             "karar": karar,
                             "kusur_kacti": etiket == 1 and karar == "kabul",
                             "dogru": (karar == "kabul") if etiket == 0 else (karar == "ret"),
                             "nokta_skoru_max": float(nokta.max()),
                             "sure_s": us.SON_SURE_S, "sure_dosya_dahil_s": toplam})
    return satirlar


def csv_yaz(yol: Path, satirlar):
    if not satirlar:
        return
    with open(yol, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(satirlar[0].keys()))
        w.writeheader()
        w.writerows(satirlar)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kategoriler", nargs="+", default=list(us.KATEGORILER))
    p.add_argument("--veri-seti", type=Path, help="AnomalyShapeNet dataset kökü (pcd/<kat>/test)")
    p.add_argument("--newton", type=Path, help="kararlar.csv içeren Newton tarama klasörü")
    p.add_argument("--cikti", type=Path, default=KOK / "results" / "model_uyarlama")
    p.add_argument("--esik-yaz", type=Path, help="hesaplanan eşikleri bu dosyaya yaz")
    a = p.parse_args()
    a.cikti.mkdir(parents=True, exist_ok=True)
    rapor = {}

    # Isınma: modelleri yükle, ilk CUDA çağrısını süreye katma
    for k in a.kategoriler:
        t0 = time.perf_counter()
        us.urun_skorla(np.random.default_rng(0).normal(size=(40000, 3)).astype(np.float32), k)
        rapor.setdefault("yukleme_s", {})[k] = time.perf_counter() - t0

    esikler = us.esikleri_oku() if us.THRESHOLDS_PATH.exists() else {}
    if a.veri_seti:
        tum, ozetler = [], []
        for k in a.kategoriler:
            s, o = veri_seti_degerlendir(a.veri_seti, k)
            tum += s
            ozetler.append(o)
            print(f"{k}: O-AUROC {o['o_auroc']:.3f} | sağlam max {o['saglam_max']:.4e} | "
                  f"kusurlu min {o['kusurlu_min']:.4e} | ort süre {o['sure_ort_s']*1000:.0f} ms")
        csv_yaz(a.cikti / "veri_seti_skorlari.csv", tum)
        csv_yaz(a.cikti / "veri_seti_ozet.csv", ozetler)
        rapor["veri_seti"] = ozetler
        esikler = {**esikler, **{o["kategori"]: {"alt": float(f"{o['alt']:.4e}"), "ust": float(f"{o['ust']:.4e}")}
                                 for o in ozetler}}
        if a.esik_yaz:
            a.esik_yaz.write_text(json.dumps(esikler, indent=2), encoding="utf-8")
            print("Eşikler yazıldı:", a.esik_yaz)

    if a.newton:
        n = newton_degerlendir(a.newton, esikler, a.cikti)
        csv_yaz(a.cikti / "newton_skorlari.csv", n)
        et = [0 if r["etiket"] == "saglam" else 1 for r in n]
        o = {"urun": len(n), "o_auroc": auroc(et, [r["skor"] for r in n]),
             "dogru_karar": int(sum(r["dogru"] for r in n)),
             "kalite_sorumlusuna": int(sum(r["karar"] == "kalite_sorumlusu" for r in n)),
             "kacan_kusurlu": int(sum(r["kusur_kacti"] for r in n)),
             "sure_ort_s": float(np.mean([r["sure_s"] for r in n])),
             "sure_max_s": float(np.max([r["sure_s"] for r in n]))}
        rapor["newton"] = o
        for r in n:
            print(f"ürün {r['urun']} ({r['etiket']:8s}) skor {r['skor']:.4e} -> {r['karar']:16s} "
                  f"{r['sure_s']*1000:.0f} ms")
        print(f"Newton O-AUROC {o['o_auroc']:.3f} | doğru karar {o['dogru_karar']}/{o['urun']} | "
              f"kalite sorumlusuna {o['kalite_sorumlusuna']} | kaçan kusurlu {o['kacan_kusurlu']}")
        if o["o_auroc"] < 0.80:
            print("UYARI: Newton O-AUROC 0,80'in altında -> Eren'e haber ver (PatchCore yedeği)")

    rapor["esikler"] = esikler
    (a.cikti / "ozet.json").write_text(json.dumps(rapor, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Çıktılar:", a.cikti)


if __name__ == "__main__":
    main()
