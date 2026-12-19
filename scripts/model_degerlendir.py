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
import re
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


def _dosya_bul(klasor: Path, r: dict) -> Path:
    ad = Path(r.get("dosya", "")).stem
    for aday in (klasor / f"{ad}.npy", klasor / f"{ad}.pcd", klasor / Path(r.get("dosya", "")).name,
                 klasor / r.get("dosya", "")):
        if aday.is_file():
            return aday
    eslesen = sorted(klasor.rglob(f"{ad}.npy")) + sorted(klasor.rglob(f"{ad}.pcd"))
    if eslesen:
        return eslesen[0]
    raise FileNotFoundError(f"{klasor} içinde {r.get('dosya')} bulunamadı")


def _tohum(klasor: Path, r: dict) -> str:
    for anahtar in ("tohum", "seed"):
        if (r.get(anahtar) or "").strip():
            return r[anahtar].strip()
    m = re.search(r"_(?:tohum|seed|s)(\d+)$", klasor.name)
    return m.group(1) if m else "0"


def _grup_adi(klasor: Path, r: dict) -> str:
    """Aynı deneyin farklı tohumlarını birleştiren ad: deney + gürültü σ (yoksa tohumsuz klasör adı)."""
    deney = (r.get("deney") or "").strip()
    if deney:
        sigma = (r.get("gurultu_sigma") or "").strip()
        return f"{deney}_{float(sigma):g}" if deney == "gurultu" and sigma else deney
    return re.sub(r"_(?:tohum|seed|s)\d+$", "", klasor.name)


def newton_degerlendir(klasor: Path, kategoriler=None):
    """kararlar.csv'deki her ürünü skorlar. Sütunlar: kategori, etiket (saglam/kusurlu), dosya;
    isteğe bağlı urun, kusur_turu."""
    satirlar = []
    with open(klasor / "kararlar.csv", encoding="utf-8") as fh:
        for n, r in enumerate(csv.DictReader(fh)):
            kat = r["kategori"].strip()
            if kategoriler and kat not in kategoriler:
                continue
            yol = _dosya_bul(klasor, r)
            t0 = time.perf_counter()
            skor, nokta = us.urun_skorla(yol, kat)
            toplam = time.perf_counter() - t0
            etiket_ad = r["etiket"].strip()
            etiket = 0 if etiket_ad == "saglam" else 1
            satirlar.append({"urun": r.get("urun", n), "dosya": yol.name, "kategori": kat, "etiket": etiket_ad,
                             "grup": _grup_adi(klasor, r), "tohum": _tohum(klasor, r),
                             "kusur_turu": (r.get("kusur_turu") or "").strip() or ("-" if etiket == 0 else "?"),
                             "skor": skor, "karar": "",
                             "nokta_skoru_max": float(nokta.max()), "_yol": yol, "_nokta": nokta,
                             "sure_s": us.SON_SURE_S, "sure_dosya_dahil_s": toplam})
    return satirlar


def haritalari_ciz(satirlar, esikler, harita_dir: Path):
    import matplotlib.pyplot as plt
    harita_dir.mkdir(parents=True, exist_ok=True)
    for r in satirlar:
        yol, nokta, kat = r["_yol"], r["_nokta"], r["kategori"]
        baslik = f"{yol.stem}  |  {r['etiket']} {r['kusur_turu'] if r['etiket'] != 'saglam' else ''}  |  " \
                 f"skor {r['skor']:.3e}  |  karar: {r['karar']}"
        kh.kusur_haritasi_ciz(yol, nokta, kat, harita_dir / f"{yol.stem}.png", esikler=esikler, baslik=baslik)
        kh.pcd_kaydet(yol, kh.renklendir(nokta, kat, esikler), harita_dir / f"{yol.stem}_renkli.pcd")
        plt.close("all")


def esik_hesapla(saglam: np.ndarray, kusurlu: np.ndarray, pay: float = 1.2) -> dict:
    """Recall odaklı eşik: hiçbir kusurlu "kabul" almasın, sağlamlar için tarama payı bırak.

    alt = min(sağlam_max × pay, kusurlu_min × 0,9)  -> kusurlular her zaman alt eşiğin üstünde
    ust = max(sağlam_max × pay, kusurlu_min)        -> üst eşiğin üstünde yalnızca kusurlu kalır
    Arası (çakışma bölgesi) kalite sorumlusuna gider. pay: aynı ürünün taramadan taramaya
    skor oynaması (~%15) için.
    """
    smax, kmin = float(saglam.max()), float(kusurlu.min())
    alt = min(smax * pay, kmin * 0.9)
    ust = max(smax * pay, kmin)
    return {"alt": float(f"{alt:.3e}"), "ust": float(f"{ust:.3e}")}


def kararlari_isle(satirlar, esikler):
    for r in satirlar:
        if r["kategori"] in esikler:
            r["karar"] = us.karar_ver(r["skor"], r["kategori"], esikler)
        k = 0 if r["etiket"] == "saglam" else 1
        r["kusur_kacti"] = k == 1 and r["karar"] == "kabul"
        r["dogru"] = (r["karar"] == "kabul") if k == 0 else (r["karar"] == "ret")


def newton_ozet(satirlar, deney: str):
    ozet, tur_ozet = [], []
    for kat in sorted({r["kategori"] for r in satirlar}):
        rs = [r for r in satirlar if r["kategori"] == kat]
        et = np.array([0 if r["etiket"] == "saglam" else 1 for r in rs])
        sk = np.array([r["skor"] for r in rs])
        ozet.append({"deney": deney, "grup": rs[0]["grup"], "tohum": rs[0]["tohum"],
                     "kategori": kat, "urun": len(rs), "kusurlu": int(et.sum()),
                     "o_auroc": auroc(et, sk),
                     "saglam_max": float(sk[et == 0].max()) if (et == 0).any() else float("nan"),
                     "kusurlu_min": float(sk[et == 1].min()) if et.any() else float("nan"),
                     "kabul": sum(r["karar"] == "kabul" for r in rs),
                     "kalite_sorumlusu": sum(r["karar"] == "kalite_sorumlusu" for r in rs),
                     "ret": sum(r["karar"] == "ret" for r in rs),
                     "kacan_kusurlu": sum(r["kusur_kacti"] for r in rs),
                     "dogru_otomatik": sum(r["dogru"] for r in rs),
                     "sure_ort_ms": 1000 * float(np.mean([r["sure_s"] for r in rs])),
                     "sure_max_ms": 1000 * float(np.max([r["sure_s"] for r in rs]))})
        for tur in sorted({r["kusur_turu"] for r in rs if r["etiket"] != "saglam"}):
            ts = [r for r in rs if r["kusur_turu"] == tur]
            ts_sk = np.array([r["skor"] for r in ts])
            alt_et = np.r_[np.zeros((et == 0).sum()), np.ones(len(ts))]
            tur_ozet.append({"deney": deney, "kategori": kat, "kusur_turu": tur, "urun": len(ts),
                             "skor_min": float(ts_sk.min()), "skor_ort": float(ts_sk.mean()),
                             "o_auroc_saglamlara_karsi": auroc(alt_et, np.r_[sk[et == 0], ts_sk]),
                             "kabul_edilen": sum(r["karar"] == "kabul" for r in ts)})
    return ozet, tur_ozet


def gruplu_ozet(ozet):
    """Tohumlar üzerinden ortalama ± standart sapma. Her klasör bir tohum sayılır."""
    import pandas as pd
    df = pd.DataFrame(ozet)
    ort = df.groupby(["grup", "deney"], as_index=False)["o_auroc"].mean().assign(kategori="ortalama")
    df = pd.concat([df[["grup", "deney", "kategori", "o_auroc"]], ort], ignore_index=True)
    g = df.groupby(["grup", "kategori"])["o_auroc"].agg(["mean", "std", "count"]).reset_index()
    g = g.rename(columns={"mean": "o_auroc_ort", "std": "o_auroc_std", "count": "tohum_sayisi"})
    g["o_auroc_std"] = g["o_auroc_std"].fillna(0.0)
    return g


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
    p.add_argument("--newton", type=Path, nargs="+", default=[],
                   help="kararlar.csv içeren tarama klasör(ler)i. İlki eşik ayarı için ana deneydir; "
                        "diğerleri (tek açı, gürültü) aynı eşiklerle karşılaştırılır.")
    p.add_argument("--cikti", type=Path, default=KOK / "results" / "model_uyarlama")
    p.add_argument("--esik-yaz", type=Path, help="hesaplanan eşikleri bu dosyaya yaz")
    p.add_argument("--esik-kaynagi", choices=["newton", "veri-seti", "yok"], default="newton",
                   help="eşikleri ilk Newton klasöründen mi, veri setinden mi hesapla (yok: dosyadakini kullan)")
    p.add_argument("--harita-yok", action="store_true", help="kusur haritası çizme (hız için)")
    p.add_argument("--on-filtre", default=None,
                   help="skordan önce gürültü azaltma: knn:<k>, duzlem:<k> ya da voksel:<kenar> (varsayılan kapalı)")
    a = p.parse_args()
    a.cikti.mkdir(parents=True, exist_ok=True)
    rapor = {"on_filtre": a.on_filtre}
    us.ON_FILTRE = a.on_filtre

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
            print(f"[veri seti] {k}: O-AUROC {o['o_auroc']:.3f} | sağlam max {o['saglam_max']:.4e} | "
                  f"kusurlu min {o['kusurlu_min']:.4e} | ort süre {o['sure_ort_s']*1000:.0f} ms")
        csv_yaz(a.cikti / "veri_seti_skorlari.csv", tum)
        csv_yaz(a.cikti / "veri_seti_ozet.csv", ozetler)
        rapor["veri_seti"] = ozetler
        if a.esik_kaynagi == "veri-seti":
            esikler = {**esikler, **{o["kategori"]: {"alt": float(f"{o['alt']:.4e}"), "ust": float(f"{o['ust']:.4e}")}
                                     for o in ozetler}}

    tum_ozet, tum_tur = [], []
    for n, klasor in enumerate(a.newton):
        deney = klasor.name
        satirlar = newton_degerlendir(klasor, kategoriler=a.kategoriler)
        if n == 0 and a.esik_kaynagi == "newton":
            for kat in sorted({r["kategori"] for r in satirlar}):
                sk = np.array([r["skor"] for r in satirlar if r["kategori"] == kat])
                et = np.array([r["etiket"] != "saglam" for r in satirlar if r["kategori"] == kat])
                if et.any() and (~et).any():
                    esikler[kat] = esik_hesapla(sk[~et], sk[et])
        kararlari_isle(satirlar, esikler)
        if not a.harita_yok:
            haritalari_ciz(satirlar, esikler, a.cikti / deney / "kusur_haritalari")
        csv_yaz(a.cikti / f"{deney}_skorlari.csv", [{k: v for k, v in r.items() if not k.startswith("_")}
                                                   for r in satirlar])
        ozet, tur = newton_ozet(satirlar, deney)
        tum_ozet += ozet
        tum_tur += tur
        print(f"\n=== {deney} ===")
        for o in ozet:
            print(f"{o['kategori']:8s} n={o['urun']:2d} O-AUROC {o['o_auroc']:.3f} | sağlam max {o['saglam_max']:.3e} | "
                  f"kusurlu min {o['kusurlu_min']:.3e} | kabul/kalite/ret {o['kabul']}/{o['kalite_sorumlusu']}/{o['ret']} | "
                  f"kaçan kusurlu {o['kacan_kusurlu']} | ort {o['sure_ort_ms']:.0f} ms")
            if o["o_auroc"] < 0.80:
                print(f"  UYARI: {o['kategori']} O-AUROC 0,80'in altında -> Eren'e haber ver (PatchCore yedeği)")
        for t in tur:
            print(f"   {t['kategori']:8s} {t['kusur_turu']:12s} n={t['urun']:2d} skor min {t['skor_min']:.3e} | "
                  f"AUROC {t['o_auroc_saglamlara_karsi']:.3f} | kabul edilen {t['kabul_edilen']}")
    if a.newton:
        csv_yaz(a.cikti / "newton_ozet.csv", tum_ozet)
        csv_yaz(a.cikti / "kusur_turu_ozet.csv", tum_tur)
        rapor["newton"] = tum_ozet
        rapor["kusur_turu"] = tum_tur
        g = gruplu_ozet(tum_ozet)
        g.to_csv(a.cikti / "newton_gruplu_ozet.csv", index=False)
        print("\n=== Tohumlar üzerinden O-AUROC (ortalama ± sapma) ===")
        tablo = g.assign(deger=g.o_auroc_ort.map("{:.3f}".format) + " ± " + g.o_auroc_std.map("{:.3f}".format)
                         + " (n=" + g.tohum_sayisi.astype(str) + ")").pivot(index="grup", columns="kategori", values="deger")
        print(tablo.to_string())

    if a.esik_yaz and a.esik_kaynagi != "yok":
        a.esik_yaz.write_text(json.dumps(esikler, indent=2), encoding="utf-8")
        print("\nEşikler yazıldı:", a.esik_yaz, json.dumps(esikler))
    rapor["esikler"] = esikler
    (a.cikti / "ozet.json").write_text(json.dumps(rapor, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print("Çıktılar:", a.cikti)


if __name__ == "__main__":
    main()
