# Modelin nokta skorları kusurun yerini buluyor mu? Newton taramalarında yaklaşık P-AUROC.
#
# Newton taramalarında nokta bazlı gerçek etiket yoktur. Etiket yerine geometrik fark kullanılır:
# sağlam referans yüzeyinden ESIK_MM'den fazla sapan nokta "kusurlu" sayılır (scripts/referans_farki.py).
# Bu etiket modelden bağımsızdır ama yaklaşıktır.
#
# Kullanım (repo kök klasöründe):  python scripts/nokta_auroc.py
import csv
import os

import numpy as np
from scipy.stats import rankdata

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARAMA = os.path.join(KOK, "data", "newton_scans_v1")
ESIK_MM = 2.0          # sağlam ürünlerdeki en büyük fark yaklaşık 1,8 mm


def auroc(skor, kusurlu):
    sira = rankdata(skor)
    n1, n0 = kusurlu.sum(), (~kusurlu).sum()
    return (sira[kusurlu].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def hesapla(esik_mm=ESIK_MM):
    fark = np.load(os.path.join(TARAMA, "referans_farki.npz"))
    sonuc = []
    for r in csv.DictReader(open(os.path.join(TARAMA, "kararlar.csv"), encoding="utf-8")):
        no = int(r["urun"])
        etiket = fark[f"fark_{no}"] > esik_mm * 10             # kayıt birimi ≈ 0,1 mm
        if r["etiket"] == "kusurlu" and etiket.any():
            skor = np.load(os.path.join(TARAMA, "nokta_skorlari", f"urun_{no:02d}_{r['kaynak']}.npy"))
            sonuc.append((no, r["kaynak"], r["kategori"], r["kusur_turu"], r["karar"], float(auroc(skor, etiket))))
    return sonuc


if __name__ == "__main__":
    S = hesapla()
    for s in S:
        print(f"{s[0]:2d} {s[1]:<20} {s[4]:<17} {s[5]:.3f}")
    a = np.array([s[5] for s in S])
    print(f"{len(a)} kusurlu ürün: ortalama {a.mean():.3f}, ortanca {np.median(a):.3f}, >= 0,85: {(a >= .85).sum()}/{len(a)}")
    for g, i in (("kategori", 2), ("kusur türü", 3)):
        print(g, {k: round(float(np.mean([s[5] for s in S if s[i] == k])), 3) for k in sorted({s[i] for s in S})})
