# Deney taramaları: newton_scans_v1'deki 38 taramadan, değişen tek faktör olacak şekilde türetilir.
#   - gürültü: normalize (birim küre) taramaya N(0, sigma) eklenir      -> newton_scans_v1_gurultu_<sigma>
#   - tek açı: tek kameranın göremediği noktalar ayıklanır (Katz HPR),  -> newton_scans_v1_tek_aci
#              kalan bulut yeniden birim küreye normalize edilir
# Aynı ürün, aynı duruş, aynı noktalar kullanılır; böylece sonuç farkı sadece test edilen faktörden gelir.
#
# Kullanım (repo kök klasöründe):  python scripts/deney_taramalari.py
import csv
import os

import numpy as np
from scipy.spatial import ConvexHull

KAYNAK = "data/newton_scans_v1"
SIGMALAR = [0.005, 0.01, 0.02]           # birim küreye göre (ürün boyutunda ~0.5 / 1 / 2 mm)
KAMERA_YUKSELME_DERECE = 30.0            # tek kamera: bandın dış tarafından (+x), 30° yukarıdan
KAMERA_UZAKLIK = 4.0                     # birim küre yarıçapı cinsinden
HPR_PARAM = 3.0                          # Katz HPR: R = max uzaklık * 10**param
TOHUM = 42
META = ["zaman_s", "parti", "urun", "kategori", "kaynak", "etiket", "kusur_turu"]   # sahte skor/karar sütunları alınmaz


def save_pcd(path, pts):
    with open(path, "w") as fh:
        fh.write("# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
                 f"WIDTH {len(pts)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(pts)}\nDATA ascii\n")
        np.savetxt(fh, pts, fmt="%.6f")


def normalize(pts):
    p = pts - pts.mean(axis=0)
    return p / np.linalg.norm(p, axis=1).max()


def gorunen_noktalar(pts, kamera, param=HPR_PARAM):
    """Katz, Tal, Basri (2007) Hidden Point Removal: kameradan görünen noktaların indeksleri."""
    p = pts - kamera
    n = np.linalg.norm(p, axis=1, keepdims=True)
    R = n.max() * (10.0 ** param)
    ters = p + 2.0 * (R - n) * p / n                    # küresel ters çevirme
    hull = ConvexHull(np.vstack([ters, np.zeros((1, 3))]))
    return np.array(sorted(v for v in hull.vertices if v < len(pts)))


def main():
    satirlar = list(csv.DictReader(open(f"{KAYNAK}/kararlar.csv", encoding="utf-8")))
    rng = np.random.default_rng(TOHUM)
    a = np.radians(KAMERA_YUKSELME_DERECE)
    kamera = KAMERA_UZAKLIK * np.array([np.cos(a), 0.0, np.sin(a)])

    deneyler = [(f"newton_scans_v1_gurultu_{s}", "gurultu", s) for s in SIGMALAR] + \
               [("newton_scans_v1_tek_aci", "tek_aci", 0.0)]
    for klasor, tur, sigma in deneyler:
        hedef = f"data/{klasor}"
        os.makedirs(hedef, exist_ok=True)
        cikti = []
        for r in satirlar:
            ad = os.path.splitext(os.path.basename(r["dosya"]))[0]
            pts = np.load(f"{KAYNAK}/{ad}.npy").astype(np.float64)
            if tur == "gurultu":
                yeni = pts + rng.normal(0.0, sigma, pts.shape)
            else:
                yeni = normalize(pts[gorunen_noktalar(pts, kamera)])
            yeni = yeni.astype(np.float32)
            np.save(f"{hedef}/{ad}.npy", yeni)
            save_pcd(f"{hedef}/{ad}.pcd", yeni)
            satir = {k: r[k] for k in META}
            satir.update(nokta_sayisi=len(yeni), dosya=f"{hedef}/{ad}.pcd", deney=tur, gurultu_sigma=sigma)
            cikti.append(satir)
        with open(f"{hedef}/kararlar.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(cikti[0].keys()))
            w.writeheader()
            w.writerows(cikti)
        ns = [c["nokta_sayisi"] for c in cikti]
        print(f"{hedef}: {len(cikti)} tarama, nokta sayısı {min(ns)}-{max(ns)} (ort. {int(np.mean(ns))})")


if __name__ == "__main__":
    main()
