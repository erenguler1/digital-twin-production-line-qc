# Sağlam referansa göre yüzey farkı: panelde kusurun yerini göstermek için.
# Her tarama, aynı kategorinin sağlam bir ürününün yüzeyiyle üst üste oturtulur (benzerlik dönüşümlü ICP);
# her noktanın referans yüzeye uzaklığı kaydedilir.
#
# DİKKAT: Bu bir MODEL ÇIKTISI DEĞİLDİR, karara etkisi yoktur. Yalnızca kalite sorumlusuna görsel yardımdır.
#
# Kullanım (repo kök klasöründe, yaklaşık 5 dk):  python scripts/referans_farki.py
#   -> data/newton_scans_v1/referans_farki.npz   (sonra: python scripts/panel_olustur.py)
import csv
import os

import numpy as np
import trimesh
from scipy.spatial import cKDTree

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARAMA = os.path.join(KOK, "data", "newton_scans_v1")
MESH = os.path.join(KOK, "data", "test_urunler_hizali")
CIKTI = os.path.join(TARAMA, "referans_farki.npz")
REF_NOKTA = 400_000          # referans yüzeyden örneklenen nokta (tarama 40.000)
UYUM = 0.8                   # oturtmada en yakın %80 nokta kullanılır; kusurlu bölge hizayı bozmasın
YAW = 24                     # denenen başlangıç açısı sayısı (ürünler banda farklı yönlerde konabilir)


def benzerlik(a, b):
    """a -> b için en küçük kareler ölçek, dönme, öteleme (Umeyama)."""
    ma, mb = a.mean(0), b.mean(0)
    A, B = a - ma, b - mb
    U, S, Vt = np.linalg.svd(B.T @ A)
    E = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ E @ Vt
    s = (S * np.diag(E)).sum() / (A ** 2).sum()
    return s, R, mb - s * R @ ma


def icp(a, agac, ref, s, R, t, adim):
    """Döner: s, R, t, uyum puanı (tüm noktalar; kırpılmış uzaklık, yani kulp gibi parçalar da sayılır)."""
    for _ in range(adim):
        d, i = agac.query(s * a @ R.T + t)
        k = d <= np.quantile(d, UYUM)
        s, R, t = benzerlik(a[k], ref[i[k]])
    d, _ = agac.query(s * a @ R.T + t)
    return s, R, t, np.minimum(d, 0.05).mean()


def icp_duzlem(a, agac, ref, normal, s, R, t, adim):
    """Nokta-düzlem ICP: yüzey üzerinde kayma serbest olduğu için simetrik gövdede (kupa, kavanoz) hızlı yakınsar."""
    for _ in range(adim):
        q = s * a @ R.T + t
        d, i = agac.query(q)
        k = d <= max(np.quantile(d, 0.9), 0.01)
        q, r, n = q[k], ref[i[k]], normal[i[k]]
        J = np.column_stack([np.cross(q, n), n, (q * n).sum(1)])           # dönme (3), öteleme (3), ölçek (1)
        x = np.linalg.lstsq(J, ((r - q) * n).sum(1), rcond=None)[0]
        aci = np.linalg.norm(x[:3])
        dR = trimesh.transformations.rotation_matrix(aci, x[:3])[:3, :3] if aci > 1e-9 else np.eye(3)
        olc = 1.0 + x[6]
        s, R, t = s * olc, dR @ R, olc * dR @ t + x[3:6]
    d, _ = agac.query(s * a @ R.T + t)
    return s, R, t, np.minimum(d, 0.05).mean()


def oturt(tarama, seyrek_agac, seyrek, agac, ref, normal, rng):
    """Birçok başlangıç açısı denenir; en iyi 6 aday sık örneklenmiş yüzeyde inceltilir, en iyi uyan seçilir."""
    a = tarama[rng.choice(len(tarama), 1500, replace=False)]
    aday = []
    for th in np.linspace(0, 2 * np.pi, YAW, endpoint=False):
        c, n = np.cos(th), np.sin(th)
        aday.append(icp(a, seyrek_agac, seyrek, 1.0, np.array([[c, -n, 0], [n, c, 0], [0, 0, 1]]), np.zeros(3), 12))
    aday.sort(key=lambda x: x[3])
    a = tarama[rng.choice(len(tarama), 6000, replace=False)]
    return min((icp_duzlem(a, agac, ref, normal, *x[:3], 30) for x in aday[:6]), key=lambda x: x[3])[:3]


def main():
    satirlar = list(csv.DictReader(open(os.path.join(TARAMA, "kararlar.csv"), encoding="utf-8")))
    saglam = {}
    for r in satirlar:
        if r["etiket"] == "saglam":
            saglam.setdefault(r["kategori"], []).append(r["kaynak"])
    yuzey, sonuc = {}, {}
    for r in satirlar:
        rng = np.random.default_rng(int(r["urun"]))
        ref_ad = next(k for k in sorted(saglam[r["kategori"]]) if k != r["kaynak"])      # kendisiyle karşılaştırma yok
        if ref_ad not in yuzey:
            m = trimesh.load(os.path.join(MESH, r["kategori"], ref_ad + ".obj"), force="mesh")
            p, yuz = trimesh.sample.sample_surface(m, REF_NOKTA, seed=0)
            p = np.asarray(p)
            p = p - p.mean(0)
            p = p / np.linalg.norm(p, axis=1).max()
            sey = p[:40000]
            yuzey[ref_ad] = (cKDTree(sey), sey, cKDTree(p), p, m.face_normals[yuz])
        tarama = np.load(os.path.join(TARAMA, f"urun_{int(r['urun']):02d}_{r['kaynak']}.npy")).astype(np.float64)
        s, R, t = oturt(tarama, *yuzey[ref_ad], rng)
        d, _ = yuzey[ref_ad][2].query(s * tarama @ R.T + t)
        no = int(r["urun"])
        sonuc[f"fark_{no}"] = np.clip(np.round(d / s * 1000), 0, 255).astype(np.uint8)     # binde bir (birim küre)
        sonuc[f"ref_{no}"] = np.array(ref_ad)
        # referans yüzeyi bu ürünün duruşuna getiren dönüşüm (panelde yan yana aynı yönde dursunlar)
        sey = yuzey[ref_ad][3][40000:46000]
        sonuc[f"refnokta_{no}"] = (((sey - t) / s) @ R).astype(np.float16)
        uzak = d / s
        if uzak.max() > 0.02:                                      # belirgin fark varsa: yakınlaştırma için o bölgenin sık noktaları
            k = uzak > 0.02
            c = np.average(tarama[k], axis=0, weights=uzak[k])
            r90 = np.quantile(np.linalg.norm(tarama[k] - c, axis=1), 0.9)
            yaricap = float(np.clip(3.0 * r90, 0.3, 0.8))
            tum = ((yuzey[ref_ad][3][:40000] - t) / s) @ R         # taramayla aynı sıklık
            sonuc[f"yakin_{no}"] = np.array([*c, yaricap], dtype=np.float32)
            sonuc[f"refyakin_{no}"] = tum[np.linalg.norm(tum - c, axis=1) < yaricap].astype(np.float16)
        print(f"{no:2d} {r['kaynak']:<19} ref {ref_ad:<17} medyan {np.median(d):.4f}  %99 {np.quantile(d, .99):.4f}  "
              f"en büyük {d.max():.4f}", flush=True)
    np.savez_compressed(CIKTI, **sonuc)
    print(f"-> {CIKTI} ({os.path.getsize(CIKTI) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
