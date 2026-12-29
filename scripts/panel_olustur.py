# Kalite sorumlusu paneli: kararlar.csv + taramalar -> tek dosyalık HTML (internet gerektirmez).
#
# Kullanım (repo kök klasöründe):
#   python scripts/panel_olustur.py
#   -> app/panel/kalite_paneli.html  (tarayıcıda çift tıklayarak açılır)
#
# Kusurun yeri iki kaynaktan boyanabilir; hangisi varsa panelde seçenek olarak çıkar:
#   - referans farkı: scripts/referans_farki.py çıktısı (sağlam ürünün yüzeyine uzaklık, model çıktısı değildir)
#   - model sapması: data/newton_scans_v1/nokta_skorlari/urun_XX_<kaynak>.npy (40.000 eleman)
import argparse
import base64
import csv
import json
import os

import numpy as np

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARAMA = os.path.join(KOK, "data", "newton_scans_v1")
NOKTA_SKOR = os.path.join(TARAMA, "nokta_skorlari")
FARK = os.path.join(TARAMA, "referans_farki.npz")
MODEL_ALT, MODEL_UST = 4, 16                   # model sapması renk ölçeği, kategorinin alt eşiğinin katı
YAKIN_NOKTA = 6000                             # kusur çevresinde eklenen en fazla nokta
FARK_ALT, FARK_UST = 12, 60                    # renk ölçeği, binde bir (≈ 1,2 mm gri biter, 6 mm tam kırmızı); tüm ürünlerde aynı
ESIK = os.path.join(KOK, "configs", "thresholds.json")
SABLON = os.path.join(KOK, "app", "panel", "sablon.html")
CIKTI = os.path.join(KOK, "app", "panel", "kalite_paneli.html")
NOKTA = 6000                                   # panelde ürün başına gösterilen nokta sayısı
DENEY_NOKTA = 3000                             # dayanıklılık koşullarında ürün başına nokta
AUROC = os.path.join(KOK, "docs", "gurultu_filtre_auroc.csv")
DENEYLER = [                                   # (anahtar, panel adı, klasör, auroc grubu)
    ("ideal", "İdeal tarama (çok açılı)", "newton_scans_v1", "newton_scans_v1"),
    ("g005", "0,5 mm gürültü", "newton_scans_v1_gurultu_0.005", "gurultu_0.005"),
    ("g01", "1 mm gürültü", "newton_scans_v1_gurultu_0.01", "gurultu_0.01"),
    ("g02", "2 mm gürültü", "newton_scans_v1_gurultu_0.02", "gurultu_0.02"),
    ("tek", "Tek açı (tek kamera)", "newton_scans_v1_tek_aci", "tek_aci"),
]


def b64(dizi):
    return base64.b64encode(np.ascontiguousarray(dizi).tobytes()).decode("ascii")


def sikistir(bulut, n, rng, merkez=None, olcek=None):
    sec = rng.choice(len(bulut), size=min(n, len(bulut)), replace=False)
    nokta = bulut[sec]
    if merkez is None:
        merkez, olcek = nokta.mean(axis=0), np.abs(nokta - nokta.mean(axis=0)).max()
    q = np.round(np.clip((nokta - merkez) / olcek, -1, 1) * 32000).astype(np.int16)   # 16 bit (6000 nokta ≈ 36 KB)
    return q, sec, merkez, olcek


def urun_verisi(satir, esik, rng, fark):
    ad = f"urun_{int(satir['urun']):02d}_{satir['kaynak']}"
    bulut = np.load(os.path.join(TARAMA, ad + ".npy")).astype(np.float32)
    q, sec, merkez, olcek = sikistir(bulut, NOKTA, rng)
    deney = {}
    for anahtar, _, klasor, _ in DENEYLER[1:]:          # aynı merkez/ölçek: koşullar birebir karşılaştırılır
        yol = os.path.join(KOK, "data", klasor, ad + ".npy")
        if os.path.exists(yol):
            deney[anahtar] = b64(sikistir(np.load(yol).astype(np.float32), DENEY_NOKTA, rng, merkez, olcek)[0])

    harita, model = None, None
    yol = os.path.join(NOKTA_SKOR, ad + ".npy")
    if os.path.exists(yol) and satir["kategori"] in esik:
        # Ölçek kategori eşiğinden, ürünler arasında sabit. kusur_haritasi.renklendir'in varsayılanı (alt–4×alt)
        # sağlam yüzeylerin yarısını renklendirdiği için panelde 4×alt'a kadar gri, 16×alt'ta tam kırmızı kullanılır.
        alt = esik[satir["kategori"]]["alt"]
        m = np.load(yol).astype(np.float32)
        model = np.clip((m / alt - MODEL_ALT) / (MODEL_UST - MODEL_ALT) * 255, 0, 255).astype(np.uint8)
        harita = model[sec]

    no, g, ref_p = int(satir["urun"]), None, None
    if f"fark_{no}" in fark:
        d = fark[f"fark_{no}"].astype(np.float32)
        g = np.clip((d[sec] - FARK_ALT) / (FARK_UST - FARK_ALT) * 255, 0, 255).astype(np.uint8)
        ref_p = np.clip((fark[f"refnokta_{no}"].astype(np.float32)[:NOKTA] - merkez) / olcek, -1.02, 1.02)
        ref_p = np.round(ref_p * 32000).astype(np.int16)

    yakin = {}
    if f"yakin_{no}" in fark:                       # kusur çevresi: taramanın kalan noktaları (yakınlaştırınca çizilir)
        *c, yaricap = fark[f"yakin_{no}"]
        ic = np.linalg.norm(bulut - np.array(c), axis=1) < yaricap
        ic[sec] = False
        i = np.flatnonzero(ic)
        i = i if len(i) <= YAKIN_NOKTA else rng.choice(i, YAKIN_NOKTA, replace=False)
        rp = fark[f"refyakin_{no}"].astype(np.float32)
        rp = rp if len(rp) <= YAKIN_NOKTA else rp[rng.choice(len(rp), YAKIN_NOKTA, replace=False)]
        kodla = lambda a: b64(np.round(np.clip((a - merkez) / olcek, -1.02, 1.02) * 32000).astype(np.int16))
        yakin = {"p": kodla(bulut[i]), "ref": kodla(rp),
                 "h": b64(model[i]) if model is not None else None,
                 "g": b64(np.clip((d[i] - FARK_ALT) / (FARK_UST - FARK_ALT) * 255, 0, 255).astype(np.uint8))}

    return {
        "yakin": yakin or None,
        "g": b64(g) if g is not None else None, "ref": str(fark[f"ref_{no}"]) if g is not None else None,
        "ref_p": b64(ref_p) if g is not None else None, "fark": round(float(d.max()) / 10, 1) if g is not None else None,
        "urun": int(satir["urun"]), "kaynak": satir["kaynak"], "kategori": satir["kategori"],
        "etiket": satir["etiket"], "kusur_turu": satir["kusur_turu"], "zaman": float(satir["zaman_s"]),
        "nokta_sayisi": int(satir["nokta_sayisi"]), "dosya": satir["dosya"],
        "skor": float(satir["skor"]), "karar": satir["karar"], "skor_kaynagi": satir["skor_kaynagi"],
        "parti": satir["ayiklama_parti"], "bolge": satir["ayiklama_bolge"],
        "dogru": satir["ayiklama_dogru"] == "True",
        "vakum": float(satir["vakum_zaman_s"]) if satir["vakum_zaman_s"] else None,
        "durus": float(satir["bant_durus_s"] or 0),
        "p": b64(q), "h": b64(harita) if harita is not None else None, "deney": deney,
    }


def auroc_oku():
    """docs/gurultu_filtre_auroc.csv -> {grup: {filtre: {kategori: [ort, std, tohum]}}}"""
    if not os.path.exists(AUROC):
        return {}
    sonuc = {}
    for r in csv.DictReader(open(AUROC, encoding="utf-8")):
        sonuc.setdefault(r["grup"], {}).setdefault(r["filtre"], {})[r["kategori"]] = [
            float(r["o_auroc_ort"]), float(r["o_auroc_std"]), int(r["tohum_sayisi"])]
    return sonuc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kararlar", default=os.path.join(TARAMA, "kararlar.csv"))
    ap.add_argument("--cikti", default=CIKTI)
    a = ap.parse_args()

    esik = json.load(open(ESIK, encoding="utf-8"))
    satirlar = list(csv.DictReader(open(a.kararlar, encoding="utf-8")))
    rng = np.random.default_rng(0)
    fark = np.load(FARK) if os.path.exists(FARK) else {}
    urunler = [urun_verisi(s, esik, rng, fark) for s in satirlar]
    veri = {"urunler": urunler, "esik": esik, "harita_var": any(u["h"] for u in urunler),
            "deneyler": [{"anahtar": d[0], "ad": d[1], "grup": d[3]} for d in DENEYLER], "auroc": auroc_oku()}

    html = open(SABLON, encoding="utf-8").read().replace("/*__VERI__*/null", json.dumps(veri, ensure_ascii=False))
    os.makedirs(os.path.dirname(a.cikti), exist_ok=True)
    open(a.cikti, "w", encoding="utf-8").write(html)
    print(f"{len(urunler)} ürün, referans farkı: {'var' if fark else 'yok'}, model sapması: "
          f"{'var' if veri['harita_var'] else 'yok'} -> {a.cikti} "
          f"({os.path.getsize(a.cikti) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
