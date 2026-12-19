# 6. adım: model (Hakan) + hat (Eren) entegrasyonu.
# Hakan'ın v1 skorları + eşikleri -> gerçek kararlar -> robot istasyonunda 38 ürün ayıklanır.
# Sonuç: data/newton_scans_v1/kararlar.csv (skor, karar, skor_kaynagi=model_v1, ayiklama_... sütunları)
#
# Kullanım (repo kök klasöründe, .venv açıkken):  python scripts/entegrasyon.py [--mesaj-esikleri]
#   --mesaj-esikleri: thresholds.json yerine Hakan'ın mesajındaki v1 eşiklerini kullan
import csv
import json
import os
import sys
from collections import Counter

sys.path.insert(0, "prototypes/newton-line")
import ayiklama_istasyonu as ai  # noqa: E402

KARARLAR = "data/newton_scans_v1/kararlar.csv"
SKOR_YOLLARI = ["data/newton_scans_v1/skorlar.csv", "skorlar.csv"]
ESIK_YOLLARI = ["configs/thresholds.json", "thresholds.json"]
ESIK_YEDEK = {                     # Hakan'ın 19 Aralık mesajındaki v1 eşikleri (alt / üst)
    "bottle0": {"alt": 2.036e-4, "ust": 2.694e-4},
    "bowl0":   {"alt": 1.424e-4, "ust": 1.940e-4},
    "cup0":    {"alt": 3.749e-4, "ust": 4.427e-4},
    "jar0":    {"alt": 1.610e-4, "ust": 2.331e-4},
}


def ilk_var_olan(yollar):
    return next((p for p in yollar if os.path.exists(p)), None)


def esikleri_oku():
    yol = None if "--mesaj-esikleri" in sys.argv else ilk_var_olan(ESIK_YOLLARI)
    if yol:
        esik = json.load(open(yol, encoding="utf-8"))
        print(f"Eşikler: {yol}")
    else:
        esik = ESIK_YEDEK
        print("Eşikler: Hakan'ın 19 Aralık mesajındaki v1 değerleri kullanılıyor")
    for k, e in sorted(esik.items()):
        print(f"   {k:<8} alt {e['alt']:.3e}  üst {e['ust']:.3e}")
    return esik


def skorlari_oku(kaynaklar):
    yol = ilk_var_olan(SKOR_YOLLARI)
    if not yol:
        sys.exit("skorlar.csv bulunamadı (git pull yaptın mı?)")
    satirlar = list(csv.DictReader(open(yol, encoding="utf-8")))
    basliklar = list(satirlar[0].keys())
    # ürün adı sütunu: değerleri kararlar.csv'deki 'kaynak' adlarıyla en çok örtüşen sütun
    ad_sut = max(basliklar, key=lambda b: sum(os.path.splitext(os.path.basename(r[b]))[0] in kaynaklar
                                             for r in satirlar))
    skor_sut = next((b for b in basliklar if b.lower() in ("skor", "score", "o_skor", "urun_skoru")), None)
    if skor_sut is None:
        sys.exit(f"skorlar.csv'de skor sütunu bulunamadı. Sütunlar: {basliklar}")
    skor = {}
    for r in satirlar:
        ad = os.path.splitext(os.path.basename(r[ad_sut]))[0]
        if ad in kaynaklar:
            skor[ad] = float(r[skor_sut])
        else:   # 'urun_07_cup0_bulge2' gibi adlarda kaynak adını içerdenbul
            eslesen = [k for k in kaynaklar if ad.endswith(k)]
            if eslesen:
                skor[eslesen[0]] = float(r[skor_sut])
    print(f"Skorlar: {yol} (ad sütunu '{ad_sut}', skor sütunu '{skor_sut}', {len(skor)} ürün)")
    return skor


def hat_karari(skor, e):
    if e is None:
        return "kalite_sorumlusu"
    if skor < e["alt"]:
        return "kabul"
    if skor < e["ust"]:
        return "kalite_sorumlusu"
    return "ret"


def main():
    satirlar = list(csv.DictReader(open(KARARLAR, encoding="utf-8")))
    esik = esikleri_oku()
    skor = skorlari_oku({r["kaynak"] for r in satirlar})
    eksik = [r["kaynak"] for r in satirlar if r["kaynak"] not in skor]
    if eksik:
        sys.exit(f"Skoru olmayan ürünler: {eksik}")

    for r in satirlar:
        s = skor[r["kaynak"]]
        r["skor"] = f"{s:.4e}"
        r["karar"] = hat_karari(s, esik.get(r["kategori"]))
        r["skor_kaynagi"] = "model_v1"

    print("\nGerçek kararlar (etiket -> karar):")
    for (etiket, karar), n in sorted(Counter((r["etiket"], r["karar"]) for r in satirlar).items()):
        print(f"   {etiket:<8} -> {karar:<17} {n}")
    kacan = [r["kaynak"] for r in satirlar if r["etiket"] == "kusurlu" and r["karar"] == "kabul"]
    print(f"   Kaçan kusur (kusurlu ama kabul): {len(kacan)} {kacan if kacan else ''}")
    print("   Hakan'ın özeti: 26 kusurlu -> 23 ret + 3 kalite; 12 sağlam -> 6 kabul + 6 kalite\n")

    sys.argv = ["entegrasyon"]
    args = ai.AyiklamaIstasyonu.create_parser().parse_known_args()[0]
    kayit = ai.hatti_calistir(satirlar, args, aci=45, mesh_klasoru="data/test_urunler_hizali")

    k = {s["kaynak"]: s for s in kayit}
    for r in satirlar:
        s = k[r["kaynak"]]
        r["ayiklama_parti"] = s["parti"]
        r["ayiklama_bolge"] = s["varis"]
        r["ayiklama_dogru"] = s["dogru"]
        r["vakum_zaman_s"] = s["hat_zamani_s"] if s["hat_zamani_s"] is not None else ""
        r["bant_durus_s"] = s["durus_s"]
    with open(KARARLAR, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(satirlar[0].keys()))
        w.writeheader()
        w.writerows(satirlar)

    print("\nKarar -> varış bölgesi:")
    for (karar, bolge), n in sorted(Counter((r["karar"], r["ayiklama_bolge"]) for r in satirlar).items()):
        print(f"   {karar:<17} -> {bolge:<15} {n}")
    print(f"\n{KARARLAR} güncellendi (skor_kaynagi = model_v1).")


if __name__ == "__main__":
    main()
