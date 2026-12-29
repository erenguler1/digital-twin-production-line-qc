# Final video (7. adım): İstasyon 1 (tarama + model kararı) -> İstasyon 2 (robot kol ile ayıklama).
# Gerçek kararlar kullanılır: data/newton_scans_v1/kararlar.csv (skor_kaynagi = model_v1).
#
# Kullanım (repo kök klasöründe):  python prototypes/newton-line/final_video.py
# Düşük çözünürlüklü hızlı deneme:  python prototypes/newton-line/final_video.py --hizli
# Çıktı: prototypes/newton-line/medya/final_video.mp4 ve final_video.webp
# Ekran kartı olmayan makinede (Linux/Colab) önce sanal ekran gerekir (Xvfb + Mesa, newton_hat.ipynb ilk hücre).
import csv
import math
import os
import sys
from collections import Counter

import imageio.v2 as imageio
import numpy as np
import warp as wp
from PIL import Image, ImageDraw, ImageFont

import newton

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ayiklama_istasyonu as ai   # noqa: E402
import tarama_istasyonu as ti     # noqa: E402

KARARLAR = "data/newton_scans_v1/kararlar.csv"
MESH = "data/test_urunler_hizali"
CIKTI = "prototypes/newton-line/medya/final_video"
K = 1 if "--hizli" in sys.argv else 2                    # 2: tam HD (1920x1080), 1: 960x540
W, H, FPS = 960 * K, 540 * K, 25
KAMERA_1_GENIS = ((4.2, -2.6, 2.8), (1.2, 0.0, 0.6))   # (göz, bakılan nokta): tüm dairesel hat
KAMERA_1_YAKIN = ((2.9, -1.3, 1.35), (1.8, -0.25, 0.6))  # tarama kapısı yakından
KAMERA_2 = dict(pos=(0.8, -1.4, 0.95), pitch=-30.0, yaw=120.0)

KARAR_AD = {"kabul": "KABUL", "kalite_sorumlusu": "KALİTE SORUMLUSU", "ret": "RET"}
KARAR_RGB = {k: tuple(int(255 * c) for c in v) for k, v in ti.KARAR_RENK.items()}


def font(boy, kalin=False):
    adaylar = (["DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "/System/Library/Fonts/Supplemental/Arial Bold.ttf"] if kalin else
               ["DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "/System/Library/Fonts/Supplemental/Arial.ttf"])
    for a in adaylar:
        try:
            return ImageFont.truetype(a, boy)
        except OSError:
            pass
    return ImageFont.load_default(size=boy)


F_BUYUK, F_ORTA, F_KUCUK, F_BASLIK = font(32 * K, True), font(20 * K, True), font(17 * K), font(20 * K, True)


def kutu(d, xy, alfa=170):
    d.rounded_rectangle(xy, radius=10 * K, fill=(15, 18, 24, alfa))


def lejant(d, x, y):
    for k in ("kabul", "kalite_sorumlusu", "ret"):
        ad = {"kabul": "Kabul", "kalite_sorumlusu": "Kalite sorumlusu", "ret": "Ret"}[k]
        d.rounded_rectangle((x, y + 3 * K, x + 16 * K, y + 19 * K), radius=3 * K, fill=KARAR_RGB[k])
        d.text((x + 24 * K, y), ad, font=F_KUCUK, fill="white")
        x += 46 * K + d.textlength(ad, font=F_KUCUK)


def yazi_ekle(kare, baslik, satirlar=(), sag=(), lejant_goster=True):
    img = Image.fromarray(kare).convert("RGBA")
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    kutu(d, (12 * K, 12 * K, 40 * K + d.textlength(baslik, font=F_BASLIK), 50 * K))
    d.text((26 * K, 20 * K), baslik, font=F_BASLIK, fill="white")
    if satirlar:
        gen = max(d.textlength(s, font=F_KUCUK) for s, _ in satirlar) + 30 * K
        kutu(d, (12 * K, H - (18 + 26 * len(satirlar)) * K, 12 * K + gen, H - 10 * K))
        for i, (s, renk) in enumerate(satirlar):
            d.text((26 * K, H - (12 + 26 * (len(satirlar) - i)) * K), s, font=F_KUCUK, fill=renk)
    if sag:
        gen = max(d.textlength(s, font=F_KUCUK) for s, _ in sag) + 30 * K
        kutu(d, (W - 12 * K - gen, 12 * K, W - 12 * K, (22 + 26 * len(sag)) * K))
        for i, (s, renk) in enumerate(sag):
            d.text((W - gen, (20 + 26 * i) * K), s, font=F_KUCUK, fill=renk)
    if lejant_goster:
        kutu(d, (W - 395 * K, H - 44 * K, W - 12 * K, H - 10 * K))
        lejant(d, W - 380 * K, H - 38 * K)
    return np.array(Image.alpha_composite(img, ov).convert("RGB"))


def kart(ust, alt=(), sure=3.0):
    img = Image.new("RGB", (W, H), (14, 17, 23))
    d = ImageDraw.Draw(img)
    y = H // 2 - (30 + 18 * len(alt)) * K
    d.text((W // 2, y), ust, font=F_BUYUK, fill="white", anchor="mm")
    for i, (s, renk) in enumerate(alt):
        d.text((W // 2, y + (60 + 34 * i) * K), s, font=F_ORTA if i == 0 else F_KUCUK, fill=renk, anchor="mm")
    return [np.array(img)] * int(sure * FPS)


def urun_listesi(satirlar):
    return [dict(ad=r["kaynak"], kategori=r["kategori"], karar=r["karar"],
                 mesh_path=f"{MESH}/{r['kategori']}/{r['kaynak']}.obj") for r in satirlar]


def kamera(g, k):
    g.set_camera(pos=wp.vec3(*k["pos"]), pitch=k["pitch"], yaw=k["yaw"])


def bak(g, goz, hedef):
    """Kamerayı 'goz' noktasından 'hedef' noktasına çevirir."""
    d = np.subtract(hedef, goz)
    g.set_camera(pos=wp.vec3(*goz), yaw=math.degrees(math.atan2(d[1], d[0])),
                 pitch=math.degrees(math.atan2(d[2], math.hypot(d[0], d[1]))))


def kamera_1(g, t):
    """İlk 1,5 s geniş açı, sonra 4 s içinde yumuşakça kapıya yaklaş."""
    a = min(max((t - 1.5) / 4.0, 0.0), 1.0)
    a = a * a * (3 - 2 * a)
    goz = np.add(np.multiply(KAMERA_1_GENIS[0], 1 - a), np.multiply(KAMERA_1_YAKIN[0], a))
    hedef = np.add(np.multiply(KAMERA_1_GENIS[1], 1 - a), np.multiply(KAMERA_1_YAKIN[1], a))
    bak(g, goz, hedef)


def istasyon_1(yazici, satirlar):
    g = newton.viewer.ViewerGL(width=W, height=H, headless=True)
    ist = ti.TaramaIstasyonu(g, urun_listesi(satirlar))
    adim, bitis, kare = 0, None, 0
    while True:
        ist.step()
        adim += 1
        if bitis is None and ist.bitti_mi():
            bitis = adim
        if bitis is not None and adim - bitis > 150:
            break
        if adim % 4:                                   # 100 fps simülasyon -> 25 fps video (gerçek zaman)
            continue
        kamera_1(g, ist.sim_time)
        ist.render()
        sayac = Counter(satirlar[j]["karar"] for j in ist.taranan)
        alt = []
        for j in ist.taranan[-3:]:
            r = satirlar[j]
            alt.append((f"{r['kaynak']:<20}  skor {f"{float(r['skor']):.2e}".replace(".", ",")}  →  {KARAR_AD[r['karar']]}",
                        KARAR_RGB[r["karar"]]))
        sag = [(f"Taranan: {len(ist.taranan)}/{len(satirlar)}", "white"),
               (f"Kabul: {sayac['kabul']}", KARAR_RGB["kabul"]),
               (f"Kalite: {sayac['kalite_sorumlusu']}", KARAR_RGB["kalite_sorumlusu"]),
               (f"Ret: {sayac['ret']}", KARAR_RGB["ret"])]
        yazici.append_data(yazi_ekle(g.get_frame().numpy(),
                                     "İstasyon 1 · 3B tarama (40.000 nokta) + model kararı", alt, sag))
        kare += 1
        if adim % 200 == 0:
            print(f"  istasyon 1: t={ist.sim_time:.1f} s, taranan {len(ist.taranan)}/{len(satirlar)}")
    return kare / FPS


def istasyon_2(yazici, parti, args):
    g = newton.viewer.ViewerGL(width=W, height=H, headless=True)
    ist = ai.AyiklamaIstasyonu(g, args, urun_listesi(parti), aci=45)
    ist.sessiz = True
    kamera(g, KAMERA_2)
    alinacak = sum(r["karar"] != "kabul" for r in parti)
    adim, bitis, kare = 0, None, 0
    while ist.sim_time < 60:
        ist.step()
        adim += 1
        if bitis is None and adim % 30 == 0 and ist.bitti_mi():
            bitis = adim
        if bitis is not None and adim - bitis > 60:
            break
        if adim % 2:                                   # 60 fps simülasyon -> 30 kare/s, 25 fps'te ~0.8x
            continue
        ist.render()
        biten = sum(1 for _, durum, _ in ist.vakum_log if durum == "KAPALI")
        sag = [(f"Robot ayıkladı: {biten}/{alinacak}", "white"),
               (f"Bant duruşu: {ist.durus_suresi:.1f} s / {ist.sim_time:.1f} s".replace(".", ","), "white")]
        alt = []
        if ist._bant_duruyor_mu() is not None:
            alt.append(("■ BANT DURDU · robot ürünü alıyor", (255, 210, 90)))
        if ist.vakum_urun is not None:
            u = ist.urunler[ist.vakum_urun - ist.robot_body_count]
            hedef = "ret bölgesi (kırmızı)" if u["karar"] == "ret" else "kalite bölgesi (turuncu)"
            alt.append((f"● VAKUM AÇIK · {u['ad']} → {hedef}", KARAR_RGB[u["karar"]]))
        alt.append(("Kabul edilenler bantta devam eder → çıkış (yeşil)", KARAR_RGB["kabul"]))
        yazici.append_data(yazi_ekle(g.get_frame().numpy(),
                                     "İstasyon 2 · Robot kol (vakumlu tutucu) ile ayıklama", alt, sag))
        kare += 1
        if adim % 300 == 0:
            print(f"  istasyon 2: t={ist.sim_time:.1f} s, ayıklanan {biten}/{alinacak}")
    ist.ozet()
    return kare / FPS


def main():
    satirlar = list(csv.DictReader(open(KARARLAR, encoding="utf-8")))
    assert all(r.get("skor_kaynagi") == "model_v1" for r in satirlar), "Önce scripts/entegrasyon.py çalışmalı"
    partiler = ai.partilere_bol(satirlar)
    ilk_iki = partiler[0] + partiler[1]                # istasyon 1'de bu ürünler taranır, ilk parti robota gider

    sys.argv = ["final_video"]
    args = ai.AyiklamaIstasyonu.create_parser().parse_known_args()[0]
    os.makedirs(os.path.dirname(CIKTI), exist_ok=True)
    yazici = imageio.get_writer(CIKTI + ".mp4", fps=FPS, codec="libx264", quality=8, macro_block_size=2)

    for k in kart("Üretim Hattı Kalite Kontrolü için Dijital İkiz",
                  [("Newton fizik motoru · 3B tarama · AF3AD anomali modeli · robot kol", "white"),
                   ("ESOGÜ Tasarım Süreçleri · Grup B · 2026", (160, 170, 185))], 3.5):
        yazici.append_data(k)
    for k in kart("İstasyon 1 · Tarama ve karar",
                  [("Ürünler dairesel banttan tarama kapısına gelir", "white"),
                   ("Nokta bulutu → model skoru → eşiklere göre karar", (160, 170, 185))], 2.5):
        yazici.append_data(k)
    print("İstasyon 1 çekiliyor...")
    sure_1 = istasyon_1(yazici, ilk_iki)

    for k in kart("İstasyon 2 · Ayıklama",
                  [("Kabul bantta devam eder, ret ve kalite ürünlerini robot alır", "white"),
                   ("Robot alırken bant durur (dur-kalk)", (160, 170, 185))], 2.5):
        yazici.append_data(k)
    print("İstasyon 2 çekiliyor...")
    sure_2 = istasyon_2(yazici, partiler[0], args)

    # Son kart: 38 ürünün gerçek sonuçları (kararlar.csv'den)
    n = len(satirlar)
    dogru = sum(r["ayiklama_dogru"] == "True" for r in satirlar)
    kacan = sum(r["etiket"] == "kusurlu" and r["karar"] == "kabul" for r in satirlar)
    yanlis_ret = sum(r["etiket"] == "saglam" and r["karar"] == "ret" for r in satirlar)
    c = Counter(r["karar"] for r in satirlar)
    for k in kart("Sonuç · 38 test ürünü",
                  [(f"{dogru}/{n} ürün kararına uygun bölgeye gitti", KARAR_RGB["kabul"]),
                   (f"Kaçan kusur: {kacan}   ·   Yanlış ret: {yanlis_ret}", "white"),
                   (f"Kabul {c['kabul']}   ·   Kalite sorumlusu {c['kalite_sorumlusu']}   ·   Ret {c['ret']}", "white"),
                   ("Hat süresi 132,7 s · 17,2 ürün/dk · darboğaz: robot kol", (160, 170, 185))], 5.0):
        yazici.append_data(k)
    yazici.close()
    print(f"Video: {CIKTI}.mp4")

    # README için döngüsel WebP: yalnızca iki istasyon (başlık kartları olmadan), 1600 px, 20 fps (GIF'ten net: 256 renk sınırı yok)
    a1 = 3.5 + 2.5                                     # ilk iki kartın süresi
    a2 = a1 + sure_1 + 2.5
    os.system(f'ffmpeg -y -loglevel error -i {CIKTI}.mp4 -filter_complex "'
              f'[0:v]trim={a1:.2f}:{a1 + sure_1 - 1.9:.2f},setpts=PTS-STARTPTS[x];'
              f'[0:v]trim={a2:.2f}:{a2 + sure_2:.2f},setpts=PTS-STARTPTS[y];'
              f'[x][y]concat=n=2:v=1,fps=20,scale=1600:-2:flags=lanczos[z]" '
              f'-map "[z]" -c:v libwebp_anim -lossless 0 -q:v 60 -compression_level 4 -loop 0 {CIKTI}.webp')
    print(f"WebP: {CIKTI}.webp")


if __name__ == "__main__":
    main()
