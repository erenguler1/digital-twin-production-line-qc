# Ayıklama istasyonunu Mac'te canlı 3B pencerede çalıştırır (Newton, CPU).
# Kullanım (repo klasöründe):  python prototypes/newton-line/yerel_calistir.py      -> 1. parti
#                              python prototypes/newton-line/yerel_calistir.py 3    -> 3. parti
# Pencerede: fareyle kamerayı çevir, WASD ile gez, SPACE ile durdur/devam.
import csv
import sys

import newton
import newton.examples

sys.path.insert(0, "prototypes/newton-line")
import ayiklama_istasyonu as ai

parti_no = int(sys.argv[1]) if len(sys.argv) > 1 else 1

satirlar = list(csv.DictReader(open("data/newton_scans_v1/kararlar.csv", encoding="utf-8")))
partiler = ai.partilere_bol(satirlar)
parti = partiler[parti_no - 1]
urunler = [dict(ad=r["kaynak"], kategori=r["kategori"], karar=r["karar"],
                mesh_path=f"data/test_urunler_hizali/{r['kategori']}/{r['kaynak']}.obj") for r in parti]
print(f"Parti {parti_no}/{len(partiler)}:", ", ".join(f"{u['ad']} ({u['karar']})" for u in urunler))

sys.argv = ["yerel"]
args = ai.AyiklamaIstasyonu.create_parser().parse_known_args()[0]
viewer = newton.viewer.ViewerGL(width=1280, height=720)
ist = ai.AyiklamaIstasyonu(viewer, args, urunler, aci=45)
try:
    import warp as wp
    viewer.set_camera(pos=wp.vec3(0.8, -1.4, 0.95), pitch=-30.0, yaw=120.0)
except Exception:
    pass

ozet_basildi = False
while viewer.is_running():
    if not viewer.is_paused():
        ist.step()
        if not ozet_basildi and ist.episode_steps % 30 == 0 and ist.bitti_mi():
            ist.ozet()
            ozet_basildi = True
    ist.render()
