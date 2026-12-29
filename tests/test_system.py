"""Sistem ve doğrulama testleri.

GPU, Newton, PyTorch ya da model dosyası gerektirmez; yalnızca repodaki kayıtlı
yapılandırma ve sonuç dosyalarını doğrular. Canlı model çıkarımını ve simülasyonu
test ETMEZ.

Çalıştırma (repo kök klasöründe):
    pip install pytest numpy
    python -m pytest tests -v
"""

import ast
import csv
import importlib.util
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))

from qc_twin.model.urun_skorla import KATEGORILER, karar_ver  # noqa: E402

ESIK_YOLU = KOK / "configs" / "thresholds.json"
KARARLAR_YOLU = KOK / "data" / "newton_scans_v1" / "kararlar.csv"
SKORLAR_YOLU = KOK / "data" / "newton_scans_v1" / "skorlar.csv"
AUROC_YOLU = KOK / "docs" / "gurultu_filtre_auroc.csv"
ENTEGRASYON_YOLU = KOK / "scripts" / "entegrasyon.py"
AYIKLAMA_YOLU = KOK / "prototypes" / "newton-line" / "ayiklama_istasyonu.py"

BEKLENEN_KATEGORILER = {"bottle0", "jar0", "cup0", "bowl0"}
BEKLENEN_BOLGE = {"kabul": "bant çıkışı", "ret": "ret bölgesi", "kalite_sorumlusu": "kalite bölgesi"}
HEDEF_O_AUROC = 0.80
HEDEF_GRUPLAR = ["newton_scans_v1", "gurultu_0.005", "gurultu_0.01"]  # ideal, ~0,5 mm, ~1 mm
FILTRELER = ["filtre_yok", "filtre_knn_16", "filtre_duzlem_32", "filtre_duzlem_64"]


def csv_oku(yol):
    with open(yol, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


ESIKLER = json.loads(ESIK_YOLU.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def kararlar():
    return csv_oku(KARARLAR_YOLU)


@pytest.fixture(scope="module")
def auroc():
    return {(r["grup"], r["filtre"], r["kategori"]): float(r["o_auroc_ort"]) for r in csv_oku(AUROC_YOLU)}


# ---------------------------------------------------------------------------
# a) Eşik dosyası
# ---------------------------------------------------------------------------
def test_esik_dosyasinda_dort_kategori_var():
    assert set(ESIKLER) == BEKLENEN_KATEGORILER
    assert set(KATEGORILER) == BEKLENEN_KATEGORILER


@pytest.mark.parametrize("kategori", sorted(BEKLENEN_KATEGORILER))
def test_esik_degerleri_gecerli(kategori):
    alt, ust = ESIKLER[kategori]["alt"], ESIKLER[kategori]["ust"]
    assert math.isfinite(alt) and math.isfinite(ust)
    assert 0 < alt < ust


# ---------------------------------------------------------------------------
# b) karar_ver sınır değerleri
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kategori", sorted(BEKLENEN_KATEGORILER))
def test_karar_ver_sinir_degerleri(kategori):
    alt, ust = ESIKLER[kategori]["alt"], ESIKLER[kategori]["ust"]
    durumlar = [
        (0.0, "kabul"),
        (math.nextafter(alt, -math.inf), "kabul"),
        (alt, "kalite_sorumlusu"),                     # alt sınır kaliteye dahil
        ((alt + ust) / 2, "kalite_sorumlusu"),
        (math.nextafter(ust, -math.inf), "kalite_sorumlusu"),
        (ust, "ret"),                                  # üst sınır rete dahil
        (ust * 10, "ret"),
    ]
    for skor, beklenen in durumlar:
        assert karar_ver(skor, kategori, ESIKLER) == beklenen, f"skor={skor!r}"


def test_gecersiz_skor_kabul_edilmez():
    """NaN skor sevkiyata gitmemeli: insan kontrolüne düşer."""
    assert karar_ver(float("nan"), "bottle0", ESIKLER) == "kalite_sorumlusu"


def test_bilinmeyen_kategori_hata_verir():
    with pytest.raises(KeyError):
        karar_ver(1e-4, "vase0", ESIKLER)


def _entegrasyondan_al():
    """scripts/entegrasyon.py'yi import etmeden (Newton ister) hat_karari ve ESIK_YEDEK'i alır."""
    agac = ast.parse(ENTEGRASYON_YOLU.read_text(encoding="utf-8"))
    alan = {}
    for dugum in agac.body:
        if isinstance(dugum, ast.FunctionDef) and dugum.name == "hat_karari":
            exec(compile(ast.Module([dugum], []), str(ENTEGRASYON_YOLU), "exec"), alan)
        elif isinstance(dugum, ast.Assign) and getattr(dugum.targets[0], "id", "") == "ESIK_YEDEK":
            alan["ESIK_YEDEK"] = ast.literal_eval(dugum.value)
    return alan


def test_hat_karari_karar_ver_ile_ayni():
    """Hattaki karar kopyası (entegrasyon.py) model modülüyle aynı sonucu vermeli."""
    hat_karari = _entegrasyondan_al()["hat_karari"]
    for kategori, e in ESIKLER.items():
        for skor in (0.0, e["alt"], (e["alt"] + e["ust"]) / 2, e["ust"], 1.0):
            assert hat_karari(skor, e) == karar_ver(skor, kategori, ESIKLER)


def test_yedek_esikler_dosya_ile_ayni():
    assert _entegrasyondan_al()["ESIK_YEDEK"] == ESIKLER


def test_esik_yoksa_kalite_sorumlusu():
    """Kategorinin eşiği yoksa (None) ürün, skoru ne olursa olsun insan kontrolüne gider."""
    hat_karari = _entegrasyondan_al()["hat_karari"]
    for skor in (0.0, 1e-4, 1.0):
        assert hat_karari(skor, None) == "kalite_sorumlusu"


def _partilere_bol_al():
    """ayiklama_istasyonu.py'yi import etmeden (newton/warp ister) partilere_bol fonksiyonunu alır."""
    agac = ast.parse(AYIKLAMA_YOLU.read_text(encoding="utf-8"))
    fonksiyon = next(d for d in agac.body if isinstance(d, ast.FunctionDef) and d.name == "partilere_bol")
    alan = {"np": np}
    exec(compile(ast.Module([fonksiyon], []), str(AYIKLAMA_YOLU), "exec"), alan)
    return alan["partilere_bol"]


# ---------------------------------------------------------------------------
# c) Final hat testi kayıtları (38 ürün)
# ---------------------------------------------------------------------------
def test_38_urun_ve_tekil_kayit(kararlar):
    assert len(kararlar) == 38
    assert sorted(int(r["urun"]) for r in kararlar) == list(range(38))
    assert len({r["kaynak"] for r in kararlar}) == 38


def test_alanlar_tutarli(kararlar):
    for r in kararlar:
        assert r["kategori"] in BEKLENEN_KATEGORILER
        assert r["kaynak"].startswith(r["kategori"] + "_")
        assert r["etiket"] in {"saglam", "kusurlu"}
        assert (r["etiket"] == "saglam") == (r["kusur_turu"] == "yok")
        assert int(r["nokta_sayisi"]) == 40000
        assert math.isfinite(float(r["skor"])) and float(r["skor"]) > 0
    assert Counter(r["etiket"] for r in kararlar) == {"kusurlu": 26, "saglam": 12}


def test_skor_kaynagi_model_v1(kararlar):
    assert {r["skor_kaynagi"] for r in kararlar} == {"model_v1"}


def test_kacan_kusurlu_yok(kararlar):
    kacan = [r["kaynak"] for r in kararlar if r["etiket"] == "kusurlu" and r["karar"] == "kabul"]
    assert kacan == []


def test_ayiklama_38_de_38_dogru(kararlar):
    assert sum(r["ayiklama_dogru"] == "True" for r in kararlar) == 38
    for r in kararlar:
        assert r["ayiklama_bolge"] == BEKLENEN_BOLGE[r["karar"]], r["kaynak"]


def test_karar_dagilimi(kararlar):
    assert Counter(r["karar"] for r in kararlar) == {"kabul": 6, "kalite_sorumlusu": 9, "ret": 23}


def test_kararlar_skor_ve_esiklerden_yeniden_uretilir(kararlar):
    for r in kararlar:
        assert karar_ver(float(r["skor"]), r["kategori"], ESIKLER) == r["karar"], r["kaynak"]


def test_skorlar_dosyasi_ile_ayni(kararlar):
    skorlar = {r["kaynak"]: r for r in csv_oku(SKORLAR_YOLU)}
    assert set(skorlar) == {r["kaynak"] for r in kararlar}
    for r in kararlar:
        s = skorlar[r["kaynak"]]
        assert float(r["skor"]) == pytest.approx(float(s["skor"]), rel=1e-4)
        assert r["karar"] == s["karar"], r["kaynak"]


def test_esikler_v1_skorlarindan_tureyen_kurala_uyar(kararlar):
    """thresholds.json, scripts/model_degerlendir.py içindeki esik_hesapla ile yeniden elde edilmeli."""
    spec = importlib.util.spec_from_file_location("model_degerlendir", KOK / "scripts" / "model_degerlendir.py")
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    skorlar = csv_oku(SKORLAR_YOLU)
    for kategori, e in ESIKLER.items():
        gruplar = {
            etiket: np.array([float(r["skor"]) for r in skorlar
                              if r["kategori"] == kategori and r["etiket"] == etiket])
            for etiket in ("saglam", "kusurlu")
        }
        hesap = modul.esik_hesapla(gruplar["saglam"], gruplar["kusurlu"])
        assert hesap["alt"] == pytest.approx(e["alt"], rel=1e-3), kategori
        assert hesap["ust"] == pytest.approx(e["ust"], rel=1e-3), kategori


def test_partilere_bol_kapasite_ve_butunluk(kararlar):
    """Her partide en fazla 6 ürün, 3 ret, 3 kalite sorumlusu; 38 ürünün her biri tam bir kez."""
    partiler = _partilere_bol_al()(kararlar)
    for parti in partiler:
        sayac = Counter(r["karar"] for r in parti)
        assert 0 < len(parti) <= 6
        assert sayac["ret"] <= 3
        assert sayac["kalite_sorumlusu"] <= 3
    dagitilan = [r["kaynak"] for parti in partiler for r in parti]
    assert len(dagitilan) == 38
    assert sorted(dagitilan) == sorted(r["kaynak"] for r in kararlar)


# ---------------------------------------------------------------------------
# d) Dayanıklılık hedefi: ideal ve <= 1 mm gürültüde ortalama O-AUROC >= 0,80
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("filtre", FILTRELER)
@pytest.mark.parametrize("grup", HEDEF_GRUPLAR)
def test_ortalama_o_auroc_hedefi(auroc, grup, filtre):
    assert auroc[(grup, filtre, "ortalama")] >= HEDEF_O_AUROC


def test_auroc_ortalamalari_kategorilerle_tutarli(auroc):
    for grup, filtre in {(g, f) for g, f, _ in auroc}:
        kategoriler = [auroc[(grup, filtre, k)] for k in BEKLENEN_KATEGORILER]
        assert all(0.0 <= v <= 1.0 for v in kategoriler)
        assert auroc[(grup, filtre, "ortalama")] == pytest.approx(sum(kategoriler) / 4, abs=1e-9)