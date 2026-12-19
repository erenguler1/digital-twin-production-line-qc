"""Tek ürünlük anomali skoru: AF3AD hazır modeli (PO3AD+AF3AD) ile.

Kullanım
--------
    from qc_twin.model.urun_skorla import urun_skorla, karar_ver

    skor, nokta_skorlari = urun_skorla("data/newton_scans/bottle0_urun_1_kusurlu.npy", "bottle0")
    karar = karar_ver(skor, "bottle0")          # "kabul" | "kalite_sorumlusu" | "ret"

Girdi
-----
- ``nokta_bulutu``: (N, 3) dizisi ya da .npy / .pcd / .txt dosya yolu. Yalnızca x, y, z
  kullanılır; nokta sayısı serbesttir (önerilen: ~40 000, ürünün tam yüzeyi).
- ``kategori``: "bottle0", "jar0", "cup0" ya da "bowl0".

Çıktı
-----
- ``skor`` (float): nokta başına tahmin edilen sapmanın (|offset|) ortalaması. Yüksek = kusurlu.
- ``nokta_skorlari`` (np.ndarray, (N,)): girdideki her nokta için sapma, girdiyle aynı sırada.
  Kusur haritası için kullanılır.

Ön işleme, AF3AD değerlendirme betiğinin test adımıyla birebir aynıdır:
CenterShift (x, y kutu merkezi, z tabanı 0) -> NormalizeCoord (birim küre) ->
MinkowskiEngine sparse_quantize (voxel_size, kategori ayarından; varsayılan 0.03).

Gereksinimler: NVIDIA GPU (CUDA), PyTorch 2.9.1 + CUDA 12.8, MinkowskiEngine 0.5.4,
AF3AD deposu ve hazır model dosyaları. Ortam kurulumu: notebooks/03_model_uyarlama_esik.ipynb

Yollar ortam değişkenleriyle değiştirilebilir:
- AF3AD_DIR   : AF3AD deposu (varsayılan /content/AF3AD)
- AF3AD_CKPTS : hazır model klasörü (varsayılan $AF3AD_DIR/ckpts/AnomalyShapeNet)
- QC_THRESHOLDS : eşik dosyası (varsayılan configs/thresholds.json)
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, Tuple, Union

import numpy as np

KATEGORILER = ("bottle0", "jar0", "cup0", "bowl0")

AF3AD_DIR = Path(os.environ.get("AF3AD_DIR", "/content/AF3AD"))
AF3AD_CKPTS = Path(os.environ.get("AF3AD_CKPTS", str(AF3AD_DIR / "ckpts" / "AnomalyShapeNet")))
_REPO_ROOT = Path(__file__).resolve().parents[3]
THRESHOLDS_PATH = Path(os.environ.get("QC_THRESHOLDS", str(_REPO_ROOT / "configs" / "thresholds.json")))

_MODELLER: Dict[str, Tuple[object, object]] = {}   # kategori -> (model, args)
_EV = None                                         # AF3AD değerlendirme betiği (modül)
SON_SURE_S: float = 0.0                            # son urun_skorla çağrısının süresi [s]

# İsteğe bağlı gürültü azaltma (deney için). None = kapalı; hattaki davranış değişmez.
#   "knn:16"     her noktayı en yakın 16 komşusunun ortalamasına taşır
#   "voksel:0.02" her noktayı bulunduğu vokselin (kenar 0,02, birim küre) ortalamasına taşır
#   "duzlem:32"  her noktayı 32 komşusuna oturtulan yerel düzleme izdüşürür (yüzey boyunca kaymaz)
# Nokta sayısı ve sırası korunur, nokta_skorlari girdiyle aynı sırada kalır.
ON_FILTRE = os.environ.get("QC_ON_FILTRE") or None


# ---------------------------------------------------------------------------
# Yükleme
# ---------------------------------------------------------------------------
def _af3ad_betigi():
    """AF3AD'nin evaluate_po3ad_checkpoint.py betiğini modül olarak yükler (bir kez)."""
    global _EV
    if _EV is None:
        if str(AF3AD_DIR) not in sys.path:
            sys.path.insert(0, str(AF3AD_DIR))
        yol = AF3AD_DIR / "scripts" / "evaluate_po3ad_checkpoint.py"
        if not yol.exists():
            raise FileNotFoundError(f"AF3AD deposu bulunamadı: {yol} (AF3AD_DIR ortam değişkenini ayarla)")
        spec = importlib.util.spec_from_file_location("af3ad_eval", yol)
        _EV = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_EV)
        _EV.load_runtime_dependencies()
    return _EV


def model_yukle(kategori: str):
    """Kategorinin hazır modelini GPU'ya yükler; aynı kategori için bir kez çalışır."""
    if kategori in _MODELLER:
        return _MODELLER[kategori]
    if kategori not in KATEGORILER:
        raise ValueError(f"Bilinmeyen kategori: {kategori}. Seçenekler: {KATEGORILER}")

    ev = _af3ad_betigi()
    import torch
    from integrations.po3ad.models.discriminator import Discriminator

    ckpt = AF3AD_CKPTS / kategori / "ckpts" / f"{kategori}.pth"
    cfg = AF3AD_CKPTS / kategori / "po3ad_eval_anomalyshapenet.yaml"
    if not ckpt.exists() or not cfg.exists():
        raise FileNotFoundError(f"Model dosyaları yok: {ckpt} / {cfg}")

    config = ev.merge_config(ev.load_yaml_config(cfg))
    config["category"] = kategori
    args = ev.namespace_from_config(config)
    ev.configure_cuda(args)                       # CUDA_VISIBLE_DEVICES ve args.device
    if not _MODELLER:                             # thread ayarı süreç başına yalnızca bir kez yapılabilir
        ev.configure_torch_runtime(1)             # değerlendirme betiğiyle aynı ayarlar

    model = Discriminator(args).to(args.device)
    model.load_state_dict(ev.load_checkpoint_state(ckpt, args.device), strict=True)
    model.eval()
    _MODELLER[kategori] = (model, args)
    return model, args


# ---------------------------------------------------------------------------
# Girdi ve ön işleme
# ---------------------------------------------------------------------------
def nokta_bulutu_oku(kaynak: Union[str, Path, np.ndarray]) -> np.ndarray:
    """(N, 3) float32 dizi döndürür. .npy, .pcd (ascii/binary), .txt/.csv destekli."""
    if isinstance(kaynak, np.ndarray):
        pts = kaynak
    else:
        yol = Path(kaynak)
        uz = yol.suffix.lower()
        if uz == ".npy":
            pts = np.load(yol)
        elif uz == ".pcd":
            import open3d as o3d
            pts = np.asarray(o3d.io.read_point_cloud(str(yol)).points)
        elif uz in (".txt", ".csv", ".xyz"):
            ilk = yol.open(encoding="utf-8").readline()
            pts = np.loadtxt(yol, delimiter="," if "," in ilk else None)
        else:
            raise ValueError(f"Desteklenmeyen dosya türü: {yol}")
    pts = np.asarray(pts, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] < 3:
        raise ValueError(f"Nokta bulutu (N, 3) olmalı, gelen: {pts.shape}")
    pts = pts[:, :3]
    if not np.isfinite(pts).all():
        raise ValueError("Nokta bulutunda NaN/inf var")
    return pts


def on_isle(pts: np.ndarray) -> np.ndarray:
    """AF3AD test dönüşümü: CenterShift(apply_z=True) + NormalizeCoord."""
    xyz = pts.astype(np.float64).copy()   # AF3AD dönüşümleri float64'te çalışır, sonra float32
    mn, mx = xyz.min(axis=0), xyz.max(axis=0)
    xyz -= np.array([(mn[0] + mx[0]) / 2, (mn[1] + mx[1]) / 2, mn[2]])
    xyz -= xyz.mean(axis=0)
    xyz /= np.max(np.sqrt((xyz ** 2).sum(axis=1)))
    return xyz.astype(np.float32)


def gurultu_azalt(xyz: np.ndarray, filtre: str) -> np.ndarray:
    """Birim küreye normalize bulutta yumuşatma. filtre: "knn:<k>", "duzlem:<k>" ya da "voksel:<kenar>"."""
    tur, _, deger = filtre.partition(":")
    if tur == "knn":
        from scipy.spatial import cKDTree
        k = int(deger or 16)
        _, idx = cKDTree(xyz).query(xyz, k=k)
        return xyz[idx].mean(axis=1).astype(np.float32)
    if tur == "duzlem":
        from scipy.spatial import cKDTree
        k = int(deger or 32)
        _, idx = cKDTree(xyz).query(xyz, k=k)
        komsu = xyz[idx].astype(np.float64)                      # (N, k, 3)
        merkez = komsu.mean(axis=1)
        fark = komsu - merkez[:, None, :]
        kov = np.einsum("nki,nkj->nij", fark, fark) / k
        _, vek = np.linalg.eigh(kov)
        normal = vek[:, :, 0]                                    # en küçük özdeğerin vektörü
        uzak = ((xyz - merkez) * normal).sum(axis=1, keepdims=True)
        return (xyz - uzak * normal).astype(np.float32)
    if tur == "voksel":
        h = float(deger or 0.02)
        _, ters = np.unique(np.floor(xyz / h).astype(np.int64), axis=0, return_inverse=True)
        ters = ters.reshape(-1)
        say = np.bincount(ters)
        ort = np.stack([np.bincount(ters, xyz[:, j]) for j in range(3)], axis=1) / say[:, None]
        return ort[ters].astype(np.float32)
    raise ValueError(f"Bilinmeyen filtre: {filtre} (knn:<k>, duzlem:<k> ya da voksel:<kenar>)")


# ---------------------------------------------------------------------------
# Skorlama
# ---------------------------------------------------------------------------
def urun_skorla(nokta_bulutu, kategori: str) -> Tuple[float, np.ndarray]:
    """Tek ürünün anomali skorunu ve nokta skorlarını döndürür. Süre: modül.SON_SURE_S."""
    global SON_SURE_S
    import torch
    import MinkowskiEngine as ME

    model, args = model_yukle(kategori)
    pts = nokta_bulutu_oku(nokta_bulutu)

    t0 = time.perf_counter()
    xyz = on_isle(pts)
    if ON_FILTRE:
        xyz = on_isle(gurultu_azalt(xyz, ON_FILTRE))
    coords, feats, _, inverse = ME.utils.sparse_quantize(
        xyz, xyz, quantization_size=float(args.voxel_size), return_index=True, return_inverse=True)
    xyz_voxel, feat_voxel = ME.utils.sparse_collate([coords], [feats])
    v2p = torch.as_tensor(np.asarray(inverse), dtype=torch.int64).to(args.device)
    with torch.no_grad():
        offset = model.test_inference(feat_voxel, xyz_voxel, v2p)
        nokta = offset.abs().sum(dim=-1).float().cpu().numpy()
    torch.cuda.synchronize()
    SON_SURE_S = time.perf_counter() - t0
    return float(nokta.mean()), nokta


# ---------------------------------------------------------------------------
# Eşikler ve karar
# ---------------------------------------------------------------------------
def esikleri_oku(yol: Union[str, Path, None] = None) -> Dict[str, Dict[str, float]]:
    with open(yol or THRESHOLDS_PATH, encoding="utf-8") as fh:
        return json.load(fh)


def karar_ver(skor: float, kategori: str, esikler: Dict[str, Dict[str, float]] = None) -> str:
    """skor < alt -> "kabul"; skor >= ust -> "ret"; arası -> "kalite_sorumlusu".

    Aradaki ürün otomatik ret edilmez, kalite sorumlusunun kontrolüne gider (JAD kararı).
    Recall için alt eşik temkinli (düşük) tutulur: kusurlu bir ürün en kötü ihtimalle insana gider.
    """
    e = (esikler or esikleri_oku())[kategori]
    if skor < e["alt"]:
        return "kabul"
    if skor >= e["ust"]:
        return "ret"
    return "kalite_sorumlusu"
