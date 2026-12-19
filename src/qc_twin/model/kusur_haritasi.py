"""Kusur haritası: urun_skorla'nın nokta_skorlari çıktısını renklendirir.

    from qc_twin.model.kusur_haritasi import renklendir, kusur_haritasi_ciz, pcd_kaydet

    renkler = renklendir(nokta_skorlari, "bottle0")            # (N, 3) RGB, 0..1
    kusur_haritasi_ciz(noktalar, nokta_skorlari, "bottle0", "harita.png", baslik="Ürün 1")
    pcd_kaydet(noktalar, renkler, "harita.pcd")                # Newton/Open3D/viser ekranı için

Renk ölçeği ürünler arasında sabittir (kategori eşiklerinden): böylece sağlam bir ürün
gri kalır, kırmızı yalnızca yüksek sapmalı bölgede görünür. Ölçek:
    nokta skoru <= vmin  -> gri,   nokta skoru >= vmax -> kırmızı,   arası -> sarı/turuncu
Ölçek HARITA_OLCEGI'nden gelir; kategori orada yoksa vmin = "alt" eşiği, vmax = 4 × "alt".
bottle0 ölçeği Newton taramalarında denendi (17 Aralık): sağlam ürün gri, şişkinlik kırmızı. (Nokta skorları ürün
skorunun aynı birimindedir; ürün skoru nokta skorlarının ortalamasıdır.)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Union

import numpy as np

_GRI = np.array([0.78, 0.78, 0.80])
_SARI = np.array([1.00, 0.80, 0.10])
_KIRMIZI = np.array([0.85, 0.05, 0.05])

# Renk ölçeği (vmin, vmax): karar eşiklerinden bağımsız, böylece eşik değişse de harita aynı görünür
HARITA_OLCEGI = {"bottle0": (2.0e-4, 8.0e-4)}


def olcek(kategori: Optional[str], esikler: Optional[Dict] = None,
          vmin: Optional[float] = None, vmax: Optional[float] = None):
    if (vmin is None or vmax is None) and kategori in HARITA_OLCEGI:
        v0, v1 = HARITA_OLCEGI[kategori]
        vmin = v0 if vmin is None else vmin
        vmax = v1 if vmax is None else vmax
    if vmin is None or vmax is None:
        if esikler is None:
            from .urun_skorla import esikleri_oku
            esikler = esikleri_oku()
        alt = float(esikler[kategori]["alt"])
        vmin = alt if vmin is None else vmin
        vmax = 4.0 * alt if vmax is None else vmax
    return float(vmin), float(vmax)


def renklendir(nokta_skorlari: np.ndarray, kategori: Optional[str] = None,
               esikler: Optional[Dict] = None, vmin: Optional[float] = None,
               vmax: Optional[float] = None) -> np.ndarray:
    """Nokta skorlarını gri -> sarı -> kırmızı renklere çevirir. (N, 3) float, 0..1."""
    vmin, vmax = olcek(kategori, esikler, vmin, vmax)
    t = np.clip((np.asarray(nokta_skorlari, dtype=np.float64) - vmin) / max(vmax - vmin, 1e-12), 0, 1)[:, None]
    alt = _GRI + (_SARI - _GRI) * np.clip(t * 2, 0, 1)
    ust = _SARI + (_KIRMIZI - _SARI) * np.clip(t * 2 - 1, 0, 1)
    return np.where(t < 0.5, alt, ust)


def kusur_haritasi_ciz(noktalar, nokta_skorlari, kategori: Optional[str] = None,
                       kayit_yolu: Union[str, Path, None] = None, baslik: str = "",
                       esikler: Optional[Dict] = None, vmin=None, vmax=None,
                       en_fazla_nokta: int = 20000):
    """Ön ve yan görünümlü iki panelli PNG üretir; matplotlib figürünü döndürür."""
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    from .urun_skorla import nokta_bulutu_oku, on_isle

    xyz = on_isle(nokta_bulutu_oku(noktalar))
    s = np.asarray(nokta_skorlari)
    if len(s) != len(xyz):
        raise ValueError(f"nokta sayısı ({len(xyz)}) ile skor sayısı ({len(s)}) farklı")
    vmin, vmax = olcek(kategori, esikler, vmin, vmax)
    renk = renklendir(s, vmin=vmin, vmax=vmax)

    sira = np.argsort(s)                       # kırmızılar en üstte çizilsin
    if len(sira) > en_fazla_nokta:
        sec = np.random.default_rng(0).choice(len(sira), en_fazla_nokta, replace=False)
        sira = sira[np.sort(sec)]

    fig = plt.figure(figsize=(9, 5.2), dpi=130)
    for k, (elev, azim, ad) in enumerate([(15, -60, "ön"), (15, 120, "arka")]):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        ax.scatter(xyz[sira, 0], xyz[sira, 1], xyz[sira, 2], c=renk[sira], s=1.2, linewidths=0)
        ax.view_init(elev=elev, azim=azim)
        ax.set_box_aspect(np.ptp(xyz, axis=0))
        ax.set_axis_off()
        ax.set_title(ad, fontsize=9)
    cmap = LinearSegmentedColormap.from_list("kusur", [_GRI, _SARI, _KIRMIZI])
    sm = matplotlib.cm.ScalarMappable(norm=Normalize(vmin, vmax), cmap=cmap)
    cb = fig.colorbar(sm, ax=fig.axes, fraction=0.025, pad=0.02)
    cb.set_label("nokta sapma skoru")
    if baslik:
        fig.suptitle(baslik, fontsize=11)
    if kayit_yolu:
        fig.savefig(kayit_yolu, bbox_inches="tight")
    return fig


def pcd_kaydet(noktalar, renkler: np.ndarray, kayit_yolu: Union[str, Path]) -> None:
    """Renkli nokta bulutunu .pcd/.ply olarak kaydeder (Open3D)."""
    import open3d as o3d
    from .urun_skorla import nokta_bulutu_oku

    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(nokta_bulutu_oku(noktalar).astype(np.float64))
    pc.colors = o3d.utility.Vector3dVector(np.asarray(renkler, dtype=np.float64))
    o3d.io.write_point_cloud(str(kayit_yolu), pc)
