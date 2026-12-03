# SPDX-FileCopyrightText: Copyright (c) 2026 Digital Twin Quality Control Project
# SPDX-License-Identifier: Apache-2.0
###########################################################################
# 3B Dijital İkiz Defo Tespit Modülü (Bombaj / Şişme ve Ezilme Analizi)
#
# Bu modül:
# 1. Referans (sağlam) 3B ürün CAD/nokta bulutu modeli ile üretim hattından
#    gelen 3B ürün taramasını (nokta bulutu veya .obj/.stl/.ply/.pcd) karşılaştırır.
# 2. GitHub'daki `vector` (scikit-hep/vector) kütüphanesi yüklüyse 3B uzaysal
#    vektör nesneleriyle, yüklü değilse NumPy vektörel hesaplamasıyla yüzey
#    normali yönündeki sapmaları (signed distance / normal displacement) ölçer.
# 3. Dışa doğru genleşmeleri "Bombaj (Şişme)", içe doğru çökmeleri "Ezilme"
#    olarak sınıflandırır ve Newton simülasyonu için `defect_labels_np`
#    (0: Sağlam, 1: Defolu) dizisini otomatik üretir.
###########################################################################

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
import numpy as np

try:
    import vector as hep_vector  # https://github.com/scikit-hep/vector
    HAS_VECTOR_LIB = True
except ImportError:
    HAS_VECTOR_LIB = False


@dataclass
class InspectionResult:
    product_id: int
    name: str
    is_defective: int           # 0: Sağlam (OK), 1: Defolu (DEFECT)
    defect_type: str            # "SAGLAM", "BOMBAJ (SISME)", "EZILME (GOCUK)", "KARMA DEFORMASYON"
    max_swelling_mm: float      # Maksimum dışa şişme (mm)
    max_dent_mm: float          # Maksimum içe ezilme (mm)
    rms_deviation_mm: float     # Kök ortalama kare geometrik sapma (mm)
    anomaly_ratio: float        # Tolerans dışı nokta oranı (0.0 - 1.0)
    points: np.ndarray          # (N, 3) 3B nokta bulutu


class DigitalTwin3DInspector:
    """
    Referans 3B kutu/konserve geometrisi (Dijital İkiz) ile taranan ürünlerin
    3B nokta bulutunu vektörel olarak kıyaslayan hibrit kalite kontrol sınıfı.
    """

    def __init__(
        self,
        box_half_extents: tuple[float, float, float] = (0.025, 0.025, 0.040),
        swelling_threshold_mm: float = 1.8,
        dent_threshold_mm: float = 1.8,
        min_anomaly_point_ratio: float = 0.015,
    ):
        self.hx, self.hy, self.hz = box_half_extents
        self.swelling_threshold_m = swelling_threshold_mm / 1000.0
        self.dent_threshold_m = dent_threshold_mm / 1000.0
        self.min_anomaly_point_ratio = min_anomaly_point_ratio

    def generate_synthetic_product_cloud(
        self,
        mode: str = "ok",
        num_points: int = 2400,
        noise_std_m: float = 0.0003,
        seed: int = 42,
    ) -> np.ndarray:
        """
        Test ve simülasyon için 3B süt/meyve suyu kutusu yüzey nokta bulutu üretir.
        mode:
          - "ok": Sağlam referans kutu (yalnızca sensör gürültüsü)
          - "swelling" (bombaj): Yan yüzeylerde dışa doğru高斯/parabolik şişme
          - "dent" (ezilme): Köşe veya yan duvarlarda içe doğru lokal göçük
        """
        rng = np.random.default_rng(seed)
        pts_per_face = num_points // 6
        faces = []

        # 6 yüzeyde (±X, ±Y, ±Z) düzgün dağılımlı nokta bulutu oluştur
        for axis in range(3):
            for sign in (-1.0, 1.0):
                u = rng.uniform(-1.0, 1.0, size=pts_per_face)
                v = rng.uniform(-1.0, 1.0, size=pts_per_face)
                face_pts = np.zeros((pts_per_face, 3), dtype=np.float32)
                if axis == 0:
                    face_pts[:, 0] = sign * self.hx
                    face_pts[:, 1] = u * self.hy
                    face_pts[:, 2] = v * self.hz
                elif axis == 1:
                    face_pts[:, 0] = u * self.hx
                    face_pts[:, 1] = sign * self.hy
                    face_pts[:, 2] = v * self.hz
                else:
                    face_pts[:, 0] = u * self.hx
                    face_pts[:, 1] = v * self.hy
                    face_pts[:, 2] = sign * self.hz
                faces.append(face_pts)

        points = np.vstack(faces)

        if mode == "swelling":
            # Bombaj etkisi: ±X ve ±Y yan yüzeylerinin merkezinde dışa doğru 4.5 mm şişme
            amplitude = 0.0045
            r2_yz = (points[:, 1] / self.hy) ** 2 + (points[:, 2] / self.hz) ** 2
            bulge_x = amplitude * np.exp(-2.2 * r2_yz)
            mask_x = np.isclose(np.abs(points[:, 0]), self.hx, atol=1e-4)
            points[mask_x, 0] += np.sign(points[mask_x, 0]) * bulge_x[mask_x]

            r2_xz = (points[:, 0] / self.hx) ** 2 + (points[:, 2] / self.hz) ** 2
            bulge_y = amplitude * np.exp(-2.2 * r2_xz)
            mask_y = np.isclose(np.abs(points[:, 1]), self.hy, atol=1e-4)
            points[mask_y, 1] += np.sign(points[mask_y, 1]) * bulge_y[mask_y]

        elif mode == "dent":
            # Ezilme etkisi: +X yüzeyinde lokal bir çarpma/göçük (-5.0 mm içe çökme)
            dent_center = np.array([self.hx, 0.005, 0.008], dtype=np.float32)
            dist2 = np.sum((points - dent_center) ** 2, axis=1)
            sigma2 = (0.012) ** 2
            dent_depth = 0.0050 * np.exp(-dist2 / sigma2)
            mask_pos_x = points[:, 0] > 0.5 * self.hx
            points[mask_pos_x, 0] -= dent_depth[mask_pos_x]

        # Gerçekçi 3B derinlik kamerası / LiDAR ölçüm gürültüsü ekle
        points += rng.normal(0.0, noise_std_m, size=points.shape).astype(np.float32)
        return points

    def load_point_cloud_from_file(self, file_path: str, num_samples: int = 2400) -> np.ndarray:
        """
        .obj, .stl, .ply veya .xyz/.npy dosyasından 3B nokta bulutu yükler.
        """
        path = Path(file_path)
        if path.suffix.lower() == ".npy":
            return np.load(path).astype(np.float32)

        import trimesh

        loaded = trimesh.load(str(path))
        if isinstance(loaded, trimesh.PointCloud):
            pts = np.asarray(loaded.vertices, dtype=np.float32)
        elif hasattr(loaded, "sample"):
            pts = np.asarray(loaded.sample(num_samples), dtype=np.float32)
        else:
            pts = np.asarray(loaded.vertices, dtype=np.float32)

        # Merkezi orijine hizala
        pts = pts - np.mean(pts, axis=0, keepdims=True)
        return pts

    def compute_signed_surface_deviation(self, points: np.ndarray) -> np.ndarray:
        """
        Her 3B noktanın referans sağlam kutu (CAD Dijital İkizi) yüzeyine olan
        işaretli sapmasını (signed distance) hesaplar:
          > 0 : Yüzeyden dışarı taşma (Bombaj / Şişme)
          < 0 : Yüzeyden içeri çökme (Ezilme / Göçük)
        """
        if HAS_VECTOR_LIB:
            # GitHub scikit-hep/vector kütüphanesi ile 3B uzaysal vektör dizisi oluşturma
            vec_arr = hep_vector.array(
                {
                    "x": points[:, 0],
                    "y": points[:, 1],
                    "z": points[:, 2],
                }
            )
            qx = np.abs(vec_arr.x) - self.hx
            qy = np.abs(vec_arr.y) - self.hy
            qz = np.abs(vec_arr.z) - self.hz
        else:
            qx = np.abs(points[:, 0]) - self.hx
            qy = np.abs(points[:, 1]) - self.hy
            qz = np.abs(points[:, 2]) - self.hz

        q = np.stack([qx, qy, qz], axis=-1)
        outside_dist = np.linalg.norm(np.maximum(q, 0.0), axis=-1)
        inside_dist = np.minimum(np.max(q, axis=-1), 0.0)
        signed_distance = outside_dist + inside_dist
        return signed_distance

    def inspect_point_cloud(self, points: np.ndarray, product_id: int = 0, name: str = "Product") -> InspectionResult:
        """
        3B nokta bulutunu analiz ederek bombaj/ezilme metriklerini ve 0/1 kararını döndürür.
        """
        signed_dev = self.compute_signed_surface_deviation(points)

        swelling_mask = signed_dev > self.swelling_threshold_m
        dent_mask = signed_dev < -self.dent_threshold_m

        swelling_ratio = float(np.mean(swelling_mask))
        dent_ratio = float(np.mean(dent_mask))
        anomaly_ratio = swelling_ratio + dent_ratio

        max_swelling_mm = float(np.max(signed_dev) * 1000.0)
        max_dent_mm = float(np.abs(np.min(signed_dev)) * 1000.0)
        rms_deviation_mm = float(np.sqrt(np.mean(signed_dev ** 2)) * 1000.0)

        has_swelling = swelling_ratio >= self.min_anomaly_point_ratio
        has_dent = dent_ratio >= self.min_anomaly_point_ratio

        if has_swelling and has_dent:
            is_defective = 1
            defect_type = "KARMA DEFORMASYON"
        elif has_swelling:
            is_defective = 1
            defect_type = "BOMBAJ (SISME)"
        elif has_dent:
            is_defective = 1
            defect_type = "EZILME (GOCUK)"
        else:
            is_defective = 0
            defect_type = "SAGLAM"

        return InspectionResult(
            product_id=product_id,
            name=name,
            is_defective=is_defective,
            defect_type=defect_type,
            max_swelling_mm=max_swelling_mm,
            max_dent_mm=max_dent_mm,
            rms_deviation_mm=rms_deviation_mm,
            anomaly_ratio=anomaly_ratio,
            points=points,
        )

    def inspect_batch(
        self,
        product_modes_or_paths: Sequence[str] = ("ok", "swelling", "ok", "dent"),
    ) -> tuple[np.ndarray, list[InspectionResult]]:
        """
        Konveyördeki ürün partisini sırayla 3B analiz eder ve Newton simülasyonunun
        doğrudan kullanacağı `defect_labels_np` (np.int32) dizisini üretir.
        """
        results: list[InspectionResult] = []
        labels: list[int] = []

        for idx, item in enumerate(product_modes_or_paths):
            if item in ("ok", "swelling", "dent"):
                pts = self.generate_synthetic_product_cloud(mode=item, seed=100 + idx)
                label_name = f"Urun_{idx}_{item.upper()}"
            else:
                pts = self.load_point_cloud_from_file(item)
                label_name = Path(item).stem

            res = self.inspect_point_cloud(pts, product_id=idx, name=label_name)
            results.append(res)
            labels.append(res.is_defective)

        defect_labels_np = np.array(labels, dtype=np.int32)
        return defect_labels_np, results


def print_inspection_report(results: Sequence[InspectionResult], defect_labels_np: np.ndarray) -> None:
    vec_backend = "scikit-hep/vector" if HAS_VECTOR_LIB else "NumPy 3D Vector"
    print("=" * 88)
    print(f"3B DIJITAL IKIZ KALITE KONTROL RAPORU (Vektor Motoru: {vec_backend})")
    print("=" * 88)
    print(
        f"{'ID':<4} | {'Urun Adi':<18} | {'Durum':<18} | {'Maks Bombaj':<12} | "
        f"{'Maks Ezilme':<12} | {'Anomali %':<10}"
    )
    print("-" * 88)
    for r in results:
        print(
            f"{r.product_id:<4} | {r.name:<18} | {r.defect_type:<18} | "
            f"{r.max_swelling_mm:>8.2f} mm | {r.max_dent_mm:>8.2f} mm | "
            f"%{r.anomaly_ratio * 100:>7.2f}"
        )
    print("-" * 88)
    print(f"Newton Simulasyonuna Aktarilan defect_labels_np = {defect_labels_np.tolist()}")
    print("=" * 88)


if __name__ == "__main__":
    inspector = DigitalTwin3DInspector()
    # Örnek: Konveyörden sırasıyla Sağlam, Bombajlı (Şişmiş), Sağlam, Ezilmiş kutu geliyor
    batch_sequence = ["ok", "swelling", "ok", "dent"]
    defect_labels_np, report = inspector.inspect_batch(batch_sequence)
    print_inspection_report(report, defect_labels_np)