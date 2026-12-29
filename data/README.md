# Data

The full Anomaly-ShapeNet dataset is not stored in this repository. The 38 test products and their Newton scans are included:

- `test_urunler_hizali/`: 38 aligned product meshes (12 healthy, 26 defective)
- `newton_scans_v1/`: 40,000-point scans, scores and decisions of the final run
- `newton_scans_v1_gurultu_*`, `newton_scans_v1_tek_aci`: noise and single-view experiments
- `newton_scans/`: early prototype scans

## Anomaly-ShapeNet

- Source: https://github.com/Chopper-233/Anomaly-ShapeNet
- License: CC BY 4.0 (attribution required)
- Content: 50 product categories, 6 defect types, 1,600 samples (OBJ mesh + PCD point cloud)

Expected layout after download:

```
data/
└── anomaly-shapenet/
    ├── <category>/
    └── ...
```

Categories used in this project: bottle0, bowl0, cup0, jar0.
