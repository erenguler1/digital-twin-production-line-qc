# Project documentation

## Milestones

| Phase | Date | Status |
| --- | --- | --- |
| Planning | 26 Nov 2026 | Done |
| Analysis | 9 Dec 2026 | Done |
| Design and implementation (final) | 30 Dec 2026 | Done |

## Planning phase summary

- **Problem:** Manual final inspection is slow, inconsistent and untraceable on fast production lines.
- **Goal:** Train a 3D anomaly detection model and run it inside a Newton-based quality-control line that sorts defective products automatically.
- **Feasibility:** No technical or legal blockers. Newton's robot arm and conveyor examples ran on a Colab T4 GPU; Anomaly-ShapeNet (CC BY 4.0), Newton (Apache 2.0) and AF3AD (MIT) allow this use; no personal data is processed.
- **Plan:** 13 activities over 52 days (9 Nov – 30 Dec 2026); critical path A → B → D → E → H → I → K → L → M.
- **Main risks:** Newton API changes (pin the version), heavy AF3AD training environment (use pretrained models first, fall back to PatchCore), no local NVIDIA GPU (use Colab).

## Final phase summary

- **Model:** pretrained AF3AD models were used without retraining; two thresholds per category were calibrated on Newton scans.
- **Line:** two stations in Newton 1.9.0 (scan gate, robot arm sorting); the belt stops while the robot picks a product.
- **Panel:** single-file web panel where a quality inspector reviews the sorted products.
- **Results:** see the evaluation table in the [main README](../README.md#evaluation).

## Files in this folder

| File | Content |
| --- | --- |
| [`model_modulu.md`](model_modulu.md) | Model module: interface, thresholds, noise and single-view experiments (Turkish) |
| [`test_raporu.md`](test_raporu.md) | Test report: automated tests, system tests, requirement coverage (Turkish) |
| `gurultu_filtre_auroc.csv`, `.png` | Noise and filter experiment results |
| `skor_dagilimi.png` | Score distribution of the 38 products |
| `AF3AD_*.pdf` | Early model evaluation notes from the analysis phase |

Course reports and slides are kept outside the repository.
