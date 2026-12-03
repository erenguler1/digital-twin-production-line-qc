# Project documentation

## Milestones

| Phase | Date | Status |
| --- | --- | --- |
| Planning | 26 Nov 2026 | Done |
| Analysis | 9 Dec 2026 | In progress |
| Design and implementation (final) | 30 Dec 2026 | Planned |

## Planning phase summary

- **Problem:** Manual final inspection is slow, inconsistent and untraceable on fast production lines.
- **Goal:** Train a 3D anomaly detection model and run it inside a Newton-based quality-control line that sorts defective products automatically.
- **Feasibility:** No technical or legal blockers. Newton's robot arm and conveyor examples ran on a Colab T4 GPU; Anomaly-ShapeNet (CC BY 4.0), Newton (Apache 2.0) and AF3AD (MIT) allow this use; no personal data is processed.
- **Plan:** 13 activities over 52 days (9 Nov – 30 Dec 2026); critical path A → B → D → E → H → I → K → L → M.
- **Main risks:** Newton API changes (pin the version), heavy AF3AD training environment (use pretrained models first, fall back to PatchCore), no local NVIDIA GPU (use Colab).

Course reports and slides are kept outside the repository; this folder holds the English design notes for each phase.
