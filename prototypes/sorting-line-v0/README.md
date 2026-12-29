# Sorting line prototype (v0)

First end-to-end prototype of the quality-control line, built in November 2026 to check that a Newton scene with a conveyor, a scan gate and a robot sorter is feasible.

## What it does

- A conveyor carries five products past a blue 3D scan gate.
- Products enter grey and turn green (OK), red (swelling) or orange (dent) at the gate.
- OK products continue to the exit; defective ones stop at the pickup point, and a Franka arm (inverse kinematics) places them on the reject table.

| File | Content |
| --- | --- |
| `example_ik_cube_stacking.py` | Newton scene: conveyor, scan gate, Franka sorter. Modified from Newton's `example_ik_cube_stacking` (Apache 2.0, header kept). |
| `defect_detector_3d.py` | Rule-based geometric inspector: compares a box-shaped point cloud with the ideal box and flags swelling or dents above 1.8 mm. |

## Limitations

This prototype is a feasibility check, not the planned system:

- **Rule-based detector.** Defects are found with a fixed geometric threshold against an ideal box, not with the AF3AD / Anomaly-ShapeNet model.
- **Decisions are precomputed.** All products are inspected when the scene starts; the scan gate only reveals the result. Capturing a point cloud from the simulated product at the gate is not implemented yet.
- **Box products.** Products are boxes with altered dimensions, not Anomaly-ShapeNet meshes.

The final version replaces them: the line with real meshes and scanning is in `prototypes/newton-line/`, the AF3AD model is in `src/qc_twin/model/`.

## Run

Requires an NVIDIA GPU (e.g., Google Colab T4).

```bash
python example_ik_cube_stacking.py --world-count 1
```

On Colab the script records the run to `ayristirma.usd` instead of opening a viewer.
