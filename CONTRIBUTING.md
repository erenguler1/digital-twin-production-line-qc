# Team workflow

## Who works where

| Folder | Owner | Activity |
| --- | --- | --- |
| `data/` | Cem | Dataset, category selection, test products (G) |
| `src/qc_twin/model/`, `configs/`, `notebooks/` | Hakan | Pretrained AF3AD models, thresholds, AUROC evaluation (I) |
| `prototypes/newton-line/` | Eren | Newton line: conveyor, scan station, sorter (F, J) |
| `scripts/`, `app/panel/` | Eren | Model–simulation integration, inspector panel (K) |
| `tests/`, `docs/` | Muhammed | Requirements, system tests, reports (E, L) |

Anyone can work anywhere; the owner reviews changes in their folder.

## Branches

- `main` always runs. Do not push unfinished work directly to it.
- Work on a branch named after you and the task: `cem/preprocessing`, `eren/conveyor-scene`.
- Open a pull request into `main`; at least one teammate looks at it before merging.

## Commits

Write short, present-tense messages in English that say what changed:

```
Add conveyor belt scene with fixed speed
Load Anomaly-ShapeNet meshes for selected categories
Fix point cloud normalization before scoring
```

Commit small and often. One commit per working step is better than one big commit at the end.

## Never commit

- The full dataset, new meshes or point clouds (`data/` is ignored; the 38 test products and their scans were added on purpose)
- Model weights and checkpoints (`*.pt`, `*.pth`)
- API keys, tokens, `.env` files, Colab or Kaggle credentials
- Simulation recordings and large outputs (`results/` is ignored; only the final demo video is kept)

If you are unsure whether a file should be committed, ask in the group first.

## Colab notebooks

Save notebooks to `notebooks/` with a clear name (`01_newton_env_test.ipynb`). Clear large outputs before committing.
