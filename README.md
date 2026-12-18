# Learning AC Power Flow with Graph Neural Networks

**Sample Efficiency and Generalization under Varying Grid Loading Conditions**  
Tetyana Ryabtseva · University of Pennsylvania · ENM 5310 · Fall 2026

## Research questions

1. Does graph message passing improve prediction when fewer training scenarios are available?
2. Does graph attention improve extrapolation to loads above the training threshold?

The dataset is the fixed IEEE 39-bus PowerGraph AC power-flow benchmark. The main study compares ridge regression, MLP, GCN, GINE, and TransformerConv using the same inputs and output mask, three training seeds for neural models, and a fixed optimizer-step budget. The supplied dispatch and voltage setpoints are known conditional inputs; this is not a demand-only predictor.

### Main experiment (standardized test MSE, means of three neural training seeds)

| Model | 5% fitting pool | 25% | 100% | Ordinary | High loading |
|---|---:|---:|---:|---:|---:|
| Ridge | 2.14e-12 | 7.16e-12 | 6.56e-12 | 2.30e-14 | 4.22e-8 |
| MLP | 2.88e-8 | 3.77e-8 | 3.86e-8 | 2.59e-9 | 2.05e-4 |
| GCN | 4.78e-7 | 5.13e-7 | 5.04e-7 | 2.89e-7 | 3.41e-3 |
| GINE | 3.35e-7 | 3.54e-7 | 3.53e-7 | 1.23e-7 | 1.16e-2 |
| TransformerConv | 1.82e-7 | 1.71e-7 | 1.89e-7 | 7.43e-8 | 1.07e-2 |

The MLP beats the three graph models in every main seed-setting comparison. GCN has lower high-load error than the attention-based model. The results do not support either hypothesis under the tested settings. They do not imply that graphs or attention are generally ineffective. The 10-layer GINE improves ordinary prediction but worsens high-load prediction; the near-parameter-matched wider comparison is incomplete.

Ridge's excellent initial result is not stable across load coverage: on split seed 7, 82 of 5,184 test cases exceed the maximum training load and account for over 99.99% of squared error. The full-data MSE becomes 3.04e-3, compared with 6.56e-12 on split seed 42. The physics checks verify the released voltages against independent solutions, but find large generator-power discrepancies under the published input convention. Further details are in the report.

## Files

- `ENM5310_Final_Report.pdf` and `report.tex`: final report and editable LaTeX source; compile twice using a LaTeX installation (or use Tectonic).
- `ENM5310_Revised_Pipeline.ipynb`: the executed main notebook; 48 main neural fits (4 models × 4 fitting cases × 3 seeds), 12 short learning-rate trials, 2 initial depth fits, ridge/baselines, physics checks, and timing.
- `ENM5310_Supplementary_Checks.ipynb`: the executed supplementary notebook; short learning-rate checks, 16 additional partition fits, depth and partial width experiments. The 120-minute limit skipped some proposed wider, higher-rate, and all longer (60k-step) runs. Its snapshot did not contain the main metrics or predictions, so some comparison columns are blank and its generator gap table contains only labels.
- `results_revised/`: unmodified main CSVs, per-run histories/metrics, configuration, environment, split indices, training normalization and closed-form ridge coefficients. Selected original prediction arrays for the full-data and ordinary/high-load experiments (needed to reproduce the CPU audit) are also included.
- `results_supplementary/`: unmodified supplementary CSVs, run histories/metrics, configuration, environment and original split/stat files.
- `results_reconciled/`: complete generator consistency, depth/width, learning-rate and partition comparisons reconstructed by joining the two actual output archives; includes the deterministic CPU ridge partition investigation.
- `audit/reconcile.py`: standalone audit of original predictions, cross-check of main/supplementary split arrays and training stats, and CPU ridge refits. No additional neural training.
- `audit/plot_partition.py`: rebuilds the partition figure from the reconciled metrics.
- `figures/`: vector PDF figures referenced by the report.
- `initial_protocol/`: original single-seed notebook, figures and metrics preserved as an audit trail. Those numbers are superseded, not mixed into the primary results.

The full raw data and neural checkpoints are not redistributed here; use the dataset link and notebooks to recreate them. The original Colab outputs remain in the student's Drive.

## Reproduce main runs

1. In Google Colab, choose a GPU runtime (main and supplementary runs used a Tesla T4). Open the executed primary notebook. Mount your Drive; inspect `PROJECT_DIR` and paths before running.
2. Set `SMOKE_TEST = True` for a quick pipeline check or `False` for the 20,000-step full study. Run all cells with the desired setting. The full experiment takes several hours. Cached outputs use protocol-specific folders and run IDs.
3. After the main pipeline completes, open the supplementary notebook. Use the same project root, dataset and protocol folder so it can read the original metrics and predictions. The original run used a 120-minute limit; each omitted fit is listed in `results_supplementary/supplementary_summary.json`. Supplementary trials are post-hoc, not new confirmatory experiments.
4. From a stable Python environment (see requirements.txt), run the CPU audit against the packaged results and the four extracted raw MAT files. Example:

```bash
python audit/reconcile.py --main results_revised --supp results_supplementary \
  --data /path/to/ieee39 --output results_reconciled
python audit/plot_partition.py
```

The main notebook downloads the archive from Figshare and extracts X.mat, Y_polar.mat, edge_index.mat and edge_attr.mat. Results may differ slightly on another GPU because message passing is not bitwise deterministic. CPU ridge refits reproduced the saved partition errors to numerical precision.

## Interpretation and limitations

The training/validation/test rows are disjoint, normalization is fitted on training data, and graph batching is checked. Nevertheless, data are highly correlated, the original tuning used more labeled scenarios than the smallest fitting set and higher-loading scenarios than the ordinary-only fitting set (restricted tuning was repeated later), and the alternative splits overlap. These facts bound the conclusions. The reported sample efficiencies are conditional on a fixed step budget, not total labeling or compute cost. The wider learning-rate grid was not fully tested, and the independent solver does not certify limits or contingencies.

## Data and references

A. Varbella et al., *PowerGraph: A power grid benchmark dataset for graph neural networks*, NeurIPS 2024 ([paper](https://arxiv.org/abs/2402.02827), [data](https://figshare.com/articles/dataset/PowerGraph/22820534), [code](https://github.com/PowerGraph-Datasets/PowerGraph-Node)). IEEE39 archive: https://ndownloader.figshare.com/files/46619152. Additional references in the report.

AI assistance was used for code development and debugging, methodological review, and report drafting/editing. The executed notebooks and exported/reconciled results document the analysis.
