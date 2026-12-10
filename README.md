# MacrolidePre

MacrolidePre provides SCAGE-based binary bioactivity prediction for macrolides, including molecular feature preparation, scaffold-based data splitting, fine-tuning, and ensemble prediction. Its explanation module partitions macrolide structures and estimates substructure contributions by masking attention keys across all encoder layers.

## Installation

The environment was tested on Ubuntu 22.04 (Linux x86_64, including WSL2), with Python 3.10, PyTorch 2.1.2, and CUDA 12.1. An NVIDIA GPU with a compatible driver and a C compiler are required for the workflow below. 

Run all commands from the repository root, `MacrolidePre1.0/`:

```bash
conda env create -f environment.yml
conda activate MacrolidePre
```

Build the SCAGE Cython extension once after installing the environment:

```bash
cd pretrain/data_process
python -m cython -2 algos.pyx
python setup.py build_ext --inplace
cd ../..
```

## Usage

The repository includes `train.csv`, `designed.csv`, training features, a scaffold split, and ten fine-tuned checkpoints. The supplied data use `smiles` for molecular structures, `label` for binary training labels (0/1), and `name` for optional prediction identifiers.



| Path | Contents |
| --- | --- |
| `features/macrolide_v03_exact.pkl` | Training features generated in Step 1 |
| `features/macrolide_v03_exact_meta.json` | Training feature metadata generated in Step 1 |
| `splits/difficulty_balanced_scaffold/macrolide_v03_exact.pkl` | Train/validation/test indices generated in Step 2 |
| `models/macrolidepre/` | Fine-tuned checkpoints and metadata generated in Step 3 |
| `features/designed/` and `features/designed_meta.json` | Design features and metadata generated in Step 4 |
| `pretrain/weights/pretrain/pretrain.pth` | Supplied SCAGE initialization checkpoint for Step 3 |

For paths containing non-ASCII characters, enable UTF-8 file I/O in the activated environment before running the workflow:

```bash
export PYTHONUTF8=1
```

### 1. Extract training features

Use the released `train.csv` in its original row order. It contains 2,578 molecules with `smiles` and binary `label` columns. Feature rows follow the CSV order, and the split indices in Step 2 are zero-based positions in that order.

```bash
python prepare.py --stage train --train-csv train.csv \
  --features-dir features --train-workers 1 --force
```

The `--force` flag regenerates the SCAGE molecular graph and geometry features. Outputs are `features/macrolide_v03_exact.pkl` and `features/macrolide_v03_exact_meta.json`. The metadata records the input SHA-256 and the numbers of usable and invalid rows.

### 2. Group molecules by scaffold and split the data

```bash
python prepare.py --stage split --train-csv train.csv \
  --split-type difficulty_balanced_scaffold --splits-dir splits
```

The splitter groups molecules by Bemis–Murcko scaffold and assigns each whole scaffold group to one of the training, validation, and test sets. The default settings target proportions of 80%, 10%, and 10% while accounting for class balance. For the supplied data and configuration, the split contains 2,062 training, 257 validation, and 259 test molecules.

### 3. Fine-tune the pre-trained checkpoint

Read the training features generated in Step 1 and the scaffold split generated in Step 2, and initialize each seed model from the supplied SCAGE pre-trained checkpoint:

```bash
python finetune.py \
  --train-pkl features/macrolide_v03_exact.pkl \
  --split-pkl splits/difficulty_balanced_scaffold/macrolide_v03_exact.pkl \
  --pretrain-ckpt pretrain/weights/pretrain/pretrain.pth \
  --models-dir models/macrolidepre \
  --logs-dir finetune_result/macrolidepre
```

Fine-tuning uses seeds 1–10 by default, with at most 60 epochs and an early-stopping patience of 10. Each seed's best checkpoint is selected by validation ROC-AUC and then evaluated on the fixed test set. Outputs include `models/macrolidepre/best_model_seed{seed}.pth`, `models/macrolidepre/finetune_meta.json`, and logs under `finetune_result/macrolidepre/`. The metadata records each seed's best epoch, validation ROC-AUC, and test ROC-AUC.

Steps 4 and 5 use these newly fine-tuned checkpoints. If you select fewer seeds through `--seeds`, pass the same selection to fine-tuning, prediction, and explanation. Conformer generation and training results can vary across runs, devices, and software environments.

### 4. Predict the designed compounds with the fine-tuned models

Generate features for `designed.csv` and predict with the checkpoints from Step 3:

```bash
python predict.py \
  --input designed.csv \
  --features-dir features \
  --force-features \
  --models-dir models/macrolidepre \
  --output results/designed_predictions.csv \
  --summary-output results/designed_summary.json
```

The `--force-features` flag regenerates the design features in `features/designed/` and their metadata at `features/designed_meta.json` before prediction. For another input CSV, provide its path through `--input`, with a `smiles` column and an optional `name` column.

Prediction averages probabilities over seeds 1–10. The output CSV contains per-seed probabilities, the ensemble mean and standard deviation, predicted labels, and processing status. A mean probability greater than 0.5 is assigned label 1. Failed molecules are recorded with their error messages.

### 5. Explain substructure contributions

Use the design input and matching feature metadata from Step 4, together with the same fine-tuned checkpoints from Step 3:

```bash
python MacrolidePre_Explain/explain.py \
  --stage all \
  --input designed.csv \
  --feature-meta features/designed_meta.json \
  --models-dir models/macrolidepre \
  --run-name designed_explanation
```

Outputs are written to `MacrolidePre_Explain/outputs/designed_explanation/`, including structure partitions, SVG figures, per-seed contributions, ensemble contributions, and a run manifest. Explanation reuses the design features used for prediction. Use a new `--run-name` for each run. For another input CSV, use the matching feature metadata generated in Step 4.

Partition rules are defined in `MacrolidePre_Explain/configs/explanation.yaml`. The default rules require a macrolactone ring of at least 12 heavy atoms. Contributions are computed as `p(full) - p(masked)`. Positive values indicate support for the predicted active class. These values measure model sensitivity to substructure masking.

## Citation

Qiao, J. et al. *A self-conformation-aware pre-training framework for molecular property prediction with substructure interpretability*. Nature Communications **16**, 4382 (2025). [https://doi.org/10.1038/s41467-025-59634-0](https://doi.org/10.1038/s41467-025-59634-0).

