# Baselines

This folder contains all baseline methods used in our selective rationalization
experiments. The proposed method, ReSR, is kept separately in `../resr`.

## Included Methods

- FR
- MGR
- MCD
- G-RAT
- GenSPP

## Structure

```text
baselines
|- components        # shared data loaders, metrics, callbacks, and Lightning modules
|- configurations    # FR, MGR, MCD, and G-RAT configurations
|- genspp            # GenSPP baseline implementation
|- modeling          # neural model layers and constraints
|- runnables         # executable scripts for gradient-based baselines
`- results           # saved metrics, checkpoints, predictions, and logs
```

## Preliminaries

Before running experiments:

1. Install the required Python packages.
2. Put Toy and HateXplain data under `data`.
3. Put HateXplain GloVe embeddings under `embeddings`.
4. Check gradient-baseline configurations in `configurations/model.py`.
5. Check GenSPP configuration in `genspp/src/utils/config.py`.

## Training Gradient-Based Baselines

Run each baseline from this folder with Python module syntax.

Toy examples:

```commandline
python -m runnables.toy_fr_train --force-retrain --seeds 2023 1337 12345 31415 42
python -m runnables.toy_mgr_train --force-retrain --seeds 2023 1337 12345 31415 42
python -m runnables.toy_mcd_train --force-retrain --seeds 2023 1337 12345 31415 42
python -m runnables.toy_grat_train --force-retrain --seeds 2023 1337 12345 31415 42
```

HateXplain examples:

```commandline
python -m runnables.hatexplain_fr_train --force-retrain --seeds 2023 1337 12345 31415 42
python -m runnables.hatexplain_mgr_train --force-retrain --seeds 2023 1337 12345 31415 42
python -m runnables.hatexplain_mcd_train --force-retrain --seeds 2023 1337 12345 31415 42
python -m runnables.hatexplain_grat_train --force-retrain --seeds 2023 1337 12345 31415 42
```

Useful arguments:

- `--force-retrain`: ignore existing checkpoints and train again.
- `--seeds`: provide one or more random seeds for repeated runs.

## Training GenSPP

GenSPP is stored in `genspp` and is launched from that subfolder.

```commandline
cd genspp
python train.py toy genspp_toy_final --n 5
python train.py hatexplain genspp_hatexplain_final --n 5
```

GenSPP arguments:

- `dataset_name`: `toy` or `hatexplain`.
- `test_name`: experiment name used for output files.
- `--n`: number of complete runs.
- `--w`: number of CPU workers for individual training.
- `--cpu`: force CPU execution.

## Results

Gradient-baseline results are saved under:

```text
results
|- toy
|  |- fr
|  |- mgr
|  |- mcd
|  `- grat
`- hatexplain
   |- fr
   |- mgr
   |- mcd
   `- grat
```

Each run folder stores checkpoints, `metrics.npy`, prediction files, and
`run_config.json` when available. These generated result folders should not be
committed to GitHub.

GenSPP saves its outputs under:

```text
genspp/results/outputs
genspp/results/weights
```

These generated folders should also be excluded from a source release.

## Showing Results

Use the result utility from this folder:

```commandline
python -m runnables.show_results
```

The summary includes FR, MGR, MCD, G-RAT, and GenSPP. ReSR is summarized from
the separate `resr` package.
