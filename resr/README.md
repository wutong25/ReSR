# ReSR

This folder contains the implementation of ReSR, the main method of this
project. ReSR is Responsibility-Aware Scheduling for Selective Rationalization,
with VRSR as its Virtual-Runtime Scheduler for Rationalization. Baseline methods
are kept separately in `../baselines`.

## How to Train

Run ReSR from the repository root with Python module syntax.

Toy:

```commandline
python -m resr.runnables.toy_resr_train --force-retrain --ablation full --seeds 2023 1337 12345 31415 42
```

HateXplain:

```commandline
python -m resr.runnables.hatexplain_resr_train --force-retrain --ablation full --seeds 2023 1337 12345 31415 42
```

Arguments:

- `--force-retrain`: ignore existing checkpoints and train again.
- `--seeds`: provide one or more random seeds for repeated runs.
- `--ablation`: choose the ReSR variant to run.

Common ablation choices:

- `full`: full ReSR.
- `no_probe`: remove the probe diagnostic branch.
- `no_reference`: remove the full-input reference branch.
- `no_scheduler`: remove VRSR scheduler decisions.
- `no_supporting_signals`: remove training-only token guidance.

## Results

ReSR results are saved under `results`:

```text
results
|- toy
|  |- resr_main
|  |- resr_no_probe
|  |- resr_no_reference
|  |- resr_no_scheduler
|  `- ...
`- hatexplain
   |- resr_main
   |- resr_no_probe
   |- resr_no_reference
   |- resr_no_scheduler
   `- ...
```

Each result folder can contain:

- `checkpoints`: model checkpoints for each seed.
- `metrics.npy`: validation and test metrics.
- `predictions_seed=*.csv`: per-seed predictions and rationales.
- `run_config.json`: selected seeds and run configuration.

## Showing Results

Summarize all ReSR variants:

```commandline
python -m resr.runnables.show_resr_variants --dataset all --split test
```

Show only the main method:

```commandline
python -m resr.runnables.show_resr_variants --dataset all --split test --contains resr_main
```

## Main Files

- `config.py`: default seeds, result paths, and shared training constants.
- `components/resr.py`: ReSR Lightning module and training logic.
- `modeling/vrsr.py`: VRSR scheduler and diagnostic logic.
- `runnables/resr_ablation.py`: ablation configuration builder.
- `runnables/resr_train_common.py`: shared Toy and HateXplain training entrypoint.
- `runnables/toy_resr_train.py`: Toy training script.
- `runnables/hatexplain_resr_train.py`: HateXplain training script.

## Data and Embeddings

ReSR reads the shared datasets from `../baselines/data` and HateXplain GloVe
embeddings from `../baselines/embeddings`. Keep these folders in place before
running HateXplain experiments. These folders are external resources and should
not be committed to GitHub.
