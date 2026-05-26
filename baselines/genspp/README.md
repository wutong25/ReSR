# GenSPP Baseline

This folder contains the GenSPP baseline used in our selective rationalization
experiments. It is adapted to live inside `baselines`, while sharing the project
data and embeddings stored in `../data` and `../embeddings`.

## How to Train

Launch experiments on Toy or HateXplain from this folder:

```commandline
python train.py toy genspp_toy_final --n 5
python train.py hatexplain genspp_hatexplain_final --n 5
```

Arguments:

- `dataset_name`: `toy` or `hatexplain`.
- `test_name`: experiment name used to save weights, masks, and metrics.
- `--n`: number of complete independent runs. Default: `5`.
- `--w`: number of CPU workers for individual training. Default: `1`.
- `--cpu`: force CPU execution instead of using GPU when available.

Example:

```commandline
python train.py toy toy_experiment --n 2
```

This command trains the GenSPP generator and predictor, evaluates the best model
on the test split, and writes the generated rationales and metrics to disk.

## Results

Results are saved under `results/outputs`:

- `masks_[test_name]`: predicted rationales on the test set.
- `metrics[test_name]`: classification and rationale metrics.

Model weights are saved under `results/weights`.

## How to Evaluate

To fine-tune the trained predictor and run a new evaluation:

```commandline
python evaluate.py toy toy_experiment_1 --e 10
python evaluate.py hatexplain hatexplain_experiment_1 --e 10
```

Arguments:

- `dataset_name`: `toy` or `hatexplain`.
- `file_name`: trained model name.
- `--e`: number of fine-tuning epochs. Default: `5`.

Evaluation overwrites the corresponding output files for that experiment name.
