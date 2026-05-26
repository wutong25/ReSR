# ReSR: Responsibility-Aware Scheduling for Selective Rationalization

This repository contains the code for ReSR and the selective rationalization
baselines used in our experiments. The project is organized around two groups
of methods:

- `baselines`: all baseline methods, including FR, MGR, MCD, G-RAT, and GenSPP.
- `resr`: the proposed ReSR method and its ablation variants.

The active GenSPP baseline used in our experiments is located in `baselines/genspp`.

## Structure

```text
ReSR
|- baselines
|  |- components
|  |- configurations
|  |- genspp
|  |- modeling
|  `- runnables
|- resr
|  |- components
|  |- modeling
|  `- runnables
`- scripts
```

Runtime output folders such as `results/`, `logs/`, and
`efficiency_results/` are not part of the source release.

## Baselines

The `baselines` folder contains the methods used for comparison:

- FR
- MGR
- MCD
- G-RAT
- GenSPP

See `baselines/README.md` for training, evaluation, and result summarization commands.

## ReSR

The `resr` folder contains the proposed responsibility-aware scheduling method. ReSR is
kept outside `baselines` because it is the main method of this project, not a
comparison baseline.

See `resr/README.md` for training commands, ablation options, and result formats.

## Quick Start

Run the baseline summary:

```commandline
cd baselines
python -m runnables.show_results
```

Run the ReSR summary from the repository root:

```commandline
python -m resr.runnables.show_resr_variants --dataset all --split test
```

Run the unified benchmark script from the repository root:

```commandline
python scripts/benchmark_all_baselines.py --dataset hatexplain --methods fr mgr mcd grat genspp resr --seeds 2023
```

## Data and Embeddings

Toy and HateXplain data should be placed under `baselines/data`. HateXplain
experiments also require GloVe embeddings under `baselines/embeddings`.
These data and embedding files are intentionally not included in the repository.

Expected layout:

```text
baselines/
|- data/
|  |- toy/
|  `- hatexplain/
`- embeddings/
   `- glove.twitter.27B.200d.txt
```

HateXplain can be obtained from the official dataset release:

- GitHub: https://github.com/hate-alert/HateXplain
- HuggingFace: https://huggingface.co/datasets/Hate-speech-CNERG/hatexplain

The Toy benchmark follows the synthetic setup used by GenSPP. If you use the
original GenSPP release, place the processed Toy files under `baselines/data/toy`
with the filenames expected by the loaders in `baselines/components`.

For HateXplain, download the Twitter GloVe embeddings from Stanford NLP:

- https://nlp.stanford.edu/projects/glove/

Place `glove.twitter.27B.200d.txt` under `baselines/embeddings`.

## Excluded Files

Generated artifacts and large external resources are excluded from this source
release:

```text
baselines/data/
baselines/embeddings/
baselines/results/
baselines/genspp/results/
resr/results/
efficiency_results/
logs/
```
