# SEGPrompt: Structural Entropy Guided Graph Prompt Learning for Multi-Domain Pre-Training

Official anonymous implementation for AAAI 2027 submission **#35012**.

## Overview

SEGPrompt is a graph prompt learning framework for multi-domain pre-training. This repository contains the implementation for node- and graph-level few-shot classification, including structural-entropy-based hierarchy construction, multi-domain pre-training, and downstream prompt tuning.

To preserve double-blind review, author identities, affiliations, personal webpages, and repository links are intentionally omitted.

## Repository Structure

```text
SEGprompt/
|-- README.md
`-- code/
    |-- main.py                  # Node classification
    |-- main-gc.py               # Graph classification
    |-- main-reddit.py           # Reddit node classification
    |-- main-reddit-gc.py        # Reddit graph classification
    |-- preprompt.py             # Pre-training model
    |-- downprompt.py            # Downstream prompt modules
    |-- downprompt_reddit.py     # Reddit downstream prompt modules
    |-- run_node.sh              # Node-classification commands
    |-- run_graph.sh             # Graph-classification commands
    |-- modules/                 # Model components
    |-- utils/                   # Data and structural-entropy utilities
    `-- checkpoints/             # Model checkpoints created at runtime
```

## Data Preparation

Run all experiments from the `code/` directory. The experiment drivers use repository-relative paths and expect datasets and few-shot splits under `code/data/`:

```text
code/data/
|-- <DatasetName>/
|-- fewshot_<dataset>_node/
`-- fewshot_<dataset>_graph/
```

PyTorch Geometric downloads supported benchmark datasets when they are not already present. The unified `code/utils/generate_data.py` utility generates both node- and graph-level few-shot data for the selected dataset. From the repository root, run:

```bash
python code/utils/generate_data.py --dataset cora
```

Supported values are `cora`, `citeseer`, `pubmed`, `photo`, `computer`, and `reddit`. Dataset names are case-insensitive. The `computer` argument maps to the official PyTorch Geometric dataset name `Computers`. Generated data are always written to `code/data/`, regardless of the current working directory.

## Running Experiments

From the repository root:

```bash
cd code
```

Run the complete node-classification configuration set:

```bash
bash run_node.sh
```

Run the complete graph-classification configuration set:

```bash
bash run_graph.sh
```

To run one configuration, invoke the corresponding driver directly. For example:

```bash
python main-reddit.py --k_shot 1
```

The main entry points are:

- `main.py`: node classification on Cora, Citeseer, Pubmed, Photo, and Computers.
- `main-gc.py`: graph classification using the corresponding generated graph splits.
- `main-reddit.py`: node classification on Reddit.
- `main-reddit-gc.py`: graph classification on Reddit-derived graph splits.

Model checkpoints are written to `code/checkpoints/`, and summary CSV files are written to `code/data/`.

## Reproducibility Notes

- The provided shell scripts contain the dataset-specific hyperparameters used by the experiment drivers.
- Use `--k_shot` to select the few-shot setting and `--seed` to control randomization where supported.
- Structural-entropy trees and unified features are generated or cached under each dataset directory.
- Keep the working directory at `code/`; otherwise, relative paths for splits and outputs may not resolve correctly.

## Anonymity

This artifact is prepared solely for anonymous peer review. Please do not add author-identifying metadata, absolute local paths, private repository URLs, API credentials, or machine-specific configuration files to the submission package.
