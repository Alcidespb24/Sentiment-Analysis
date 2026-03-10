# Financial Text Sentiment Analysis with CNN + BiLSTM

A reproducible deep-learning workflow for binary sentiment classification on stock-market text. The project combines deterministic text preprocessing, pre-trained word embeddings, and a hybrid **Conv1D + Bidirectional LSTM** architecture, with evaluation artifacts for model diagnostics.

## Why this project exists

Financial text (headlines, short posts, market commentary) is noisy and context-dependent. This repository is structured to show an end-to-end ML workflow for handling that noise: from cleaning and representation, through sequence modeling, to evaluation plots that make model behavior inspectable.

## Problem framing

- **Task**: Binary sentiment classification (`Positive` vs `Negative`) on stock-market-related text.
- **Input**: Short, informal financial text strings.
- **Output**: Sentiment probability and thresholded class label.
- **Dataset source used in workflow**: Kaggle Stock Market Sentiment Dataset (`stock_data.csv`).

> Note: this repository does not claim production deployment. It is a portfolio-grade modeling workflow focused on experimentation, architecture, and evaluation discipline.

## Model architecture

The notebook implements a hybrid neural architecture:

1. **Tokenized sequence input** (max length 50)
2. **Embedding layer** initialized with pre-trained **GloVe 300d** vectors (frozen)
3. **Spatial dropout** for embedding regularization
4. **Conv1D** for local n-gram feature extraction
5. **Bidirectional LSTM** for sequential context modeling
6. **Dense + dropout blocks** for non-linear classification
7. **Sigmoid output** for binary sentiment probability

This architecture is designed to combine local phrase detection (CNN) with longer-range sequence context (BiLSTM).

## Repository structure

```text
.
├── data/
│   └── stock_data.csv
├── notebook/
│   └── working_ideas.ipynb
├── visualizations/
│   ├── normalized_confusion_matrix.png
│   ├── precision_recall_curve.png
│   ├── roc_curve.png
│   └── sentiment_distribution.png
├── main.py
├── pyproject.toml
└── README.md
```

## Pipeline overview

### 1) Data preparation

- Load `stock_data.csv`
- Normalize labels from original values (`1`, `-1`) to binary classes
- Stratified train/test split (80/20)

### 2) Text preprocessing

The preprocessing function in the notebook performs:

- lowercasing
- removal of URLs and mentions
- removal of non-alphanumeric symbols
- optional stopword removal
- optional Snowball stemming

### 3) Representation

- Keras tokenizer fit on training text
- integer sequence encoding + zero padding
- embedding matrix built from pre-trained GloVe vectors

### 4) Hybrid modeling

- TensorFlow/Keras model with Conv1D + BiLSTM backbone
- Binary cross-entropy objective
- Adam optimizer
- early stopping and validation monitoring

### 5) Evaluation and diagnostics

The workflow includes:

- classification report
- confusion matrix
- ROC curve (AUC)
- precision-recall curve
- probability distribution checks

Committed evaluation images are available in `visualizations/`.

## Evaluation artifacts currently in this repo

- `visualizations/normalized_confusion_matrix.png`
- `visualizations/roc_curve.png`
- `visualizations/precision_recall_curve.png`
- `visualizations/sentiment_distribution.png`

The repository intentionally avoids hard-coding headline performance numbers in this README; metrics should be read from a fresh run of the notebook to ensure reproducibility.

## How to run

### Prerequisites

- Python 3.12+
- `uv` package manager

### Setup

```bash
# from repo root
uv sync
```

### Dataset

The notebook expects:

```text
data/stock_data.csv
```

If missing, download from Kaggle: <https://www.kaggle.com/datasets/yash612/stockmarket-sentiment-dataset>

### Execute workflow

```bash
uv run jupyter notebook notebook/working_ideas.ipynb
```

Run cells in order to reproduce preprocessing, training, and evaluation artifacts.

## Reproducibility notes

- Random seed and train/test split parameters are configured in notebook cells.
- Embedding download/loading is scripted in the notebook.
- This repo is currently notebook-first; a dedicated training CLI/script is a recommended next step.

## Current limitations

- Training and evaluation are notebook-centric rather than packaged as modular scripts.
- External assets (Kaggle data, GloVe files) must be acquired separately.
- No experiment tracking backend (MLflow/W&B) is currently wired in.
- No model serving or inference API is included.

## Next improvements

- Refactor notebook logic into `src/` modules (`data`, `features`, `models`, `evaluation`).
- Add a CLI entrypoint (`train`, `evaluate`, `predict`).
- Introduce experiment tracking and model versioning.
- Add automated tests for preprocessing and data contracts.
- Add configuration management (YAML/Hydra/Pydantic settings).

---

## Suggested GitHub metadata

### Recommended repository description

> Deep learning pipeline for financial-text sentiment classification using preprocessing, GloVe embeddings, and a CNN + BiLSTM architecture with evaluation diagnostics.

### Recommended topics

`nlp`, `sentiment-analysis`, `financial-nlp`, `deep-learning`, `tensorflow`, `keras`, `bilstm`, `cnn`, `word-embeddings`, `glove`, `text-classification`, `machine-learning`

### Optional repository name improvement

`financial-text-sentiment-cnn-bilstm`
