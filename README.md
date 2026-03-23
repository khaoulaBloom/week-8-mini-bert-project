# Week 8 Mini BERT Project

Minimal sentence-pair classification training project using `bert-base-uncased` with PyTorch + Hugging Face Transformers.

## Overview

This project trains a small BERT classifier on sentence-pair data in `data/train.csv`.

- Task type: binary classification (`label` is `0` or `1`)
- Model: `BertForSequenceClassification` (`bert-base-uncased`)
- Tokenization: paired input (`sentence1`, `sentence2`)
- Output artifact: `model.pt`

## Project Structure

```text
week-8-mini-bert-project/
├── data/
│   └── train.csv
├── model.py
├── train.py
├── predict.py
├── utils.py
├── main.py
├── requirements.txt
└── README.md
```

## Dataset Format

`data/train.csv` must contain:

- `sentence1` (text)
- `sentence2` (text)
- `label` (integer class id, currently binary: `0` or `1`)

Example:

```csv
sentence1,sentence2,label
I love machine learning,I enjoy AI,1
The sky is blue,Apples are red,0
```

## Requirements

- Python `3.11+` (project metadata uses `>=3.11`)
- `pip`
- Internet access on first run (to download `bert-base-uncased` from Hugging Face)

Dependencies:

- `torch`
- `transformers`
- `pandas`
- `scikit-learn`

## Setup

1. Create and activate a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Train

Run training:

```bash
python3 train.py
```

Current training behavior in `train.py`:

- Max sequence length: `64`
- Batch size: `2`
- Epochs: `2`
- Optimizer: `AdamW` with learning rate `2e-5`
- Saves weights to `model.pt`

## How It Works

1. `model.py` loads tokenizer and pretrained BERT classifier with `num_labels=2`.
2. `train.py` reads `data/train.csv`.
3. `SentenceDataset` tokenizes each sentence pair.
4. Data is fed through BERT, loss is computed, and optimizer updates parameters.
5. Final model weights are saved as `model.pt`.

## Common Issues

### 1) `ImportError: cannot import name 'AdamW' from 'transformers'`

Use `from torch.optim import AdamW` (already fixed in this project).

### 2) Hugging Face download/network errors

If you see errors like hostname resolution failures while fetching model files:

- Check internet connection
- Retry the command
- If on a restricted network, configure proxy settings
- Optionally pre-download `bert-base-uncased` on a machine with internet, then run offline with local cache

## Next Improvements

- Add validation split + accuracy/F1 tracking
- Implement `predict.py` for inference on new sentence pairs
- Add model checkpointing per epoch
- Add reproducibility controls (seed setting)
- Add CLI arguments for hyperparameters
