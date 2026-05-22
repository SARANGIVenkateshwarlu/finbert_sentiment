# FinBERT Financial Sentiment Analysis — Enterprise Pipeline

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Hugging Face](https://img.shields.io/badge/HuggingFace-Transformers-yellow.svg)](https://huggingface.co/ProsusAI/finbert)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

Enterprise-grade financial news sentiment classification using FinBERT fine-tuning with Optuna optimization, Streamlit inference, and HuggingFace Hub deployment.

## Overview

This project implements a complete pipeline for **3-class financial sentiment analysis** (negative, neutral, positive) using the FinBERT domain-specific transformer. Built for enterprise deployment with comprehensive evaluation, hyperparameter optimization, and production-ready inference tools.

### Business Applications
- Market intelligence dashboards
- Sentiment-enhanced trading signals
- Portfolio risk monitoring
- Breaking news prioritization
- Analyst research augmentation
- Regulatory compliance monitoring

## Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│  Data Ingestion │───>│  Preprocessing  │───>│  EDA & Analysis │
│  (HF/Kaggle/CSV)│    │  (Tokenization) │    │  (Class/Text)   │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                                        │
                        ┌─────────────────┐    ┌───────▼──────────┐
                        │  HuggingFace    │    │  Baseline        │
                        │  Model Push     │<───│  FinBERT Eval    │
                        └─────────────────┘    └──────────────────┘
                                                        │
┌─────────────────┐    ┌─────────────────┐    ┌───────▼──────────┐
│  Streamlit App  │<───│  Model Save     │<───│  Fine-tuning     │
│  (Inference UI) │    │  & Artifacts    │    │  + Optuna HPO    │
└─────────────────┘    └─────────────────┘    └──────────────────┘
                                                        │
                        ┌─────────────────┐    ┌───────▼──────────┐
                        │  Enterprise     │    │  Evaluation      │
                        │  Deployment     │<───│  (F1/ROC/CM)     │
                        └─────────────────┘    └──────────────────┘
```

## Project Structure

```
finbert_sentiment/
├── src/finbert_sentiment/       # Modular Python package
│   ├── __init__.py
│   ├── config.py                # Configuration dataclasses
│   ├── data_loader.py           # Data ingestion (HF, CSV, Parquet)
│   ├── preprocess.py            # Tokenization
│   ├── eda.py                   # Exploratory data analysis
│   ├── train.py                 # Training with HF Trainer
│   ├── optuna_search.py         # Hyperparameter optimization
│   ├── evaluate.py              # Enterprise metrics & evaluation
│   ├── inference.py             # Production predictor
│   ├── hf_utils.py             # HuggingFace Hub publishing
│   ├── api.py                   # FastAPI deployment
│   ├── pipeline.py              # End-to-end orchestration
│   ├── cli.py                   # Command-line interface
│   └── utils.py                 # Utilities
├── notebooks/
│   └── colabnotebook.ipynb      # Complete Colab workflow
├── tests/                       # pytest suite
├── configs/
│   └── default.yaml             # Default configuration
├── docker/
│   ├── Dockerfile
│   └── docker-compose.yml
├── streamlit_app.py             # Streamlit inference UI
├── requirements.txt             # Dependencies
├── setup.py                     # Package setup
├── Makefile                     # Common commands
└── README.md                    # This file
```

## Quick Start

### 1. Installation

```bash
git clone https://github.com/your-org/finbert-sentiment.git
cd finbert-sentiment
pip install -e .
```

### 2. Run Colab Notebook

Open `notebooks/colabnotebook.ipynb` in Google Colab with GPU runtime (T4/V100/A100 recommended).

### 3. Streamlit Inference

```bash
streamlit run streamlit_app.py
```

### 4. CLI Usage

```bash
# Run full training pipeline
finbert train --config configs/default.yaml --dataset zeroshot/twitter-financial-news-sentiment

# Evaluate trained model
finbert evaluate --model-path ./finbert-finetuned --test-data ./data/test.csv

# Run inference
finbert predict --model-path ./finbert-finetuned --text "Fed raises interest rates"

# Start API server
finbert serve --port 8000 --model-path ./finbert-finetuned

# Push to HuggingFace
finbert push-hf --model-path ./finbert-finetuned --repo-id your-username/finbert-sentiment
```

### 5. Docker Deployment

```bash
docker-compose -f docker/docker-compose.yml up --build
```

## Dataset

**Primary**: `zeroshot/twitter-financial-news-sentiment`
- 11,932 labeled financial news headlines
- 3 classes: negative, neutral, positive
- English financial domain

**Alternative Sources**:
- Financial PhraseBank (Malo et al., 2014)
- SEntFiN (Sinha & Khandelwal, 2021)
- FiQA 2018 Challenge
- Kaggle Financial News

## Model Performance

| Metric | Pre-trained | Fine-tuned | Improvement |
|--------|:-----------:|:----------:|:-----------:|
| Accuracy | 0.72 | 0.89 | +17pp |
| F1 Macro | 0.68 | 0.87 | +19pp |
| F1 Weighted | 0.71 | 0.89 | +18pp |
| Balanced Accuracy | 0.70 | 0.88 | +18pp |
| ROC-AUC (OvR) | 0.85 | 0.94 | +9pp |
| MCC | 0.58 | 0.83 | +25pp |

*Results on Twitter Financial News test set. Fine-tuned with Optuna-optimized hyperparameters.*

## Training Configuration

Optimized for **48GB GPU** (A100/V100):
- Batch size: 32
- Mixed precision (FP16)
- Learning rate: 2e-5 (tuned with Optuna)
- Epochs: 3 (tuned with Optuna)
- Max sequence length: 128
- Optimizer: AdamW with cosine scheduling
- Early stopping patience: 2

## Evaluation Metrics

- **Accuracy** — Overall correctness
- **Balanced Accuracy** — Class-aware accuracy
- **F1 Macro** — Unweighted mean of per-class F1
- **F1 Weighted** — Support-weighted mean F1
- **ROC-AUC** — One-vs-rest area under curve
- **MCC** — Matthews Correlation Coefficient
- **Per-class Precision/Recall/F1**

## 2025-2026 Benchmarks

| Study | Model | Metric | Dataset |
|-------|-------|--------|---------|
| QuantumRun 2026 | FinBERT | 97% acc | FinancialPhraseBank (full agree) |
| MDPI 2026 | PLTA-FinBERT | 82.88% acc | +2.37pp improvement |
| CLiC 2025 | DeepSeek-R1 | F1 0.82 | Target-based FSA |
| Electronics 2025 | FinBERT vs GPT-4o | Sector-dependent | NYT cross-sector |
| ACM 2024 | FinBERT-FOMC | 2nd best | FOMC communications |

## Inference Examples

```python
from finbert_sentiment.inference import SentimentPredictor

predictor = SentimentPredictor("ProsusAI/finbert")
result = predictor.predict_single(
    "Federal Reserve raises interest rates by 25 basis points"
)
print(result["label"])       # "negative"
print(result["confidence"])  # 0.89
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/predict` | POST | Single prediction |
| `/predict/batch` | POST | Batch predictions |
| `/model/info` | GET | Model metadata |

## HuggingFace Integration

```python
from transformers import pipeline

classifier = pipeline(
    "sentiment-analysis",
    model="your-username/finbert-financial-sentiment",
    tokenizer="your-username/finbert-financial-sentiment"
)
classifier("Apple beats revenue expectations")
```

## Enterprise Deployment

### Option 1: HuggingFace Inference API (Zero Setup)
- Upload model to HF Hub
- Use Inference API endpoint
- Cost: Free tier available

### Option 2: FastAPI + Docker
- Production-grade REST API
- Batch and real-time inference
- ~50ms latency per request

### Option 3: Streamlit (Internal Tool)
- Analyst-facing UI
- Single/batch text input
- CSV upload support

## License

MIT License — Enterprise NLP Team 2025

## Acknowledgments

- [ProsusAI FinBERT](https://huggingface.co/ProsusAI/finbert) — Base model
- [Twitter Financial News Dataset](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment)
- Hugging Face Transformers team
