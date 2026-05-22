"""FinBERT Sentiment Analysis - Enterprise Financial NLP System

Fine-tuning pipeline for financial news sentiment classification with:
- Data ingestion from Hugging Face, Kaggle, local CSV
- Exploratory data analysis with financial text-specific metrics
- Baseline FinBERT inference
- Full fine-tuning with mixed precision
- Optuna hyperparameter optimization
- Enterprise-grade evaluation (accuracy, F1, confusion matrix, ROC-AUC)
- Streamlit inference app
- Hugging Face Hub integration
"""
__version__ = "2.0.0"
__author__ = "Enterprise NLP Team"

from .pipeline import SentimentPipeline
from .data_loader import DataLoader
from .evaluate import Evaluator

__all__ = ["SentimentPipeline", "DataLoader", "Evaluator"]
