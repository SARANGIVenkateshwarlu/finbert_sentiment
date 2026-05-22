"""Training module for FinBERT fine-tuning."""
import os
import logging
from typing import Dict, Any, Optional, Callable
import numpy as np
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    DataCollatorWithPadding,
)
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    balanced_accuracy_score, confusion_matrix,
)
from .config import PipelineConfig
from .utils import get_device, count_parameters

logger = logging.getLogger(__name__)


class MetricsComputer:
    """Compute enterprise-grade classification metrics."""

    @staticmethod
    def compute(eval_pred) -> Dict[str, float]:
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, preds, average=None, labels=[0, 1, 2], zero_division=0
        )
        return {
            "accuracy": accuracy_score(labels, preds),
            "balanced_accuracy": balanced_accuracy_score(labels, preds),
            "f1_macro": np.mean(f1),
            "f1_weighted": precision_recall_fscore_support(labels, preds, average="weighted", zero_division=0)[2],
            "precision_macro": np.mean(precision),
            "recall_macro": np.mean(recall),
            "f1_negative": f1[0],
            "f1_neutral": f1[1],
            "f1_positive": f1[2],
        }


class FinBERTTrainer:
    """End-to-end FinBERT training pipeline."""

    def __init__(self, config: PipelineConfig):
        self.cfg = config
        self.device = get_device()
        self.model = None
        self.tokenizer = None
        self.trainer = None
        self.metrics = MetricsComputer()

    def load_model(self, model_name: Optional[str] = None, num_labels: int = 3):
        """Load pretrained FinBERT model."""
        name = model_name or self.cfg.model.base_model
        logger.info(f"Loading model: {name}")
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            name, num_labels=num_labels, hidden_dropout_prob=self.cfg.model.dropout,
            attention_probs_dropout_prob=self.cfg.model.dropout,
        )
        self.model.to(self.device)
        n_params = count_parameters(self.model)
        logger.info(f"Model loaded: {n_params:,} trainable parameters")
        return self.model, self.tokenizer

    def setup_trainer(self, train_ds, val_ds, output_dir: Optional[str] = None) -> Trainer:
        """Configure Hugging Face Trainer."""
        out_dir = output_dir or self.cfg.training.output_dir
        os.makedirs(out_dir, exist_ok=True)

        args = TrainingArguments(
            output_dir=out_dir,
            num_train_epochs=self.cfg.training.num_epochs,
            per_device_train_batch_size=self.cfg.training.batch_size,
            per_device_eval_batch_size=self.cfg.training.batch_size * 2,
            gradient_accumulation_steps=self.cfg.training.gradient_accumulation_steps,
            learning_rate=self.cfg.training.learning_rate,
            weight_decay=self.cfg.training.weight_decay,
            warmup_ratio=self.cfg.training.warmup_ratio,
            max_grad_norm=self.cfg.training.max_grad_norm,
            save_strategy=self.cfg.training.save_strategy,
            eval_strategy=self.cfg.training.eval_strategy,
            load_best_model_at_end=self.cfg.training.load_best_model_at_end,
            metric_for_best_model=self.cfg.training.metric_for_best_model,
            greater_is_better=self.cfg.training.greater_is_better,
            seed=self.cfg.training.seed,
            fp16=self.cfg.training.fp16 and torch.cuda.is_available(),
            dataloader_num_workers=self.cfg.training.dataloader_num_workers,
            remove_unused_columns=self.cfg.training.remove_unused_columns,
            report_to=self.cfg.training.report_to,
            logging_dir=f"{out_dir}/logs",
            logging_steps=50,
        )

        self.trainer = Trainer(
            model=self.model,
            args=args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            tokenizer=self.tokenizer,
            compute_metrics=self.metrics.compute,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
        )
        return self.trainer

    def train(self) -> Dict[str, Any]:
        """Run training."""
        logger.info("Starting training...")
        result = self.trainer.train()
        logger.info(f"Training complete. Final loss: {result.training_loss:.4f}")
        return result

    def evaluate(self, test_ds) -> Dict[str, float]:
        """Evaluate on test set."""
        logger.info("Evaluating on test set...")
        result = self.trainer.evaluate(test_ds)
        logger.info(f"Test results: {result}")
        return result

    def save(self, output_dir: Optional[str] = None) -> str:
        """Save model and tokenizer."""
        out_dir = output_dir or self.cfg.training.output_dir
        self.trainer.save_model(out_dir)
        self.tokenizer.save_pretrained(out_dir)
        logger.info(f"Saved to {out_dir}")
        return out_dir
