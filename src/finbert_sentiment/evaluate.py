"""Enterprise-grade evaluation for financial sentiment models."""
import os
import time
import logging
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    precision_recall_fscore_support, confusion_matrix,
    classification_report, roc_auc_score, matthews_corrcoef,
)

logger = logging.getLogger(__name__)


class Evaluator:
    """Comprehensive model evaluation with enterprise metrics."""

    LABEL_NAMES = ["negative", "neutral", "positive"]

    def __init__(self, output_dir: str = "plots"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def evaluate(self, y_true, y_pred, y_prob=None, dataset_name: str = "test") -> Dict[str, Any]:
        """Compute all evaluation metrics."""
        logger.info(f"Evaluating on {len(y_true)} samples")
        results = {}

        # Basic metrics
        results["accuracy"] = accuracy_score(y_true, y_pred)
        results["balanced_accuracy"] = balanced_accuracy_score(y_true, y_pred)
        results["mcc"] = matthews_corrcoef(y_true, y_pred)

        # Per-class and aggregated metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0
        )
        results["precision_macro"] = np.mean(precision)
        results["recall_macro"] = np.mean(recall)
        results["f1_macro"] = np.mean(f1)
        results["f1_weighted"] = precision_recall_fscore_support(
            y_true, y_pred, average="weighted", zero_division=0
        )[2]

        # Per-class F1
        for i, name in enumerate(self.LABEL_NAMES):
            results[f"f1_{name}"] = f1[i]
            results[f"precision_{name}"] = precision[i]
            results[f"recall_{name}"] = recall[i]

        # ROC-AUC (one-vs-rest)
        if y_prob is not None and y_prob.shape[1] == 3:
            try:
                from sklearn.preprocessing import label_binarize
                y_bin = label_binarize(y_true, classes=[0, 1, 2])
                results["roc_auc_ovr"] = roc_auc_score(y_bin, y_prob, multi_class="ovr", average="macro")
            except Exception as e:
                logger.warning(f"ROC-AUC computation failed: {e}")

        # Confusion matrix
        results["confusion_matrix"] = confusion_matrix(y_true, y_pred).tolist()

        # Classification report
        results["classification_report"] = classification_report(
            y_true, y_pred, target_names=self.LABEL_NAMES, digits=4
        )

        # Save results
        self._save_results(results, dataset_name)
        self._plot_confusion_matrix(y_true, y_pred, dataset_name)

        return results

    def compare_models(self, model_results: Dict[str, Dict], save_path: str = "plots/model_comparison.csv") -> pd.DataFrame:
        """Create comparison table of multiple model results."""
        records = []
        for model_name, metrics in model_results.items():
            record = {"model": model_name}
            for k in ["accuracy", "balanced_accuracy", "f1_macro", "f1_weighted", "mcc"]:
                record[k] = metrics.get(k, np.nan)
            records.append(record)
        df = pd.DataFrame(records).sort_values("f1_macro", ascending=False)
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        df.to_csv(save_path, index=False)
        return df

    def benchmark_latency(self, model, tokenizer, texts: List[str],
                          device: str = "cuda", n_runs: int = 3) -> Dict[str, float]:
        """Measure inference latency."""
        import torch
        latencies = []
        model.to(device)
        model.eval()
        for _ in range(n_runs):
            start = time.time()
            with torch.no_grad():
                inputs = tokenizer(texts, return_tensors="pt", padding=True,
                                   truncation=True, max_length=128).to(device)
                model(**inputs)
            latencies.append(time.time() - start)
        return {
            "mean_ms": np.mean(latencies) * 1000,
            "std_ms": np.std(latencies) * 1000,
            "min_ms": np.min(latencies) * 1000,
            "max_ms": np.max(latencies) * 1000,
            "throughput_sps": len(texts) / np.mean(latencies),
        }

    def error_analysis(self, texts: List[str], y_true, y_pred,
                       y_prob=None, n_samples: int = 20) -> pd.DataFrame:
        """Analyze misclassified examples."""
        errors = []
        for i, (t, yt, yp) in enumerate(zip(texts, y_true, y_pred)):
            if yt != yp:
                conf = max(y_prob[i]) if y_prob is not None else None
                errors.append({
                    "text": t[:200],
                    "true": self.LABEL_NAMES[yt],
                    "predicted": self.LABEL_NAMES[yp],
                    "confidence": conf,
                })
        df = pd.DataFrame(errors)
        # Group by error type
        df["error_type"] = df["true"] + "_as_" + df["predicted"]
        error_counts = df["error_type"].value_counts().to_dict()
        logger.info(f"Error breakdown: {error_counts}")
        return df.head(n_samples)

    def _save_results(self, results: Dict, dataset_name: str) -> None:
        import json
        path = os.path.join(self.output_dir, f"results_{dataset_name}.json")
        serializable = {k: v for k, v in results.items() if not isinstance(v, np.ndarray)}
        with open(path, "w") as f:
            json.dump(serializable, f, indent=2, default=str)

    def _plot_confusion_matrix(self, y_true, y_pred, dataset_name: str) -> str:
        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(7, 6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=self.LABEL_NAMES,
                    yticklabels=self.LABEL_NAMES, ax=ax)
        ax.set_title(f"Confusion Matrix - {dataset_name}", fontsize=13, fontweight="bold")
        ax.set_ylabel("True")
        ax.set_xlabel("Predicted")
        plt.tight_layout()
        path = os.path.join(self.output_dir, f"confusion_{dataset_name}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        return path
