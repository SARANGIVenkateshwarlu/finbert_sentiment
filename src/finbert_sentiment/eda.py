"""Exploratory Data Analysis for financial sentiment datasets."""
import os
import logging
from collections import Counter
from typing import Dict, Any, Optional, List
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

logger = logging.getLogger(__name__)


class EDAAnalyzer:
    """Comprehensive EDA for financial sentiment text data."""

    def __init__(self, output_dir: str = "plots"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        sns.set_style("whitegrid")
        self.label_names = {0: "negative", 1: "neutral", 2: "positive"}
        self.colors = ["#e74c3c", "#95a5a6", "#2ecc71"]

    def run_full_analysis(self, texts: List[str], labels: List[int],
                          tokenizer=None, title: str = "Dataset") -> Dict[str, Any]:
        """Run complete EDA suite and save plots."""
        logger.info(f"Running EDA on {len(texts)} samples")
        results = {}
        results["class_distribution"] = self.plot_class_distribution(labels, title)
        results["text_length"] = self.plot_text_length_distribution(texts, labels, title)
        if tokenizer:
            results["token_stats"] = self.analyze_token_lengths(texts, tokenizer)
        results["wordcloud"] = self.plot_wordcloud(texts, labels, title)
        results["class_stats"] = self.class_statistics(texts, labels)
        logger.info("EDA complete")
        return results

    def plot_class_distribution(self, labels: List[int], title: str) -> str:
        """Plot and save class distribution bar chart."""
        counts = Counter(labels)
        ordered = [counts.get(i, 0) for i in range(3)]
        fig, ax = plt.subplots(figsize=(8, 5))
        bars = ax.bar([self.label_names[i] for i in range(3)], ordered, color=self.colors, edgecolor="black")
        ax.set_title(f"Class Distribution - {title}", fontsize=13, fontweight="bold")
        ax.set_ylabel("Count")
        for bar, count in zip(bars, ordered):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(ordered)*0.01,
                    f"{count}\n({count/sum(ordered)*100:.1f}%)", ha="center", fontsize=10)
        plt.tight_layout()
        path = os.path.join(self.output_dir, f"class_dist_{title.lower().replace(' ', '_')}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        return path

    def plot_text_length_distribution(self, texts: List[str], labels: List[int], title: str) -> str:
        """Plot text length distribution by class."""
        df = pd.DataFrame({"length": [len(t.split()) for t in texts], "label": labels})
        fig, ax = plt.subplots(figsize=(10, 5))
        for i in range(3):
            subset = df[df["label"] == i]["length"]
            ax.hist(subset, bins=50, alpha=0.6, label=self.label_names[i], color=self.colors[i])
        ax.set_title(f"Text Length Distribution - {title}", fontsize=13, fontweight="bold")
        ax.set_xlabel("Word Count")
        ax.set_ylabel("Frequency")
        ax.legend()
        plt.tight_layout()
        path = os.path.join(self.output_dir, f"text_length_{title.lower().replace(' ', '_')}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        return path

    def analyze_token_lengths(self, texts: List[str], tokenizer) -> Dict[str, float]:
        """Analyze token length statistics."""
        lengths = [len(tokenizer.encode(t, add_special_tokens=True)) for t in texts]
        stats = {
            "mean_tokens": np.mean(lengths),
            "median_tokens": np.median(lengths),
            "max_tokens": max(lengths),
            "pct_over_128": sum(1 for l in lengths if l > 128) / len(lengths) * 100,
        }
        logger.info(f"Token stats: {stats}")
        return stats

    def plot_wordcloud(self, texts: List[str], labels: List[int], title: str) -> Dict[str, str]:
        """Generate word clouds per class."""
        paths = {}
        for i in range(3):
            class_texts = [t for t, l in zip(texts, labels) if l == i]
            text = " ".join(class_texts)
            if text.strip():
                wc = WordCloud(width=800, height=400, background_color="white",
                               colormap="RdYlGn" if i == 2 else ("RdGy" if i == 0 else "Greys")).generate(text)
                fig, ax = plt.subplots(figsize=(10, 5))
                ax.imshow(wc, interpolation="bilinear")
                ax.axis("off")
                ax.set_title(f"Word Cloud - {self.label_names[i].title()}", fontsize=13)
                path = os.path.join(self.output_dir, f"wordcloud_{self.label_names[i]}_{title.lower().replace(' ', '_')}.png")
                plt.savefig(path, dpi=150, bbox_inches="tight")
                plt.close()
                paths[self.label_names[i]] = path
        return paths

    def class_statistics(self, texts: List[str], labels: List[int]) -> Dict[str, Any]:
        """Compute per-class text statistics."""
        stats = {}
        for i in range(3):
            class_texts = [t for t, l in zip(texts, labels) if l == i]
            word_counts = [len(t.split()) for t in class_texts]
            char_counts = [len(t) for t in class_texts]
            stats[self.label_names[i]] = {
                "count": len(class_texts),
                "avg_words": np.mean(word_counts) if word_counts else 0,
                "avg_chars": np.mean(char_counts) if char_counts else 0,
                "avg_word_length": np.mean([len(w) for t in class_texts for w in t.split()]) if class_texts else 0,
            }
        return stats

    def plot_confusion_matrix(self, y_true, y_pred, title: str = "Confusion Matrix") -> str:
        """Plot confusion matrix."""
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(7, 6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["negative", "neutral", "positive"],
                    yticklabels=["negative", "neutral", "positive"], ax=ax)
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_ylabel("True")
        ax.set_xlabel("Predicted")
        plt.tight_layout()
        path = os.path.join(self.output_dir, f"confusion_matrix_{title.lower().replace(' ', '_')}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        return path
