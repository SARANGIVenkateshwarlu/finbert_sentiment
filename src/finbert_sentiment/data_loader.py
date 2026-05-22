"""Data loading from Hugging Face, Kaggle, CSV, JSON, Parquet."""
import os
import logging
from typing import Optional, Union, Dict, Tuple
import pandas as pd
from datasets import load_dataset, Dataset, DatasetDict

logger = logging.getLogger(__name__)


class DataLoader:
    """Unified data loader for financial sentiment datasets."""

    SUPPORTED_LABEL_MAPS = {
        "3class": {"negative": 0, "neutral": 1, "positive": 2},
        "3class_numeric": {0: 0, 1: 1, 2: 2},
        "sentiment_150": {"negative": 0, "neutral": 1, "positive": 2},
    }

    def __init__(self, text_col: str = "text", label_col: str = "label"):
        self.text_col = text_col
        self.label_col = label_col
        self.dataset: Optional[DatasetDict] = None
        self.label_names = ["negative", "neutral", "positive"]

    def from_huggingface(self, dataset_name: str, split_map: Optional[Dict] = None) -> DatasetDict:
        """Load dataset from Hugging Face Hub."""
        logger.info(f"Loading dataset: {dataset_name}")
        try:
            ds = load_dataset(dataset_name)
            if split_map:
                ds = DatasetDict({k: ds[v] for k, v in split_map.items()})
            self.dataset = self._standardize(ds)
            logger.info(f"Loaded: {self._describe()}")
            return self.dataset
        except Exception as e:
            logger.error(f"HF load failed: {e}")
            raise

    def from_csv(self, path: str, split_ratios: Tuple[float, float, float] = (0.7, 0.15, 0.15)) -> DatasetDict:
        """Load and split a CSV file."""
        logger.info(f"Loading CSV: {path}")
        df = pd.read_csv(path)
        return self._df_to_datasetdict(df, split_ratios)

    def from_dataframe(self, df: pd.DataFrame, split_ratios: Tuple[float, float, float] = (0.7, 0.15, 0.15)) -> DatasetDict:
        """Convert DataFrame to DatasetDict."""
        return self._df_to_datasetdict(df, split_ratios)

    def from_parquet(self, path: str, split_ratios: Tuple[float, float, float] = (0.7, 0.15, 0.15)) -> DatasetDict:
        """Load and split a Parquet file."""
        logger.info(f"Loading Parquet: {path}")
        df = pd.read_parquet(path)
        return self._df_to_datasetdict(df, split_ratios)

    def from_json(self, path: str, split_ratios: Tuple[float, float, float] = (0.7, 0.15, 0.15)) -> DatasetDict:
        """Load and split a JSON file."""
        logger.info(f"Loading JSON: {path}")
        df = pd.read_json(path)
        return self._df_to_datasetdict(df, split_ratios)

    def _df_to_datasetdict(self, df: pd.DataFrame, ratios: Tuple[float, float, float]) -> DatasetDict:
        """Split DataFrame into train/val/test DatasetDict."""
        df = self._clean_df(df)
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        n = len(df)
        i1, i2 = int(n * ratios[0]), int(n * (ratios[0] + ratios[1]))
        splits = {
            "train": Dataset.from_pandas(df.iloc[:i1].reset_index(drop=True)),
            "validation": Dataset.from_pandas(df.iloc[i1:i2].reset_index(drop=True)),
            "test": Dataset.from_pandas(df.iloc[i2:].reset_index(drop=True)),
        }
        self.dataset = DatasetDict(splits)
        logger.info(f"Split: {self._describe()}")
        return self.dataset

    def _clean_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and validate DataFrame."""
        # Rename common column variants
        col_map = {
            "summary": "text", "headline": "text", "sentence": "text",
            "content": "text", "news": "text", "description": "text",
            "sentiment": "label", "category": "label", "class": "label",
        }
        df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
        # Ensure required columns exist
        if self.text_col not in df.columns:
            raise ValueError(f"Text column '{self.text_col}' not found. Columns: {list(df.columns)}")
        if self.label_col not in df.columns:
            raise ValueError(f"Label column '{self.label_col}' not found. Columns: {list(df.columns)}")
        # Drop nulls
        initial = len(df)
        df = df.dropna(subset=[self.text_col, self.label_col])
        df = df[df[self.text_col].str.strip() != ""]
        dropped = initial - len(df)
        if dropped:
            logger.warning(f"Dropped {dropped} rows with null/empty text")
        # Normalize labels
        df[self.label_col] = self._normalize_labels(df[self.label_col])
        return df

    def _normalize_labels(self, labels) -> pd.Series:
        """Map various label formats to 0=negative, 1=neutral, 2=positive."""
        unique = labels.unique()
        # Already numeric 0,1,2
        if set(unique).issubset({0, 1, 2}):
            return labels.astype(int)
        # String labels
        mapping = {}
        for u in unique:
            s = str(u).lower().strip()
            if s in ("negative", "neg", "bearish", "sell"):
                mapping[u] = 0
            elif s in ("positive", "pos", "bullish", "buy"):
                mapping[u] = 2
            else:
                mapping[u] = 1  # neutral
        return labels.map(mapping).astype(int)

    def _standardize(self, ds: DatasetDict) -> DatasetDict:
        """Standardize dataset columns."""
        def rename_cols(example):
            result = {"text": example.get(self.text_col, example.get("text", "")),
                      "label": int(example.get(self.label_col, example.get("label", 1)))}
            return result
        ds = ds.map(rename_cols, remove_columns=ds["train"].column_names)
        return ds

    def _describe(self) -> str:
        if self.dataset is None:
            return "No dataset loaded"
        parts = []
        for split, ds in self.dataset.items():
            parts.append(f"{split}={len(ds)}")
        return " | ".join(parts)

    def get_label_distribution(self) -> Dict[str, Dict[int, int]]:
        """Get label distribution per split."""
        if self.dataset is None:
            return {}
        dist = {}
        for split, ds in self.dataset.items():
            counts = {}
            for ex in ds:
                lbl = ex["label"]
                counts[lbl] = counts.get(lbl, 0) + 1
            dist[split] = counts
        return dist
