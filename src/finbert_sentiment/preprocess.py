"""Text preprocessing and tokenization for financial sentiment."""
import logging
from typing import Dict, List, Optional, Callable
from transformers import AutoTokenizer
from datasets import Dataset, DatasetDict

logger = logging.getLogger(__name__)


class TextPreprocessor:
    """Tokenization and preprocessing pipeline for FinBERT."""

    def __init__(self, model_name: str = "ProsusAI/finbert", max_length: int = 128):
        self.model_name = model_name
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        logger.info(f"Loaded tokenizer: {model_name} (vocab={len(self.tokenizer)})")

    def tokenize_dataset(self, dataset: DatasetDict) -> DatasetDict:
        """Tokenize all splits in a DatasetDict."""
        logger.info(f"Tokenizing with max_length={self.max_length}")
        return dataset.map(
            self._tokenize_function,
            batched=True,
            remove_columns=dataset["train"].column_names,
            desc="Tokenizing",
        )

    def _tokenize_function(self, examples: Dict) -> Dict:
        """Tokenize a batch of examples."""
        texts = [str(t) for t in examples["text"]]
        return self.tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors=None,
        )

    def tokenize_single(self, text: str) -> Dict:
        """Tokenize a single text for inference."""
        return self.tokenizer(
            str(text),
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )

    def decode(self, token_ids: List[int]) -> str:
        """Decode token IDs back to text."""
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)

    def get_vocab_size(self) -> int:
        return len(self.tokenizer)

    def token_length_stats(self, texts: List[str]) -> Dict[str, float]:
        """Compute token length statistics for a list of texts."""
        lengths = [len(self.tokenizer.encode(t, add_special_tokens=True)) for t in texts]
        return {
            "mean": sum(lengths) / len(lengths),
            "median": sorted(lengths)[len(lengths) // 2],
            "max": max(lengths),
            "min": min(lengths),
            "pct_over_128": sum(1 for l in lengths if l > 128) / len(lengths) * 100,
            "pct_over_256": sum(1 for l in lengths if l > 256) / len(lengths) * 100,
        }
