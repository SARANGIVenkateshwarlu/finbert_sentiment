"""Inference module for production deployment."""
import logging
from typing import List, Dict, Union, Optional
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

logger = logging.getLogger(__name__)


class SentimentPredictor:
    """Production-ready sentiment predictor."""

    LABEL_NAMES = ["negative", "neutral", "positive"]
    ID2LABEL = {0: "negative", 1: "neutral", 2: "positive"}

    def __init__(self, model_path: str = "ProsusAI/finbert", device: str = "auto"):
        self.model_path = model_path
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.model = None
        self.tokenizer = None
        self._load()

    def _load(self) -> None:
        """Load model and tokenizer."""
        logger.info(f"Loading model from {self.model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_path)
        self.model.to(self.device)
        self.model.eval()
        logger.info("Model loaded and ready for inference")

    def predict(self, texts: Union[str, List[str]], return_probs: bool = True) -> List[Dict]:
        """Predict sentiment for one or more texts."""
        if isinstance(texts, str):
            texts = [texts]

        inputs = self.tokenizer(
            texts, return_tensors="pt", padding=True,
            truncation=True, max_length=128
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            preds = np.argmax(probs, axis=-1)

        results = []
        for i, (pred, prob) in enumerate(zip(preds, probs)):
            result = {
                "text": texts[i][:200],
                "label": self.ID2LABEL[pred],
                "label_id": int(pred),
                "confidence": float(prob[pred]),
            }
            if return_probs:
                result["probabilities"] = {
                    name: float(p) for name, p in zip(self.LABEL_NAMES, prob)
                }
            results.append(result)
        return results

    def predict_single(self, text: str, return_probs: bool = True) -> Dict:
        """Predict sentiment for a single text."""
        return self.predict(text, return_probs=return_probs)[0]

    def predict_batch(self, texts: List[str], batch_size: int = 64,
                      return_probs: bool = True) -> List[Dict]:
        """Predict sentiment in batches for efficiency."""
        all_results = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            all_results.extend(self.predict(batch, return_probs=return_probs))
        return all_results
