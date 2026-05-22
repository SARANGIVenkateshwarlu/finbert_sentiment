"""Hugging Face Hub utilities for model publishing."""
import os
import logging
from typing import Optional
from huggingface_hub import HfApi, create_repo, upload_folder
from transformers import AutoModelForSequenceClassification, AutoTokenizer

logger = logging.getLogger(__name__)


class HuggingFacePublisher:
    """Publish models and artifacts to Hugging Face Hub."""

    def __init__(self, token: Optional[str] = None):
        self.token = token or os.environ.get("HF_TOKEN")
        self.api = HfApi(token=self.token)

    def push_model(self, model_path: str, repo_id: str,
                   private: bool = False, create: bool = True) -> str:
        """Push a saved model to Hugging Face Hub."""
        if create:
            try:
                create_repo(repo_id, token=self.token, private=private, exist_ok=True)
                logger.info(f"Created/verified repo: {repo_id}")
            except Exception as e:
                logger.warning(f"Repo creation: {e}")

        upload_folder(
            folder_path=model_path,
            repo_id=repo_id,
            token=self.token,
        )
        url = f"https://huggingface.co/{repo_id}"
        logger.info(f"Model uploaded: {url}")
        return url

    def push_model_card(self, repo_id: str, metrics: dict,
                        model_name: str = "FinBERT-Sentiment") -> None:
        """Create a model card with metrics and usage info."""
        card = f"""---
language: en
tags:
- financial-sentiment
- sentiment-analysis
- finbert
- transformers
license: mit
---

# {model_name}

Enterprise-grade financial news sentiment classification model.

## Model Description

This model is a fine-tuned variant of FinBERT (ProsusAI/finbert) for 3-class
financial sentiment analysis (negative, neutral, positive).

## Performance

| Metric | Value |
|--------|-------|
| Accuracy | {metrics.get('accuracy', 'N/A'):.4f} |
| F1 Macro | {metrics.get('f1_macro', 'N/A'):.4f} |
| F1 Weighted | {metrics.get('f1_weighted', 'N/A'):.4f} |
| Balanced Acc | {metrics.get('balanced_accuracy', 'N/A'):.4f} |

## Usage

```python
from transformers import pipeline
classifier = pipeline("sentiment-analysis", model="{repo_id}")
result = classifier("Fed raises interest rates by 25 basis points")
```

## Training

- Base model: ProsusAI/finbert
- Fine-tuning: Full fine-tuning with mixed precision
- Optimizer: AdamW with cosine scheduling
- Evaluation: Accuracy, F1-macro, balanced accuracy

## Limitations

- Optimized for English financial news
- May not generalize to social media or informal text
- 3-class classification (no fine-grained sentiment)
"""
        # Write to README.md in model directory for upload
        readme_path = f"artifacts/README.md"
        os.makedirs("artifacts", exist_ok=True)
        with open(readme_path, "w") as f:
            f.write(card)
        logger.info(f"Model card written to {readme_path}")

    def verify_auth(self) -> bool:
        """Verify Hugging Face authentication."""
        try:
            user = self.api.whoami()
            logger.info(f"Authenticated as: {user['name']}")
            return True
        except Exception as e:
            logger.error(f"Authentication failed: {e}")
            return False
