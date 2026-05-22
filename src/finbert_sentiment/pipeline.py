"""End-to-end pipeline orchestrating the full FinBERT workflow."""
import os
import logging
from typing import Dict, Any
from .config import PipelineConfig
from .utils import setup_logging, set_seed, get_device
from .data_loader import DataLoader
from .preprocess import TextPreprocessor
from .eda import EDAAnalyzer
from .train import FinBERTTrainer
from .optuna_search import OptunaOptimizer
from .evaluate import Evaluator
from .inference import SentimentPredictor
from .hf_utils import HuggingFacePublisher

logger = logging.getLogger(__name__)


class SentimentPipeline:
    """Complete FinBERT sentiment analysis pipeline."""

    def __init__(self, config: PipelineConfig):
        self.cfg = config
        self.data_loader = DataLoader(config.data.text_column, config.data.label_column)
        self.preprocessor = None
        self.trainer = None
        self.evaluator = Evaluator(output_dir="plots")

    def run(self) -> Dict[str, Any]:
        """Execute full pipeline."""
        setup_logging("INFO", "logs/pipeline.log")
        set_seed(self.cfg.training.seed)
        device = get_device()

        logger.info("=" * 60)
        logger.info("FinBERT Sentiment Analysis Pipeline v2.0")
        logger.info("=" * 60)

        # Step 1: Data Loading
        logger.info("Step 1: Data Loading")
        if self.cfg.data.hf_dataset:
            dataset = self.data_loader.from_huggingface(self.cfg.data.hf_dataset)
        elif self.cfg.data.train_path:
            dataset = self.data_loader.from_csv(self.cfg.data.train_path)
        else:
            # Default: Financial PhraseBank-style dataset
            dataset = self.data_loader.from_huggingface(
                "zeroshot/twitter-financial-news-sentiment"
            )

        # Step 2: EDA
        logger.info("Step 2: Exploratory Data Analysis")
        eda = EDAAnalyzer(output_dir="plots")
        for split in ["train", "validation", "test"]:
            if split in dataset:
                texts = dataset[split]["text"]
                labels = dataset[split]["label"]
                eda.run_full_analysis(texts, labels, title=split)

        # Step 3: Preprocessing
        logger.info("Step 3: Tokenization")
        self.preprocessor = TextPreprocessor(
            model_name=self.cfg.model.base_model,
            max_length=self.cfg.model.max_length,
        )
        tokenized = self.preprocessor.tokenize_dataset(dataset)

        # Token stats
        token_stats = self.preprocessor.token_length_stats(dataset["train"]["text"][:1000])
        logger.info(f"Token stats: {token_stats}")

        # Step 4: Baseline Inference
        logger.info("Step 4: Baseline Inference (pre-trained)")
        predictor = SentimentPredictor(self.cfg.model.base_model)
        sample_texts = dataset["test"]["text"][:100]
        baseline_preds = predictor.predict_batch(sample_texts)
        logger.info(f"Baseline sample: {baseline_preds[0]}")

        # Step 5: Training
        logger.info("Step 5: Model Training")
        self.trainer = FinBERTTrainer(self.cfg)
        self.trainer.load_model(num_labels=3)
        self.trainer.setup_trainer(tokenized["train"], tokenized["validation"])

        # Optuna optimization
        if self.cfg.optuna.enabled:
            logger.info("Step 5b: Optuna Hyperparameter Optimization")
            optimizer = OptunaOptimizer(
                model_fn=lambda: self.trainer.load_model(num_labels=3)[0],
                tokenizer=self.trainer.tokenizer,
                train_ds=tokenized["train"],
                val_ds=tokenized["validation"],
                config=self.cfg,
            )
            opt_results = optimizer.run()
            if opt_results.get("best_params"):
                # Update config with best params
                for k, v in opt_results["best_params"].items():
                    if hasattr(self.cfg.training, k):
                        setattr(self.cfg.training, k, v)
                # Rebuild trainer with optimized params
                self.trainer = FinBERTTrainer(self.cfg)
                self.trainer.load_model(num_labels=3)
                self.trainer.setup_trainer(tokenized["train"], tokenized["validation"])

        # Train
        self.trainer.train()

        # Step 6: Evaluation
        logger.info("Step 6: Evaluation")
        eval_result = self.trainer.evaluate(tokenized["test"])

        # Get predictions for detailed evaluation
        from torch.utils.data import DataLoader as TorchDataLoader
        self.trainer.model.eval()
        all_preds, all_labels, all_probs = [], [], []
        test_loader = TorchDataLoader(tokenized["test"], batch_size=32)
        import torch
        with torch.no_grad():
            for batch in test_loader:
                inputs = {k: v.to(self.trainer.device) for k, v in batch.items()
                         if k in ["input_ids", "attention_mask"]}
                labels = batch["label"].to(self.trainer.device)
                outputs = self.trainer.model(**inputs)
                probs = torch.softmax(outputs.logits, dim=-1)
                preds = torch.argmax(probs, dim=-1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())

        all_preds = __import__("numpy").array(all_preds)
        all_labels = __import__("numpy").array(all_labels)
        all_probs = __import__("numpy").array(all_probs)

        detailed = self.evaluator.evaluate(
            all_labels, all_preds, all_probs, dataset_name="test"
        )

        # Error analysis
        error_df = self.evaluator.error_analysis(
            dataset["test"]["text"], all_labels, all_preds, all_probs
        )
        error_df.to_csv("plots/error_analysis.csv", index=False)

        # Step 7: Save
        logger.info("Step 7: Saving Artifacts")
        model_path = self.trainer.save()

        # Step 8: Push to Hugging Face
        logger.info("Step 8: Hugging Face Publishing")
        publisher = HuggingFacePublisher()
        if publisher.verify_auth():
            publisher.push_model_card("enterprise/finbert-sentiment", detailed)

        logger.info("Pipeline complete!")
        return {
            "model_path": model_path,
            "test_accuracy": detailed.get("accuracy"),
            "test_f1_macro": detailed.get("f1_macro"),
            "test_f1_weighted": detailed.get("f1_weighted"),
            "baseline_sample": baseline_preds[0] if baseline_preds else None,
        }
