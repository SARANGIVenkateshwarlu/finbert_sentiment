"""Optuna hyperparameter optimization for FinBERT."""
import os
import logging
from typing import Dict, Any, Optional
import optuna
from optuna.integration import TransformersTrainerPruningCallback
from transformers import TrainingArguments, Trainer, EarlyStoppingCallback
from .train import MetricsComputer
from .utils import set_seed

logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)


class OptunaOptimizer:
    """Hyperparameter tuning with Optuna."""

    def __init__(self, model_fn, tokenizer, train_ds, val_ds, config):
        self.model_fn = model_fn
        self.tokenizer = tokenizer
        self.train_ds = train_ds
        self.val_ds = val_ds
        self.cfg = config
        self.study = None
        self.best_params = None

    def create_study(self) -> optuna.Study:
        """Create Optuna study."""
        self.study = optuna.create_study(
            study_name=self.cfg.optuna.study_name,
            direction=self.cfg.optuna.direction,
            pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=5),
        )
        return self.study

    def objective(self, trial: optuna.Trial) -> float:
        """Optuna objective function."""
        set_seed(self.cfg.training.seed)

        # Hyperparameters to optimize
        lr = trial.suggest_float("learning_rate", 1e-6, 1e-4, log=True)
        batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])
        epochs = trial.suggest_int("num_epochs", 2, 5)
        weight_decay = trial.suggest_float("weight_decay", 0.0, 0.1)
        warmup = trial.suggest_float("warmup_ratio", 0.0, 0.3)

        model = self.model_fn()

        args = TrainingArguments(
            output_dir=f"./artifacts/optuna/trial_{trial.number}",
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size * 2,
            learning_rate=lr,
            weight_decay=weight_decay,
            warmup_ratio=warmup,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1_macro",
            greater_is_better=True,
            fp16=torch.cuda.is_available(),
            seed=self.cfg.training.seed,
            report_to="none",
            remove_unused_columns=False,
            logging_steps=999999,
        )

        metrics = MetricsComputer()
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=self.train_ds,
            eval_dataset=self.val_ds,
            tokenizer=self.tokenizer,
            compute_metrics=metrics.compute,
            callbacks=[
                EarlyStoppingCallback(early_stopping_patience=2),
                TransformersTrainerPruningCallback(trial, "eval_f1_macro"),
            ],
        )

        trainer.train()
        result = trainer.evaluate()
        f1 = result.get("eval_f1_macro", 0.0)
        return float(f1)

    def run(self) -> Dict[str, Any]:
        """Run optimization study."""
        if not self.cfg.optuna.enabled:
            logger.info("Optuna disabled in config")
            return {}

        logger.info(f"Starting Optuna: {self.cfg.optuna.n_trials} trials")
        self.create_study()
        self.study.optimize(
            self.objective,
            n_trials=self.cfg.optuna.n_trials,
            timeout=self.cfg.optuna.timeout,
            show_progress_bar=True,
        )

        self.best_params = self.study.best_params
        logger.info(f"Best trial: {self.study.best_trial.number}")
        logger.info(f"Best F1-macro: {self.study.best_value:.4f}")
        logger.info(f"Best params: {self.best_params}")
        return {
            "best_params": self.best_params,
            "best_value": self.study.best_value,
            "n_trials": len(self.study.trials),
        }

    def plot_optimization_history(self, save_path: str = "plots/optuna_history.png") -> str:
        """Plot optimization history."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig = optuna.visualization.matplotlib.plot_optimization_history(self.study)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        return save_path
