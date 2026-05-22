"""Configuration management for FinBERT sentiment pipeline."""
import os
import yaml
from typing import Dict, Any, Optional
from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    base_model: str = "ProsusAI/finbert"
    num_labels: int = 3
    max_length: int = 128
    dropout: float = 0.1


@dataclass
class TrainingConfig:
    output_dir: str = "./artifacts/model"
    num_epochs: int = 3
    batch_size: int = 32
    gradient_accumulation_steps: int = 1
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    save_strategy: str = "epoch"
    eval_strategy: str = "epoch"
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "f1_macro"
    greater_is_better: bool = True
    seed: int = 42
    fp16: bool = True
    dataloader_num_workers: int = 4
    remove_unused_columns: bool = False
    report_to: str = "none"


@dataclass
class OptunaConfig:
    enabled: bool = True
    n_trials: int = 20
    timeout: int = 3600
    study_name: str = "finbert_optimization"
    direction: str = "maximize"


@dataclass
class DataConfig:
    train_path: Optional[str] = None
    val_path: Optional[str] = None
    test_path: Optional[str] = None
    hf_dataset: Optional[str] = "zeroshot/twitter-financial-news-sentiment"
    text_column: str = "text"
    label_column: str = "label"
    label_map: Dict[str, int] = field(default_factory=lambda: {"negative": 0, "neutral": 1, "positive": 2})
    test_size: float = 0.15
    val_size: float = 0.15


@dataclass
class InferenceConfig:
    model_path: str = "./artifacts/model"
    device: str = "auto"
    batch_size: int = 64
    max_length: int = 128


class PipelineConfig:
    """Master configuration container."""

    def __init__(self, config_path: Optional[str] = None):
        self.model = ModelConfig()
        self.training = TrainingConfig()
        self.optuna = OptunaConfig()
        self.data = DataConfig()
        self.inference = InferenceConfig()
        if config_path and os.path.exists(config_path):
            self.from_yaml(config_path)

    def from_yaml(self, path: str) -> "PipelineConfig":
        with open(path, "r") as f:
            cfg = yaml.safe_load(f)
        for section in ["model", "training", "optuna", "data", "inference"]:
            if section in cfg:
                section_obj = getattr(self, section)
                for k, v in cfg[section].items():
                    if hasattr(section_obj, k):
                        setattr(section_obj, k, v)
        return self

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model": self.model.__dict__,
            "training": self.training.__dict__,
            "optuna": self.optuna.__dict__,
            "data": self.data.__dict__,
            "inference": self.inference.__dict__,
        }
