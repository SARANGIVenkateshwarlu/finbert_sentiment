"""Command-line interface for FinBERT sentiment pipeline."""
import argparse
import logging
from .utils import setup_logging
from .config import PipelineConfig
from .pipeline import SentimentPipeline

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(prog="finbert", description="FinBERT Sentiment CLI")
    sub = parser.add_subparsers(dest="command")

    # Train
    train_cmd = sub.add_parser("train", help="Run training pipeline")
    train_cmd.add_argument("--config", default="configs/default.yaml")
    train_cmd.add_argument("--dataset", default=None, help="HuggingFace dataset name")
    train_cmd.add_argument("--output", default=None, help="Output directory")
    train_cmd.add_argument("--optuna", action="store_true", help="Enable Optuna tuning")

    # Evaluate
    eval_cmd = sub.add_parser("evaluate", help="Evaluate a trained model")
    eval_cmd.add_argument("--model-path", required=True)
    eval_cmd.add_argument("--test-data", required=True)

    # Predict
    pred_cmd = sub.add_parser("predict", help="Run inference on text")
    pred_cmd.add_argument("--model-path", default="ProsusAI/finbert")
    pred_cmd.add_argument("--text", required=True)

    # Serve
    serve_cmd = sub.add_parser("serve", help="Start API server")
    serve_cmd.add_argument("--host", default="0.0.0.0")
    serve_cmd.add_argument("--port", type=int, default=8000)
    serve_cmd.add_argument("--model-path", default="ProsusAI/finbert")

    # Push to HF
    push_cmd = sub.add_parser("push-hf", help="Push model to HuggingFace")
    push_cmd.add_argument("--model-path", required=True)
    push_cmd.add_argument("--repo-id", required=True)

    args = parser.parse_args()
    setup_logging()

    if args.command == "train":
        cfg = PipelineConfig(args.config)
        if args.dataset:
            cfg.data.hf_dataset = args.dataset
        if args.output:
            cfg.training.output_dir = args.output
        cfg.optuna.enabled = args.optuna
        pipeline = SentimentPipeline(cfg)
        pipeline.run()

    elif args.command == "serve":
        import os
        import uvicorn
        from .api import app
        os.environ["FINBERT_MODEL_PATH"] = args.model_path
        uvicorn.run(app, host=args.host, port=args.port)

    elif args.command == "predict":
        from .inference import SentimentPredictor
        predictor = SentimentPredictor(args.model_path)
        result = predictor.predict_single(args.text)
        print(f"\nText: {result['text']}")
        print(f"Sentiment: {result['label']} (confidence: {result['confidence']:.3f})")
        if result.get('probabilities'):
            for k, v in result['probabilities'].items():
                print(f"  {k}: {v:.3f}")

    elif args.command == "push-hf":
        from .hf_utils import HuggingFacePublisher
        publisher = HuggingFacePublisher()
        if publisher.verify_auth():
            publisher.push_model(args.model_path, args.repo_id)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
