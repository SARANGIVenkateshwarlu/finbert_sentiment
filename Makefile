.PHONY: install test lint format clean serve streamlit

install:
	pip install -e .

test:
	pytest tests/ -v --cov=finbert_sentiment --cov-report=term-missing

lint:
	flake8 src/ tests/ --max-line-length=100

format:
	black src/ tests/ --line-length=100

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf build/ dist/ *.egg-info/ .pytest_cache/

serve:
	uvicorn finbert_sentiment.api:app --host 0.0.0.0 --port 8000 --reload

streamlit:
	streamlit run streamlit_app.py
