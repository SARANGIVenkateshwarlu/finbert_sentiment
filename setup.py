#!/usr/bin/env python3
"""FinBERT Sentiment Analysis - Enterprise Financial NLP"""
from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="finbert-sentiment",
    version="2.0.0",
    author="Enterprise NLP Team",
    description="Enterprise Financial News Sentiment Analysis with FinBERT",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/enterprise/finbert-sentiment",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Financial and Insurance Industry",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.10",
    install_requires=requirements,
    entry_points={"console_scripts": ["finbert=finbert_sentiment.cli:main"]},
)
