"""
FinBERT Sentiment Analysis - Streamlit Inference App
Enterprise-grade financial news sentiment classification UI
"""
import os
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime

# Set page config
st.set_page_config(
    page_title="FinBERT Sentiment Analysis",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f4e79;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .result-positive { color: #27ae60; font-weight: bold; }
    .result-negative { color: #e74c3c; font-weight: bold; }
    .result-neutral { color: #7f8c8d; font-weight: bold; }
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 1rem;
        border-left: 4px solid #1f4e79;
    }
</style>
""", unsafe_allow_html=True)

# Cache model loading
@st.cache_resource(show_spinner="Loading FinBERT model...")
def load_predictor(model_path="ProsusAI/finbert"):
    from finbert_sentiment.inference import SentimentPredictor
    return SentimentPredictor(model_path)

# Session state for history
if "history" not in st.session_state:
    st.session_state.history = []

def predict_sentiment(text, predictor):
    result = predictor.predict_single(text, return_probs=True)
    return result

def plot_probabilities(probs):
    labels = ["Negative", "Neutral", "Positive"]
    colors = ["#e74c3c", "#95a5a6", "#2ecc71"]
    values = [probs["negative"], probs["neutral"], probs["positive"]]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.barh(labels, values, color=colors, edgecolor="black", height=0.6)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Probability", fontsize=12)
    ax.set_title("Sentiment Probabilities", fontsize=14, fontweight="bold")
    for bar, val in zip(bars, values):
        ax.text(val + 0.02, bar.get_y() + bar.get_height()/2,
                f"{val:.3f}", va="center", fontsize=11)
    plt.tight_layout()
    return fig

def main():
    # Header
    st.markdown('<div class="main-header">📊 FinBERT Sentiment Analysis</div>',
                unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Enterprise Financial News Sentiment Classification</div>',
                unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")

        # Model selection
        model_option = st.selectbox(
            "Select Model",
            ["ProsusAI/finbert (Pre-trained)", "Custom Fine-tuned Model"],
        )

        model_path = "ProsusAI/finbert"
        if model_option == "Custom Fine-tuned Model":
            custom_path = st.text_input("Model path or HF repo", "artifacts/model")
            model_path = custom_path

        # Load model
        try:
            predictor = load_predictor(model_path)
            st.success("✅ Model loaded successfully")
        except Exception as e:
            st.error(f"❌ Model loading failed: {e}")
            return

        st.divider()
        st.header("ℹ️ About")
        st.markdown("""
        **Model**: FinBERT (ProsusAI)\n
        **Classes**: Negative, Neutral, Positive\n
        **Max Length**: 128 tokens\n
        **Version**: 2.0.0
        """)

    # Main content - tabs
    tab1, tab2, tab3 = st.tabs(["📝 Single Text", "📁 Batch Upload", "📜 History"])

    # Tab 1: Single text
    with tab1:
        col1, col2 = st.columns([2, 1])

        with col1:
            st.subheader("Enter Financial News Text")
            text_input = st.text_area(
                "Text input",
                placeholder="e.g., Federal Reserve raises interest rates by 25 basis points amid inflation concerns...",
                height=150,
                label_visibility="collapsed",
            )

            col_btn1, col_btn2 = st.columns([1, 4])
            with col_btn1:
                analyze_btn = st.button("🔍 Analyze", type="primary", use_container_width=True)
            with col_btn2:
                example_btn = st.button("📋 Load Example", use_container_width=False)

            if example_btn:
                examples = [
                    "Apple reports record quarterly revenue of $123.9 billion, exceeding analyst expectations",
                    "SEC announces investigation into accounting irregularities at major tech firm",
                    "Federal Reserve holds interest rates steady, signals potential cuts later this year",
                    "Global supply chain disruptions lead to 15% decline in manufacturing output",
                    "Tesla announces plans to build new $5 billion gigafactory in Southeast Asia",
                ]
                st.session_state.example_text = __import__("random").choice(examples)
                st.rerun()

            if "example_text" in st.session_state:
                text_input = st.session_state.example_text
                del st.session_state.example_text
                st.rerun()

            if analyze_btn and text_input.strip():
                with st.spinner("Analyzing sentiment..."):
                    result = predict_sentiment(text_input, predictor)

                # Add to history
                st.session_state.history.append({
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                    "text": text_input[:200],
                    "label": result["label"],
                    "confidence": result["confidence"],
                })

                with col2:
                    st.subheader("Result")
                    label = result["label"]
                    confidence = result["confidence"]

                    if label == "positive":
                        st.markdown(f'<div class="result-positive">📈 POSITIVE</div>',
                                    unsafe_allow_html=True)
                    elif label == "negative":
                        st.markdown(f'<div class="result-negative">📉 NEGATIVE</div>',
                                    unsafe_allow_html=True)
                    else:
                        st.markdown(f'<div class="result-neutral">➖ NEUTRAL</div>',
                                    unsafe_allow_html=True)

                    st.metric("Confidence", f"{confidence:.1%}")

                    st.subheader("Probabilities")
                    fig = plot_probabilities(result["probabilities"])
                    st.pyplot(fig)

                    st.subheader("Details")
                    details = {
                        "Predicted Class": label.title(),
                        "Confidence": f"{confidence:.4f}",
                        "Negative Prob": f"{result['probabilities']['negative']:.4f}",
                        "Neutral Prob": f"{result['probabilities']['neutral']:.4f}",
                        "Positive Prob": f"{result['probabilities']['positive']:.4f}",
                    }
                    st.json(details)

        # Tab 2: Batch upload
    with tab2:
        st.subheader("Batch CSV Upload")
        uploaded_file = st.file_uploader("Upload CSV with a 'text' column", type=["csv"])

        if uploaded_file:
            df = pd.read_csv(uploaded_file)
            st.write(f"Uploaded {len(df)} rows")
            st.dataframe(df.head(10), use_container_width=True)

            text_col = st.selectbox("Select text column", df.columns)
            if st.button("🚀 Run Batch Analysis", type="primary"):
                with st.spinner(f"Processing {len(df)} samples..."):
                    texts = df[text_col].astype(str).tolist()
                    results = predictor.predict_batch(texts, batch_size=32)

                results_df = pd.DataFrame([
                    {
                        "text": r["text"],
                        "sentiment": r["label"],
                        "confidence": r["confidence"],
                        "neg_prob": r["probabilities"]["negative"],
                        "neu_prob": r["probabilities"]["neutral"],
                        "pos_prob": r["probabilities"]["positive"],
                    }
                    for r in results
                ])

                st.subheader("Results")
                st.dataframe(results_df, use_container_width=True)

                # Distribution
                col_d1, col_d2 = st.columns(2)
                with col_d1:
                    st.subheader("Sentiment Distribution")
                    dist = results_df["sentiment"].value_counts()
                    fig, ax = plt.subplots()
                    colors = {"negative": "#e74c3c", "neutral": "#95a5a6", "positive": "#2ecc71"}
                    ax.pie(dist.values, labels=dist.index, autopct="%1.1f%%",
                           colors=[colors.get(l, "#3498db") for l in dist.index])
                    st.pyplot(fig)

                with col_d2:
                    st.subheader("Confidence Distribution")
                    fig, ax = plt.subplots()
                    for label in ["negative", "neutral", "positive"]:
                        subset = results_df[results_df["sentiment"] == label]["confidence"]
                        if len(subset) > 0:
                            ax.hist(subset, bins=20, alpha=0.6, label=label)
                    ax.set_xlabel("Confidence")
                    ax.set_ylabel("Count")
                    ax.legend()
                    st.pyplot(fig)

                # Download
                csv = results_df.to_csv(index=False)
                st.download_button("📥 Download Results CSV", csv,
                                   "sentiment_results.csv", "text/csv")

    # Tab 3: History
    with tab3:
        st.subheader("Analysis History")
        if st.session_state.history:
            history_df = pd.DataFrame(st.session_state.history)
            st.dataframe(history_df, use_container_width=True)
            if st.button("🗑️ Clear History"):
                st.session_state.history = []
                st.rerun()
        else:
            st.info("No analysis history yet. Run some predictions!")


if __name__ == "__main__":
    main()
