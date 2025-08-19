# Install dependencies first (run in terminal if not installed)
# pip install streamlit transformers torch matplotlib

import streamlit as st
from transformers import pipeline
import matplotlib.pyplot as plt

# -----------------------
# Load Pre-trained Models
# -----------------------

@st.cache_resource
def load_models():
    sentiment_model = pipeline("sentiment-analysis")
    emotion_model = pipeline(
        "text-classification",
        model="bhadresh-savani/distilbert-base-uncased-emotion",
        return_all_scores=True
    )
    return sentiment_model, emotion_model

sentiment_analyzer, emotion_analyzer = load_models()

# -----------------------
# Streamlit UI
# -----------------------

st.set_page_config(page_title="AI Sentiment & Emotion Analyzer", page_icon="🧠", layout="centered")

st.title("🧠 Sentiment & Emotion Analyzer")
st.write("Paste any text below and get AI-powered sentiment and emotion insights.")

# Input box
user_text = st.text_area("Enter text here:", height=150)

if st.button("🔍 Analyze"):
    if user_text.strip() == "":
        st.warning("Please enter some text to analyze.")
    else:
        # Sentiment
        sentiment = sentiment_analyzer(user_text)[0]

        # Emotions
        emotions = emotion_analyzer(user_text)[0]
        emotions_sorted = sorted(emotions, key=lambda x: x['score'], reverse=True)

        # Display Sentiment
        st.subheader("📌 Sentiment Analysis")
        st.write(f"**Sentiment:** {sentiment['label']}  \n**Confidence:** {round(sentiment['score'], 3)}")

        # Display Emotions
        st.subheader("🎭 Emotion Analysis")
        for emo in emotions_sorted:
            st.write(f"{emo['label']}: {round(emo['score'], 3)}")

        # Plot emotions
        labels = [emo['label'] for emo in emotions_sorted]
        scores = [emo['score'] for emo in emotions_sorted]

        fig, ax = plt.subplots()
        ax.bar(labels, scores, color='skyblue')
        ax.set_title("Emotion Distribution")
        ax.set_ylabel("Confidence Score")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45)
        st.pyplot(fig)
