
import re
import html
import joblib
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

st.set_page_config(page_title="GTA VI Review Sentiment", page_icon="🎮", layout="centered")

@st.cache_resource
def load_files():
    return joblib.load("best_model.pkl"), joblib.load("tfidf_vectorizer.pkl")

model, tfidf = load_files()

# --- same cleaning as in the notebook ---
KEEP = {"not", "no", "nor", "never", "cannot", "without", "very", "too", "nothing"}
STOP_WORDS = set(ENGLISH_STOP_WORDS) - KEEP

def clean_text(text):
    text = html.unescape(str(text))
    text = text.replace("\u2019", "'")
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"n't\b", " not", text)
    text = re.sub(r"[^a-z\u00e0-\u00ff\s]", " ", text)
    words = [w for w in text.split() if w not in STOP_WORDS and len(w) > 1]
    return " ".join(words)

DESCRIPTIONS = {
    "Negative": "The player is unhappy with the game (score 0-4)",
    "Neutral": "Mixed or average experience (score 5-6)",
    "Positive": "The player is satisfied with the game (score 7-10)",
}
EMOJI = {"Negative": "😞", "Neutral": "😐", "Positive": "😊"}

st.title("💊 GTA VI Review Sentiment Classifier")
st.write("Paste a game review (GTA VI) and the model will predict whether it is **Negative**, **Neutral** or **Positive**.")

examples = {
    "-- choose an example --": "",
    "Positive": "Absolutely incredible game, the best open world I have ever played.",
    "Negative": "Terrible game. Full of bugs, boring story and it did not live up to the hype.",
    "Mixed": "The graphics are great but the performance is bad and the missions are repetitive.",
}
choice = st.selectbox("Try an example (optional)", list(examples.keys()))
text = st.text_area("Game review", value=examples[choice], height=150,
                    placeholder="Type or paste a game review here...")

if st.button("Predict", type="primary"):
    cleaned = clean_text(text)
    if len(cleaned.split()) < 2:
        st.warning("Please enter a longer review (at least a few words).")
    else:
        X = tfidf.transform([cleaned])
        pred = model.predict(X)[0]
        probs = model.predict_proba(X)[0]

        st.subheader(f"Prediction: {pred} {EMOJI[pred]}")
        st.caption(DESCRIPTIONS[pred])
        st.metric("Confidence", f"{probs.max() * 100:.1f}%")

        prob_df = pd.DataFrame({"Class": model.classes_, "Probability": probs}).set_index("Class")
        st.bar_chart(prob_df)
        for c, p in zip(model.classes_, probs):
            st.write(f"{c}: **{p * 100:.1f}%**")

        with st.expander("See the cleaned text the model used"):
            st.write(cleaned)

st.markdown("---")
st.caption("NLP Semester Project | TF-IDF + best model from the notebook | Dataset: GTA VI Metacritic user reviews")
