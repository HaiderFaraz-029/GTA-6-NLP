# -*- coding: utf-8 -*-
"""Reviews_NLP_project

# NLP Semester Project: Multiclass Text Classification & Deployment

**Dataset:** GTA VI user reviews (Metacritic, PlayStation 5 and Xbox Series X), 3 sentiment classes: Negative / Neutral / Positive

Input text column: review_text | Target class column: sentiment (made from the 0-10 `score` column: 0-4 Negative, 5-6 Neutral, 7-10 Positive)

Run: python reviews_nlp_project.py reviews.csv

# Step 1: Setup
"""

import os, re, sys, html, shutil, warnings
import joblib  # for saving/loading the model
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")  # hide unnecessary warnings
pd.set_option("display.max_colwidth", 100)   # show longer text in tables

# Create a project folder: everything we upload to GitHub is saved here
PROJECT_DIR = "nlp_project"
os.makedirs(f"{PROJECT_DIR}/data", exist_ok=True)
os.makedirs(f"{PROJECT_DIR}/results", exist_ok=True)
print("Setup complete. Project folder:", PROJECT_DIR)

"""# Step 2: Load Dataset"""

#Cell 2.1

# Path of reviews.csv (pass it as the first argument, default: reviews.csv)
DATA_PATH = sys.argv[1] if len(sys.argv) > 1 else "reviews.csv"
print("Using:", DATA_PATH)

#Cell 2.2

# Column names used throughout the project
TEXT_COL, RATING_COL, TARGET_COL = "review_text", "score", "sentiment"

df = pd.read_csv(DATA_PATH)   # read the dataset
print("Dataset Shape:", df.shape)
print("Columns:", df.columns.tolist())

# The dataset has no class column, so we create the 3 classes from the score (0-10)
def rating_to_sentiment(r):
    if r <= 4:  # 0-4
        return "Negative"
    if r <= 6:
        return "Neutral"
    return "Positive"

df[TARGET_COL] = df[RATING_COL].apply(rating_to_sentiment)

print(f"\nInput text column  : {TEXT_COL}")
print(f"Target class column: {TARGET_COL}  (made from '{RATING_COL}')")
print(df[[TEXT_COL, RATING_COL, TARGET_COL, "platform"]].head())
print("\nDataset Information:")
df.info()

"""# Step 3: Class distribution, missing values, duplicates"""

#Cell 3.1

# Count of samples in each class
order = ["Negative", "Neutral", "Positive"]
dist = df[TARGET_COL].value_counts().reindex(order)
print("Number of classes:", dist.shape[0])
print(pd.DataFrame({"Count": dist, "Percentage": (dist / len(df) * 100).round(2)}))

# Bar chart of class distribution (classes are IMBALANCED)
ax = dist.plot(kind="bar", figsize=(7, 5), color=["#d9534f", "#f0ad4e", "#5cb85c"], edgecolor="black")
plt.title("Distribution of Sentiment Classes")
plt.xlabel("Sentiment"); plt.ylabel("Number of Samples")
plt.xticks(rotation=0)
for i, v in enumerate(dist.values):
    ax.text(i, v + 400, str(v), ha="center", fontsize=10)
plt.tight_layout()
plt.savefig(f"{PROJECT_DIR}/results/class_distribution.png", dpi=300)
plt.close()

# Number of words in each review
df["word_count"] = df[TEXT_COL].astype(str).str.split().str.len()
print("\nWords per review:")
print(df["word_count"].describe().round(2))

#3.2

# Check missing values
print("Missing values per column:")
print(df.isnull().sum())

# Check duplicate records
print("\nFully duplicated rows        :", df.duplicated().sum())
print("Duplicate review texts       :", df.duplicated(subset=[TEXT_COL]).sum())

#3.3

# Remove missing values (in the columns we use) and duplicate reviews
before = len(df)
df = df.dropna(subset=[TEXT_COL, TARGET_COL])
df = df.drop_duplicates(subset=[TEXT_COL]).reset_index(drop=True)
print(f"Rows before: {before} | after: {len(df)} | removed: {before - len(df)}")
print(df[TARGET_COL].value_counts().reindex(order))

"""Observation: No column has missing values. Some review texts (e.g. "Great game") and some review_ids are repeated. Duplicate texts were removed so the same text cannot appear in both training and test data (duplicates inflate the scores). The classes are imbalanced: the scores are mostly 0 or 10 (people either love or hate the game), so Neutral (5-6) is the smallest class.

# Step 4: Preprocessing
"""

#4.1
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Negation / intensity words are KEPT because they change the sentiment ("not good")
KEEP = {"not", "no", "nor", "never", "cannot", "without", "very", "too", "nothing"}
STOP_WORDS = set(ENGLISH_STOP_WORDS) - KEEP

def clean_text(text):
    text = html.unescape(str(text))                         # 1. HTML entities: &#039; -> '
    text = text.replace("\u2019", "'")                       # curly apostrophe -> normal one
    text = text.lower()                                     # 2. lowercase
    text = re.sub(r"http\S+|www\.\S+", " ", text)           # 3. remove urls
    text = re.sub(r"n't\b", " not", text)                   # 4. don't -> do not
    text = re.sub(r"[^a-z\u00e0-\u00ff\s]", " ", text)                   # 5. remove numbers, punctuation, emojis (accented letters are kept)
    words = [w for w in text.split() if w not in STOP_WORDS and len(w) > 1]  # 6. stopwords + 1-letter words
    return " ".join(words)

df["cleaned_text"] = df[TEXT_COL].apply(clean_text)   # create the cleaned column

print(df[[TEXT_COL, "cleaned_text"]].head(8))   # compare before and after
print("Empty texts after cleaning:", (df["cleaned_text"] == "").sum())

#4.2

# Drop rows that became empty after cleaning (if any)
df = df[df["cleaned_text"] != ""].reset_index(drop=True)

# Also drop reviews that became identical after cleaning (keeps train/test completely separate)
df = df.drop_duplicates(subset=["cleaned_text"]).reset_index(drop=True)
print("Final dataset shape:", df.shape)
print(df[TARGET_COL].value_counts().reindex(order))

"""### Preprocessing techniques used
1. HTML entity decoding + curly apostrophes: a few reviews contain codes like `&amp;`, and many use the curly apostrophe (didn’t); both are turned into normal characters so "didn't" can be handled.
2. Lowercasing: "Great" and "great" are treated as the same word.
3. URL removal: links carry no sentiment.
4. Contraction handling: "don't" -> "do not", "didn't" -> "did not", so negation is kept as the word "not".
5. Removing numbers, punctuation and special characters (accented letters like é, ñ, ã are kept, because about 12% of the reviews are written in Spanish, Portuguese, French and other languages): they add noise (numbers like "10/10" or "30 fps" are not sentiment).
6. Stopword removal: common words like "the", "is", "and" are removed. Negation words (not, no, never, without...) are deliberately KEPT, because "not good" and "good" have opposite sentiment.
7. Duplicate removal (before and after cleaning): gives an honest, unbiased evaluation.

Lemmatization/stemming was skipped to keep the project simple and the app lightweight; TF-IDF with 1-2 word phrases already captures most of the useful information.

# Step 5: Split + TF-IDF
"""

#5.1

from sklearn.model_selection import train_test_split

# 80% training, 20% testing. stratify keeps the same class ratio in both parts
X_train, X_test, y_train, y_test = train_test_split(
    df["cleaned_text"], df[TARGET_COL],
    test_size=0.2, random_state=42, stratify=df[TARGET_COL])

print("Training samples:", len(X_train))
print("Testing samples :", len(X_test))
print("\nTraining class ratio (%):")
print((y_train.value_counts(normalize=True) * 100).round(2))

#5.2

from sklearn.feature_extraction.text import TfidfVectorizer

# TF-IDF: converts text to numbers. ngram_range=(1,2) uses single words and 2-word phrases.
# min_df=3 ignores very rare words, max_features keeps the 50,000 best terms
tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=50000, min_df=3, sublinear_tf=True)

X_train_tfidf = tfidf.fit_transform(X_train)   # learn vocabulary from training data ONLY
X_test_tfidf  = tfidf.transform(X_test)        # apply the same vocabulary to test data

print("Training TF-IDF shape:", X_train_tfidf.shape)
print("Testing TF-IDF shape :", X_test_tfidf.shape)
print("Vocabulary size      :", len(tfidf.vocabulary_))

"""TF-IDF (Term Frequency - Inverse Document Frequency) converts each review into a numeric vector. Words that appear often in a review get a higher score, while words that appear in almost every review get a lower score. We use unigrams + bigrams so phrases like "not work" or "side effects" are captured. The vectorizer is fitted on training data only, so no information from the test data leaks into training.

# Step 6: Train models
"""

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

# Three models to compare. class_weight="balanced" helps the small Neutral class.
models = {
    "Multinomial Naive Bayes": MultinomialNB(alpha=0.5),
    "Logistic Regression": LogisticRegression(max_iter=1000, C=2, class_weight="balanced"),
    "Linear SVM": CalibratedClassifierCV(LinearSVC(C=0.5, class_weight="balanced"), cv=3),   # wrapped to get probabilities
}

predictions = {}
for name, model in models.items():
    model.fit(X_train_tfidf, y_train)
    predictions[name] = model.predict(X_test_tfidf)
    print(f"{name} trained successfully")

"""# Step 7: Evaluation"""

from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, ConfusionMatrixDisplay)

rows = []  # stores the scores of each model
for name, pred in predictions.items():
    print("=" * 70)
    print(name.upper())
    print("=" * 70)
    print(classification_report(y_test, pred, digits=3, zero_division=0))  # precision, recall, F1 per class

    # Overall scores. MACRO average treats all 3 classes equally (important because classes are imbalanced)
    rows.append({
        "Model": name,
        "Accuracy":        accuracy_score(y_test, pred),
        "Precision(macro)": precision_score(y_test, pred, average="macro", zero_division=0),
        "Recall(macro)":    recall_score(y_test, pred, average="macro", zero_division=0),
        "F1(macro)":        f1_score(y_test, pred, average="macro", zero_division=0),
        "F1(weighted)":     f1_score(y_test, pred, average="weighted", zero_division=0),
    })

    # Confusion matrix: shows which classes get confused
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, labels=order, cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(f"Confusion Matrix: {name}")
    plt.tight_layout()
    plt.savefig(f"{PROJECT_DIR}/results/confusion_matrix_{name.lower().replace(' ', '_')}.png", dpi=300)
    plt.close()

"""# Step 8: Comparison + best model"""

# Comparison table, best model on top (sorted by macro F1)
results_df = pd.DataFrame(rows).sort_values(["F1(macro)", "Accuracy"], ascending=False).reset_index(drop=True)
print(results_df.round(4))
results_df.round(4).to_csv(f"{PROJECT_DIR}/results/model_comparison.csv", index=False)

results_df.set_index("Model")[["Accuracy", "Precision(macro)", "Recall(macro)", "F1(macro)"]].plot(
    kind="bar", figsize=(10, 5), ylim=(0.3, 1.0), edgecolor="black")
plt.title("Model Comparison"); plt.ylabel("Score"); plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(f"{PROJECT_DIR}/results/model_comparison.png", dpi=300)
plt.close()

# Select the best model (highest macro F1-score)
best_model_name = results_df.loc[0, "Model"]
best_model = models[best_model_name]
print("Best Performing Model:", best_model_name)

"""### Conclusion

Three models were trained on TF-IDF features: Multinomial Naive Bayes, Logistic Regression and Linear SVM. All three reached 84-87% accuracy, but accuracy alone is misleading here because the classes are imbalanced (about 51% Negative, 43% Positive and only about 5% Neutral).

Linear SVM has the highest accuracy (about 87%), but it almost never predicts the small Neutral class, so its macro F1-score is lower (about 0.61). Multinomial Naive Bayes never predicts Neutral at all (macro F1 about 0.57). Logistic Regression with balanced class weights has the best macro F1-score (about 0.68) and the best recall for the Neutral class, so it was selected as the final model.

Macro F1 was used to choose the best model because it gives the same importance to Negative, Neutral and Positive. The Neutral class is the hardest one: ratings 5-6 are a grey area between good and bad, so the text is naturally mixed.

# Step 9: Error analysis
"""

# Find the test reviews the best model got wrong
best_pred = predictions[best_model_name]
mask = (best_pred != y_test.values)

errors = pd.DataFrame({
    "text": X_test[mask].values,
    "actual": y_test[mask].values,
    "predicted": best_pred[mask],
})
print(f"Misclassified samples: {len(errors)} out of {len(y_test)} ({len(errors)/len(y_test)*100:.1f}%)")
print("\nMost common confusions:")
print(errors.groupby(["actual", "predicted"]).size().sort_values(ascending=False).head(6).rename("count").reset_index())
print("\nSample errors:")
print(errors.head(10))
errors.to_csv(f"{PROJECT_DIR}/results/misclassified_samples.csv", index=False)

"""### Observation (Error Analysis)

The best model (Logistic Regression) misclassified about 15-16% of the test reviews. Most mistakes involve the Neutral class, and the biggest confusion is Negative reviews predicted as Neutral or Positive, followed by Positive predicted as Negative.

Reasons: (1) a score is a personal judgement, so two reviews with similar words can have different scores (e.g. a player praises the graphics but still gives 0/10 as a protest); (2) many reviews are review-bombing, sarcastic or about topics outside the game (politics, price, no physical edition), so the words do not match the score; (3) Neutral has the fewest training samples; (4) about 12% of the reviews are not in English, and the English stopword list does not help for them; (5) TF-IDF only counts words and cannot understand sarcasm or the whole sentence.

In future, multilingual models such as XLM-RoBERTa, which understand the context of the full sentence in many languages, could reduce these errors. Reviews with clear words (best, masterpiece, worst, refund, broken) are predicted with very high confidence.

# Step 10: Save model + vectorizer
"""

# Save the best model and the TF-IDF vectorizer (both are needed by the app)
joblib.dump(best_model, f"{PROJECT_DIR}/best_model.pkl")
joblib.dump(tfidf, f"{PROJECT_DIR}/tfidf_vectorizer.pkl")

# Save a small sample of the dataset for GitHub (the full CSV is too big for the GitHub web upload)
df[[TEXT_COL, RATING_COL, TARGET_COL]].sample(5000, random_state=42).to_csv(f"{PROJECT_DIR}/data/reviews_sample.csv", index=False)

# Reload to prove the model works without retraining
loaded_model = joblib.load(f"{PROJECT_DIR}/best_model.pkl")
loaded_tfidf = joblib.load(f"{PROJECT_DIR}/tfidf_vectorizer.pkl")
print("Saved & reloaded successfully:", type(loaded_model).__name__)

"""# Step 11: Test on new sentences"""

def predict_sentiment(review):
    vec = loaded_tfidf.transform([clean_text(review)])
    pred = loaded_model.predict(vec)[0]
    probs = loaded_model.predict_proba(vec)[0]
    return pred, probs.max() * 100

test_reviews = [
    "Absolutely incredible game, the best open world I have ever played.",
    "Terrible game. Full of bugs, boring story and it did not live up to the hype.",
    "The graphics are great but the performance is bad and the missions are repetitive.",
    "Amazing story and beautiful graphics, I love this game, Rockstar did it again!",
    "Worst release ever, I want a refund, the game crashes all the time.",
    "It is okay, not sure if it is as good as GTA V yet.",
]
for s in test_reviews:
    pred, conf = predict_sentiment(s)
    print(f"{s[:60]:60s} -> {pred:9s} ({conf:.1f}%)")

"""# Step 12: Streamlit app files"""

APP_CODE = r'''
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
'''
with open(f"{PROJECT_DIR}/app.py", "w", encoding="utf-8") as f:
    f.write(APP_CODE)

#12.2

import sklearn
with open(f"{PROJECT_DIR}/requirements.txt", "w") as f:
    f.write(f"streamlit\nscikit-learn=={sklearn.__version__}\njoblib=={joblib.__version__}\npandas\nnumpy\n")
print(open(f"{PROJECT_DIR}/requirements.txt").read())

readme = """# GTA VI Review Sentiment Classifier (NLP Semester Project)

Multiclass text classification: Negative / Neutral / Positive.

- Dataset: GTA VI user reviews from Metacritic (PlayStation 5 and Xbox Series X), file reviews.csv
- Input column: review_text | Target: sentiment (made from score: 0-4 Negative, 5-6 Neutral, 7-10 Positive)
- Features: TF-IDF (unigrams + bigrams)
- Models compared: Multinomial Naive Bayes, Logistic Regression, Linear SVM
- Best model is selected by macro F1-score and saved as best_model.pkl with tfidf_vectorizer.pkl
- Full pipeline: reviews_nlp_project.py (python reviews_nlp_project.py reviews.csv). data/reviews_sample.csv is a 5,000 row sample of the cleaned data.

Run locally: pip install -r requirements.txt, then streamlit run app.py

Deployed app: PASTE YOUR STREAMLIT LINK HERE
"""
with open(f"{PROJECT_DIR}/README.md", "w") as f:
    f.write(readme)
print("Project files:", sorted(os.listdir(PROJECT_DIR)))

"""# Step 13: Zip all the files"""

#downloading all the files

shutil.copy(__file__, f"{PROJECT_DIR}/reviews_nlp_project.py")
shutil.make_archive("nlp_project", "zip", PROJECT_DIR)
print("Created nlp_project.zip")

