# GTA VI Review Sentiment Classifier (NLP Semester Project)
Name: Haider Faraz
Multiclass text classification: Negative / Neutral / Positive.

- Dataset: GTA VI user reviews from Metacritic (PlayStation 5 and Xbox Series X), file reviews.csv
- Input column: review_text | Target: sentiment (made from score: 0-4 Negative, 5-6 Neutral, 7-10 Positive)
- Features: TF-IDF (unigrams + bigrams)
- Models compared: Multinomial Naive Bayes, Logistic Regression, Linear SVM
- Best model is selected by macro F1-score and saved as best_model.pkl with tfidf_vectorizer.pkl
- Full pipeline: reviews_nlp_project.py (python reviews_nlp_project.py reviews.csv). data/reviews_sample.csv is a 5,000 row sample of the cleaned data.

Run locally: pip install -r requirements.txt, then streamlit run app.py

Deployed app: (https://gta-6-nlp-xawllcrx9mgtzxrhkpfpue.streamlit.app/)
