"""
Traditional NLP Sentiment Analysis using TF-IDF and Logistic Regression.

Trained on the Stanford IMDb dataset to provide a direct baseline comparison
against modern Transformer-based architectures (e.g., DistilBERT).

Usage:
    Train model:
        python sentiment_analysis.py --mode train

    Evaluate saved model:
        python sentiment_analysis.py --mode evaluate

    Predict text:
        python sentiment_analysis.py --mode predict --text "The movie was brilliant and thrilling!"

    Interactive CLI:
        python sentiment_analysis.py --mode interactive
"""

import argparse
import json
import os
import re
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    log_loss,
)

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# -----------------------------
# Configuration & Constants
# -----------------------------
MODEL_DIR = Path("traditional_model")
MODEL_FILE = MODEL_DIR / "sentiment_model.pkl"
VECTORIZER_FILE = MODEL_DIR / "tfidf_vectorizer.pkl"
RESULTS_FILE = MODEL_DIR / "evaluation_results.json"
CONFUSION_MATRIX_FILE = MODEL_DIR / "confusion_matrix.png"

# Also maintain root-level paths for backward compatibility
LEGACY_MODEL_FILE = Path("sentiment_model.pkl")
LEGACY_VECTORIZER_FILE = Path("tfidf_vectorizer.pkl")
LEGACY_CM_FILE = Path("confusion_matrix.png")

LABEL_NAMES = ["NEGATIVE", "POSITIVE"]
SEED = 42

# Ensure required NLTK resources are downloaded
try:
    _stopwords = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords", quiet=True)
    _stopwords = set(stopwords.words("english"))

# Retain sentiment-critical negation tokens in stopwords
NEGATION_WORDS = {"not", "no", "nor", "neither", "never", "cannot", "hardly", "barely"}
_stopwords = _stopwords - NEGATION_WORDS

stemmer = PorterStemmer()


def preprocess_text(text: str) -> str:
    """Clean and preprocess raw text for classical NLP:
    - Strips HTML tags (frequent in IMDb reviews)
    - Lowercases text
    - Replaces non-alphabet characters with whitespace
    - Tokenizes and removes non-negation stopwords
    - Applies Porter stemming
    """
    # Remove HTML break tags / markup
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.lower()
    # Retain only letters and whitespace
    text = re.sub(r"[^a-z\s]", " ", text)

    words = text.split()
    cleaned_words = [
        stemmer.stem(w) for w in words if w not in _stopwords and len(w) > 1
    ]
    return " ".join(cleaned_words)


def load_imdb_data():
    """Load the official Stanford IMDb movie reviews dataset from Hugging Face."""
    print("Downloading / loading Stanford IMDb dataset...")
    dataset = load_dataset("stanfordnlp/imdb")

    train_reviews = dataset["train"]["text"]
    train_labels = dataset["train"]["label"]

    test_reviews = dataset["test"]["text"]
    test_labels = dataset["test"]["label"]

    print(f"Loaded {len(train_reviews):,} training reviews and {len(test_reviews):,} test reviews.")
    return train_reviews, train_labels, test_reviews, test_labels


def train_traditional_model():
    """Train TF-IDF Vectorizer + Logistic Regression on IMDb reviews and evaluate."""
    print("=" * 60)
    print("Training Traditional NLP Sentiment Analysis Pipeline")
    print("=" * 60)

    train_texts, y_train, test_texts, y_test = load_imdb_data()

    print("\n[1/4] Preprocessing training texts...")
    cleaned_train = [preprocess_text(t) for t in train_texts]

    print("[2/4] Preprocessing test texts...")
    cleaned_test = [preprocess_text(t) for t in test_texts]

    print("\n[3/4] Fitting TF-IDF Vectorizer (max_features=25,000, ngrams=(1,2))...")
    tfidf = TfidfVectorizer(
        max_features=25000,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    X_train = tfidf.fit_transform(cleaned_train)
    X_test = tfidf.transform(cleaned_test)
    print(f"TF-IDF feature matrix shape: {X_train.shape}")

    print("\n[4/4] Fitting Logistic Regression classifier...")
    model = LogisticRegression(
        C=1.0,
        max_iter=1000,
        random_state=SEED,
        solver="lbfgs",
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    print("\nEvaluating on official test set...")
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)

    accuracy = float(accuracy_score(y_test, y_pred))
    test_loss = float(log_loss(y_test, y_prob))
    report = classification_report(
        y_test,
        y_pred,
        target_names=LABEL_NAMES,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_test, y_pred).tolist()

    print(f"\nTest Accuracy : {accuracy * 100:.2f}%")
    print(f"Test Log Loss : {test_loss:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=LABEL_NAMES, zero_division=0))

    # Save artifacts
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_FILE)
    joblib.dump(tfidf, VECTORIZER_FILE)
    # Also save to legacy paths in root for backward compatibility
    joblib.dump(model, LEGACY_MODEL_FILE)
    joblib.dump(tfidf, LEGACY_VECTORIZER_FILE)

    # Plot & save confusion matrix
    cm = np.array(matrix)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=LABEL_NAMES)
    disp.plot(ax=ax, cmap="Blues", values_format="d")
    plt.title("Traditional Model Confusion Matrix (IMDb Test Set)")
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_FILE, dpi=300)
    plt.savefig(LEGACY_CM_FILE, dpi=300)
    plt.close()

    results = {
        "model_type": "TF-IDF + Logistic Regression",
        "dataset": "stanfordnlp/imdb",
        "test_loss": test_loss,
        "accuracy": accuracy,
        "classification_report": report,
        "confusion_matrix": matrix,
    }

    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nModel and results saved in: {MODEL_DIR.resolve()}")
    print(f"Confusion matrix plot saved to: {CONFUSION_MATRIX_FILE.resolve()}")


def load_saved_model():
    """Load model and vectorizer from disk."""
    model_path = MODEL_FILE if MODEL_FILE.exists() else LEGACY_MODEL_FILE
    vec_path = VECTORIZER_FILE if VECTORIZER_FILE.exists() else LEGACY_VECTORIZER_FILE

    if not model_path.exists() or not vec_path.exists():
        raise FileNotFoundError(
            f"Saved model or vectorizer not found. Please train first: python sentiment_analysis.py --mode train"
        )

    model = joblib.load(model_path)
    tfidf = joblib.load(vec_path)
    return model, tfidf


def evaluate_saved_model():
    """Evaluate already saved model on IMDb test set."""
    model, tfidf = load_saved_model()
    _, _, test_texts, y_test = load_imdb_data()

    print("Preprocessing test reviews...")
    cleaned_test = [preprocess_text(t) for t in test_texts]
    X_test = tfidf.transform(cleaned_test)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)

    acc = accuracy_score(y_test, y_pred)
    loss = log_loss(y_test, y_prob)

    print(f"\nTest Accuracy : {acc * 100:.2f}%")
    print(f"Test Log Loss : {loss:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=LABEL_NAMES, zero_division=0))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))


def predict_sentiment(text: str) -> dict:
    """Predict sentiment and return probabilities formatted identically to the transformer output."""
    model, tfidf = load_saved_model()

    cleaned = preprocess_text(text)
    vector = tfidf.transform([cleaned])
    probabilities = model.predict_proba(vector)[0]
    predicted_id = int(np.argmax(probabilities))

    return {
        "text": text,
        "sentiment": LABEL_NAMES[predicted_id],
        "confidence_percent": round(float(probabilities[predicted_id]) * 100, 2),
        "probabilities": {
            "negative": round(float(probabilities[0]) * 100, 2),
            "positive": round(float(probabilities[1]) * 100, 2),
        },
    }


def run_interactive_loop():
    """Interactive CLI for testing movie reviews."""
    print("\n" + "=" * 40)
    print("    MOVIE REVIEW ANALYZER (Classical)")
    print("=" * 40)
    print("Enter a movie review below to predict its sentiment.")
    print("Type 'exit' or 'quit' to stop.\n")

    while True:
        try:
            review = input("\nEnter Movie Review: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break

        if not review:
            continue
        if review.lower() in ("exit", "quit"):
            print("Thank you for using the Movie Review Analyzer!")
            break

        result = predict_sentiment(review)
        sentiment = result["sentiment"]
        conf = result["confidence_percent"]

        print("\n--- Review Analysis Result ---")
        print(f"Sentiment  : {sentiment}")
        print(f"Confidence : {conf}%")
        print(
            f"Probabilities: Positive {result['probabilities']['positive']}%, "
            f"Negative {result['probabilities']['negative']}%"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Traditional NLP Sentiment Analysis using TF-IDF + Logistic Regression."
    )
    parser.add_argument(
        "--mode",
        choices=["train", "evaluate", "predict", "interactive"],
        default="interactive",
        help="Execution mode (default: interactive).",
    )
    parser.add_argument(
        "--text",
        type=str,
        default="",
        help="Text string to classify when using --mode predict.",
    )
    args = parser.parse_args()

    if args.mode == "train":
        train_traditional_model()
    elif args.mode == "evaluate":
        evaluate_saved_model()
    elif args.mode == "predict":
        if not args.text.strip():
            parser.error("Please supply text using --text when in predict mode.")
        res = predict_sentiment(args.text)
        print(json.dumps(res, indent=2))
    elif args.mode == "interactive":
        run_interactive_loop()


if __name__ == "__main__":
    main()
