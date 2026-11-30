# Traditional NLP Sentiment Analysis (TF-IDF + Logistic Regression)

A classical Natural Language Processing (NLP) project that builds, evaluates, and deploys a **TF-IDF + Logistic Regression** classifier to predict movie review sentiment on the Stanford IMDb dataset.

This project serves as the baseline to contrast against the **Transformer-based (DistilBERT)** deep learning project.

---

## 1. Project Features

- Uses the official **Stanford IMDb movie reviews dataset** (25,000 train / 25,000 test reviews).
- **Rule-based NLP preprocessing:**
  - Strips HTML markup (`<br />` tags).
  - Normalizes text and eliminates punctuation/digits.
  - Removes non-essential stopwords while strictly **preserving sentiment-bearing negations** (`not`, `no`, `nor`, `never`, `cannot`, etc.).
  - Applies **Porter Stemming** to condense morphological variants.
- Extracts unigram and bigram features using **TF-IDF Vectorization** (25,000 top features with sublinear term frequency scaling).
- Trains an optimized **Logistic Regression** classifier with L-BFGS solver.
- Comprehensive evaluation: Accuracy, Precision, Recall, F1-score, Log-Loss, and Confusion Matrix.
- Multiple execution modes: Training, Evaluation, Single text prediction, and an Interactive terminal prompt.
- Saves model weights (`sentiment_model.pkl`), vectorizer (`tfidf_vectorizer.pkl`), and metrics (`evaluation_results.json`).

---

## 2. Model & Dataset

### Algorithm Architecture
- **Feature Extraction:** TF-IDF (`TfidfVectorizer` with `ngram_range=(1, 2)` and `sublinear_tf=True`)
- **Classifier:** Logistic Regression with `C=1.0`, `max_iter=1000`
- **Output:** Calibrated probabilities via Softmax / Sigmoid function

### Dataset
- **IMDb Dataset:** 50,000 polar movie reviews from Hugging Face Datasets (`stanfordnlp/imdb`).
- Balanced 50/50 split between positive and negative reviews.
- Label `0`: Negative
- Label `1`: Positive

---

## 3. Project Structure

```text
traditional_sentiment_analysis/
├── sentiment_analysis.py       # Main training, evaluation, and inference script
├── download_dataset.py         # Utility to cache NLTK and IMDb datasets
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
├── confusion_matrix.png        # Generated confusion matrix plot
└── traditional_model/          # Saved model artifacts
    ├── sentiment_model.pkl     # Serialized Logistic Regression model
    ├── tfidf_vectorizer.pkl    # Serialized TF-IDF vectorizer
    ├── evaluation_results.json # Quantitative test metrics
    └── confusion_matrix.png    # High-res confusion matrix
```

---

## 4. Requirements & Installation

- Python 3.9+
- Works fast on standard CPU hardware (no GPU required, trains in ~1-2 minutes).

### Step 1: Create and activate virtual environment

**Windows:**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 2: Install dependencies

```bash
pip install -r requirements.txt
```

---

## 5. Usage

### A. Train the Model
```bash
python sentiment_analysis.py --mode train
```
This loads IMDb, preprocesses text, fits TF-IDF, trains Logistic Regression, evaluates on the 25k test set, and saves the artifacts to `traditional_model/`.

### B. Evaluate an Existing Model
```bash
python sentiment_analysis.py --mode evaluate
```

### C. Predict Sentiment for a Review
```bash
python sentiment_analysis.py --mode predict --text "The cinematography was stunning and the acting was top tier."
```
Example JSON output:
```json
{
  "text": "The cinematography was stunning and the acting was top tier.",
  "sentiment": "POSITIVE",
  "confidence_percent": 96.42,
  "probabilities": {
    "negative": 3.58,
    "positive": 96.42
  }
}
```

### D. Interactive Terminal Mode
```bash
python sentiment_analysis.py --mode interactive
```
Prompts you to type any review and gives immediate classification with confidence scores.

---

## 6. Performance & Comparison

| Metric | Classical (TF-IDF + Logistic Reg.) | Transformer (DistilBERT) |
|---|---:|---:|
| **Test Accuracy** | ~89.0% - 89.5% | ~92.5% - 93.5% |
| **Training Time** | ~1 - 2 minutes (CPU) | ~15 - 30 minutes (GPU) / ~2-3 hours (CPU) |
| **Inference Latency** | < 5 ms per review | ~30 - 60 ms per review |
| **Model Size** | ~400 KB (model) + 8 MB (vectorizer) | ~260 MB (neural network weights) |
| **Context Awareness** | Bag-of-Words / N-grams | Bidirectional Self-Attention |

---

## 7. Project Summary

This project demonstrates the strength, speed, and interpretability of traditional statistical NLP. By carefully preserving negations and leveraging n-gram TF-IDF representations, classical models can achieve near 90% accuracy on IMDb with virtually zero specialized compute requirements.
