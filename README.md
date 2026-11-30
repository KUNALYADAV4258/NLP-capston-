# Natural Language Processing (NLP): Traditional vs. Transformer Sentiment Analysis

A comparative Natural Language Processing project contrasting **classical Machine Learning (TF-IDF + Logistic Regression)** with **modern Deep Learning (DistilBERT Transformer Transfer Learning)** for binary sentiment classification on the Stanford IMDb benchmark.

---

## 1. Project Organization

```text
nlp project/
├── traditional_sentiment_analysis/     # Project 1: Classical NLP (Without Transformer)
│   ├── sentiment_analysis.py          # TF-IDF + Logistic Regression pipeline
│   ├── download_dataset.py            # Dataset & NLTK caching helper
│   ├── requirements.txt               # Dependencies for classical pipeline
│   ├── README.md                      # Detailed classical project documentation
│   └── traditional_model/             # Saved model (.pkl) & evaluation results (.json)
│
├── transformer_sentiment_analysis/     # Project 2: Deep Learning (With Transformer)
│   ├── sentiment_analysis.py          # DistilBERT fine-tuning script (PyTorch)
│   ├── requirements.txt               # Dependencies for transformer pipeline
│   ├── README.md                      # Detailed transformer project documentation
│   └── sentiment_transformer/         # Saved model checkpoints & results (.json)
│
├── compare_models.py                  # Side-by-side benchmark & inference comparison script
└── README.md                          # Main project guide (this file)
```

---

## 2. Comparative Analysis

| Dimension | Classical NLP (Without Transformer) | Deep Learning (With Transformer) |
| :--- | :--- | :--- |
| **Model** | **Logistic Regression** (`sklearn`) | **DistilBERT** (`distilbert-base-uncased`) |
| **Text Representation** | **TF-IDF Vectorizer** (N-grams, top 25k features) | **Contextual Subword Embeddings** (WordPiece) |
| **Context Understanding** | Surface lexical frequency & localized n-grams | Bidirectional multi-head self-attention |
| **Preprocessing Required** | HTML stripping, tokenization, stopword filtering, stemming | Minimal (whitespace normalization only) |
| **Compute / Training** | CPU (~1–2 minutes on any PC) | GPU (~15–30 minutes on NVIDIA RTX 4050 / Colab T4) |
| **Inference Latency** | **Ultra-fast (< 5 ms / review)** | Moderate (~30–60 ms / review) |
| **Expected Accuracy** | **~89.0% – 89.5%** on IMDb test set | **~92.5% – 93.5%** on IMDb test set |
| **Handling of Nuance** | Struggles with sarcasm, double negatives, long-range context | Robust at resolving ambiguous syntax and negations |

---

## 3. Quick Start

### Option A: Traditional Model (No GPU Required)
```powershell
cd traditional_sentiment_analysis
pip install -r requirements.txt

# 1. Train model on IMDb
python sentiment_analysis.py --mode train

# 2. Predict custom text
python sentiment_analysis.py --mode predict --text "An absolute masterpiece with stellar performances."

# 3. Interactive prompt
python sentiment_analysis.py --mode interactive
```

### Option B: Transformer Model (GPU Recommended)
```powershell
cd transformer_sentiment_analysis
pip install -r requirements.txt

# 1. Fine-tune DistilBERT
python sentiment_analysis.py --mode train --epochs 3

# 2. Predict custom text
python sentiment_analysis.py --mode predict --text "An absolute masterpiece with stellar performances."
```

### Option C: Side-by-Side Comparison
From the root folder, run:
```powershell
python compare_models.py --text "The visual effects were astonishing, but the script felt flat."
```
Or start the interactive side-by-side tester:
```powershell
python compare_models.py --interactive
```

---

## 4. Key Takeaways & Trade-offs

1. **When to use Classical (TF-IDF):**
   - Resource-constrained environments (low RAM, no GPU, serverless microservices).
   - Real-time applications requiring sub-10ms response times.
   - When 89% accuracy is sufficient and interpretability (top weighted words) is essential.

2. **When to use Transformers (DistilBERT):**
   - When squeezing out the highest possible accuracy and nuance matter.
   - For complex, lengthy texts where syntax and relational context alter word meaning.
   - When transfer learning from vast pre-training corpora is needed.
