# Transformer-Based Sentiment Analysis

An intermediate-level Natural Language Processing (NLP) project that fine-tunes **DistilBERT** using the **Hugging Face Transformers** ecosystem to classify IMDb movie reviews as positive or negative.

## 1. Project features

- Downloads the IMDb dataset automatically.
- Creates a stratified training/validation split from the official training set.
- Tokenizes text with the pretrained DistilBERT tokenizer.
- Fine-tunes `distilbert/distilbert-base-uncased` for binary classification.
- Tracks validation accuracy and saves the best checkpoint.
- Evaluates the best model on the held-out IMDb test set.
- Reports accuracy, precision, recall, F1-score, and a confusion matrix.
- Predicts sentiment and class probabilities for new text.

## 2. Model and dataset

### Model

**DistilBERT** is a smaller, faster Transformer encoder distilled from BERT. The project loads its pretrained weights and adds a two-class sequence-classification head.

### Dataset

The project uses the IMDb movie review dataset from Hugging Face:

- 25,000 training reviews in the original training split.
- 25,000 test reviews.
- Balanced positive and negative labels.
- Label `0`: Negative.
- Label `1`: Positive.

The original training split is divided into:
- 90% training data.
- 10% validation data.

The official test split is kept separate until final evaluation.

Dataset page: https://huggingface.co/datasets/stanfordnlp/imdb

## 3. Project structure

```text
transformer_sentiment_analysis/
├── sentiment_analysis.py
├── requirements.txt
├── README.md
└── sentiment_transformer/       # Created after training
    ├── config.json
    ├── model.safetensors
    ├── tokenizer.json
    ├── tokenizer_config.json
    ├── vocab.txt
    └── evaluation_results.json
```

## 4. Requirements

- Python 3.9 or newer.
- Internet connection for downloading the dataset and pretrained model.
- 8 GB RAM is a practical starting point.
- NVIDIA GPU is recommended for faster training, but CPU training is supported and will be slower.

## 5. Installation

### Step 1: Create and activate a virtual environment

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 2: Install dependencies

```bash
pip install -r requirements.txt
```

For GPU training, install the PyTorch build appropriate for your CUDA version by following the official selector:
https://pytorch.org/get-started/locally/

## 6. Run the project

### Train the model

```bash
python sentiment_analysis.py --mode train --epochs 3
```

Training will:
1. Download/load IMDb.
2. Tokenize the reviews.
3. Fine-tune DistilBERT.
4. Evaluate after each epoch on the validation split.
5. Save the checkpoint with the best validation accuracy.
6. Evaluate that checkpoint on the official test split.

The model and evaluation results are saved to `sentiment_transformer/`.

### Evaluate an already trained model

```bash
python sentiment_analysis.py --mode evaluate
```

### Predict sentiment for new text

```bash
python sentiment_analysis.py --mode predict --text "This movie was brilliant and entertaining."
```

Example output format:

```json
{
  "text": "This movie was brilliant and entertaining.",
  "sentiment": "POSITIVE",
  "confidence_percent": 98.0,
  "probabilities": {
    "negative": 2.0,
    "positive": 98.0
  }
}
```

The numbers above are illustrative. Actual probabilities depend on the trained checkpoint and input.

## 7. Training configuration

Default settings in `sentiment_analysis.py`:

| Parameter | Value |
|---|---:|
| Pretrained model | DistilBERT base uncased |
| Maximum sequence length | 256 tokens |
| Batch size | 16 |
| Learning rate | 0.00002 |
| Epochs | 3 |
| Optimizer | AdamW |
| Scheduler | Linear warmup/decay |
| Loss | Cross-entropy |
| Classes | 2 |

You can change these settings near the top of the Python file.

## 8. Evaluation metrics

The test evaluation reports:

- **Accuracy:** fraction of all predictions that are correct.
- **Precision:** fraction of predicted positives that are truly positive (per class).
- **Recall:** fraction of actual positives identified (per class).
- **F1-score:** harmonic mean of precision and recall.
- **Confusion matrix:** counts of correct and incorrect predictions for each class.

No accuracy is hard-coded. Use the metrics printed by your own training run and stored in `sentiment_transformer/evaluation_results.json`.

## 9. Run on Google Colab

1. Open https://colab.research.google.com/.
2. Upload `sentiment_analysis.py` and `requirements.txt`, or clone your project repository.
3. Select **Runtime → Change runtime type → T4 GPU** if available.
4. Install dependencies:

   ```python
   !pip install -r requirements.txt
   ```

5. Start training:

   ```python
   !python sentiment_analysis.py --mode train --epochs 3
   ```

6. Predict:

   ```python
   !python sentiment_analysis.py --mode predict --text "I loved this film."
   ```

If you want to keep the trained model after the Colab session ends, download the `sentiment_transformer` folder or save it to Google Drive.

## 10. Notes and limitations

- The model is trained on movie reviews, so its performance may be lower on domains such as product reviews, news, sarcasm, or short social-media posts.
- The confidence score is the model's softmax probability; it is not a guarantee that the prediction is correct.
- The first run requires internet access and downloads the dataset and pretrained model.
- Training time depends on hardware, batch size, and available memory.
- If GPU memory is insufficient, reduce `BATCH_SIZE` to `8` or `4` and/or reduce `MAX_LENGTH`.

## 11. Useful references

- Hugging Face Transformers: https://huggingface.co/docs/transformers/
- Sequence classification guide: https://huggingface.co/docs/transformers/tasks/sequence_classification
- DistilBERT model: https://huggingface.co/distilbert/distilbert-base-uncased
- IMDb dataset: https://huggingface.co/datasets/stanfordnlp/imdb
- PyTorch installation: https://pytorch.org/get-started/locally/

## 12. Project summary

This project demonstrates transfer learning for NLP. Instead of training a Transformer from scratch, it fine-tunes pretrained DistilBERT on labeled IMDb reviews and uses the resulting classifier to predict positive or negative sentiment.

**Author:** Add your name here  
**Project:** Transformer-Based Sentiment Analysis  
**Framework:** Hugging Face Transformers + PyTorch
