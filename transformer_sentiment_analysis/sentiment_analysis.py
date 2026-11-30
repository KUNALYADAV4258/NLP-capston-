"""
Transformer-Based Sentiment Analysis using Hugging Face DistilBERT.

Train:
    python sentiment_analysis.py --mode train --epochs 3

Evaluate:
    python sentiment_analysis.py --mode evaluate

Predict:
    python sentiment_analysis.py --mode predict --text "The movie was excellent!"

The IMDb dataset is downloaded automatically from Hugging Face Datasets.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)
from torch.optim import AdamW
from tqdm.auto import tqdm


MODEL_NAME = "distilbert/distilbert-base-uncased"
OUTPUT_DIR = Path("sentiment_transformer")
MAX_LENGTH = 256
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
SEED = 42
LABEL_NAMES = ["NEGATIVE", "POSITIVE"]


def set_seed(seed: int = SEED) -> None:
    """Set random seeds for more reproducible experiments."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Use CUDA when available; otherwise use CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_and_prepare_data(tokenizer):
    """Load IMDb and create tokenized train, validation, and test splits."""
    print("Downloading/loading IMDb dataset...")
    dataset = load_dataset("stanfordnlp/imdb")

    split = dataset["train"].train_test_split(
        test_size=0.1,
        seed=SEED,
        stratify_by_column="label",
    )

    def tokenize_batch(batch):
        # Keep negation and sentiment-bearing words; only normalize whitespace.
        texts = [" ".join(text.split()) for text in batch["text"]]
        return tokenizer(
            texts,
            truncation=True,
            max_length=MAX_LENGTH,
        )

    train_data = split["train"].map(tokenize_batch, batched=True)
    val_data = split["test"].map(tokenize_batch, batched=True)
    test_data = dataset["test"].map(tokenize_batch, batched=True)

    # Rename labels for the Hugging Face PyTorch model interface.
    train_data = train_data.rename_column("label", "labels")
    val_data = val_data.rename_column("label", "labels")
    test_data = test_data.rename_column("label", "labels")

    for data in (train_data, val_data, test_data):
        data.set_format(
            type="torch",
            columns=["input_ids", "attention_mask", "labels"],
        )

    return train_data, val_data, test_data


def build_model_and_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        id2label={0: "NEGATIVE", 1: "POSITIVE"},
        label2id={"NEGATIVE": 0, "POSITIVE": 1},
    )
    return model, tokenizer


def make_loaders(train_data, val_data, test_data, tokenizer):
    collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        return_tensors="pt",
    )
    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collator,
    )
    val_loader = DataLoader(
        val_data,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collator,
    )
    test_loader = DataLoader(
        test_data,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collator,
    )
    return train_loader, val_loader, test_loader


def evaluate(model, loader, device):
    """Return labels, predictions, and mean loss for a data loader."""
    model.eval()
    all_labels, all_predictions = [], []
    total_loss = 0.0

    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating", leave=False):
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs = model(**batch)
            total_loss += outputs.loss.item()

            predictions = torch.argmax(outputs.logits, dim=1)
            all_predictions.extend(predictions.cpu().tolist())
            all_labels.extend(batch["labels"].cpu().tolist())

    mean_loss = total_loss / max(len(loader), 1)
    return all_labels, all_predictions, mean_loss


def train_model(args):
    set_seed()
    device = get_device()
    print(f"Using device: {device}")

    model, tokenizer = build_model_and_tokenizer()
    train_data, val_data, test_data = load_and_prepare_data(tokenizer)
    train_loader, val_loader, test_loader = make_loaders(
        train_data, val_data, test_data, tokenizer
    )

    model.to(device)
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)

    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )

    best_val_accuracy = -1.0
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{args.epochs}",
        )

        for batch in progress:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)

            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            running_loss += loss.item()
            progress.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = running_loss / max(len(train_loader), 1)
        y_true, y_pred, val_loss = evaluate(model, val_loader, device)
        val_accuracy = accuracy_score(y_true, y_pred)

        print(
            f"\nEpoch {epoch + 1}: "
            f"train_loss={train_loss:.4f}, "
            f"val_loss={val_loss:.4f}, "
            f"val_accuracy={val_accuracy:.4f}"
        )

        # Save the best validation checkpoint.
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            model.save_pretrained(OUTPUT_DIR)
            tokenizer.save_pretrained(OUTPUT_DIR)
            print(f"Saved best model to: {OUTPUT_DIR.resolve()}")

    print("\nEvaluating best saved model on the held-out test set...")
    best_model = AutoModelForSequenceClassification.from_pretrained(OUTPUT_DIR)
    best_model.to(device)

    y_true, y_pred, test_loss = evaluate(best_model, test_loader, device)
    accuracy = accuracy_score(y_true, y_pred)
    report = classification_report(
        y_true,
        y_pred,
        target_names=LABEL_NAMES,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred).tolist()

    results = {
        "test_loss": test_loss,
        "accuracy": accuracy,
        "classification_report": report,
        "confusion_matrix": matrix,
    }

    with open(OUTPUT_DIR / "evaluation_results.json", "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    print(f"\nTest loss: {test_loss:.4f}")
    print(f"Test accuracy: {accuracy:.4f}")
    print("\nClassification report:")
    print(
        classification_report(
            y_true,
            y_pred,
            target_names=LABEL_NAMES,
            zero_division=0,
        )
    )
    print("Confusion matrix:")
    print(np.array(matrix))
    print(f"\nModel and results saved in: {OUTPUT_DIR.resolve()}")


def evaluate_saved_model():
    if not OUTPUT_DIR.exists():
        raise FileNotFoundError(
            f"Model folder '{OUTPUT_DIR}' not found. Train the model first."
        )

    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained(OUTPUT_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(OUTPUT_DIR)
    model.to(device)

    dataset = load_dataset("stanfordnlp/imdb")
    test_data = dataset["test"]

    def tokenize_batch(batch):
        texts = [" ".join(text.split()) for text in batch["text"]]
        return tokenizer(texts, truncation=True, max_length=MAX_LENGTH)

    test_data = test_data.map(tokenize_batch, batched=True)
    test_data = test_data.rename_column("label", "labels")
    test_data.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "labels"],
    )
    collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")
    loader = DataLoader(test_data, batch_size=BATCH_SIZE, collate_fn=collator)

    y_true, y_pred, loss = evaluate(model, loader, device)
    print(f"Test loss: {loss:.4f}")
    print(f"Test accuracy: {accuracy_score(y_true, y_pred):.4f}")
    print(classification_report(
        y_true, y_pred, target_names=LABEL_NAMES, zero_division=0
    ))
    print("Confusion matrix:")
    print(confusion_matrix(y_true, y_pred))


def predict_sentiment(text: str):
    if not OUTPUT_DIR.exists():
        raise FileNotFoundError(
            f"Model folder '{OUTPUT_DIR}' not found. Train the model first."
        )

    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained(OUTPUT_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(OUTPUT_DIR)
    model.to(device)
    model.eval()

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH,
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits
        probabilities = torch.softmax(logits, dim=1)[0]

    predicted_id = int(torch.argmax(probabilities).item())
    return {
        "text": text,
        "sentiment": LABEL_NAMES[predicted_id],
        "confidence_percent": round(float(probabilities[predicted_id]) * 100, 2),
        "probabilities": {
            "negative": round(float(probabilities[0]) * 100, 2),
            "positive": round(float(probabilities[1]) * 100, 2),
        },
    }


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune DistilBERT for IMDb sentiment analysis."
    )
    parser.add_argument(
        "--mode",
        choices=["train", "evaluate", "predict"],
        default="train",
        help="Choose training, evaluation, or prediction mode.",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument(
        "--text",
        type=str,
        default="",
        help="Text to classify when --mode predict is selected.",
    )
    args = parser.parse_args()

    if args.epochs < 1:
        parser.error("--epochs must be at least 1")

    if args.mode == "train":
        train_model(args)
    elif args.mode == "evaluate":
        evaluate_saved_model()
    elif args.mode == "predict":
        if not args.text.strip():
            parser.error("Provide text with --text when using predict mode.")
        result = predict_sentiment(args.text)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
