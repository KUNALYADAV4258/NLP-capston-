"""
Benchmark & Comparison Script: Traditional vs. Transformer Sentiment Analysis.

Takes any input review and compares predictions, confidence percentages, and
inference times from both models side-by-side.

Usage:
    python compare_models.py --text "The visual effects were incredible, but the story was weak."
    python compare_models.py --interactive
"""

import argparse
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
TRAD_DIR = ROOT_DIR / "traditional_sentiment_analysis"
TRANS_DIR = ROOT_DIR / "transformer_sentiment_analysis"

# Add subdirectories to sys.path so we can import modules
sys.path.insert(0, str(TRAD_DIR))
sys.path.insert(0, str(TRANS_DIR))


def run_traditional_prediction(text: str):
    """Run inference with the traditional TF-IDF + Logistic Regression model."""
    try:
        import traditional_sentiment_analysis.sentiment_analysis as trad_module
    except ImportError:
        # Fallback when running directly from the directory
        import sentiment_analysis as trad_module

    start_time = time.perf_counter()
    result = trad_module.predict_sentiment(text)
    latency_ms = (time.perf_counter() - start_time) * 1000.0
    result["latency_ms"] = round(latency_ms, 2)
    return result


def run_transformer_prediction(text: str):
    """Run inference with the fine-tuned DistilBERT transformer model."""
    try:
        import transformer_sentiment_analysis.sentiment_analysis as trans_module
    except ImportError:
        import sentiment_analysis as trans_module

    start_time = time.perf_counter()
    result = trans_module.predict_sentiment(text)
    latency_ms = (time.perf_counter() - start_time) * 1000.0
    result["latency_ms"] = round(latency_ms, 2)
    return result


def compare(text: str):
    print("\n" + "=" * 70)
    print("                SENTIMENT ANALYSIS MODEL COMPARISON")
    print("=" * 70)
    print(f"Input Text: \"{text}\"\n")

    # 1. Traditional Model
    trad_status = "Available"
    trad_res = None
    trad_err = None
    try:
        trad_res = run_traditional_prediction(text)
    except Exception as e:
        trad_status = "Not Available"
        trad_err = str(e)

    # 2. Transformer Model
    trans_status = "Available"
    trans_res = None
    trans_err = None
    try:
        trans_res = run_transformer_prediction(text)
    except Exception as e:
        trans_status = "Not Available"
        trans_err = str(e)

    # Display comparison table
    print("-" * 70)
    print(f"{'Metric / Attribute':<25} | {'Classical (TF-IDF + LogReg)':<20} | {'Transformer (DistilBERT)':<20}")
    print("-" * 70)

    if trad_res:
        t_sent = f"{trad_res['sentiment']} ({trad_res['confidence_percent']}%)"
        t_lat = f"{trad_res['latency_ms']} ms"
        t_probs = f"Pos: {trad_res['probabilities']['positive']}% / Neg: {trad_res['probabilities']['negative']}%"
    else:
        t_sent = "Needs Training"
        t_lat = "N/A"
        t_probs = "N/A"

    if trans_res:
        tr_sent = f"{trans_res['sentiment']} ({trans_res['confidence_percent']}%)"
        tr_lat = f"{trans_res['latency_ms']} ms"
        tr_probs = f"Pos: {trans_res['probabilities']['positive']}% / Neg: {trans_res['probabilities']['negative']}%"
    else:
        tr_sent = "Needs Training"
        tr_lat = "N/A"
        tr_probs = "N/A"

    print(f"{'Prediction (Confidence)':<25} | {t_sent:<20} | {tr_sent:<20}")
    print(f"{'Probabilities':<25} | {t_probs:<20} | {tr_probs:<20}")
    print(f"{'Inference Latency':<25} | {t_lat:<20} | {tr_lat:<20}")
    print("-" * 70)

    if not trad_res:
        print(f"\n[Classical Model Note]: {trad_err}")
        print(" -> Train it via: cd traditional_sentiment_analysis && python sentiment_analysis.py --mode train")

    if not trans_res:
        print(f"\n[Transformer Model Note]: {trans_err}")
        print(" -> Train it via: cd transformer_sentiment_analysis && python sentiment_analysis.py --mode train")

    print("=" * 70 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Side-by-side comparison of Classical vs Transformer sentiment analysis."
    )
    parser.add_argument(
        "--text",
        type=str,
        default="",
        help="Text string to compare across both models.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Run interactive prompt to test multiple sentences.",
    )
    args = parser.parse_args()

    if args.interactive:
        print("\nInteractive Comparison Mode. Type 'exit' to quit.")
        while True:
            try:
                line = input("\nEnter text to analyze: ").strip()
            except (KeyboardInterrupt, EOFError):
                break
            if not line:
                continue
            if line.lower() in ("exit", "quit"):
                break
            compare(line)
    elif args.text.strip():
        compare(args.text.strip())
    else:
        # Default test sentence
        sample = "The movie had phenomenal acting and cinematography, but the pacing felt a bit sluggish in the middle."
        print("No --text provided. Running demonstration with sample sentence:")
        compare(sample)


if __name__ == "__main__":
    main()
