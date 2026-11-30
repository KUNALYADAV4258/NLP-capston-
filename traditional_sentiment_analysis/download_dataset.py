"""
Helper script to download required NLTK resources and verify IMDb dataset availability.
"""
import nltk
from datasets import load_dataset

print("Downloading NLTK stopwords and punkt tokenizers...")
nltk.download('stopwords')
nltk.download('punkt')

print("\nVerifying Stanford IMDb dataset download from Hugging Face...")
dataset = load_dataset("stanfordnlp/imdb")
print(f"IMDb dataset ready! Train samples: {len(dataset['train']):,}, Test samples: {len(dataset['test']):,}")
