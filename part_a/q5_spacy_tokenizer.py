import sys
import spacy
import nltk
from nltk.tokenize import word_tokenize

# Force UTF-8 stdout so printing any non-cp1256 character (smart quotes,
# dashes, etc.) never crashes with UnicodeEncodeError on Windows terminals.
sys.stdout.reconfigure(encoding='utf-8')

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

# Blank English pipeline - tokenizer only, no trained model needed
nlp = spacy.blank("en")

# Read the same text file used in the group's Q1
with open('Data_1.txt', 'r', encoding='utf-8') as file:
    text = file.read()

# --- Alternative Tokenization: spaCy ---
doc = nlp(text)
tokens_spacy = [token.text for token in doc]

print("spaCy Tokenization (raw):")
print(tokens_spacy)
print("\nNumber of spaCy Tokens (raw):")
print(len(tokens_spacy))

# Excluding whitespace tokens (e.g. the newline character)
tokens_spacy_clean = [token.text for token in doc if not token.is_space]
print("\nspaCy Tokenization (excluding whitespace tokens):")
print(tokens_spacy_clean)
print("\nNumber of spaCy Tokens (excluding whitespace tokens):")
print(len(tokens_spacy_clean))

# --- Group's NLTK approach (for comparison) ---
tokens_nltk = word_tokenize(text)
print("\nNLTK Tokenization (Q1, for comparison):")
print(tokens_nltk)
print("\nNumber of NLTK Tokens:")
print(len(tokens_nltk))

# --- Direct comparison ---
print("\nTokens in spaCy but not in NLTK:")
print(set(tokens_spacy) - set(tokens_nltk))

print("\nTokens in NLTK but not in spaCy:")
print(set(tokens_nltk) - set(tokens_spacy))