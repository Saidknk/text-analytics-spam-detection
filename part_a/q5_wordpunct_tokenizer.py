# =============================================================================
# CT107-3-3-TXSA  |  Individual Component  |  Q5
# Topic     : Alternative Tokenization Approach - NLTK WordPunctTokenizer
# Dataset   : Data_1.txt (same file used by the group's Q1)
# =============================================================================

import nltk
from nltk.tokenize import word_tokenize, WordPunctTokenizer

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

# ---------------------------------------------------------------------------
# Load the same text file used in the group's Q1
# ---------------------------------------------------------------------------
with open('Data_1.txt', 'r', encoding='utf-8') as file:
    text = file.read()

print("Original Text:")
print(text)

# ---------------------------------------------------------------------------
# Alternative Tokenization: NLTK WordPunctTokenizer
# ---------------------------------------------------------------------------
# WordPunctTokenizer splits text into alphabetic and non-alphabetic
# (punctuation) sequences using the regex pattern \w+|[^\w\s]+.
# Unlike word_tokenize, it always treats punctuation marks - including
# internal ones such as hyphens - as their own separate tokens.
wpt = WordPunctTokenizer()
tokens_wpt = wpt.tokenize(text)

print("\nWordPunctTokenizer Tokenization:")
print(tokens_wpt)
print("\nNumber of WordPunctTokenizer Tokens:")
print(len(tokens_wpt))

# --- Group's NLTK approach (for comparison) ---
tokens_nltk = word_tokenize(text)
print("\nNLTK word_tokenize (Q1, for comparison):")
print(tokens_nltk)
print("\nNumber of NLTK Tokens:")
print(len(tokens_nltk))

# --- Direct comparison ---
print("\nTokens in WordPunctTokenizer but not in NLTK word_tokenize:")
print(set(tokens_wpt) - set(tokens_nltk))

print("\nTokens in NLTK word_tokenize but not in WordPunctTokenizer:")
print(set(tokens_nltk) - set(tokens_wpt))
