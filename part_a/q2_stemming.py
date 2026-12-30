# =============================================================================
# CT107-3-3-TXSA  |  Group Assignment  |  Part A  |  Q2
# Topic  : Word Stemming – Regex vs Porter vs Lancaster
# Dataset: Data_1.txt
# =============================================================================

import sys
sys.stdout.reconfigure(encoding='utf-8')

import nltk
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, LancasterStemmer, RegexpStemmer

nltk.download('punkt',     quiet=True)
nltk.download('punkt_tab', quiet=True)

# ---------------------------------------------------------------------------
# Load and tokenise Data_1.txt
# ---------------------------------------------------------------------------
with open('Data_1.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# Keep only alphabetic tokens (removes punctuation and numbers)
# and convert to lower case for consistent stemming
tokens = word_tokenize(text)
words  = [w.lower() for w in tokens if w.isalpha()]

print("=" * 70)
print("ORIGINAL TOKENS (lower-cased, alphabetic only)")
print("=" * 70)
print(words)
print(f"\nTotal words: {len(words)}")


# ---------------------------------------------------------------------------
# Q2.1 – Importance of Stemming in Text Analytics
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("Q2.1  –  Importance of Stemming")
print("=" * 70)
print("""
  Stemming reduces inflected or derived words to their common base form,
  called the stem.  For example, 'classification', 'classified', and
  'classifying' all reduce to 'classif'.

  Benefits:
  1. Vocabulary Reduction – fewer unique terms means smaller feature
     spaces, which speeds up model training and reduces memory usage.
  2. Improved Recall – a search or classifier that recognises 'classif'
     will match all its inflections, improving coverage.
  3. Consistency – normalising words avoids treating the same concept
     as multiple separate features.
  4. Better Generalisation – models trained on stemmed text tend to
     generalise more robustly to unseen variations of the same word.
""")


# ---------------------------------------------------------------------------
# Q2.2 – Stemming with three stemmers
# ---------------------------------------------------------------------------

# Regex stemmer: strips the listed suffixes when the remaining stem
# is at least 4 characters long (min=4 prevents over-stemming short words)
regex_stemmer    = RegexpStemmer('ing$|s$|e$|able$', min=4)

porter_stemmer   = PorterStemmer()    # rule-based, moderate aggressiveness
lancaster_stemmer = LancasterStemmer()  # most aggressive, iterative rules

stems_regex    = [regex_stemmer.stem(w)     for w in words]
stems_porter   = [porter_stemmer.stem(w)    for w in words]
stems_lancaster = [lancaster_stemmer.stem(w) for w in words]

print("=" * 70)
print("Q2.2  –  Stemming Output")
print("=" * 70)

print("\n--- Regex Stemmer ---")
print(stems_regex)

print("\n--- Porter Stemmer ---")
print(stems_porter)

print("\n--- Lancaster Stemmer ---")
print(stems_lancaster)

# ---------------------------------------------------------------------------
# Side-by-side comparison table for selected words
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("Side-by-side comparison (selected words)")
print("=" * 70)
print(f"{'Original':<20} {'Regex':<20} {'Porter':<20} {'Lancaster':<20}")
print("-" * 80)
for orig, reg, por, lan in zip(words, stems_regex, stems_porter, stems_lancaster):
    print(f"{orig:<20} {reg:<20} {por:<20} {lan:<20}")


# ---------------------------------------------------------------------------
# Q2.3 – Differences among the three stemmers
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("Q2.3  –  Differences Among the Three Stemmers")
print("=" * 70)
print("""
  Regex Stemmer
  - Uses a manually defined list of suffixes ('ing', 's', 'e', 'able').
  - Only removes the FIRST matching suffix in a single pass.
  - Very predictable and transparent, but limited in coverage.
  - Example: 'classifying' -> 'classify' (strips 'ing'), but
    'assigned' -> 'assigned' (no matching suffix).

  Porter Stemmer
  - Applies a fixed sequence of rule-based reduction steps.
  - Moderately aggressive: produces readable, though sometimes
    imprecise, stems (e.g. 'classification' -> 'classif').
  - Widely used in information retrieval; good balance between
    over-stemming and under-stemming.

  Lancaster Stemmer
  - Uses a large iterative rule table and continues stemming until
    no more rules apply.
  - Most aggressive of the three; can produce very short, unreadable
    stems (e.g. 'interesting' -> 'interest' or shorter).
  - Risk of over-stemming: different words may collapse to the same
    stem, losing important distinctions.
  - Best when maximum recall is more important than readability.

  Summary:
  Regex < Porter < Lancaster in terms of aggressiveness.
  For general text analytics, Porter is usually the recommended choice
  as it balances precision and recall effectively.
""")