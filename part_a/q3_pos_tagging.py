# =============================================================================
# CT107-3-3-TXSA  |  Group Assignment  |  Part A  |  Q3
# Topic  : POS Tagging & Syntactic Analysis (Parse Trees)
# Dataset: Data_2.txt
# =============================================================================

import nltk
from nltk.tokenize import word_tokenize
from nltk import pos_tag, RegexpParser
from textblob import TextBlob

nltk.download('punkt',        quiet=True)
nltk.download('punkt_tab',    quiet=True)
nltk.download('averaged_perceptron_tagger',     quiet=True)
nltk.download('averaged_perceptron_tagger_eng', quiet=True)

# ---------------------------------------------------------------------------
# Load Data_2.txt
# ---------------------------------------------------------------------------
with open('Data_2.txt', 'r', encoding='utf-8') as f:
    text = f.read().strip()

print("=" * 70)
print("SENTENCE")
print("=" * 70)
print(text)


# ---------------------------------------------------------------------------
# Q3.1 – POS Tagging using three methods
# ---------------------------------------------------------------------------

tokens = word_tokenize(text)

# --- (a) NLTK POS Tagger ---------------------------------------------------
# Uses the Averaged Perceptron Tagger trained on the Penn Treebank corpus.
nltk_tags = pos_tag(tokens)

print("\n" + "=" * 70)
print("Q3.1 (a)  –  NLTK POS Tagger")
print("=" * 70)
print(f"{'Token':<20} {'POS Tag':<10}")
print("-" * 30)
for word, tag in nltk_tags:
    print(f"{word:<20} {tag:<10}")

# --- (b) TextBlob POS Tagger -----------------------------------------------
# TextBlob uses a pattern-based tagger that applies lexical rules.
# It returns Penn Treebank tags like NLTK but uses a different algorithm.
blob = TextBlob(text)
textblob_tags = blob.tags

print("\n" + "=" * 70)
print("Q3.1 (b)  –  TextBlob POS Tagger")
print("=" * 70)
print(f"{'Token':<20} {'POS Tag':<10}")
print("-" * 30)
for word, tag in textblob_tags:
    print(f"{word:<20} {tag:<10}")

# --- (c) Regex POS Tagger --------------------------------------------------
# RegexpTagger applies user-defined regular expression patterns to assign tags.
# It is a simple fallback tagger; words that do not match any pattern receive
# the default tag 'NN' (noun).
patterns = [
    (r'.*ing$',          'VBG'),   # gerunds / present participles
    (r'.*ed$',           'VBD'),   # simple past tense
    (r'.*es$',           'VBZ'),   # 3rd person singular present
    (r'.*ould$',         'MD'),    # modal verbs (could, would, should)
    (r'^-?[0-9]+(.[0-9]+)?$', 'CD'),  # cardinal numbers
    (r'.*',              'NN'),    # default: noun
]
regex_tagger = nltk.RegexpTagger(patterns)
regex_tags   = regex_tagger.tag(tokens)

print("\n" + "=" * 70)
print("Q3.1 (c)  –  Regex POS Tagger")
print("=" * 70)
print(f"{'Token':<20} {'POS Tag':<10}")
print("-" * 30)
for word, tag in regex_tags:
    print(f"{word:<20} {tag:<10}")


# ---------------------------------------------------------------------------
# Q3.2 – Comparison of POS Taggers
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("Q3.2  –  Comparison of POS Taggers")
print("=" * 70)

# Combined table
print(f"\n{'Token':<20} {'NLTK':<12} {'TextBlob':<12} {'Regex':<12}")
print("-" * 56)
nltk_dict     = dict(nltk_tags)
textblob_dict = dict(textblob_tags)
regex_dict    = dict(regex_tags)

for word in tokens:
    nt = nltk_dict.get(word, '-')
    tb = textblob_dict.get(word, '-')
    rx = regex_dict.get(word, '-')
    print(f"{word:<20} {nt:<12} {tb:<12} {rx:<12}")

print("""
  NLTK (Averaged Perceptron Tagger)
  - Trained on a large annotated corpus (Penn Treebank).
  - Considers surrounding context (previous words and tags).
  - Most accurate for standard English text.

  TextBlob (Pattern-based Tagger)
  - Uses a combination of lexicon look-up and pattern rules.
  - Generally agrees with NLTK on common words; may differ on
    less frequent or ambiguous tokens.
  - Easier to use but slightly less accurate than NLTK.

  Regex Tagger
  - Relies entirely on hand-crafted suffix patterns; no context.
  - Very fast but highly limited: words that do not match a pattern
    all receive 'NN' regardless of their actual role.
  - Useful as a fallback or for domain-specific rule sets.
""")


# ---------------------------------------------------------------------------
# Q3.3 – Parse Tree using NLTK RegexpParser (Chunk Grammar)
# ---------------------------------------------------------------------------
print("=" * 70)
print("Q3.3  –  Parse Trees")
print("=" * 70)

# Grammar 1: Noun Phrase (NP) chunks
grammar_np = r"""
  NP: {<DT>?<JJ>*<NN.*>+}   # optional determiner + adjectives + nouns
"""

# Grammar 2: Verb Phrase (VP) chunks
grammar_vp = r"""
  VP: {<VB.*><NP|PP|CLAUSE>+$}  # verb followed by NP/PP
"""

# Grammar 3: Combined NP + VP for a fuller shallow parse
grammar_combined = r"""
  NP: {<DT>?<JJ>*<NN.*>+}
  VP: {<VB.*><NP>}
"""

print("\n--- Grammar 1: Noun Phrase (NP) Chunking ---")
np_parser  = RegexpParser(grammar_np)
np_tree    = np_parser.parse(nltk_tags)
print(np_tree)
np_tree.pretty_print()

print("\n--- Grammar 2: Combined NP + VP Chunking ---")
combined_parser = RegexpParser(grammar_combined)
combined_tree   = combined_parser.parse(nltk_tags)
print(combined_tree)
combined_tree.pretty_print()
