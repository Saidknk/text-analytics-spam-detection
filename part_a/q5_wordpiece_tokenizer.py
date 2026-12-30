"""
CT107-3-3-TXSA  -  Individual Component (Q5)
Alternative Tokenisation Approach: BERT WordPiece (Subword) Tokenisation
Corpus: Data_1.txt (the same file used by the group in Q1)
"""

import os
from collections import Counter
from transformers import BertTokenizer

# --- 1. Load the same corpus used by the group in Q1 -------------------
# __file__ makes the path independent of the current working directory,
# so the script works no matter which folder it is launched from.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(BASE_DIR, 'Data_1.txt')

with open(data_path, 'r', encoding='utf-8') as file:
    text = file.read()

print("Original Text:")
print(text)

# --- 2. Load the pre-trained WordPiece vocabulary ----------------------
# The vocabulary was learned statistically from a large corpus; it is not
# a hand-written rule set like split(), regex or NLTK.
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

print("\nWordPiece Vocabulary Size:", tokenizer.vocab_size)

# --- 3. WordPiece tokenisation ----------------------------------------
tokens_wp = tokenizer.tokenize(text)

print("\nWordPiece Tokenization:")
print(tokens_wp)
print("\nNumber of WordPiece Tokens:")
print(len(tokens_wp))

# --- 4. Model-ready integer IDs with [CLS] and [SEP] -------------------
encoded = tokenizer(text)
ids = encoded['input_ids']

print("\nNumber of Token IDs (including [CLS] and [SEP]):", len(ids))
print("First 12 tokens with special tokens:")
print(tokenizer.convert_ids_to_tokens(ids)[:12])
print("First 12 Token IDs:", ids[:12])

# --- 5. Which words were fragmented into subwords? --------------------
# A '##' prefix marks a subword that attaches to the previous token.
continuation = [t for t in tokens_wp if t.startswith('##')]

print("\nNumber of continuation ('##') subwords:", len(continuation))
print("Continuation subwords:", continuation)

fragmented = []
buffer = None
for tok in tokens_wp:
    if tok.startswith('##'):
        buffer[1].append(tok)
    else:
        if buffer is not None and buffer[1]:
            fragmented.append((buffer[0], buffer[1]))
        buffer = (tok, [])
if buffer is not None and buffer[1]:
    fragmented.append((buffer[0], buffer[1]))

print("\nWords fragmented into subwords:")
if fragmented:
    for head, tail in fragmented:
        whole = head + "".join(t[2:] for t in tail)
        print(f"  {whole:<16} ->  {[head] + tail}")
else:
    print("  (none)")

# --- 6. Vocabulary statistics ----------------------------------------
print("\nUnique WordPiece tokens:", len(set(tokens_wp)))
print("Out-of-vocabulary [UNK] tokens:", tokens_wp.count('[UNK]'))

print("\n8 most frequent WordPiece tokens:")
for tok, cnt in Counter(tokens_wp).most_common(8):
    print(f"  {tok:<16} {cnt}")

# --- 7. Reconstruction check -----------------------------------------
restored = tokenizer.convert_tokens_to_string(tokens_wp)
print("\nReconstructed text (first 100 characters):")
print(restored[:100])