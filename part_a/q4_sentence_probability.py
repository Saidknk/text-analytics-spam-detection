import nltk
import pandas as pd
from nltk.tokenize import word_tokenize

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

# Read Data_3.txt
df = pd.read_csv("Data_3.txt", header=None, names=["text"])
sentences = df["text"].dropna().str.strip()
sentences = sentences[sentences.str.startswith("<s>")].tolist()

train = sentences[:3]
target = sentences[3]

# Tokenize using NLTK word_tokenize while keeping <s> and </s> correct
def tokenize(text):
    text = text.replace("<s>", "START").replace("</s>", "END")
    tokens = word_tokenize(text)
    
    final_tokens = []
    for word in tokens:
        if word == "START":
            final_tokens.append("<s>")
        elif word == "END":
            final_tokens.append("</s>")
        else:
            final_tokens.append(word)
    
    return final_tokens

train_tokens = []
for sentence in train:
    train_tokens.append(tokenize(sentence))

target_tokens = tokenize(target)

# Count unigrams and bigrams
unigram_list = []
bigram_list = []

for sentence in train_tokens:
    for word in sentence:
        unigram_list.append(word)

    for i in range(len(sentence) - 1):
        bigram_list.append((sentence[i], sentence[i + 1]))

unigrams = pd.Series(unigram_list).value_counts()
bigrams = pd.Series(bigram_list).value_counts()

# Create target bigrams
target_bigrams = []

for i in range(len(target_tokens) - 1):
    target_bigrams.append((target_tokens[i], target_tokens[i + 1]))

# Vocabulary size
V = len(unigrams)

# Calculate probabilities
unsmoothed_final = 1
smoothed_final = 1
rows = []

for w1, w2 in target_bigrams:
    bigram_count = bigrams.get((w1, w2), 0)
    previous_count = unigrams.get(w1, 0)

    unsmoothed = bigram_count / previous_count
    smoothed = (bigram_count + 1) / (previous_count + V)

    unsmoothed_final *= unsmoothed
    smoothed_final *= smoothed

    rows.append([
        w1 + " " + w2,
        bigram_count,
        previous_count,
        unsmoothed,
        smoothed
    ])

# Display results
table = pd.DataFrame(rows, columns=[
    "Bigram",
    "Bigram Count",
    "Previous Word Count",
    "Unsmoothed Probability",
    "Smoothed Probability"
])

print("Target sentence:", target)

print("\nTarget bigrams:")
for w1, w2 in target_bigrams:
    print(w1, w2)

print("\nCalculation table:")
print(table.to_string(index=False))

print("\nFinal unsmoothed probability:", unsmoothed_final)
print("Final add-one smoothed probability:", smoothed_final)