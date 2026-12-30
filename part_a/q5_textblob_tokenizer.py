import nltk
from textblob import TextBlob

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

# Read Data_1.txt
with open("Data_1.txt", "r", encoding="utf-8") as file:
    text = file.read()

print("Original Text:")
print(text)

# Alternative tokenization using TextBlob
blob = TextBlob(text)
textblob_tokens = list(blob.words)

print("\nTextBlob Tokenization:")
print(textblob_tokens)

print("\nNumber of TextBlob Tokens:")
print(len(textblob_tokens))