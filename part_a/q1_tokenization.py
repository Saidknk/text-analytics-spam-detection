import nltk
import re
import string
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')

# Read the text file
with open('Data_1.txt', 'r', encoding='utf-8') as file:
    text = file.read()

print("Original Text:")
print(text)

# Split Tokenization
tokens_split = text.split()
print("\nSplit Tokenization:")
print(tokens_split)
print("\nNumber of Split Tokens:")
print(len(tokens_split))

# Regular Expression Tokenization
tokens_re = re.findall(r'\b\w+\b', text)
print("\nRegex Tokenization:")
print(tokens_re)
print("\nNumber of Regular Expression Tokens:")
print(len(tokens_re))

# NLTK Tokenization
tokens_nltk = word_tokenize(text)
print("\nNLTK Tokenization:")
print(tokens_nltk)
print("\nNumber of NLTK Tokens:")
print(len(tokens_nltk))
# Stop words and punctuation removal
stop_words = set(stopwords.words('english'))

filtered_words = []

for word in tokens_nltk:
    if word.lower() not in stop_words and word not in string.punctuation:
        filtered_words.append(word)

print("\nFiltered Words:")
print(filtered_words)
print("\nNumber of Filtered Words:")
print(len(filtered_words))

# Stop words found
stop_words_found = []

for word in tokens_nltk:
    if word.lower() in stop_words:
        stop_words_found.append(word)

print("\nStop Words Found:")
print(sorted(set(word.lower() for word in stop_words_found)))
print("\nNumber of Distinct Stop Words Found:")
print(len(set(word.lower() for word in stop_words_found)))