import os
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from collections import Counter
from nltk.util import ngrams

# Download required resources
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')

# Get script directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

TRAIN_PATH = os.path.join(BASE_DIR, "training")
TEST_PATH = os.path.join(BASE_DIR, "test")

# Load corpus files
def load_corpus(folder_path):
    texts = []
    for filename in os.listdir(folder_path):
        if filename.endswith(".txt"):
            with open(os.path.join(folder_path, filename), "r", encoding="utf-8") as f:
                texts.append(f.read())
    return texts


# Load training and test data
train_texts = load_corpus(TRAIN_PATH)
test_texts = load_corpus(TEST_PATH)

# Combine texts
train_corpus = " ".join(train_texts)
test_corpus = " ".join(test_texts)

# Tokenize
train_tokens = word_tokenize(train_corpus)
test_tokens = word_tokenize(test_corpus)

# Normalize words
train_words = [word.lower() for word in train_tokens if word.isalpha()]
test_words = [word.lower() for word in test_tokens if word.isalpha()]

# Stopwords
stop_words = set(stopwords.words("english"))

filtered_words = [word for word in train_words if word not in stop_words]

# Corpus statistics
num_documents = len(train_texts)
total_words = len(train_words)

vocab = set(train_words)
vocab_size = len(vocab)

# Lexical richness
ttr = vocab_size / total_words

# Lexical richness interpretation
if ttr > 0.3:
    richness_level = "High lexical diversity"
elif ttr > 0.2:
    richness_level = "Moderate lexical diversity"
else:
    richness_level = "Low lexical diversity"

# Word frequency
freq_dist = Counter(filtered_words)
most_common_words = freq_dist.most_common(10)

# Bigram analysis
bigrams = list(ngrams(filtered_words, 2))
bigram_freq = Counter(bigrams)
top_bigrams = bigram_freq.most_common(10)

# Unknown words in test set
unknown_words = [word for word in test_words if word not in vocab]
unknown_unique = set(unknown_words)
num_unknown_unique = len(unknown_unique)

# -------------------------------
# Results
# -------------------------------
print("\n--- Corpus Statistics ---")
print("Number of training documents:", num_documents)
print("Total number of words:", total_words)
print("Vocabulary size:", vocab_size)
print("Lexical richness (TTR):", round(ttr, 4))
print("Lexical richness interpretation:", richness_level)

print("\n--- Most Common Words (excluding stopwords) ---")
for word, freq in most_common_words:
    print(word, ":", freq)

print("\n--- Top Bigrams ---")
for (w1, w2), freq in top_bigrams:
    print(f"{w1} {w2} :", freq)

print("\n--- Test Set Analysis ---")
print("Number of unique unknown words in test set:", len(unknown_unique))

print("\nExamples of unknown words:")
print(list(unknown_unique))
