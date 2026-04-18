import os
import re
from collections import Counter

# -----------------------------
# Load corpus
# -----------------------------
def load_corpus(folder_path):
    texts = []
    for filename in os.listdir(folder_path):
        if filename.endswith(".txt"):
            with open(os.path.join(folder_path, filename), "r", encoding="utf-8") as f:
                texts.append(f.read())
    return texts


# -----------------------------
# Build vocabulary (char-level)
# -----------------------------
def get_vocab(corpus):
    vocab = Counter()
    for text in corpus:
        words = re.findall(r"\b\w+\b", text.lower())
        for word in words:
            if len(word) == 1:
                symbols = [word + "</w>"]
            else:
                symbols = list(word[:-1]) + [word[-1] + "</w>"]
            vocab[tuple(symbols)] += 1
    return vocab


# -----------------------------
# Count pair frequencies
# -----------------------------
def get_stats(vocab):
    pairs = Counter()
    for word, freq in vocab.items():
        for i in range(len(word) - 1):
            pairs[(word[i], word[i + 1])] += freq
    return pairs


# -----------------------------
# Merge most frequent pair
# -----------------------------
def merge_vocab(pair, vocab):
    new_vocab = {}
    bigram = ' '.join(pair)
    replacement = ''.join(pair)

    for word, freq in vocab.items():
        w = ' '.join(word)
        w_new = w.replace(bigram, replacement)
        new_vocab[tuple(w_new.split())] = freq

    return new_vocab


# -----------------------------
# Train BPE model
# -----------------------------
def learn_bpe(corpus, num_merges=1000):
    vocab = get_vocab(corpus)
    merges = []

    for i in range(num_merges):
        pairs = get_stats(vocab)

        if not pairs:
            print(f"Stopped early at {i} merges (no more pairs)")
            break

        best_pair = max(pairs, key=pairs.get)
        vocab = merge_vocab(best_pair, vocab)
        merges.append(best_pair)

    print(f"\nTotal merges learned: {len(merges)}")
    return merges, vocab


# -----------------------------
# Encode a word using BPE
# -----------------------------
def encode_word(word, merges):
    if len(word) == 1:
        symbols = [word + "</w>"]
    else:
        symbols = list(word[:-1]) + [word[-1] + "</w>"]

    for merge in merges:
        i = 0
        while i < len(symbols) - 1:
            if (symbols[i], symbols[i + 1]) == merge:
                symbols[i:i+2] = [''.join(merge)]
            else:
                i += 1

    return symbols


# -----------------------------
# MAIN
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_PATH = os.path.join(BASE_DIR, "training")
TEST_PATH = os.path.join(BASE_DIR, "test")

# Load data
train_texts = load_corpus(TRAIN_PATH)
test_texts = load_corpus(TEST_PATH)

# -----------------------------
# Train BPE on training set
# -----------------------------
merges, final_vocab = learn_bpe(train_texts, num_merges=1000)

print("\nFirst 10 merges:")
print(merges[:10])

print("\nFinal vocabulary size after BPE:", len(final_vocab))


# -----------------------------
# Apply BPE to test set
# -----------------------------
print("\n--- BPE Tokenization of Test Set ---")

for i, text in enumerate(test_texts):
    print(f"\nDocument {i+1}:\n")

    words = re.findall(r"\b\w+\b", text.lower())[:100]

    for word in words:
        if len(word) > 6:  # only interesting words
            encoded = encode_word(word, merges)
            print(f"{word:} -> {' + '.join(encoded)}")