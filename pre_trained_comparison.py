from transformers import AutoTokenizer
import re
import os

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
# Extract "interesting" words
# (long + non-trivial)
# -----------------------------
def get_interesting_words(text, min_len=7, limit=20):
    words = re.findall(r"\b\w+\b", text.lower())
    words = [w for w in words if len(w) >= min_len]
    return words[:limit]


# -----------------------------
# Load pretrained tokenizers
# -----------------------------
bpe_tokenizer = AutoTokenizer.from_pretrained("gpt2")     # BPE
wp_tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")  # WordPiece


# -----------------------------
# MAIN
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEST_PATH = os.path.join(BASE_DIR, "test")

test_texts = load_corpus(TEST_PATH)

print("\n--- Pretrained Tokenizer Comparison ---\n")

for i, text in enumerate(test_texts):
    print(f"\nDocument {i+1}:\n")

    words = get_interesting_words(text)

    for word in words:
        bpe_tokens = bpe_tokenizer.tokenize(word)
        wp_tokens = wp_tokenizer.tokenize(word)

        print(f"{word:15}")
        print(f"  BPE (GPT-2):     {' + '.join(bpe_tokens)}")
        print(f"  WordPiece (BERT): {' + '.join(wp_tokens)}")
        print()