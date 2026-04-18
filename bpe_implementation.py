from collections import Counter

def get_vocab(corpus):
    vocab = Counter()
    for word in corpus.split():
        # Add end-of-word token
        symbols = list(word)[:-1] + [word[-1] + "</w>"]
        vocab[tuple(symbols)] += 1
    return vocab

def get_stats(vocab):
    pairs = Counter()
    for word, freq in vocab.items():
        for i in range(len(word)-1):
            pairs[(word[i], word[i+1])] += freq
    return pairs

def merge_vocab(pair, vocab):
    new_vocab = {}
    bigram = ' '.join(pair)
    replacement = ''.join(pair)
    for word, freq in vocab.items():
        w = ' '.join(word)
        w_new = w.replace(bigram, replacement)
        new_vocab[tuple(w_new.split())] = freq
    return new_vocab

def learn_bpe(corpus, num_merges=5):
    vocab = get_vocab(corpus)
    merges = []
    print("Initial Vocabulary:", vocab)
    
    for i in range(num_merges):
        pairs = get_stats(vocab)
        if not pairs:
            break
        best_pair = max(pairs, key=pairs.get)
        merges.append(best_pair)
        vocab = merge_vocab(best_pair, vocab)
        print(f"Merge {i+1}: {best_pair} -> {vocab}")
    return merges

def encode_word(word, merges):
    symbols = list(word)[:-1] + [word[-1] + "</w>"]
    for pair in merges:
        i = 0
        while i < len(symbols)-1:
            if (symbols[i], symbols[i+1]) == pair:
                symbols = symbols[:i] + [''.join(pair)] + symbols[i+2:]
            else:
                i += 1
    return symbols

# Example usage
corpus = "new newer low lower"
merges = learn_bpe(corpus, num_merges=6)
print("\nLearned merges:", merges)

for word in corpus.split():
    print(f"{word} -> {encode_word(word, merges)}")