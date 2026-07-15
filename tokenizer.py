"""Byte-level BPE tokenizer trained ONLY on train_corpus.txt.

Guarantees:
  1. Byte fallback: the base vocab (ids 0-255) is exactly the 256 byte
     values, so ANY UTF-8 text encodes, even bytes/characters never seen
     during BPE training (they just stay as unmerged single-byte tokens).
  2. Lossless: decode(encode(text)) == text exactly. Pretokenization
     splits text into whitespace-runs / non-whitespace-runs (a full
     partition of the string with no gaps), BPE merges only ever combine
     byte sequences within one chunk, and decode is a straight
     concatenation of each token's raw bytes followed by one utf-8
     decode -- so the original byte sequence is always reproduced
     exactly regardless of which merges fired.
  3. Everything needed is saved to a JSON file next to this module
     (resolved via __file__, no internet, no cwd assumptions) and
     load() takes no required arguments.

Interface (unchanged from the starter):
  load() -> tokenizer object with .encode(str)->list[int],
            .decode(list[int])->str, .vocab_size
"""
import json
import os
import re
from collections import Counter

_MERGES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "bpe_merges.json")

# Partition of the string into whitespace-runs and non-whitespace-runs.
# Every character belongs to exactly one match, in order -> lossless.
_PRETOKEN_RE = re.compile(r"\s+|\S+")


def _chunks(text):
    return _PRETOKEN_RE.findall(text)


def _get_pairs(ids):
    return list(zip(ids, ids[1:]))


def _merge_seq(ids, pair, new_id):
    out = []
    i = 0
    n = len(ids)
    a, b = pair
    while i < n:
        if i < n - 1 and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def train_bpe(corpus_path, vocab_size=4096, verbose=True):
    """Train byte-level BPE merges on corpus_path only. Returns
    (merges: list[[a,b]] in order, vocab_size actually achieved)."""
    assert vocab_size > 256
    num_merges = vocab_size - 256

    text = open(corpus_path, encoding="utf-8").read()
    chunk_list = _chunks(text)
    chunk_freq = Counter(chunk_list)

    # unique words as mutable token-id lists + parallel frequency array
    words = []
    freqs = []
    for chunk, f in chunk_freq.items():
        words.append(list(chunk.encode("utf-8")))
        freqs.append(f)

    pair_counts = Counter()
    pair_positions = {}  # pair -> set(word_idx)
    for wi, w in enumerate(words):
        for p in _get_pairs(w):
            pair_counts[p] += freqs[wi]
            pair_positions.setdefault(p, set()).add(wi)

    vocab = {i: bytes([i]) for i in range(256)}
    merges = []

    for m in range(num_merges):
        if not pair_counts:
            break
        best = max(pair_counts.items(),
                    key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))[0]
        new_id = 256 + m
        merges.append(best)
        vocab[new_id] = vocab[best[0]] + vocab[best[1]]

        affected = list(pair_positions.get(best, ()))
        for wi in affected:
            w = words[wi]
            f = freqs[wi]
            old_pairs = _get_pairs(w)
            for p in set(old_pairs):
                pair_counts[p] -= f * old_pairs.count(p)
                if pair_counts[p] <= 0:
                    del pair_counts[p]
                s = pair_positions.get(p)
                if s is not None:
                    s.discard(wi)
                    if not s:
                        del pair_positions[p]
            w_new = _merge_seq(w, best, new_id)
            words[wi] = w_new
            new_pairs = _get_pairs(w_new)
            for p in set(new_pairs):
                pair_counts[p] = pair_counts.get(p, 0) + f * new_pairs.count(p)
                pair_positions.setdefault(p, set()).add(wi)

        if verbose and (m % 200 == 0 or m == num_merges - 1):
            print(f"bpe merge {m+1}/{num_merges}: {best} -> {new_id} "
                  f"(freq {pair_counts.get(best, 0)})")

    achieved = 256 + len(merges)
    return [[a, b] for a, b in merges], achieved


class BPETokenizer:
    def __init__(self, merges):
        self.merges = [tuple(p) for p in merges]
        self.rank = {p: i for i, p in enumerate(self.merges)}
        self.vocab = {i: bytes([i]) for i in range(256)}
        for i, (a, b) in enumerate(self.merges):
            self.vocab[256 + i] = self.vocab[a] + self.vocab[b]
        self.vocab_size = 256 + len(self.merges)

    def _encode_chunk(self, ids):
        ids = list(ids)
        while len(ids) >= 2:
            pairs = _get_pairs(ids)
            ranked = [(self.rank[p], p) for p in pairs if p in self.rank]
            if not ranked:
                break
            _, best = min(ranked)
            new_id = 256 + self.rank[best]
            ids = _merge_seq(ids, best, new_id)
        return ids

    def encode(self, text):
        out = []
        for chunk in _chunks(text):
            out.extend(self._encode_chunk(list(chunk.encode("utf-8"))))
        return out

    def decode(self, ids):
        b = b"".join(self.vocab[i] for i in ids)
        return b.decode("utf-8", errors="replace")

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"type": "bpe", "merges": self.merges}, f)


class ByteTokenizer:
    """Fallback used only if no trained merges file is present."""
    vocab_size = 256

    def encode(self, text):
        return list(text.encode("utf-8"))

    def decode(self, ids):
        return bytes(ids).decode("utf-8", errors="replace")


def load(path=None):
    """Return the tokenizer used by train.py / evaluate.py. No required
    args; resolves the merges file relative to this module's location."""
    p = path or _MERGES_PATH
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        return BPETokenizer(data["merges"])
    return ByteTokenizer()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="train_corpus.txt")
    ap.add_argument("--vocab_size", type=int, default=4096)
    ap.add_argument("--out", default=_MERGES_PATH)
    args = ap.parse_args()
    merges, achieved = train_bpe(args.data, args.vocab_size)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"type": "bpe", "merges": merges}, f)
    print(f"saved {len(merges)} merges -> vocab_size {achieved} to {args.out}")

    tok = BPETokenizer(merges)
    text = open(args.data, encoding="utf-8").read()
    sample = text[:200000]
    ids = tok.encode(sample)
    assert tok.decode(ids) == sample, "lossless round-trip FAILED"
    nbytes = len(sample.encode("utf-8"))
    print(f"round-trip OK. sample compression: {nbytes} bytes -> "
          f"{len(ids)} tokens ({nbytes/len(ids):.3f} bytes/token)")
