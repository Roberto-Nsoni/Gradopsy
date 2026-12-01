from __future__ import annotations
import json

from gradopsy.data.text import ALPHABET

Pair = tuple[str, str]

SEPARATORS = " \n.,"
CACHE_SIZE = 200_000


def chunks(text: str) -> list[str]:
    """
    Splits the text in the pieces a merge can never cross: a word with the space before it, and
    '.', ',' and '\\n' on their own. So " the" can become one token, but "the city" never does.
    """
    out = []
    current = ""

    for char in text:
        if char not in SEPARATORS:
            current += char
            continue

        if current:
            out.append(current)

        # A space starts the next word, a mark or a line break is a chunk alone
        if char == " ":
            current = char
        else:
            out.append(char)
            current = ""

    if current:
        out.append(current)

    return out


def get_pairs(seq: list[str]) -> list[Pair]:
    return [(seq[i], seq[i + 1]) for i in range(len(seq) - 1)]


def merge_pair(seq: list[str], pair: Pair) -> list[str]:
    merged = []
    i = 0

    while i < len(seq):
        if i < len(seq) - 1 and (seq[i], seq[i + 1]) == pair:
            merged.append(seq[i] + seq[i + 1])
            i += 2
        else:
            merged.append(seq[i])
            i += 1

    return merged


class BPE:
    """
    Byte-pair encoding (Sennrich et al., 2016) over the characters of ALPHABET. Starting from single
    characters, the most frequent pair of tokens is merged into a new token, again and again.
    """
    def __init__(self, merges: list | None = None) -> None:
        self.merges: list[Pair] = [(a, b) for a, b in merges or []]
        self.vocab: list[str] = list(ALPHABET) + [a + b for a, b in self.merges]

        self.ids: dict[str, int] = {token: i for i, token in enumerate(self.vocab)}
        self.ranks: dict[Pair, int] = {pair: r for r, pair in enumerate(self.merges)}

        self.cache: dict[str, list[int]] = {}

    def __len__(self) -> int:
        return len(self.vocab)

    @classmethod
    def train(cls, text: str, size: int) -> BPE:
        # Every different chunk once, with the number of times it appears
        counts: dict[str, int] = {}
        for chunk in chunks(text):
            counts[chunk] = counts.get(chunk, 0) + 1

        words = [list(chunk) for chunk in counts]
        freq = list(counts.values())

        # How many times each pair appears, and in which words. After a merge only the words with
        # the merged pair change, so only those are counted again
        pair_count: dict[Pair, int] = {}
        where: dict[Pair, set[int]] = {}

        for i, word in enumerate(words):
            for pair in get_pairs(word):
                pair_count[pair] = pair_count.get(pair, 0) + freq[i]
                where.setdefault(pair, set()).add(i)

        merges = []

        while len(ALPHABET) + len(merges) < size and pair_count:
            best = max(pair_count, key=lambda pair: pair_count[pair])
            merges.append(best)

            for i in list(where.get(best, ())):
                for pair in get_pairs(words[i]):
                    pair_count[pair] -= freq[i]
                    if pair_count[pair] <= 0:
                        del pair_count[pair]
                    where.get(pair, set()).discard(i)

                words[i] = merge_pair(words[i], best)

                for pair in get_pairs(words[i]):
                    pair_count[pair] = pair_count.get(pair, 0) + freq[i]
                    where.setdefault(pair, set()).add(i)

            where.pop(best, None)

        return cls(merges)

    def encode_chunk(self, chunk: str) -> list[int]:
        if chunk in self.cache:
            return self.cache[chunk]

        seq = list(chunk)

        # The merges in the order they were learned, as in training
        while len(seq) > 1:
            pairs = [pair for pair in get_pairs(seq) if pair in self.ranks]
            if not pairs:
                break

            first = min(pairs, key=lambda pair: self.ranks[pair])
            seq = merge_pair(seq, first)

        ids = [self.ids[token] for token in seq]

        if len(self.cache) < CACHE_SIZE:
            self.cache[chunk] = ids

        return ids

    def encode(self, text: str) -> list[int]:
        ids = []

        for chunk in chunks(text):
            ids.extend(self.encode_chunk(chunk))

        return ids

    def decode(self, ids: list[int]) -> str:
        return "".join(self.vocab[i] for i in ids)

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump({"merges": [list(m) for m in self.merges]}, f)

    @classmethod
    def load(cls, path: str) -> BPE:
        with open(path) as f:
            return cls(json.load(f)["merges"])
