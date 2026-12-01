import unicodedata
from typing import Callable

import numpy as np

ALPHABET = "\n abcdefghijklmnopqrstuvwxyz0123456789.,'"

def clean_characters(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).lower()

    cleaned = ""

    for char in text:
        if char in ALPHABET:
            out = char
        elif char in ("‘", "’"):
            out = "'"
        elif unicodedata.combining(char):
            continue
        else:
            out = " "

        if out in " \n" and cleaned.endswith(out):
            continue
        cleaned += out
        
    return cleaned


class Vocab:
    def __init__(self, alphabet: str = ALPHABET):
        self.itos = list(alphabet)
        self.stoi = {char: i for i, char in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode(self, text: str) -> np.ndarray:
        ids = []

        for char in text:
            if char not in self.stoi:
                raise ValueError(f"Character outside alphabet: {char}")

            ids.append(self.stoi[char])

        return np.array(ids, dtype=np.uint8)

    def decode(self, ids) -> str:
        return "".join(self.itos[i] for i in ids)


def sample(next_probs: Callable[[list[int]], np.ndarray], vocab: Vocab, n: int,
    rng: np.random.Generator, start: str = "\n") -> str:

    ids = list(vocab.encode(start))

    for _ in range(n):
        p = next_probs(ids)
        p = p / np.sum(p)

        next_id = rng.choice(len(vocab), p=p)
        ids.append(int(next_id))

    return vocab.decode(ids[len(start):])
