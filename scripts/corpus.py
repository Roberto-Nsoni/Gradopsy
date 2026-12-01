"""What the language scripts share: FineWeb-Edu in the BPE tokens, and the name each model is saved under."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from gradopsy.data.bpe import BPE

PROCESSED = ROOT / "data" / "processed"
OUT = ROOT / "demos" / "public" / "language"
FINEWEB = 20_000_000        # tokens of FineWeb-Edu the bigram, the MLP and the RNN read (the transformer: scripts/train_student.py)


def args(default_steps):
    """python scripts/train_<model>.py [steps]"""
    return int(sys.argv[1]) if len(sys.argv) > 1 else default_steps


def name(arch):
    return f"{arch}-fineweb-tokens"


def held_out():
    """FineWeb-Edu's held-out split, as ids, with the vocabulary size and how to turn ids back into text."""
    bpe = BPE.load(OUT / "bpe-fineweb.json")
    ids = np.fromfile(PROCESSED / "fineweb-bpe" / "val.bin", dtype=np.uint16).astype(np.int64)
    return ids, len(bpe), bpe.decode


def load():
    """The first FINEWEB training tokens, the vocabulary size, characters per token, and how to decode."""
    bpe = BPE.load(OUT / "bpe-fineweb.json")
    ids = np.fromfile(PROCESSED / "fineweb-bpe" / "train.bin", dtype=np.uint16, count=FINEWEB).astype(np.int64)
    return ids, len(bpe), len(bpe.decode(ids[:1_000_000].tolist())) / 1_000_000, bpe.decode
