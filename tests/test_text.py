import numpy as np

from gradopsy.data import ALPHABET, Vocab, clean_characters, sample, one_hot
from gradopsy.nn import Linear, CrossEntropyFromLogits
from gradopsy.tensor import Tensor

TEXT = "the cat sat on the mat.\nthe dog, it's said, sat too."


# ------- Vocab and cleaning --------

def test_encode_decode_roundtrip():
    v = Vocab()
    assert len(v) == len(ALPHABET)
    assert v.decode(v.encode(TEXT)) == TEXT

def test_encode_rejects_outside_alphabet():
    try:
        Vocab().encode("Hello")
    except ValueError:
        return
    raise AssertionError("encode accepted a character outside the alphabet")

def test_clean_characters():
    assert clean_characters("Café, it’s Zürich") == "cafe, it's zurich"
    assert clean_characters("in 1990 (or so)") == "in 1990 or so "


# ------- one_hot --------

def test_one_hot():
    oh = one_hot(np.array([0, 3, 3, 1]), 5)
    assert oh.shape == (4, 5)
    assert np.array_equal(oh.sum(axis=1), np.ones(4))
    assert np.array_equal(oh.argmax(axis=1), [0, 3, 3, 1])


# ------- Sampling --------

def test_sample_deterministic_and_in_alphabet():
    v = Vocab()
    P = np.random.default_rng(0).random((len(v), len(v)))
    a = sample(lambda ids: P[ids[-1]], v, 200, np.random.default_rng(3))
    b = sample(lambda ids: P[ids[-1]], v, 200, np.random.default_rng(3))
    assert a == b and len(a) == 200
    assert set(a) <= set(ALPHABET)

def test_sample_does_not_change_the_model():
    v = Vocab()
    P = np.random.default_rng(0).random((len(v), len(v)))
    before = P.copy()
    sample(lambda ids: P[ids[-1]], v, 200, np.random.default_rng(3))
    assert np.array_equal(P, before)

def test_sample_follows_a_deterministic_model():
    v = Vocab()
    V = len(v)
    P = np.zeros((V, V))
    for i in range(V - 1):
        P[i, i + 1] = 1
    assert sample(lambda ids: P[ids[-1]], v, V - 1, np.random.default_rng(0)) == ALPHABET[1:]


# ------- The bigram net --------

def test_zero_init_bigram_loss_is_log_v():
    v = Vocab()
    V = len(v)
    ids = v.encode(TEXT)
    net = Linear(V, V, bias=False)
    net.W.data[:] = 0
    loss = CrossEntropyFromLogits()(net(Tensor(one_hot(ids[:-1], V))), Tensor(ids[1:]))
    assert np.isclose(loss.data.item(), np.log(V))
