"""Tests du Transformer avec un mini-tokenizer et un mini-modèle (sans téléchargement).

Ignorés si l'extra `transformer` (torch, transformers) n'est pas installé, comme en CI.
"""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from phishbench.models.transformer import TransformerClassifier, tokenize  # noqa: E402

WORDS = ["click", "here", "verify", "your", "account", "meeting", "notes", "attached"]


@pytest.fixture
def tokenizer(tmp_path: Path):
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS]
    (tmp_path / "vocab.txt").write_text("\n".join(vocab))
    return transformers.BertTokenizerFast(vocab_file=str(tmp_path / "vocab.txt"))


@pytest.fixture
def model():
    torch.manual_seed(0)
    config = transformers.DistilBertConfig(
        vocab_size=len(WORDS) + 5, dim=16, hidden_dim=32, n_layers=1, n_heads=2, num_labels=2
    )
    return transformers.DistilBertForSequenceClassification(config)


def test_truncate_gives_one_sequence_per_email(tokenizer) -> None:
    texts = ["click here " * 50, "meeting notes"]
    enc, index = tokenize(tokenizer, texts, max_length=16, strategy="truncate")
    assert index == [0, 1]
    assert all(len(ids) <= 16 for ids in enc["input_ids"])


def test_chunk_splits_long_emails_and_caps_chunks(tokenizer) -> None:
    texts = ["click here " * 50, "meeting notes"]
    enc, index = tokenize(tokenizer, texts, max_length=16, strategy="chunk", stride=4, max_chunks=3)
    assert index == [0, 0, 0, 1]
    assert len(enc["input_ids"]) == 4
    assert all(len(ids) <= 16 for ids in enc["input_ids"])


def test_unknown_strategy_raises(tokenizer) -> None:
    with pytest.raises(ValueError):
        tokenize(tokenizer, ["x"], max_length=16, strategy="sliding")


@pytest.mark.parametrize("strategy", ["truncate", "chunk"])
def test_classifier_returns_one_probability_pair_per_email(tokenizer, model, strategy) -> None:
    config = {"max_length": 16, "strategy": strategy, "chunk": {"stride": 4, "max_chunks": 4}}
    clf = TransformerClassifier(model, tokenizer, config, device=torch.device("cpu"))
    texts = ["verify your account " * 30, "meeting notes attached", "click here"]
    proba = clf.predict_proba(texts)
    assert proba.shape == (3, 2)
    assert np.allclose(proba.sum(axis=1), 1)
    assert ((proba >= 0) & (proba <= 1)).all()


def test_chunk_max_is_at_least_truncate_score(tokenizer, model) -> None:
    text = ["meeting notes attached " * 10 + "click here verify your account " * 10]
    base = {"max_length": 16, "chunk": {"stride": 4, "max_chunks": 8, "aggregation": "max"}}
    trunc = TransformerClassifier(
        model, tokenizer, {**base, "strategy": "truncate"}, torch.device("cpu")
    )
    chunk = TransformerClassifier(
        model, tokenizer, {**base, "strategy": "chunk"}, torch.device("cpu")
    )
    # Le premier morceau est identique au texte tronqué : le max ne peut pas être plus bas.
    assert chunk.predict_proba(text)[0, 1] >= trunc.predict_proba(text)[0, 1] - 1e-6


def test_save_and_load_roundtrip(tokenizer, model, tmp_path: Path) -> None:
    config = {"max_length": 16, "strategy": "truncate", "chunk": {}}
    clf = TransformerClassifier(model, tokenizer, config, device=torch.device("cpu"))
    clf.save(tmp_path / "m")
    loaded = TransformerClassifier.load(tmp_path / "m", device=torch.device("cpu"))
    texts = ["click here", "meeting notes"]
    assert np.allclose(clf.predict_proba(texts), loaded.predict_proba(texts), atol=1e-5)
