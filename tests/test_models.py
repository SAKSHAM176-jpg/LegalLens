"""Runs the real Sentence Transformers code paths on tiny, randomly initialised models.

This checks our use of the library (shapes, normalisation, activation), not retrieval quality,
and needs no download. Use scripts/check_connections.py to verify the real models.
"""
import math

import pytest

from app.errors import ServiceUnavailable
from app.services.embedding_service import EmbeddingService
from app.services.reranking_service import Reranker

WORDS = "[PAD] [UNK] [CLS] [SEP] [MASK] the notice period is days rent deposit dimension check".split()


@pytest.fixture(scope="module")
def tiny_models(tmp_path_factory):
    from transformers import BertConfig, BertForSequenceClassification, BertModel, BertTokenizerFast

    root = tmp_path_factory.mktemp("models")
    (root / "vocab.txt").write_text("\n".join(WORDS))
    tokenizer = BertTokenizerFast(vocab=str(root / "vocab.txt"))
    config = dict(vocab_size=len(WORDS), hidden_size=384, num_hidden_layers=1,
                  num_attention_heads=2, intermediate_size=64)
    for name, model in (("embed", BertModel(BertConfig(**config))),
                        ("rank", BertForSequenceClassification(BertConfig(num_labels=1, **config)))):
        model.save_pretrained(root / name)
        tokenizer.save_pretrained(root / name)
    return root


def test_embedding_generation(tiny_models):
    service = EmbeddingService(str(tiny_models / "embed"), 384)
    vectors = service.embed(["the notice period", "rent deposit"])
    assert [len(v) for v in vectors] == [384, 384]
    assert math.isclose(sum(x * x for x in vectors[0]), 1.0, rel_tol=1e-4)
    assert len(service.embed_query("rent")) == 384


def test_wrong_dimension_is_refused(tiny_models):
    with pytest.raises(ServiceUnavailable):
        EmbeddingService(str(tiny_models / "embed"), 128).embed_query("rent")


def test_reranker_scores_each_passage(tiny_models):
    scores = Reranker(str(tiny_models / "rank")).score("notice period", ["the notice period", "rent"])
    assert len(scores) == 2 and all(0 < s < 1 for s in scores)


def test_missing_reranker_degrades_gracefully(tmp_path):
    assert Reranker(str(tmp_path / "nothing-here")).score("q", ["p"]) is None
