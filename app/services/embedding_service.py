"""Dense embeddings (meaning) and BM25 sparse vectors (exact words)."""
import hashlib
import re
from collections import Counter
from threading import Lock

from app.errors import ServiceUnavailable

STOPWORDS = frozenset(
    "a an and are as at be been by for from has have if in into is it its of on or shall that the their "
    "there these this to was were will with what when which who how does do did can much many any".split()
)


class EmbeddingService:
    """Sentence Transformers wrapper. The model loads on first use (about 90 MB download once)."""

    def __init__(self, model_name: str, dim: int = 384):
        self.model_name, self.dim = model_name, dim
        self._model = None
        self._lock = Lock()

    def _load(self):
        with self._lock:
            if self._model is None:
                try:
                    from sentence_transformers import SentenceTransformer

                    model = SentenceTransformer(self.model_name)
                except Exception as exc:
                    raise ServiceUnavailable(f"The embedding model could not be loaded: {type(exc).__name__}") from exc
                size = len(model.encode("dimension check"))
                if size != self.dim:
                    raise ServiceUnavailable(f"Model produces {size} dimensions; expected {self.dim}.")
                self._model = model
        return self._model

    def embed(self, texts: list[str]) -> list[list[float]]:
        model = self._load()
        try:
            return model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False).tolist()
        except Exception as exc:
            raise ServiceUnavailable("Embedding generation failed.") from exc

    def embed_query(self, text: str) -> list[float]:
        return self.embed([text])[0]


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+(?:\.[0-9]+)*", text.lower().replace(",", ""))
    # Very light plural folding so "penalties" matches "penalty".
    stemmed = []
    for word in words:
        if word in STOPWORDS:
            continue
        if len(word) > 4 and word.endswith("ies"):
            word = word[:-3] + "y"
        elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        stemmed.append(word)
    return stemmed


def _token_id(token: str) -> int:
    return int.from_bytes(hashlib.blake2b(token.encode(), digest_size=4).digest(), "big")


def sparse_document(text: str, k1: float = 1.2, b: float = 0.75, avg_len: float = 90.0):
    """BM25 term-frequency part. Qdrant applies the IDF part itself (Modifier.IDF)."""
    tokens = tokenize(text)
    weights: dict[int, float] = {}
    for token, tf in Counter(tokens).items():
        key = _token_id(token)
        weights[key] = weights.get(key, 0.0) + tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(tokens) / avg_len))
    return list(weights), list(weights.values())


def sparse_query(text: str):
    keys = list(dict.fromkeys(_token_id(t) for t in tokenize(text)))
    return keys, [1.0] * len(keys)
