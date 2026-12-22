"""Cross-encoder reranking: reads question and passage together, so it judges relevance better."""
import logging
import math
from threading import Lock

log = logging.getLogger(__name__)


class Reranker:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None
        self._failed = False
        self._lock = Lock()

    def _load(self):
        with self._lock:
            if self._model is None and not self._failed:
                try:
                    from sentence_transformers import CrossEncoder

                    self._model = CrossEncoder(self.model_name)
                except Exception as exc:  # degrade to hybrid order instead of breaking chat
                    log.warning("Reranker unavailable: %s", exc)
                    self._failed = True
        return self._model

    def score(self, query: str, passages: list[str]) -> list[float] | None:
        """Scores in 0..1, or None if the model cannot be used."""
        model = self._load()
        if model is None or not passages:
            return None
        try:
            import torch

            logits = model.predict([(query, p) for p in passages], activation_fn=torch.nn.Identity(),
                                   show_progress_bar=False)
        except Exception as exc:
            log.warning("Reranking failed: %s", exc)
            return None
        return [1 / (1 + math.exp(-max(min(float(x), 30), -30))) for x in logits]
