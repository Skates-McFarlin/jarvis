"""Judge whether web search terms are about private people or business. Runs on the CPU.

A linear classifier over the embedding model that Knowledge uses, trained on made-up queries.
The model is downloaded on first use, and the query never leaves the computer.
"""

import json
import math
from pathlib import Path
import threading

from .knowledge_vec import FastEmbedCpuEmbedder

WEIGHTS = Path(__file__).parent / "assets" / "query_privacy.json"
# A query at least this likely to be private is not sent.
PRIVATE_FROM = 0.35
# Scored on every load. A model that cannot tell these apart would pass everything, so it is refused.
KNOWN_PRIVATE = "Colin Hargreaves overdraft and divorce papers"
KNOWN_PUBLIC = "weather in Toronto today"


class QueryPrivacyModel:
    def __init__(self, make_embedder=FastEmbedCpuEmbedder):
        self.make_embedder = make_embedder
        self.lock = threading.Lock()
        self.loaded = None

    def probability(self, query):
        """Return how likely the query is to be private, from 0 to 1. Raises RuntimeError if it cannot be judged."""
        with self.lock:
            if self.loaded is None:
                self.loaded = self.load()
            return self.score(query, *self.loaded)

    def load(self):
        data = json.loads(WEIGHTS.read_text(encoding="utf-8"))
        # A new embedder each time, because one that failed to download never tries again.
        embedder = self.make_embedder()
        if embedder.model_name != data["embedding_model"]:
            raise RuntimeError("The search privacy weights belong to a different embedding model.")
        loaded = embedder, data["weights"], data["bias"]
        if self.score(KNOWN_PRIVATE, *loaded) < 0.9 or self.score(KNOWN_PUBLIC, *loaded) > 0.1:
            raise RuntimeError("The search privacy model failed its self-test.")
        return loaded

    @staticmethod
    def score(query, embedder, weights, bias):
        vector = embedder.embed_query(query)
        if len(vector) != len(weights):
            raise RuntimeError("The embedding model for the search privacy check could not be loaded.")
        logit = bias + sum(a * b for a, b in zip(vector, weights))
        if not math.isfinite(logit):
            raise RuntimeError("The search privacy model returned an invalid score.")
        return 1 / (1 + math.exp(-max(-60.0, min(60.0, logit))))


MODEL = QueryPrivacyModel()


def privacy_check(config):
    """The model that judges web searches, or None when privacy_check under [search] is false."""
    return None if config.search.get("privacy_check", True) is False else MODEL
