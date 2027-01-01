"""Offline tests for BharatRAGLangChainEvaluator single-metric dispatch."""

from __future__ import annotations

import importlib
import sys
import types

import numpy as np
import pytest

import bharatrag
from bharatrag.embeddings import indic_embeddings
from bharatrag.metrics import answer_relevance, context_relevance, groundedness


QUESTION = "question"
CTX_1 = "context one"
CTX_2 = "context two"
CLAIM_1 = "First claim"
CLAIM_2 = "Second claim"
TWO_CLAIM_ANSWER = f"{CLAIM_1}. {CLAIM_2}."

# Exact unit vectors chosen so every cosine similarity has a clean decimal value.
_VECTORS = {
    QUESTION: np.array([0.8, 0.6, 0.0], dtype=float),
    CTX_1: np.array([1.0, 0.0, 0.0], dtype=float),
    CTX_2: np.array([0.6, 0.0, 0.8], dtype=float),
    CLAIM_1: np.array([1.0, 0.0, 0.0], dtype=float),
    CLAIM_2: np.array([0.6, 0.8, 0.0], dtype=float),
    TWO_CLAIM_ANSWER: np.array([0.0, 0.8, 0.6], dtype=float),
}


class CountingFakeEmbedder:
    """Deterministic offline embedder that tracks encoding and similarity calls."""

    def __init__(self, language: str = "hindi"):
        self.language = language
        self.embed_calls: list[str] = []
        self.embed_batch_calls: list[list[str]] = []
        self.similarity_calls: list[tuple[str, str]] = []
        self.similarity_one_to_many_calls: list[tuple[str, list[str]]] = []

    def embed(self, text: str) -> np.ndarray:
        self.embed_calls.append(text)
        return _VECTORS.get(text, np.array([0.0, 1.0, 0.0], dtype=float))

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        self.embed_batch_calls.append(list(texts))
        return np.vstack([
            _VECTORS.get(t, np.array([0.0, 1.0, 0.0], dtype=float)) for t in texts
        ])

    def similarity(self, text1: str, text2: str) -> float:
        self.similarity_calls.append((text1, text2))
        emb1 = self.embed(text1).reshape(1, -1)
        emb2 = self.embed(text2).reshape(1, -1)
        score = float(indic_embeddings._cosine_similarity_matrix(emb1, emb2)[0][0])
        return float(np.clip(score, 0.0, 1.0))

    def similarity_one_to_many(self, query: str, candidates: list[str]) -> list[float]:
        self.similarity_one_to_many_calls.append((query, list(candidates)))
        query_emb = self.embed(query).reshape(1, -1)
        candidate_embs = self.embed_batch(candidates)
        scores = indic_embeddings._cosine_similarity_matrix(query_emb, candidate_embs)[0]
        return [float(np.clip(s, 0.0, 1.0)) for s in scores]


@pytest.fixture
def lc_env(monkeypatch):
    """Load BharatRAGLangChainEvaluator with mocked StringEvaluator and spy embedder."""
    class DummyStringEvaluator:
        pass

    fake_lc_core = types.ModuleType("langchain_core")
    fake_lc_eval = types.ModuleType("langchain_core.evaluation")
    fake_lc_eval.StringEvaluator = DummyStringEvaluator

    monkeypatch.setitem(sys.modules, "langchain_core", fake_lc_core)
    monkeypatch.setitem(sys.modules, "langchain_core.evaluation", fake_lc_eval)
    monkeypatch.delitem(sys.modules, "bharatrag.integrations.langchain", raising=False)

    created_embedders: list[CountingFakeEmbedder] = []
    metric_calls: list[str] = []

    def fake_embedder_factory(language: str = "hindi") -> CountingFakeEmbedder:
        embedder = CountingFakeEmbedder(language=language)
        created_embedders.append(embedder)
        return embedder

    class SpyContextRelevance(context_relevance.ContextRelevance):
        def score(self, question: str, contexts: list) -> float:
            metric_calls.append("context_relevance")
            return super().score(question, contexts)

    class SpyGroundedness(groundedness.Groundedness):
        def score(self, answer: str, contexts: list) -> float:
            metric_calls.append("groundedness")
            return super().score(answer, contexts)

    class SpyAnswerRelevance(answer_relevance.AnswerRelevance):
        def score(self, question: str, answer: str) -> float:
            metric_calls.append("answer_relevance")
            return super().score(question, answer)

    monkeypatch.setattr(bharatrag, "IndicEmbedder", fake_embedder_factory)
    monkeypatch.setattr(indic_embeddings, "IndicEmbedder", fake_embedder_factory)
    monkeypatch.setattr(bharatrag, "ContextRelevance", SpyContextRelevance)
    monkeypatch.setattr(bharatrag, "Groundedness", SpyGroundedness)
    monkeypatch.setattr(bharatrag, "AnswerRelevance", SpyAnswerRelevance)

    lc_module = importlib.import_module("bharatrag.integrations.langchain")

    try:
        yield types.SimpleNamespace(
            module=lc_module,
            evaluator_cls=lc_module.BharatRAGLangChainEvaluator,
            embedders=created_embedders,
            metric_calls=metric_calls,
            reset=lambda: (created_embedders.clear(), metric_calls.clear()),
        )
    finally:
        sys.modules.pop("bharatrag.integrations.langchain", None)


def _overall_embed_count(lc_env) -> int:
    lc_env.reset()
    ev = lc_env.evaluator_cls(metric="overall", language="hindi")
    result = ev._evaluate_strings(
        prediction=TWO_CLAIM_ANSWER,
        reference=[CTX_1, CTX_2],
        input=QUESTION,
    )
    assert result == {"score": 0.7067}
    assert lc_env.metric_calls == [
        "context_relevance",
        "groundedness",
        "answer_relevance",
    ]
    embedder = lc_env.embedders[0]
    return len(embedder.embed_calls) + len(embedder.embed_batch_calls)


def test_context_relevance_runs_only_requested_metric(lc_env):
    overall_calls = _overall_embed_count(lc_env)
    lc_env.reset()

    ev = lc_env.evaluator_cls(metric="context_relevance", language="hindi")
    result = ev._evaluate_strings(
        prediction=TWO_CLAIM_ANSWER,
        reference=[CTX_1, CTX_2],
        input=QUESTION,
    )

    assert result == {"score": 0.64}
    assert lc_env.metric_calls == ["context_relevance"]
    assert len(lc_env.embedders) == 1
    embedder = lc_env.embedders[0]
    assert embedder.embed_calls == [QUESTION]
    assert embedder.embed_batch_calls == [[CTX_1, CTX_2]]
    assert len(embedder.embed_calls) + len(embedder.embed_batch_calls) < overall_calls


def test_groundedness_runs_only_requested_metric_and_honors_threshold(lc_env):
    overall_calls = _overall_embed_count(lc_env)
    lc_env.reset()

    ev = lc_env.evaluator_cls(
        metric="groundedness", language="hindi", groundedness_threshold=0.8
    )
    result = ev._evaluate_strings(
        prediction=TWO_CLAIM_ANSWER,
        reference=[CTX_1, CTX_2],
        input=QUESTION,
    )

    assert result == {"score": 0.5}
    assert lc_env.metric_calls == ["groundedness"]
    assert len(lc_env.embedders) == 1
    embedder = lc_env.embedders[0]
    assert embedder.embed_calls == [CLAIM_1, CLAIM_2]
    assert embedder.embed_batch_calls == [[CTX_1, CTX_2], [CTX_1, CTX_2]]
    assert embedder.similarity_calls == []
    assert len(embedder.embed_calls) + len(embedder.embed_batch_calls) < overall_calls


def test_answer_relevance_runs_only_requested_metric(lc_env):
    overall_calls = _overall_embed_count(lc_env)
    lc_env.reset()

    ev = lc_env.evaluator_cls(metric="answer_relevance", language="hindi")
    result = ev._evaluate_strings(
        prediction=TWO_CLAIM_ANSWER,
        reference=[CTX_1, CTX_2],
        input=QUESTION,
    )

    assert result == {"score": 0.48}
    assert lc_env.metric_calls == ["answer_relevance"]
    assert len(lc_env.embedders) == 1
    embedder = lc_env.embedders[0]
    assert embedder.embed_calls == [QUESTION, TWO_CLAIM_ANSWER]
    assert embedder.embed_batch_calls == []
    assert len(embedder.embed_calls) + len(embedder.embed_batch_calls) < overall_calls


def test_overall_metric_delegates_to_evaluate(lc_env):
    ev = lc_env.evaluator_cls(metric="overall", language="hindi")
    result = ev._evaluate_strings(
        prediction=TWO_CLAIM_ANSWER,
        reference=[CTX_1, CTX_2],
        input=QUESTION,
    )

    assert result == {"score": 0.7067}
    assert lc_env.metric_calls == [
        "context_relevance",
        "groundedness",
        "answer_relevance",
    ]
    assert len(lc_env.embedders) == 1


def test_missing_reference_returns_zero_without_loading_embedder(lc_env):
    ev = lc_env.evaluator_cls(metric="groundedness", language="hindi")

    assert ev._evaluate_strings(
        prediction=TWO_CLAIM_ANSWER, reference=None, input=QUESTION
    ) == {"score": 0.0}
    assert ev._evaluate_strings(
        prediction=TWO_CLAIM_ANSWER, reference="", input=QUESTION
    ) == {"score": 0.0}
    assert lc_env.embedders == []
    assert lc_env.metric_calls == []


def test_single_string_and_list_reference_supported(lc_env):
    ev = lc_env.evaluator_cls(metric="context_relevance", language="hindi")

    str_result = ev._evaluate_strings(
        prediction=TWO_CLAIM_ANSWER, reference=CTX_1, input=QUESTION
    )
    list_result = ev._evaluate_strings(
        prediction=TWO_CLAIM_ANSWER, reference=[CTX_1], input=QUESTION
    )

    assert str_result == {"score": 0.8}
    assert list_result == {"score": 0.8}


def test_unknown_kwarg_and_invalid_threshold_raise(lc_env):
    bad_kwarg = lc_env.evaluator_cls(
        metric="answer_relevance", language="hindi", unknown_option=True
    )
    with pytest.raises(TypeError, match="unknown_option"):
        bad_kwarg._evaluate_strings(
            prediction=TWO_CLAIM_ANSWER, reference=CTX_1, input=QUESTION
        )

    bad_threshold = lc_env.evaluator_cls(
        metric="groundedness", language="hindi", groundedness_threshold=1.5
    )
    with pytest.raises(ValueError, match="threshold must be between 0 and 1"):
        bad_threshold._evaluate_strings(
            prediction=TWO_CLAIM_ANSWER, reference=CTX_1, input=QUESTION
        )
