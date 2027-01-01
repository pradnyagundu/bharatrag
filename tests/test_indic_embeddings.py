"""Offline tests for IndicEmbedder model caching and thread safety."""

import sys
import threading
import time
import types

import pytest

from bharatrag.embeddings import indic_embeddings
from bharatrag.embeddings.indic_embeddings import INDIC_MODELS, IndicEmbedder


@pytest.fixture
def isolated_model_cache():
    """Start each test with an empty cache and restore its prior contents."""
    original = dict(indic_embeddings._model_cache)
    indic_embeddings._model_cache.clear()
    try:
        yield indic_embeddings._model_cache
    finally:
        indic_embeddings._model_cache.clear()
        indic_embeddings._model_cache.update(original)


def _install_fake_sentence_transformers(monkeypatch, factory) -> None:
    """Inject a fake sentence_transformers module without importing PyTorch."""
    fake_module = types.ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = factory
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)


def test_concurrent_load_initializes_model_once(monkeypatch, isolated_model_cache):
    """Concurrent callers for the same language must construct one model."""
    num_threads = 5
    start_barrier = threading.Barrier(num_threads)
    calls_lock = threading.Lock()
    calls = []

    class FakeSentenceTransformer:
        def __init__(self, model_name: str):
            with calls_lock:
                calls.append(model_name)
            # Hold construction open so unsynchronized callers race the cache miss.
            time.sleep(0.05)
            self.model_name = model_name

    _install_fake_sentence_transformers(monkeypatch, FakeSentenceTransformer)

    results = [None] * num_threads
    errors = []

    def worker(index: int) -> None:
        try:
            start_barrier.wait(timeout=5)
            results[index] = IndicEmbedder(language="hindi").model
        except BaseException as exc:  # pragma: no cover - surfaced by assertion below
            errors.append(exc)

    threads = [
        threading.Thread(target=worker, args=(i,)) for i in range(num_threads)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
        assert not thread.is_alive(), "Worker thread hung while loading model"

    assert errors == []
    assert calls == [INDIC_MODELS["hindi"]]
    assert results[0] is not None
    assert all(model is results[0] for model in results)


def test_cached_model_is_reused_without_reloading(monkeypatch, isolated_model_cache):
    """Repeated initialization for the same language reuses the cached model."""
    calls = []

    class FakeSentenceTransformer:
        def __init__(self, model_name: str):
            calls.append(model_name)
            self.model_name = model_name

    _install_fake_sentence_transformers(monkeypatch, FakeSentenceTransformer)

    first = IndicEmbedder(language="hindi")
    second = IndicEmbedder(language="hindi")

    assert calls == [INDIC_MODELS["hindi"]]
    assert second.model is first.model


def test_failed_load_releases_lock_and_does_not_cache(monkeypatch, isolated_model_cache):
    """A load failure must not poison the cache or leave the lock held."""
    attempts = 0

    class FlakySentenceTransformer:
        def __init__(self, model_name: str):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError("transient download failure")
            self.model_name = model_name

    _install_fake_sentence_transformers(monkeypatch, FlakySentenceTransformer)

    with pytest.raises(RuntimeError, match="transient download failure"):
        IndicEmbedder(language="hindi")

    assert "hindi" not in isolated_model_cache

    recovered = IndicEmbedder(language="hindi")
    assert attempts == 2
    assert isolated_model_cache["hindi"] is recovered.model
