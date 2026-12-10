"""Fast unit tests for dashboard input and benchmark orchestration."""

import bharatrag
from dashboard import utils
from dashboard.benchmark import evaluate_benchmark, load_benchmark
from dashboard.utils import InputValidationError, samples_from_rows


def test_samples_from_rows_splits_context_chunks_and_ignores_empty_rows():
    samples = samples_from_rows(
        [
            {
                "question": "What is BharatRAG?",
                "contexts": "First chunk\n\nSecond chunk",
                "answer": "It evaluates RAG systems.",
            },
            {"question": "", "contexts": "", "answer": ""},
        ]
    )

    assert len(samples) == 1
    assert samples[0].contexts == ("First chunk", "Second chunk")


def test_samples_from_rows_rejects_partial_rows():
    try:
        samples_from_rows(
            [{"question": "Question", "contexts": "Context", "answer": ""}]
        )
    except InputValidationError as error:
        assert "Row 1" in str(error)
    else:
        raise AssertionError("Expected a partial dashboard row to be rejected")


def test_load_benchmark_exposes_languages_and_categories():
    dataset = load_benchmark("data/benchmark.json")

    assert "hindi" in dataset.languages
    assert len(dataset.for_language("hindi")) == 30
    assert "government_scheme" in dataset.categories_for_language("hindi")


def test_evaluate_benchmark_uses_correct_and_hallucinated_answers(monkeypatch):
    dataset = load_benchmark("data/benchmark.json")
    calls = []

    def fake_evaluate(questions, contexts, answers, language):
        calls.append(answers)
        score = 0.8 if answers[0] == dataset.for_language(language)[0].correct_answer else 0.2
        return {
            "context_relevance": score,
            "groundedness": score,
            "answer_relevance": score,
            "overall": score,
        }

    monkeypatch.setattr("dashboard.benchmark.evaluate", fake_evaluate)
    comparison = evaluate_benchmark(dataset, "hindi")

    assert len(calls) == 2
    assert comparison.correct.overall == 0.8
    assert comparison.hallucinated.overall == 0.2


def test_run_evaluation_scores_each_sample_once(monkeypatch):
    samples = [
        utils.EvaluationSample("Q1", ("C1",), "A1"),
        utils.EvaluationSample("Q2", ("C2",), "A2"),
    ]
    monkeypatch.setattr(
        bharatrag.IndicEmbedder, "_load_model", staticmethod(lambda *_: object())
    )
    calls = []

    def fake_score(metric, values):
        def score(self, first, second):
            calls.append((metric, first, second))
            return values[first]
        return score

    monkeypatch.setattr(
        bharatrag.ContextRelevance, "score", fake_score("context", {"Q1": 0.2, "Q2": 0.6})
    )
    monkeypatch.setattr(
        bharatrag.Groundedness, "score", fake_score("ground", {"A1": 0.4, "A2": 0.8})
    )
    monkeypatch.setattr(
        bharatrag.AnswerRelevance, "score", fake_score("answer", {"Q1": 0.6, "Q2": 1.0})
    )

    report = utils.run_evaluation(samples, "english")

    assert calls == [
        ("context", "Q1", ["C1"]),
        ("ground", "A1", ["C1"]),
        ("answer", "Q1", "A1"),
        ("context", "Q2", ["C2"]),
        ("ground", "A2", ["C2"]),
        ("answer", "Q2", "A2"),
    ]
    assert report.samples == (
        utils.SampleEvaluation(samples[0], utils.MetricScores(0.2, 0.4, 0.6, 0.4)),
        utils.SampleEvaluation(samples[1], utils.MetricScores(0.6, 0.8, 1.0, 0.8)),
    )
    assert report.summary == utils.MetricScores(0.4, 0.6, 0.8, 0.6)

    assert bharatrag.evaluate(["Q1"], [["C1"]], ["A1"], "english") == {
        "context_relevance": 0.2,
        "groundedness": 0.4,
        "answer_relevance": 0.6,
        "overall": 0.4,
        "language": "english",
        "num_questions": 1,
    }
