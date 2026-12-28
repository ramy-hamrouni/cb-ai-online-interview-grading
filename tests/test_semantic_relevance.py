"""Offline tests for online_grading/semantic_relevance.py (no API calls).

Run from the repository root:

    python -m unittest discover -s tests -v

The OpenAI client is replaced by a fake, so no key or network access is needed.
"""
import itertools
import os
import sys
import threading
import types
import unittest
from pathlib import Path

os.environ.setdefault("OPENAI_API_KEY", "test-key-not-used")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "online_grading"))

import semantic_relevance as sr  # noqa: E402

FIELDS = ["relevance", "completeness", "depth_of_explanation", "specificity",
          "clarity_coherence", "professional_knowledge_tech_terms"]


def _completion(parsed, refusal=None):
    msg = types.SimpleNamespace(parsed=parsed, refusal=refusal, content=None)
    return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])


class FakeCompletions:
    """Returns scripted grading outputs in call order; competency descriptions on request."""

    def __init__(self, runs, fail_on=None, refuse=False, empty_reason=False):
        self.runs = runs                  # list of (6 scores..., has_complete_sentence)
        self.fail_on = fail_on
        self.refuse = refuse
        self.empty_reason = empty_reason
        self.grading_calls = []
        self._counter = itertools.count()
        self._lock = threading.Lock()

    def parse(self, **kw):
        if kw["response_format"] is sr.CompetencyDescription:
            return _completion(sr.CompetencyDescription(competencyDescription="Ability to test."))
        with self._lock:
            i = next(self._counter)
            self.grading_calls.append(kw)
        if self.fail_on is not None and i == self.fail_on:
            raise ValueError("boom")
        if self.refuse:
            return _completion(None, refusal="refused")
        row = self.runs[i % len(self.runs)]
        vals = {f: sr.CriterionScore(score=row[j],
                                     reason="" if (self.empty_reason and j == 5) else f"{f} reason call {i}")
                for j, f in enumerate(FIELDS)}
        return _completion(sr.ConsolidatedGrading(**vals, has_complete_sentence=row[6]))


class FakeClient:
    def __init__(self, completions):
        self.chat = types.SimpleNamespace(completions=completions)


class _ClientMixin:
    def use_fake(self, runs, **kw):
        fake = FakeCompletions(runs, **kw)
        self._saved = sr.OPENAI_CLIENT
        sr.OPENAI_CLIENT = FakeClient(fake)
        sr._description_cache.clear()
        self.addCleanup(self._restore)
        return fake

    def _restore(self):
        sr.OPENAI_CLIENT = self._saved


# -----------------------------------------------------------------------------
# REQ-003 / REQ-004 / REQ-005: deterministic aggregation
# -----------------------------------------------------------------------------
class TestAggregation(unittest.TestCase):
    def dims(self, *vals):
        return dict(zip(sr.DIMENSION_KEYS, vals))

    def test_configuration_matches_req003(self):
        self.assertEqual(list(sr.CORRECTION_FACTORS.values()), [1, 1.05, 1.05, 1.05, 1.05, 1.05])
        self.assertEqual(list(sr.DIMENSION_WEIGHTS.values()), [30, 12.5, 12.5, 25, 10, 10])
        self.assertEqual((sr.MIN_SENTENCE_SCORE, sr.SHORT_VIDEO_SECONDS, sr.SHORT_VIDEO_MAX_SCORE), (10, 20, 30))

    def test_weighted_base_and_rounding(self):
        d = self.dims(80, 50, 40, 60, 70, 60)
        expected = (80 * 30 + 52.5 * 12.5 + 42 * 12.5 + 63 * 25 + 73.5 * 10 + 63 * 10) / 100
        self.assertAlmostEqual(sr.calculate_base_score(d), expected)
        self.assertEqual(sr.calculate_final_score(d), int(expected + 0.5))

    def test_corrected_score_capped_at_100(self):
        self.assertEqual(sr.corrected_scores(self.dims(100, 100, 100, 100, 100, 100))["completeness"], 100)
        self.assertEqual(sr.calculate_final_score(self.dims(100, 100, 100, 100, 100, 0)), 90)

    def test_half_up_rounding(self):
        self.assertEqual(sr.calculate_final_score(self.dims(40.5, 0, 0, 0, 0, 0)), 12)  # 12.15
        self.assertEqual(int(40.5 + 0.5), 41)

    def test_no_fbp_bonus(self):
        self.assertFalse(hasattr(sr, "FRAMEWORKS_BONUS"))
        self.assertEqual(sr.calculate_final_score(self.dims(*[96] * 6)), int(min(100, (96 * 30 + 100.8 * 70) / 100) + 0.5))

    def test_req004_req005_acceptance_tables(self):
        cases = [  # (seconds, rounded, has_sentence, expected final)
            (5, 0, True, 10), (5, 0, False, 0), (15, 7, True, 10), (15, 25, True, 25),
            (15, 30, True, 30), (15, 85, True, 30), (19.99, 85, True, 30), (20, 85, True, 85),
            (60, 85, True, 85), (None, 85, True, 85), (None, 0, True, 10), (None, 7, False, 7),
            (None, 45, True, 45),
        ]
        for secs, rounded, sent, expected in cases:
            with self.subTest(secs=secs, rounded=rounded, sent=sent):
                self.assertEqual(sr.apply_score_constraints(rounded, sent, secs)[0], expected)

    def test_invalid_durations_rejected(self):
        for bad in (-1, float("nan"), float("inf"), "x", True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                sr.validate_answer_seconds(bad)
        self.assertIsNone(sr.validate_answer_seconds(None))
        self.assertIsNone(sr.validate_answer_seconds("  "))
        self.assertEqual(sr.validate_answer_seconds("12.5"), 12.5)


# -----------------------------------------------------------------------------
# Prompt and schema (REQ-001, REQ-002, REQ-006)
# -----------------------------------------------------------------------------
class TestPrompt(unittest.TestCase):
    def test_system_prompt_contains_all_parts(self):
        p = sr.build_system_prompt()
        for name in ["COMMON_GRADING_INSTRUCTIONS", "RELEVANCE_RUBRIC", "COMPLETENESS_RUBRIC", "DEPTH_RUBRIC",
                     "SPECIFICITY_RUBRIC", "CLARITY_COHERENCE_RUBRIC", "PROFESSIONAL_KNOWLEDGE_RUBRIC",
                     "CRITERION_OUTPUT_INSTRUCTIONS", "SENTENCE_FLAG_OUTPUT_INSTRUCTIONS",
                     "CONSOLIDATED_GRADING_INSTRUCTIONS"]:
            self.assertIn(getattr(sr, name).strip(), p, name)

    def test_time_constraint_and_clarifications_present(self):
        p = sr.build_system_prompt()
        self.assertIn("Participants have between 1 and 3 minutes to answer each interview question", p)
        self.assertIn("Clarification — category (b)", p)
        self.assertIn("Clarification — transcription errors", p)
        self.assertIn("INDEPENDENCE RULE", p)
        self.assertNotIn("Clarification — restated goals", p)
        self.assertNotIn("Clarification — group names", p)

    def test_no_obsolete_criteria(self):
        p = sr.build_system_prompt().lower()
        self.assertNotIn("frameworks & best practices (fbp)", p)
        self.assertEqual(set(sr.ConsolidatedGrading.model_fields),
                         set(FIELDS) | {"has_complete_sentence"})

    def test_user_prompt_inputs(self):
        u = sr.build_user_prompt("Q?", "My answer.", "Problem Solving", "Ability to solve.")
        for part in ("# COMPETENCY", "Name: Problem Solving", "Description: Ability to solve.",
                     "# INTERVIEW QUESTION", "Q?", "# CANDIDATE ANSWER", "My answer."):
            self.assertIn(part, u)

    def test_schema_bounds(self):
        with self.assertRaises(Exception):
            sr.CriterionScore(score=101, reason="x")
        with self.assertRaises(Exception):
            sr.CriterionScore(score=-1, reason="x")


# -----------------------------------------------------------------------------
# Grading: repeated consolidated calls, median per criterion, vote
# -----------------------------------------------------------------------------
RUNS = [
    (60, 50, 40, 70, 80, 55, True),
    (75, 50, 48, 62, 70, 65, False),
    (70, 100, 44, 66, 90, 50, True),
]


class TestGrading(_ClientMixin, unittest.TestCase):
    def test_three_runs_median_reason_and_vote(self):
        fake = self.use_fake(RUNS)
        g = sr.grade_answer("Q?", "Answer text here.", "Problem Solving", "d")
        self.assertEqual(len(fake.grading_calls), 3)
        self.assertEqual({c: v["score"] for c, v in g["scores"].items()},
                         {"REL": 70, "CMP": 50, "DEP": 44, "SPC": 66, "ART": 80, "TEC": 55})
        self.assertTrue(g["has_complete_sentence"])           # 2 of 3
        for c, v in g["scores"].items():                       # reason from the median run
            call = int(v["reason"].rsplit(" ", 1)[1])
            self.assertEqual(RUNS[call][list(sr.CRITERION_RUBRICS).index(c)], v["score"])
        self.assertEqual(len(g["runs"]), 3)

    def test_request_parameters(self):
        fake = self.use_fake(RUNS)
        sr.grade_answer("Q?", "Answer text here.", runs=1)
        kw = fake.grading_calls[0]
        self.assertIs(kw["response_format"], sr.ConsolidatedGrading)
        self.assertEqual(kw["model"], sr.GRADING_LLM)
        self.assertEqual(kw["messages"][0]["content"], sr.build_system_prompt())

    def test_single_run(self):
        fake = self.use_fake(RUNS)
        g = sr.grade_answer("Q?", "Answer text here.", runs=1)
        self.assertEqual(len(fake.grading_calls), 1)
        self.assertEqual(g["scores"]["REL"]["score"], 60)

    def test_failed_call_raises(self):
        self.use_fake(RUNS, fail_on=1)
        with self.assertRaises(RuntimeError):
            sr.grade_answer("Q?", "Answer text here.")

    def test_refusal_and_empty_reason_raise(self):
        self.use_fake(RUNS, refuse=True)
        with self.assertRaises(RuntimeError):
            sr.grade_answer("Q?", "Answer text here.")
        self.use_fake(RUNS, empty_reason=True)
        with self.assertRaises(RuntimeError):
            sr.grade_answer("Q?", "Answer text here.")

    def test_transient_errors_retried(self):
        import httpx
        fake = self.use_fake(RUNS)
        real_parse, calls = fake.parse, {"n": 0}

        def flaky(**kw):
            if kw["response_format"] is sr.ConsolidatedGrading and calls["n"] == 0:
                calls["n"] += 1
                raise sr._openai.APIConnectionError(request=httpx.Request("POST", "https://x"))
            return real_parse(**kw)
        fake.parse = flaky
        saved_sleep, sr.time.sleep = sr.time.sleep, lambda s: None
        try:
            g = sr.grade_answer("Q?", "Answer text here.", runs=1)
        finally:
            sr.time.sleep = saved_sleep
        self.assertEqual(g["scores"]["REL"]["score"], 60)


# -----------------------------------------------------------------------------
# Public interface (REQ-006.1)
# -----------------------------------------------------------------------------
class TestSemanticRelevance(_ClientMixin, unittest.TestCase):
    def test_signature_unchanged(self):
        import inspect
        self.assertEqual(str(inspect.signature(sr.semantic_relevance)),
                         "(question, answer, word_count, category, answer_seconds=None)")

    def test_returns_final_integer(self):
        self.use_fake(RUNS)
        score = sr.semantic_relevance("Q?", "I fixed the outage by rolling back.", 8, "Problem Solving", 60)
        dims = {"relevance": 70, "completeness": 50, "depth_of_explanation": 44, "specificity": 66,
                "clarity_coherence": 80, "professional_knowledge_tech_terms": 55}
        self.assertIsInstance(score, int)
        self.assertEqual(score, sr.calculate_final_score(dims))

    def test_short_video_cap(self):
        self.use_fake([(100, 100, 100, 100, 100, 100, True)])
        self.assertEqual(sr.semantic_relevance("Q?", "I fixed the outage by rolling back.", 8, "PS", 5), 30)
        self.use_fake([(100, 100, 100, 100, 100, 100, True)])
        self.assertEqual(sr.semantic_relevance("Q?", "I fixed the outage by rolling back.", 8, "PS", None), 100)

    def test_minimum_score_for_short_sentence(self):
        fake = self.use_fake([(0, 0, 0, 0, 0, 0, True)])
        self.assertEqual(sr.semantic_relevance("Q?", "I did it.", 3, "PS", 5), 10)   # under 15 chars: raw kept
        self.assertEqual(len(fake.grading_calls), 3)

    def test_blank_answer_scores_zero_without_call(self):
        fake = self.use_fake(RUNS)
        self.assertEqual(sr.semantic_relevance("Q?", "   ", 0, "PS"), 0)
        self.assertEqual(fake.grading_calls, [])

    def test_input_validation(self):
        self.use_fake(RUNS)
        with self.assertRaises(ValueError):
            sr.semantic_relevance("", "answer", 1, "PS")
        with self.assertRaises(ValueError):
            sr.semantic_relevance("Q?", "answer", 1, " ")
        with self.assertRaises(ValueError):
            sr.semantic_relevance("Q?", "an answer here", 3, "PS", answer_seconds=-3)


if __name__ == "__main__":
    unittest.main()
