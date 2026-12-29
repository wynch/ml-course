#!/usr/bin/env python3
"""Tests for scripts/quiz_balance.py. Run: python3 -m unittest scripts/test_quiz_balance.py"""

from __future__ import annotations

from pathlib import Path
import shutil
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import i18n  # noqa: E402
import quiz_balance  # noqa: E402
from quiz_balance import Question  # noqa: E402


def ask(right: int, *wrong: int, quiz: str = "01", id: str = "q1", lang: str = "en") -> Question:
    """A question whose right option comes first, given the lengths."""
    return Question(quiz, id, lang, (right, *wrong), 0)


class Length(unittest.TestCase):
    def test_only_what_a_learner_sees_counts(self):
        self.assertEqual(quiz_balance.visible('Use <code class="x">a &lt; b</code>,\n      not&nbsp;<b>a</b>'),
                         "Use a < b, not a")
        self.assertEqual(quiz_balance.visible("keep i < n and n > i"), "keep i < n and n > i")

    def test_longest_and_shortest_need_a_gap(self):
        self.assertTrue(ask(51, 50, 40).longest)
        self.assertFalse(ask(50, 50, 40).longest)
        self.assertTrue(ask(39, 50, 40).shortest)
        self.assertFalse(ask(40, 50, 40).shortest)


class Judging(unittest.TestCase):
    def test_a_right_option_far_longer_or_shorter_is_named(self):
        self.assertIsNone(ask(140, 100, 60).problem)
        self.assertEqual(ask(141, 100, 60).problem, "the right option has 141 characters, the longest wrong one 100")
        self.assertIsNone(ask(60, 100, 120).problem)
        self.assertEqual(ask(59, 100, 120).problem, "the right option has 59 characters, the shortest wrong one 100")

    def test_very_short_options_are_not_judged(self):
        self.assertIsNone(ask(4, 1, 2).problem)     # 0.67 beside 0 and .5
        self.assertIsNone(ask(12, 24, 24).problem)  # twice as short, 12 characters apart
        self.assertIsNotNone(ask(11, 24, 24).problem)

    def test_half_of_a_quiz_may_have_the_longest_right(self):
        half = [ask(11, 10, id="q1"), ask(11, 10, id="q2"), ask(10, 11, 9, id="q3"), ask(10, 11, 9, id="q4")]
        self.assertEqual(quiz_balance.problems(half, every_quiz=False), [])
        more = half[:3] + [ask(11, 10, id="q4")]
        self.assertEqual(quiz_balance.problems(more, every_quiz=False), [
            "01 (en): the right option is the longest in 3 of 4 questions (q1 q2 q4); at most 50% may be"])

    def test_each_language_is_judged_alone(self):
        found = quiz_balance.problems([ask(10, 11, 9), ask(9, 11, 10, lang="es")], every_quiz=False)
        self.assertEqual(found, ["01 (es): the right option is the shortest in 1 of 1 questions (q1); at most 50% may be"])

    def test_all_quizzes_together_are_held_to_less(self):
        quizzes = [ask(right, 11, 9, quiz=quiz, id=id) for quiz in ("01", "02")
                   for id, right in (("q1", 12), ("q2", 10))]
        self.assertEqual(quiz_balance.problems(quizzes, every_quiz=False), [])
        self.assertEqual(quiz_balance.problems(quizzes), [
            "all quizzes (en): the right option is the longest in 50% of 4 questions; at most 35% may be"])


class Reading(unittest.TestCase):
    def test_a_missing_node_is_said(self):
        with mock.patch.object(shutil, "which", lambda name: None):
            with self.assertRaisesRegex(SystemExit, "node is not installed"):
                quiz_balance.evaluate(["[]"])

    def test_options_kept_in_the_page(self):
        page = ('<button class="opt" data-q="q1" data-i="0"><span class="ltr">A</span><span class="txt">'
                '<span class="mono">[9]</span></span></button>\n'
                '<button class="opt" data-q="q1" data-i="1"><span class="ltr">B</span><span class="txt">no</span></button>\n'
                'const QUIZ = {"questions":[{"id":"q1","kind":"single","answer":1}]};\n')
        self.assertEqual(quiz_balance.page_bank("x.html", page, "en"), [
            {"id": "q1", "kind": "single", "answer": 1, "options": ['<span class="mono">[9]</span>', "no"]}])

    def test_a_bank_in_a_file_is_read_from_the_english_one(self):
        # The built 34.fr.json may be old, or not there.
        with mock.patch.object(i18n, "translated", return_value=('{"questions": []}', 0)) as translated:
            quiz_balance.page_bank("34.html", '<lk-quiz id="quiz" src="34.fr.json"></lk-quiz>', "fr")
        translated.assert_called_once_with("quizzes/34.json", "fr")

    def test_a_page_without_questions_is_an_error(self):
        with self.assertRaisesRegex(SystemExit, "x.html: no question bank found"):
            quiz_balance.page_bank("x.html", "<p>Plain</p>", "en")

    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_every_quiz_of_the_course_is_read(self):
        pages = quiz_balance.read_pages()
        import build_reader

        self.assertEqual(len(pages), len(build_reader.MODULES) * len(i18n.LANGUAGES))
        banks = {**pages, **quiz_balance.read_inline()}
        key = lambda questions: [(question["id"], question["kind"], question["answer"]) for question in questions]
        for (quiz, lang), questions in banks.items():
            self.assertTrue(questions, quiz)
            self.assertEqual(key(questions), key(banks[(quiz, "en")]), (quiz, lang))
            for question in questions:
                if question["kind"] == "single":
                    self.assertIn(question["answer"], range(len(question["options"])), (quiz, question["id"]))
                    self.assertGreater(len(question["options"]), 2, (quiz, question["id"]))


if __name__ == "__main__":
    unittest.main()
