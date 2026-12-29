#!/usr/bin/env python3
"""Check that nobody can pass a quiz by picking the longest option.

    python3 scripts/quiz_balance.py            # the report: every quiz, every language
    python3 scripts/quiz_balance.py --check    # exit 1 when a quiz gives its answers away
    python3 scripts/quiz_balance.py --check 19 "reader 01"    # these quizzes only

It reads the single-answer questions of the quizzes in quizzes/ and of the
reader's inline quizzes (QUIZZES in build_reader.py), in each language. The
length of an option is the number of characters a learner sees: no tags,
entities resolved. Translations come from the catalogs, so no build is needed.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import html
import json
import re
import shutil
from statistics import mean, median
import subprocess

import i18n


# In one quiz, the right option may be the longest (or the shortest) in at
# most this share of the questions; over all quizzes, in at most that one.
QUIZ_SHARE = 0.5
TOTAL_SHARE = 0.35
# In one question, the right option may be at most this many times as long as
# the longest wrong one, and at least this many times as long as the shortest.
LONG = 1.4
SHORT = 0.6
# A gap of this many characters or less is never judged: a number, a name or a
# formula may be twice as long as another and give no hint.
FLOOR = 12


@dataclass(frozen=True)
class Question:
    """One single-answer question in one language."""
    quiz: str
    id: str
    lang: str
    lengths: tuple[int, ...]
    answer: int

    @property
    def right(self) -> int:
        return self.lengths[self.answer]

    @property
    def wrong(self) -> list[int]:
        return [length for index, length in enumerate(self.lengths) if index != self.answer]

    @property
    def longest(self) -> bool:
        """Longer than every wrong option. A tie gives nothing away."""
        return self.right > max(self.wrong)

    @property
    def shortest(self) -> bool:
        return self.right < min(self.wrong)

    @property
    def ratio(self) -> float:
        return self.right / mean(self.wrong)

    @property
    def problem(self) -> str | None:
        """Why the right option stands out by its length alone, or None."""
        most, least = max(self.wrong), min(self.wrong)
        if self.right > LONG * most and self.right - most > FLOOR:
            return f"the right option has {self.right} characters, the longest wrong one {most}"
        if self.right < SHORT * least and least - self.right > FLOOR:
            return f"the right option has {self.right} characters, the shortest wrong one {least}"
        return None


# ---------- reading the quizzes ----------

_TAG = re.compile(r"</?[A-Za-z][^<>]*>")
_BANK = re.compile(r"^(?:const|var) QUESTIONS = (\[.*?^\]);", re.S | re.M)
_INLINED = re.compile(r"^const QUIZ = (\{.*\});$", re.M)
_BUTTON = re.compile(r'<button class="opt" data-q="(\w+)" data-i="(\d+)">.*?<span class="txt">(.*?)</span></button>', re.S)
_PLAYER = re.compile(r'<lk-quiz\b[^>]*\bsrc="([^"]+\.json)"')
# Each bank is an array literal of plain values: evaluate it alone, outside the page.
_NODE = """
const banks = JSON.parse(require("fs").readFileSync(0, "utf8"));
const read = (code) => require("vm").runInNewContext("(" + code + ")");
process.stdout.write(JSON.stringify(banks.map(read)));
"""


def visible(text: str) -> str:
    """What a learner sees of a piece of HTML."""
    return i18n.squeeze(html.unescape(_TAG.sub("", text))).strip()


def evaluate(banks: list[str]) -> list[list[dict]]:
    """The value of each JavaScript array, read by node."""
    node = shutil.which("node")
    if not node:
        raise SystemExit("quiz_balance: node is not installed, and the quiz pages cannot be read without it")
    result = subprocess.run([node, "-e", _NODE], input=json.dumps(banks), capture_output=True, text=True)
    if result.returncode:
        raise SystemExit(f"quiz_balance: node could not read a question bank:\n{result.stderr}")
    return json.loads(result.stdout)


def page_bank(page: str, text: str, lang: str) -> str | list[dict]:
    """A page's questions, or the JavaScript array that holds them."""
    script = _BANK.search(text)
    if script:
        return script.group(1)
    inlined = _INLINED.search(text)
    if inlined:
        # Quizzes 03 and 04: the answers are in one JSON line, the options in the page.
        options: dict[str, list[str]] = defaultdict(list)
        for question, index, option in _BUTTON.findall(text):
            if int(index) != len(options[question]):
                raise SystemExit(f"quiz_balance: {page}: the options of {question} are out of order")
            options[question].append(option)
        return [{**question, "options": options[question["id"]]} for question in json.loads(inlined.group(1))["questions"]]
    player = _PLAYER.search(text)
    if player:
        # A translated page names the built file, 34.fr.json: start from the English one.
        source = i18n.english_name(f"quizzes/{player.group(1)}")
        return json.loads(i18n.translated(source, lang)[0])["questions"]
    raise SystemExit(f"quiz_balance: {page}: no question bank found")


def quiz_pages() -> list[str]:
    """The quiz of each module, 05a.html. The folder holds other pages too."""
    return [page for page in i18n.source_pages("quizzes") if re.fullmatch(r"quizzes/\d\d[a-z]?\.html", page)]


def read_pages() -> dict[tuple[str, str], list[dict]]:
    """(quiz, language) -> every question of that page, as the page holds it."""
    found: dict[tuple[str, str], list[dict]] = {}
    scripts: dict[tuple[str, str], str] = {}
    for page in quiz_pages():
        quiz = page.rpartition("/")[2][: -len(".html")]
        english = i18n.read_source(page)
        for lang in i18n.LANGUAGES:
            text = english if lang == "en" else i18n.translated(page, lang, english)[0]
            bank = page_bank(page, text, lang)
            if isinstance(bank, str):
                scripts[(quiz, lang)] = bank
                bank = []  # keeps the place, filled below
            found[(quiz, lang)] = bank
    found.update(zip(scripts, evaluate(list(scripts.values()))))
    return found


def read_inline() -> dict[tuple[str, str], list[dict]]:
    """The same for the short quizzes inside the reader, which hold plain text."""
    import build_reader

    found = {}
    for lang in i18n.LANGUAGES:
        strings = {} if lang == "en" else i18n.reader_strings(lang)
        for module, questions in build_reader.QUIZZES.items():
            key = f"quiz.{module}."
            found[(f"reader {module[:2]}", lang)] = [
                {"id": question["id"], "kind": "single", "answer": question["correct"],
                 "options": [html.escape(strings.get(f"{key}{question['id']}.choice.{index}", choice))
                             for index, choice in enumerate(question["choices"])]}
                for question in questions
            ]
    return found


def single_questions(banks: dict[tuple[str, str], list[dict]]) -> list[Question]:
    return [
        Question(quiz, question["id"], lang, tuple(len(visible(option)) for option in question["options"]),
                 question["answer"])
        for (quiz, lang), questions in banks.items()
        for question in questions if question["kind"] == "single"
    ]


# ---------- judging and showing them ----------

def share(questions: list[Question], what: str) -> float:
    return sum(getattr(question, what) for question in questions) / len(questions)


def grouped(questions: list[Question]) -> dict[tuple[str, str], list[Question]]:
    groups: dict[tuple[str, str], list[Question]] = defaultdict(list)
    for question in questions:
        groups[(question.quiz, question.lang)].append(question)
    return groups


def problems(questions: list[Question], every_quiz: bool = True) -> list[str]:
    """What gives an answer away. The share over all quizzes counts only when
    `questions` holds every quiz."""
    found = []
    for (quiz, lang), group in grouped(questions).items():
        found += [f"{quiz} {question.id} ({lang}): {question.problem}" for question in group if question.problem]
        for what in ("longest", "shortest"):
            if share(group, what) > QUIZ_SHARE:
                count = sum(getattr(question, what) for question in group)
                names = " ".join(question.id for question in group if getattr(question, what))
                found.append(f"{quiz} ({lang}): the right option is the {what} in {count} of {len(group)} "
                             f"questions ({names}); at most {QUIZ_SHARE:.0%} may be")
    for lang in i18n.LANGUAGES if every_quiz else ():
        group = [question for question in questions if question.lang == lang]
        for what in ("longest", "shortest"):
            if group and share(group, what) > TOTAL_SHARE:
                found.append(f"all quizzes ({lang}): the right option is the {what} in {share(group, what):.0%} "
                             f"of {len(group)} questions; at most {TOTAL_SHARE:.0%} may be")
    return found


def report(questions: list[Question]) -> str:
    """One line per quiz. Three numbers in a cell are the languages, in order."""
    langs = list(i18n.LANGUAGES)
    groups = grouped(questions)
    places = max(len(question.lengths) for question in questions)
    letters = "ABCDEFGH"[:places]
    lines = ["Of the single-answer questions: in how many the right option is the longest, the shortest;",
             "how long it is beside the mean of the wrong ones (median); where it stands.",
             f"Each group of three: {', '.join(langs)}.", "",
             f"{'quiz':<11}{'asked':>5}  {'longest':>11}  {'shortest':>11}  {'ratio':>14}  " +
             "".join(f"{letter:>4}" for letter in letters)]

    def row(name: str, by_lang: list[list[Question]]) -> str:
        cell = lambda what, width: " ".join(f"{sum(getattr(q, what) for q in group):>{width}}" for group in by_lang)
        ratio = " ".join(f"{median(q.ratio for q in group):>4.2f}" for group in by_lang)
        stands = "".join(f"{sum(q.answer == place for q in by_lang[0]):>4}" for place in range(places))
        return f"{name:<11}{len(by_lang[0]):>5}  {cell('longest', 3)}  {cell('shortest', 3)}  {ratio}  {stands}"

    for quiz in dict.fromkeys(question.quiz for question in questions):
        lines.append(row(quiz, [groups[(quiz, lang)] for lang in langs]))
    everything = [[question for question in questions if question.lang == lang] for lang in langs]
    lines += ["", row("all", everything)]
    percent = lambda what: " ".join(f"{share(group, what):>3.0%}" for group in everything)
    lines.append(f"{'':<16}  {percent('longest')}  {percent('shortest')}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("quiz", nargs="*", help="the quizzes to read, such as 05a or \"reader 01\"; all by default")
    parser.add_argument("--check", action="store_true", help="name what gives an answer away; exit 1 if anything does")
    args = parser.parse_args()
    questions = single_questions({**read_pages(), **read_inline()})
    unknown = set(args.quiz) - {question.quiz for question in questions}
    if unknown:
        raise SystemExit(f"quiz_balance: no such quiz: {', '.join(sorted(unknown))}")
    if args.quiz:
        questions = [question for question in questions if question.quiz in args.quiz]
    if not args.check:
        print(report(questions))
        return
    found = problems(questions, every_quiz=not args.quiz)
    for line in found:
        print(line)
    quizzes = len({question.quiz for question in questions})
    print(f"quiz balance: {'FAIL' if found else 'PASS'} ({quizzes} quizzes, "
          f"{len(questions) // len(i18n.LANGUAGES)} questions, {len(i18n.LANGUAGES)} languages, {len(found)} problems)")
    raise SystemExit(1 if found else 0)


if __name__ == "__main__":
    main()
