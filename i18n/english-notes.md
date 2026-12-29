# What the translators found in the English, and what became of it

Translating a text means reading every sentence against the code and the
results beside it. The translators and reviewers of the French and Spanish
(December 2026) wrote down about 130 places where the English looked wrong.

On 2026-12-25 the list was worked through. Each note was checked against the
script, the result file or the page code it rests on. What was wrong was
repaired in English, then in French and Spanish, by one worker per group of
modules, and each group was then read by an independent reviewer. The
commits are named "Course: English errors in modules …" and "Review fixes:
English repairs in modules …"; each says what was wrong and how we know.

In round numbers: 120 repaired, 5 right numbers marked "before rounding",
5 left as they are. This file keeps only what is still open.

When an item here is repaired in the English: for a page, change it, then
`python3 scripts/i18n.py extract <page> --write`, give the changed strings
their French and Spanish, and `check`; for a lesson, make the same change in
the two translations and stamp them.

## Left as they are, and why

- Lesson 07, the cost of a step with and without the cache: the note saw a
  contradiction; there is none (both passages count per decode step).
- Lesson 08: 43.8% is called "barely above" the 33% baseline. Loose, but
  both numbers stand in the sentence.
- Lesson 16: "for that" (it means "to prevent that"). Clear in place.
- Lesson 30: "under 10 epochs" can read as fewer than 10 epochs or as
  10-epoch training. Settling it needs the paper, which is not in the repo.
- Explorable 20: a message no click can reach. Harmless.
- Smaller points inside repaired items, judged loose and not false: lesson
  17 "Since DeepSeek-R1" and "the library way"; lesson 18 "the review's
  seeds"; lesson 19, E as the loss floor and as the number of experts
  (defined at each use); lesson 22 "the vote finds 69.5%"; lesson 36 "all
  of them in seed 1" (true either way).

## Repaired on less than full evidence

- Lesson 06: the link named "smol-course module 3" opens the course root.
  The words "module 3" now stand outside the link; whether module 3 is the
  right one was not checked (no network).
- Lesson 08: "5.5M weights" after the head swap is counted from the
  ViT-tiny layout (5,524,995 with 3 classes); the model was not loaded.
- Lesson 36: the sphere-packing row's date became 2026-04 on the strength
  of its arXiv number (2604.23468).
- Architecture explorer, Nemotron 3 Nano: the trained context now reads
  "512K (…); up to 1M supported", from the record's own words; the paper
  was not opened.

## Found on the way, not repaired

Code, figures and result files of a module were never changed: the lesson
is what was repaired.

- `src/corpus.py` in modules 11 and 12: docstrings say row groups of
  "1,000 lines"; they are rows.
- `modules/06-fine-tuning/python/figures_concept.py`: a docstring still says
  "you train 0.x%".
- Module 18, `hf_compare.py`: its figure divides bytes by 2²⁰; the lesson
  and the explorable count in 10⁶.
- Module 28: a figure writes "MB" for 2²⁰ bytes; the lesson now says so.
- Module 30, `results/expectations.json`: the forecast says NaN at epochs
  15 to 17; the run gave 16, 16, 17. The lesson is right.
- Module 27: the lesson, the quiz and the explorable label sizes counted in
  2²⁰ and 2³⁰ bytes as MB and GB (19,537,920 bytes as "18.6 MB"), without
  saying so. Lessons 28, 29 and 30 now say so.
- Architecture explorer: `lowerFirst` would write "multimax output head",
  where the French and Spanish treat Multimax as a name. Not checked
  whether any path shows it.

## The tools

- Numbers typed in a quiz: the English parser strips commas, so "7,59" is
  759. Right for English. The French and Spanish pages read a decimal comma
  (a translated code segment), except the one numeric question of quizzes
  34 and 35, which the learnkit player reads.
- The learnkit player's own words stay English ("Select all that apply.").
  The French and Spanish of quizzes 34 and 35 therefore keep their own
  "pick all that apply" in the question, where the English dropped it.
- `extract` took a sentence holding `[MASK]` for a CSS selector: repaired
  (`scripts/i18n.py`, with tests). It still never proposes a string with no
  word of two letters or more, such as a placeholder "e.g. 42": add those
  by hand.
