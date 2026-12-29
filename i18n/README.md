# Translations

English is the only source. A translation is the English file plus a catalog
of strings; `scripts/i18n.py build` applies it. A translated page is build
output, ignored by git: never edit one. `build` also writes the quiz banks
(`quizzes/04.json`, `04.fr.json`, …), which "Due today" asks missed questions
from; `scripts/build_banks.mjs` reads them out of the quiz pages, and needs
node. How to word a translation: [glossary.md](glossary.md).

## How it works

| Surface | Source of the translation | Output |
|---|---|---|
| A page or script (`.html`, `.js`, `.json`) | `i18n/pages/<path>.json` | `<name>.fr.html` beside the English |
| A lesson or guide (`.md`) | `README.fr.md` beside `README.md` | read by the reader build |
| The reader's shell | `i18n/pages/site/app.js.json`, `site/index.html.json` | `reader/index.fr.html`, `reader/app.fr.js` |
| Titles, tracks, inline quizzes | `i18n/reader.json` | `reader/course-content.fr.js` |

A catalog is a list of segments, one per line:

```json
{"en": ">Reset<", "fr": ">Réinitialiser<", "es": ""}
{"en": "\"canvas-main\"", "skip": "an element id"}
```

- `en` is an exact piece of the English file, with the character on each
  side of it (`>…<`, `"…"`, `` `…` ``), so a word is never taken for a name.
- An empty `fr` means not translated: the English stays. `skip` means never
  translate, and says why.
- White space in `en` matches any white space. Every match is replaced, the
  longest first, in one pass over the English.
- `i18n/pages/<dir>/_shared.json` holds strings common to a folder's pages.
  A page's own segment wins; a `skip` there keeps that string in English.

The build also points each link at the target's translation when it exists,
sets `<html lang>` and the `hreflang` links, and adds a small switcher to a
page that has none. A page with a hand-written `i18n:switcher` block (the
three hubs) is built in every language, even untranslated: the block is fixed.

## Translate a page

```sh
python3 scripts/i18n.py extract explorables/04-attention.html --write
# fill "fr" and "es" in i18n/pages/explorables/04-attention.html.json
python3 scripts/i18n.py build && python3 scripts/i18n.py check
```

`extract` proposes strings; it does not decide. Read its list:

- Mark what is not text `skip`: ids, class names, keys, sample data.
- A word that is both text and a name (`"step"` on an axis, `class="step"`):
  `skip` it and write a longer segment by hand, such as `fillText("step",`;
  the same gives one string two translations. `check` warns when a
  translated string also lands where no text is. If all matches may change
  together (a status the code sets and compares), add `"everywhere": "<why>"`.
- A line over 2,000 characters is taken for data and skipped, with a note.
  If it holds text (quizzes 03, 04), add `--long-lines`: the catalog remembers.
- `python3 scripts/i18n.py shared quizzes --write` collects the strings
  most pages of a folder share. Run it before `extract`.
- The build repoints links to `.html` pages only. A page that loads a
  translated data file needs a segment: `src="34.json"` → `src="34.fr.json"`.
- When the English changes, `check` names each `en` that is gone and counts
  the new strings; `extract --write` adds them and keeps every translation.

## Translate a lesson

Write `README.fr.md` beside `README.md`, then stamp it:
`python3 scripts/i18n.py stamp modules/01-autograd/README.fr.md`.
A lesson's second part (`PART-2.md`, listed in `SECOND_PARTS` of
`scripts/build_reader.py`) works the same way; its titles are in `reader.json`.
`stamp` writes line 1: the English file's name and hash. When the English
changes, the lesson is "stale": still used, and listed by `check` and
`status`. Update it, then stamp again. An untranslated lesson shows the
English text under a one-line note.

## Numbers

After a translation or a review, run `python3 scripts/i18n_nobreak.py --write`.
The glossary asks for `18 000` where the English writes `18,000`; this pass
makes that space a no-break space in every catalog and translated lesson, so
a number never breaks across two lines. Without `--write` it only counts.

Keep the English structure, in order: heading levels, code blocks (byte for
byte), inline code, link and image targets, table rows. A link to a heading
of the same file names the translated heading: `(#la-fin)`. `check` fails
otherwise, with file and line; a stale lesson is exempt until updated.

## Translate the reader

- Buttons and messages: the two catalogs under `i18n/pages/site/`.
- Titles, track names and the inline quiz questions: `i18n/reader.json`
  (`python3 scripts/i18n.py extract reader --write` adds new strings). An
  entry whose `en` no longer matches the build is an error: redo it.
- Build order: `i18n.py build`, `build_reader.py`, `check_offline.py`.

The reader has one shell per language, always built, and one progress store
for all. Opening a language's shell stores the choice, so the app reopens in
it; that language's pages are then saved for offline use.

## Add a language

1. `scripts/i18n.py`: add the code and the language's own name to `LANGUAGES`.
2. `site/sw.js`: add the code to `LANGS`. `site/index.html`: add it to the
   test in the redirect script. `check` fails while these three disagree.
3. `.gitignore`: add the `*.xx.html`, `*.xx.js` and `quizzes/*.xx.json` lines.
4. In each hub's `i18n:switcher` block (the landing, the two galleries) add
   `<a hreflang="xx" lang="xx" title="…" href="index.xx.html">XX</a>`.
5. Add the language's column to [glossary.md](glossary.md), then translate.

## Checks

- `python3 scripts/i18n.py check` fails on: an `en` that no longer occurs; a
  translation that lost its first or last character, a `${…}` or a tag, or
  would end its string (a quote, a line break, a `\`); a built page whose
  tags differ from the English page's; a built script `node --check` rejects
  (weaker without `node`, with a note); a lesson without its line 1 or with
  another structure; a hub switcher that does not link every language; a
  stale `i18n/reader.json` entry. It warns on stale lessons, new strings, a
  translation equal to the English, and a string that is also a name.
- `python3 scripts/i18n.py status`: what is translated, per surface.
- `python3 -m unittest scripts/test_i18n.py`: the tool's tests. CI runs all.

## Known limits

- Figures keep their English labels. Code, command output and recorded
  model text stay in English. An English leaf page has no switcher.
- `palace/tools/build_palace.py` and `scripts/build_pack.py` list a folder's
  `*.html`, built pages included, for now; CI checks the palace first.
- The learnkit quiz player's own buttons and `manifest.webmanifest` are not
  translated. A half-done catalog gives a half-English page.
