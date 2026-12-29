#!/usr/bin/env python3
"""Translate the course from catalogs of strings. English is the only source.

    python3 scripts/i18n.py extract <source file> [--write] [--long-lines]
    python3 scripts/i18n.py extract reader [--write]
    python3 scripts/i18n.py shared <dir> [--write]
    python3 scripts/i18n.py build
    python3 scripts/i18n.py check
    python3 scripts/i18n.py status
    python3 scripts/i18n.py stamp <translated .md>

How it works, and how to translate: i18n/README.md.
"""

from __future__ import annotations

import argparse
import bisect
from collections import Counter
from functools import lru_cache
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
I18N = ROOT / "i18n"
CATALOGS = I18N / "pages"
READER_STRINGS = I18N / "reader.json"

# Every language the course exists in, with its own name. English comes first:
# it is the source. To add a language, see i18n/README.md.
LANGUAGES = {"en": "English", "fr": "Français", "es": "Español"}
LANGS = tuple(code for code in LANGUAGES if code != "en")
_CODES = "|".join(LANGS)

# The reader's shell is written by build_reader.py, into reader/, through
# render_shell() below. `build` leaves these two sources alone.
SHELL = {"site/index.html": "reader/index.html", "site/app.js": "reader/app.js"}
# Pages that exist in every language whatever the catalogs say.
ALWAYS = {"reader/index.html"}

# Tags that stay inside a run of text; any other tag ends the run.
INLINE = {"a", "b", "strong", "i", "em", "code", "span", "sub", "sup", "br",
          "kbd", "var", "small", "mark", "abbr"}
VOID = {"br", "wbr", "img", "input", "hr", "meta", "link"}
# Attributes whose value is text for a reader.
ATTRS = {"title", "alt", "placeholder", "aria-label"}
META = {"description", "og:title", "og:description", "twitter:title", "twitter:description"}
# A longer line is inlined data: nothing is proposed from it.
MAX_LINE = 2000

SWITCHER = re.compile(r"(<!-- i18n:switcher -->)(.*?)(<!-- /i18n:switcher -->)", re.S)
PILL = re.compile(r"<!-- i18n:pill -->.*?<!-- /i18n:pill -->\n?", re.S)
ALTERNATE = re.compile(r'<link rel="alternate" hreflang="[^"]*" href="[^"]*">\n?')
LESSON_STAMP = re.compile(r"<!-- i18n: source=(\S+) sha256=([0-9a-f]{12}) -->")
LANG_SUFFIX = re.compile(rf"\.({_CODES})(\.[A-Za-z0-9]+)$")
LANG_FILE = re.compile(rf"\.({_CODES})\.[A-Za-z0-9]+(?:\.html)?$")


# ---------- names ----------

def sibling(path: str, lang: str) -> str:
    """The translated sibling of a source path: x.html -> x.fr.html."""
    if lang == "en":
        return path
    stem, dot, extension = path.rpartition(".")
    return f"{stem}.{lang}{dot}{extension}"


def lang_of(name: str) -> str | None:
    """The language a generated file is in, read from its name; None for English.

    Matches x.fr.html, app.fr.js, 34.fr.json, README.fr.md and the reader's
    view of it, README.fr.md.html.
    """
    found = LANG_FILE.search(name.rsplit("/", 1)[-1])
    return found.group(1) if found else None


def english_name(path: str) -> str:
    """The source path a translated path stands beside."""
    head, slash, name = path.rpartition("/")
    return head + slash + re.sub(rf"\.({_CODES})(\.[A-Za-z0-9]+(?:\.html)?)$", r"\2", name)


def normalize(path: str) -> str:
    parts: list[str] = []
    for part in path.split("/"):
        if not part or part == ".":
            continue
        if part == "..":
            if parts:
                parts.pop()
        else:
            parts.append(part)
    return "/".join(parts)


def squeeze(text: str) -> str:
    return re.sub(r"\s+", " ", text)


# ---------- matching ----------

@lru_cache(maxsize=None)
def pattern(en: str) -> re.Pattern[str]:
    """`en` as a pattern: any run of whitespace matches any run of whitespace."""
    parts = re.split(r"(\s+)", en)
    return re.compile("".join(r"\s+" if part.isspace() else re.escape(part) for part in parts if part))


def occurs(en: str, text: str) -> bool:
    anchor = max(en.split(), key=len, default="")
    return anchor in text and bool(pattern(en).search(text))


def choose(text: str, entries: list[tuple[str, str, bool]]) -> list[tuple[int, int, str]]:
    """Every match of every entry in `text`, longest first, none overlapping.

    An entry is (en, replacement, own): a page's own segment beats a shared
    one of the same length.
    """
    found = []
    for order, (en, new, own) in enumerate(entries):
        anchor = max(en.split(), key=len, default="")
        if anchor not in text:
            continue
        for match in pattern(en).finditer(text):
            found.append((match.start() - match.end(), not own, match.start(), order, match.end(), new))
    found.sort()
    starts: list[int] = []
    ends: dict[int, int] = {}
    chosen = []
    for _, _, start, _, end, new in found:
        at = bisect.bisect_right(starts, start)
        if at and ends[starts[at - 1]] > start:
            continue
        if at < len(starts) and starts[at] < end:
            continue
        starts.insert(at, start)
        ends[start] = end
        chosen.append((start, end, new))
    chosen.sort()
    return chosen


def replace(text: str, entries: list[tuple[str, str, bool]]) -> tuple[str, int]:
    """Apply the entries to `text` in one pass over the original."""
    chosen = choose(text, entries)
    if not chosen:
        return text, 0
    out = []
    position = 0
    for start, end, new in chosen:
        out.append(text[position:start])
        out.append(inside_placeholders(new, entries))
        position = end
    out.append(text[position:])
    return "".join(out), len(chosen)


def inside_placeholders(new: str, entries: list[tuple[str, str, bool]]) -> str:
    """Translate the strings that sit inside a translation's ${…} code.

    A placeholder is code, copied as it is from the English, so a string in it
    is still English: `${done ? "Saved" : "Save"}`. Prose is never touched twice.
    """
    spans = placeholders(new)
    if not spans:
        return new
    out = []
    position = 0
    for start, end in spans:
        out.append(new[position:start + 2])
        out.append(replace(new[start + 2:end - 1], entries)[0])
        position = end - 1
    out.append(new[position:])
    return "".join(out)


def usable(segment: dict, lang: str) -> bool:
    return "skip" not in segment and bool(segment.get(lang))


def entries_for(segments: list[tuple[dict, bool]], lang: str) -> list[tuple[str, str, bool]]:
    """The (en, translation, own) entries that one language applies."""
    seen = set()
    entries = []
    for segment, own in sorted(segments, key=lambda pair: not pair[1]):
        key = squeeze(segment["en"])
        if key in seen:
            continue  # the page's own segment already settles this string
        if usable(segment, lang):
            entries.append((segment["en"], segment[lang], own))
        elif "skip" not in segment:
            continue  # not translated here: a shared segment may still fill it
        seen.add(key)
    return entries


def apply_segments(text: str, segments: list[tuple[dict, bool]], lang: str) -> tuple[str, int]:
    """Translate `text` with (segment, own) pairs; returns it and the match count."""
    return replace(text, entries_for(segments, lang))


# ---------- a small JavaScript lexer ----------

class Tok:
    __slots__ = ("kind", "start", "end", "text", "parts")

    def __init__(self, kind, start, end, text="", parts=None):
        self.kind, self.start, self.end, self.text, self.parts = kind, start, end, text, parts


_JS = re.compile(r"""
    (?P<ws>\s+)
  | (?P<comment>//[^\n]*|/\*.*?\*/)
  | (?P<string>"(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*')
  | (?P<number>(?:0[xXbBoO][\da-fA-F_]+|(?:\d[\d_]*\.?[\d_]*|\.\d[\d_]*)(?:[eE][+-]?\d+)?)n?)
  | (?P<word>[A-Za-z_$ª-￿][\w$]*)
  | (?P<punct>>>>=|\.\.\.|===|!==|\*\*=|<<=|>>=|>>>|&&=|\|\|=|\?\?=|=>|==|!=|<=|>=|&&|\|\||\?\?
              |\?\.|\+\+|--|\+=|-=|\*=|/=|%=|&=|\|=|\^=|\*\*|<<|>>|[{}()\[\];,.<>+\-*/%&|^!~?:=@\#\\])
""", re.S | re.X)
_REGEX = re.compile(r"/(?![*/])(?:[^/\\\[\n]|\\[^\n]|\[(?:[^\]\\\n]|\\[^\n])*\])+/[A-Za-z]*")
_TEMPLATE_TEXT = re.compile(r"[^`\\$]+")
# After one of these words a slash opens a regex, not a division.
_REGEX_AFTER = {"return", "typeof", "instanceof", "in", "of", "new", "delete", "void",
                "throw", "case", "do", "else", "yield", "await"}


def lex(text: str, position: int, end: int, out: list[Tok], in_expression: bool = False) -> int:
    """Lex text[position:end] into `out`.

    Inside a template's ${…} (`in_expression`), stops at the closing brace and
    returns its index; otherwise returns `end`.
    """
    depth = 0
    last: Tok | None = None  # the last token that is neither space nor comment
    while position < end:
        char = text[position]
        if char == "`":
            token = lex_template(text, position, end)
            if token is None:
                token = Tok("punct", position, position + 1, "`")
            out.append(token)
            last = token
            position = token.end
            continue
        if char == "/" and regex_may_start(last):
            match = _REGEX.match(text, position, end)
            if match:
                token = Tok("regex", position, match.end())
                out.append(token)
                last = token
                position = match.end()
                continue
        match = _JS.match(text, position, end)
        if not match:
            position += 1
            continue
        kind = match.lastgroup
        if kind == "punct":
            if in_expression:
                if char == "{":
                    depth += 1
                elif char == "}":
                    if depth == 0:
                        return position
                    depth -= 1
            token = Tok(kind, position, match.end(), match.group())
        elif kind == "word":
            token = Tok(kind, position, match.end(), match.group())
        else:
            token = Tok(kind, position, match.end())
        out.append(token)
        if kind not in ("ws", "comment"):
            last = token
        position = match.end()
    return end


def regex_may_start(last: Tok | None) -> bool:
    if last is None:
        return True
    if last.kind == "punct":
        return last.text not in (")", "]", "++", "--")
    return last.kind == "word" and last.text in _REGEX_AFTER


def lex_template(text: str, start: int, end: int) -> Tok | None:
    """One template literal from its backtick; None when it never closes."""
    parts = []
    position = start + 1
    while position < end:
        char = text[position]
        if char == "\\":
            position += 2
        elif char == "`":
            return Tok("template", start, position + 1, parts=parts)
        elif char == "$" and text.startswith("${", position):
            inner: list[Tok] = []
            close = lex(text, position + 2, end, inner, in_expression=True)
            if close >= end:
                return None
            parts.append((position, close + 1, inner))
            position = close + 1
        elif char == "$":
            position += 1
        else:
            position = _TEMPLATE_TEXT.match(text, position, end).end()
    return None


def placeholders(text: str) -> list[tuple[int, int]]:
    """The spans of the top-level ${…} in a piece of template text."""
    spans = []
    position = 0
    while True:
        position = text.find("${", position)
        if position < 0:
            return spans
        close = lex(text, position + 2, len(text), [], in_expression=True)
        if close >= len(text):
            return spans
        spans.append((position, close + 1))
        position = close + 1


# ---------- what counts as prose ----------

_LETTERS = re.compile(r"[^\W\d_]{2,}")
_NOISE = re.compile(r"&#?\w+;|\\u[0-9a-fA-F]{4}|\\x[0-9a-fA-F]{2}|\\[nrtbfv0]|+")
_WORD = re.compile(r"[^\W\d_]+(?:[-'’][^\W\d_]+)*")
_CORE = re.compile(r"[^\W\d_](?:.*[^\W\d_])?", re.S)
_FONTS = re.compile(r"\b(?:sans-serif|serif|monospace|system-ui|ui-monospace)\b|\b\d+(?:\.\d+)?(?:px|pt|rem|em)\b")
_SELECTOR = re.compile(
    # An attribute selector follows a name or opens the string: `a[href]`,
    # `[hidden]`. A bracket after a space is prose: "starts as [MASK] and".
    r"(?:^|[\s,>+~(])[.#][A-Za-z_-]|(?:^|[\w\]*.)>+~,])\[[\w-]+(?:[~|^$*]?=|\])"
    r"|:(?:checked|hover|focus|active|disabled|not|first-child|last-child|nth-child|root|before|after)\b")


def wordy(text: str) -> bool:
    """True when the text holds a word of two letters or more."""
    return bool(_LETTERS.search(_NOISE.sub(" ", text)))


def words(text: str) -> list[str]:
    found = []
    for token in _NOISE.sub(" ", text).split():
        core = _CORE.search(token)
        if core and _WORD.fullmatch(core.group()) and len(core.group()) >= 2:
            found.append(core.group())
    return found


def code_token(text: str) -> bool:
    """A URL, or one token that is a path, a file name, a colour or an identifier."""
    text = text.strip()
    if not text:
        return True
    if re.match(r"(?:[a-z][a-z0-9+.-]*:)?//|(?:https?|mailto|data|file|blob|javascript):", text):
        return True
    if re.search(r"\s", text):
        return False
    bare = text.rstrip(".,:;!?…")
    if "/" in text:
        return True
    if re.fullmatch(r"[\w-]+(?:\.[\w-]+)*\.[A-Za-z][A-Za-z0-9]{0,4}", bare):
        return True  # a file name
    if re.fullmatch(r"#[0-9a-fA-F]{3,8}", text):
        return True
    if re.fullmatch(r"[\w$]+(?:[-_.:][\w$]+)+", bare) and not re.fullmatch(r"[A-Z][a-z]+(?:-[A-Za-z]+)+", bare):
        return True  # kebab, snake, dotted
    return bool(re.search(r"[a-z][A-Z]|[A-Za-z]\d|\d[A-Za-z]|_", bare))  # camelCase, names with digits


def not_text(text: str) -> bool:
    """A string of code, never prose: also a selector, a font, a CSS function."""
    text = text.strip()
    if code_token(text) or text == "use strict":
        return True
    if re.fullmatch(r"(?:[a-zA-Z-]+\d*\([^)]*\)[\s,]*)+", text):
        return True  # rgb(…), translate(…) …
    if _FONTS.search(text) and len(text.split()) <= 6:
        return True
    if re.fullmatch(r"[\w\s.#>\[\]=\"'\\:,*()+~^$|-]+", text) and _SELECTOR.search(text):
        return True
    return False


def prose(text: str, relaxed: bool = False) -> bool:
    """Two words or more, or one capitalised word of three letters or more.

    `relaxed` (the string is known to be shown): one word is enough.
    """
    if not_text(text):
        return False
    found = words(text)
    if len(found) >= 2 or (relaxed and found):
        return True
    if len(found) == 1:
        if len(found[0]) >= 3 and found[0][0].isupper():
            return True
        # A piece of a sentence built by concatenation: " of ", "Answer: ".
        return text != text.strip(" ")
    return False


# ---------- markup: text runs and attributes ----------

class Piece:
    """One piece of markup: text, a tag, a comment, or an edge of a string."""
    __slots__ = ("kind", "start", "end", "name", "closing", "attrs", "solo")

    def __init__(self, kind, start, end, name="", closing=False, attrs=(), solo=False):
        self.kind, self.start, self.end = kind, start, end
        self.name, self.closing, self.attrs, self.solo = name, closing, attrs, solo

    @property
    def boundary(self) -> bool:
        return self.kind != "text" and not (self.kind == "tag" and self.name in INLINE)


_TAG_START = re.compile(r"<(?:/?[A-Za-z]|!)")
_TAG_NAME = re.compile(r"<(/?)([A-Za-z][^\s/>]*)")
_ATTR = re.compile(r"""([^\s=<>/"'`\\]+)(?:\s*=\s*(?:(\\?["'])(.*?)\2|[^\s>"'`]+))?""", re.S)
_SPACE = re.compile(r"\s+")
_MID_TAG = re.compile(r"""[^<>]*["'][^<>]*>""")


def scan_markup(source: str, start: int, end: int, in_string: bool = False) -> list[Piece]:
    """Cut source[start:end] into pieces. `source` may have its ${…} masked."""
    pieces: list[Piece] = []
    position = start
    if in_string:
        # A string may open in the middle of a tag: `">Open</a>`.
        first = source.find("<", start, end)
        match = _MID_TAG.match(source, start, first if first >= 0 else end)
        if match:
            pieces.append(Piece("tag", start, match.end(), name="?"))
            position = match.end()
    while position < end:
        at = source.find("<", position, end)
        while at >= 0 and not _TAG_START.match(source, at, end):
            at = source.find("<", at + 1, end)
        if at < 0:
            pieces.append(Piece("text", position, end))
            break
        if at > position:
            pieces.append(Piece("text", position, at))
        if source.startswith("<!", at):
            close = source.find("-->" if source.startswith("<!--", at) else ">", at, end)
            stop = end if close < 0 else close + (3 if source.startswith("<!--", at) else 1)
            pieces.append(Piece("comment", at, stop))
            position = stop
            continue
        match = _TAG_NAME.match(source, at, end)
        closing, name = bool(match.group(1)), match.group(2).lower()
        position = match.end()
        attrs = []
        solo = name in VOID
        while True:
            space = _SPACE.match(source, position, end)
            if space:
                position = space.end()
            if position >= end:
                break  # the tag runs past the end of the string
            if source[position] == ">":
                position += 1
                break
            if source.startswith("/>", position):
                solo = True
                position += 2
                break
            attr = _ATTR.match(source, position, end)
            if attr:
                attrs.append((attr.group(1).lower(), attr.start(), attr.end(),
                              attr.group(3) if attr.group(2) else None))
                position = attr.end()
            else:
                position += 1
        pieces.append(Piece("tag", at, position, name, closing, attrs, solo))
        if name in ("script", "style") and not closing and not solo:
            close = re.compile(rf"</{name}\b", re.I).search(source, position, end)
            stop = close.start() if close else end
            pieces.append(Piece("raw", position, stop, name))
            position = stop
    return pieces


class Element:
    __slots__ = ("open", "children", "close")

    def __init__(self, open_piece):
        self.open, self.children, self.close = open_piece, [], None


def nest(group: list[Piece]) -> list:
    """Pair the inline tags of one run into a small tree."""
    root: list = []
    stack = [root]
    opened: list[Element] = []
    for piece in group:
        if piece.kind == "text" or piece.solo:
            stack[-1].append(piece)
        elif piece.closing:
            match = next((i for i in range(len(opened) - 1, -1, -1) if opened[i].open.name == piece.name), None)
            if match is None:
                stack[-1].append(piece)
                continue
            del opened[match + 1:], stack[match + 2:]
            opened.pop().close = piece
            stack.pop()
        else:
            element = Element(piece)
            stack[-1].append(element)
            opened.append(element)
            stack.append(element.children)
    return root


def node_start(node) -> int:
    return node.open.start if isinstance(node, Element) else node.start


def node_end(node) -> int:
    if isinstance(node, Element):
        if node.close:
            return node.close.end
        return node_end(node.children[-1]) if node.children else node.open.end
    return node.end


def node_wordy(node, source: str) -> bool:
    if isinstance(node, Element):
        return any(node_wordy(child, source) for child in node.children)
    return node.kind == "text" and wordy(source[node.start:node.end])


def emit_runs(nodes: list, left: int, right: int, source: str, out: list[tuple[int, int]]) -> None:
    """Add the runs of text among `nodes` to `out`, each with its delimiters.

    `left` and `right` are the indexes of the delimiters around the nodes. An
    empty element at either end is left out. Without text of its own at this
    level, each element is looked into on its own.
    """
    nodes = list(nodes)
    is_text = lambda node: isinstance(node, Piece) and node.kind == "text"
    blank = lambda node: is_text(node) and not source[node.start:node.end].strip()
    while True:
        k = 0
        while k < len(nodes) and blank(nodes[k]):
            k += 1
        if k < len(nodes) and not is_text(nodes[k]) and not node_wordy(nodes[k], source):
            left = node_end(nodes[k]) - 1
            nodes = nodes[k + 1:]
        else:
            break
    while True:
        k = len(nodes) - 1
        while k >= 0 and blank(nodes[k]):
            k -= 1
        if k >= 0 and not is_text(nodes[k]) and not node_wordy(nodes[k], source):
            right = node_start(nodes[k])
            nodes = nodes[:k]
        else:
            break
    if not any(node_wordy(node, source) for node in nodes):
        return
    if any(is_text(node) and node_wordy(node, source) for node in nodes):
        out.append((left, right + 1))
        return
    for node in nodes:
        if isinstance(node, Element) and node_wordy(node, source):
            emit_runs(node.children, node.open.end - 1,
                      node.close.start if node.close else right, source, out)


def markup_spans(source: str, pieces: list[Piece]) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """The text runs and the text attributes among the pieces, as spans."""
    runs: list[tuple[int, int]] = []
    group: list[Piece] = []
    left: Piece | None = None
    pre = 0  # inside <pre>: a code listing, which stays as it is
    for piece in pieces:
        if not piece.boundary:
            group.append(piece)
            continue
        if group and left is not None and not pre:
            emit_runs(nest(group), left.end - 1, piece.start, source, runs)
        if piece.kind == "tag" and piece.name == "pre":
            pre = max(0, pre + (-1 if piece.closing else 1))
        group = []
        left = piece
    attrs = []
    for piece in pieces:
        if piece.kind != "tag" or piece.closing:
            continue
        values = {name: value for name, _, _, value in piece.attrs}
        meta = piece.name == "meta" and (values.get("name") in META or values.get("property") in META)
        for name, start, end, value in piece.attrs:
            if value is None or not wordy(value) or code_token(value):
                continue
            if name in ATTRS or (meta and name == "content") or (name == "label" and piece.name.startswith("lk-")):
                attrs.append((start, end))
    inside = lambda span: any(a <= span[0] and span[1] <= b for a, b in runs)
    return runs, [span for span in attrs if not inside(span)]


# ---------- extraction ----------

_COMPARE = {"===", "!==", "==", "!="}
# Calls whose text argument names a thing, or speaks to a developer (an Error,
# the console): it is never shown to a learner.
_LOOKUPS = {"getElementById", "querySelector", "querySelectorAll", "closest", "matches",
            "createElement", "createElementNS", "addEventListener", "removeEventListener",
            "getAttribute", "hasAttribute", "removeAttribute", "getItem", "setItem",
            "removeItem", "getContext", "matchMedia", "require", "Error", "TypeError",
            "RangeError", "log", "warn", "error", "info", "debug"}
# Properties and keys whose value is shown, and those whose value is code.
_SHOWN = {"textContent", "innerHTML", "innerText", "title", "placeholder", "alt", "ariaLabel"}
_SHOWN_CALLS = {"fillText", "strokeText", "alert", "confirm"}
_CODE = {"className", "id", "type", "href", "src", "font", "fillStyle", "strokeStyle",
         "cssText", "htmlFor", "rel", "target"}
_SHOWN_KEYS = {"label", "title", "text", "caption", "hint", "tooltip", "placeholder",
               "heading", "message", "note", "legend", "desc", "description"}
_CODE_KEYS = {"id", "kind", "type", "code", "cls", "className", "class", "key", "href",
              "url", "path", "file", "selector", "color", "fill", "stroke", "font"}
_JSON_CODE_KEYS = _CODE_KEYS | {"src"}
# Under these keys a name is one token. Three plain words or more are a label:
# `code: "read the code"` in a table of labels whose keys are the kinds.
_NAME_KEYS = {"id", "kind", "type", "code", "key"}
_PHRASE = re.compile(r"[^\W\d_]+(?:[ '’-][^\W\d_]+){2,}[.!?…]?")


def shown_names(tokens: list[Tok], names: set[str], inside: bool = False) -> None:
    """Collect the properties a script shows: `status` in `el.textContent = s.status`.

    A string stored under such a name is text for a reader, even one bare word.
    """
    tokens = [token for token in tokens if token.kind not in ("ws", "comment")]
    showing = inside
    for index, token in enumerate(tokens):
        if token.kind == "punct" and token.text in (";", "{", "}") and not inside:
            showing = False
        elif token.text in ("=", "+=") and index and tokens[index - 1].text in _SHOWN:
            showing = True
        elif showing and token.kind == "word" and index and tokens[index - 1].text == ".":
            # A method is called and a compared property is tested: neither is shown.
            if index + 1 == len(tokens) or (tokens[index + 1].text != "(" and tokens[index + 1].text not in _COMPARE):
                names.add(token.text)
        if token.kind == "template":
            for _, _, inner in token.parts:
                shown_names(inner, names, showing)


def statement_target(text: str, tokens: list[Tok], index: int, shown: set[str]) -> str | None:
    """What the statement around a token feeds: "shown", "code" or None."""
    depth = 0
    for j in range(index - 1, max(-1, index - 60), -1):
        token = tokens[j]
        if token.kind != "punct":
            continue
        if token.text in (")", "]"):
            depth += 1
        elif token.text in ("(", "["):
            if depth == 0 and j and tokens[j - 1].text in _SHOWN_CALLS:
                return "shown"
            if depth == 0 and j and tokens[j - 1].text == "setAttribute" and j + 1 < index:
                # The first argument names the attribute; the rest is its value.
                name = tokens[j + 1]
                return "shown" if name.kind == "string" and text[name.start + 1:name.end - 1] in ATTRS else "code"
            depth = max(0, depth - 1)
        elif depth == 0 and token.text in (";", "{", "}"):
            return None
        elif depth == 0 and token.text in ("=", "+=") and j and tokens[j - 1].kind == "word":
            name = tokens[j - 1].text
            if name in _SHOWN or name in shown:
                return "shown"
            styled = j >= 3 and tokens[j - 2].text == "." and tokens[j - 3].text in ("style", "dataset")
            return "code" if name in _CODE or styled else None
    return None


def key_of(tokens: list[Tok], index: int, text: str) -> str | None:
    """The object key a value sits under, as in `key: "value"`."""
    if index < 2 or tokens[index - 1].text != ":":
        return None
    key = tokens[index - 2]
    if index >= 3 and tokens[index - 3].text not in ("{", ","):
        return None
    if key.kind == "word":
        return key.text
    return text[key.start + 1:key.end - 1] if key.kind == "string" else None


def label_table(tokens: list[Tok], index: int) -> list[int]:
    """The values of the object a string sits in, when it holds only
    `key: "string"` pairs; an empty list otherwise."""
    def pair(at: int) -> bool:
        return (at >= 2 and tokens[at].kind in ("string", "template") and tokens[at - 1].text == ":"
                and tokens[at - 2].kind in ("word", "string"))

    if not pair(index):
        return []
    first = index
    while first >= 4 and tokens[first - 3].text == "," and pair(first - 4):
        first -= 4
    if first < 3 or tokens[first - 3].text != "{":
        return []
    values = [first]
    while values[-1] + 4 < len(tokens) and tokens[values[-1] + 1].text == "," and pair(values[-1] + 4):
        values.append(values[-1] + 4)
    last = values[-1] + 1
    if last < len(tokens) and tokens[last].text == ",":
        last += 1
    return values if last < len(tokens) and tokens[last].text == "}" else []


def js_spans(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """The spans of script text[start:end] worth proposing."""
    tokens: list[Tok] = []
    lex(text, start, end, tokens)
    shown: set[str] = set()
    shown_names(tokens, shown)
    spans: list[tuple[int, int]] = []
    js_walk(text, tokens, spans, shown)
    return spans


def js_walk(text: str, tokens: list[Tok], spans: list[tuple[int, int]], shown: set[str]) -> None:
    tokens = [token for token in tokens if token.kind not in ("ws", "comment")]
    verdicts: dict[int, str] = {}
    for index, token in enumerate(tokens):
        if token.kind == "template":
            for _, _, inner in token.parts:
                js_walk(text, inner, spans, shown)
        if token.kind not in ("string", "template"):
            continue
        body = text[token.start + 1:token.end - 1]
        masked = body
        if token.kind == "template" and token.parts:
            chars = list(body)
            for a, b, _ in token.parts:
                chars[a - token.start - 1:b - token.start - 1] = "" * (b - a)
            masked = "".join(chars)
        if _TAG_START.search(masked):
            # Markup: its runs of text and its text attributes, piece by piece.
            # The quotes stand in for the tags around a run.
            pieces = [Piece("edge", -1, 0), *scan_markup(masked, 0, len(masked), in_string=True),
                      Piece("edge", len(masked), len(masked) + 1)]
            runs, attrs = markup_spans(masked, pieces)
            shift = token.start + 1
            spans.extend((a + shift, b + shift) for a, b in runs + attrs)
            continue
        verdicts[index] = js_verdict(text, tokens, index, masked, shown)
    for index, verdict in verdicts.items():
        if verdict == "maybe":
            # The other branch of a ternary is shown, so this one is too.
            pairs = []
            if index >= 1 and index + 2 < len(tokens) and tokens[index - 1].text == "?" and tokens[index + 1].text == ":":
                pairs.append(index + 2)
            if index >= 3 and tokens[index - 1].text == ":" and tokens[index - 3].text == "?":
                pairs.append(index - 2)
            if any(verdicts.get(other) == "yes" for other in pairs):
                verdict = "yes"
            # So is one word in a table of labels: an object of three entries
            # or more whose values are all strings, none of them code, one of
            # them plainly text.
            others = [verdicts.get(other, "yes") for other in label_table(tokens, index) if other != index]
            if len(others) >= 2 and "yes" in others and "no" not in others:
                verdict = "yes"
        if verdict == "yes":
            spans.append((tokens[index].start, tokens[index].end))


def js_verdict(text: str, tokens: list[Tok], index: int, body: str, shown: set[str]) -> str:
    """Whether to propose a plain string: "yes", "no", or "maybe" (one bare word)."""
    # A ${…} stands for one word when judging the shape: `index.${code}.html`.
    if not wordy(body) or not_text(re.sub("\ue000+", "x", body)):
        return "no"
    before = tokens[index - 1] if index else None
    after = tokens[index + 1] if index + 1 < len(tokens) else None
    if (before and (before.text in _COMPARE or before.text == "case")) or (after and after.text in _COMPARE):
        return "no"
    if after and after.text == ":" and (before is None or before.text in ("{", ",")):
        return "no"  # an object key
    relaxed = False
    if before and before.text == "(" and index >= 2 and tokens[index - 2].text in _LOOKUPS:
        return "no"
    if (index >= 4 and before.text == "," and tokens[index - 2].kind == "string"
            and tokens[index - 3].text == "(" and tokens[index - 4].text == "setAttribute"):
        name = tokens[index - 2]
        if text[name.start + 1:name.end - 1] not in ATTRS:
            return "no"
        relaxed = True
    key = key_of(tokens, index, text)
    if key in _CODE_KEYS and not (key in _NAME_KEYS and _PHRASE.fullmatch(body)):
        return "no"
    target = statement_target(text, tokens, index, shown)
    if target == "code":
        return "no"
    if prose(body, relaxed or target == "shown" or key in _SHOWN_KEYS or key in shown):
        return "yes"
    return "maybe" if any(len(word) >= 3 for word in words(body)) else "no"


_JSON_STRING = re.compile(r'"(?:[^"\\]|\\.)*"')


def json_spans(text: str) -> list[tuple[int, int]]:
    """String values of a JSON file that read as prose."""
    spans = []
    key = None
    for match in _JSON_STRING.finditer(text):
        rest = text[match.end():match.end() + 40].lstrip()
        if rest.startswith(":"):
            key = match.group()[1:-1]
            continue
        body = match.group()[1:-1]
        before = text[max(0, match.start() - 40):match.start()].rstrip()
        under = key if before.endswith(":") else None
        if under not in _JSON_CODE_KEYS and wordy(body) and not code_token(body):
            spans.append(match.span())
    return spans


_DATA_URL = re.compile(r"data:[\w/+.-]+;base64,[A-Za-z0-9+/=]+")


def long_lines(text: str) -> list[tuple[int, int, int]]:
    """(line number, start, end) of every line longer than MAX_LINE.

    An inlined picture (a base64 data: URL) does not count toward the length:
    the text beside it, such as its alt, is still text.
    """
    found = []
    position = 0
    for number, line in enumerate(text.split("\n"), 1):
        if len(line) > MAX_LINE and len(_DATA_URL.sub("", line)) > MAX_LINE:
            found.append((number, position, position + len(line)))
        position += len(line) + 1
    return found


def html_spans(text: str) -> tuple[list[tuple[int, int]], list[str]]:
    pieces = scan_markup(text, 0, len(text))
    runs, attrs = markup_spans(text, pieces)
    # The links of a language switcher are language codes, not words.
    blocks = [match.span(2) for match in SWITCHER.finditer(text)]
    runs, attrs = ([span for span in found if not any(a <= span[0] and span[1] <= b for a, b in blocks)]
                   for found in (runs, attrs))
    spans = [run for run in runs if not code_token(re.sub(r"<[^>]*>", "", text[run[0] + 1:run[1] - 1]))]
    spans += attrs
    notes = []
    for index, piece in enumerate(pieces):
        if piece.kind != "raw" or piece.name != "script":
            continue
        kind = dict((name, value) for name, _, _, value in pieces[index - 1].attrs).get("type") or ""
        if kind in ("", "module", "text/javascript", "application/javascript"):
            spans += js_spans(text, piece.start, piece.end)
        else:
            line = text.count("\n", 0, piece.start) + 1
            notes.append(f"skipped data block ({kind}) at line {line}, {(piece.end - piece.start) / 1024:.1f} KB")
            spans = [span for span in spans if span[1] <= piece.start or span[0] >= piece.end]
    return spans, notes


def text_spans(source: str, text: str, with_long_lines: bool = False) -> tuple[list[tuple[int, int]], list[str]]:
    """Where one source holds text to translate, as (start, end) spans, and notes."""
    notes: list[str] = []
    if source.endswith(".html"):
        spans, notes = html_spans(text)
    elif source.endswith(".js"):
        spans = js_spans(text, 0, len(text))
    elif source.endswith(".json"):
        spans = json_spans(text)
    else:
        raise SystemExit(f"i18n: cannot extract from {source}: not .html, .js or .json")
    for number, start, end in long_lines(text):
        if with_long_lines:
            continue
        notes.append(f"skipped data line {number}, {(end - start) / 1024:.1f} KB")
        spans = [span for span in spans if span[1] <= start or span[0] >= end]
    return sorted(set(spans)), notes


def extract(source: str, text: str, with_long_lines: bool = False) -> tuple[list[str], list[str]]:
    """The strings to propose from one source, in reading order, and notes."""
    spans, notes = text_spans(source, text, with_long_lines)
    proposals = []
    seen = set()
    for start, end in spans:
        en = re.sub(r"[ \t\r]*\n\s*", " ", text[start:end])
        if squeeze(en) not in seen:
            seen.add(squeeze(en))
            proposals.append(en)
    return proposals, notes


# ---------- catalogs ----------

def catalog_path(source: str) -> Path:
    return CATALOGS / f"{source}.json"


def shared_path(directory: str) -> Path:
    return CATALOGS / directory / "_shared.json"


def read_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def dump_catalog(catalog: dict) -> str:
    """One segment per line, so a change to one string is one line of diff."""
    lines = ["{"]
    for key, value in catalog.items():
        if key != "segments":
            lines.append(f"  {json.dumps(key)}: {json.dumps(value, ensure_ascii=False)},")
    lines.append('  "segments": [')
    segments = catalog["segments"]
    for index, segment in enumerate(segments):
        comma = "," if index < len(segments) - 1 else ""
        lines.append(f"    {json.dumps(segment, ensure_ascii=False)}{comma}")
    lines += ["  ]", "}"]
    return "\n".join(lines) + "\n"


def write_if_changed(path: Path, text: str) -> bool:
    if path.is_file() and path.read_text(encoding="utf-8") == text:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return True


def catalog_sources() -> list[str]:
    """Every source file that has a catalog of its own."""
    if not CATALOGS.is_dir():
        return []
    return sorted(
        path.relative_to(CATALOGS).as_posix()[: -len(".json")]
        for path in CATALOGS.rglob("*.json")
        if path.name != "_shared.json"
    )


def segments_for(source: str) -> list[tuple[dict, bool]]:
    """A source's segments: its own (own=True), then its folder's shared ones."""
    own = read_json(catalog_path(source)) or {"segments": []}
    shared = read_json(shared_path(source.rpartition("/")[0])) or {"segments": []}
    return [(segment, True) for segment in own["segments"]] + [(segment, False) for segment in shared["segments"]]


def source_pages(directory: str) -> list[str]:
    """The English .html pages directly in a folder."""
    return sorted(
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / directory).glob("*.html")
        if not lang_of(path.name)
    )


def read_source(source: str) -> str:
    path = ROOT / source
    if not path.is_file():
        raise SystemExit(f"i18n: no such source file: {source}")
    return path.read_text(encoding="utf-8")


def new_segment(en: str) -> dict:
    return {"en": en, **{lang: "" for lang in LANGS}}


def merge(source: str, text: str, catalog: dict | None, proposals: list[str],
          shared: set[str]) -> tuple[dict, dict]:
    """Merge proposals into a catalog. Nothing translated or skipped is lost.

    A segment whose `en` left the source is stale: kept, at the end, when it
    holds a translation or a skip (someone must redo it), dropped otherwise.
    """
    old = (catalog or {}).get("segments", [])
    done = lambda segment: "skip" in segment or any(segment.get(lang) for lang in LANGS)
    gone = [segment for segment in old if not occurs(segment["en"], text)]
    dropped = [segment for segment in gone if not done(segment)]
    kept = [segment for segment in old
            if (done(segment) or squeeze(segment["en"]) not in shared) and segment not in dropped]
    known = {squeeze(segment["en"]) for segment in kept}
    fresh = [en for en in proposals if squeeze(en) not in known and squeeze(en) not in shared]
    stale = [segment for segment in gone if done(segment)]
    stale_keys = {squeeze(segment["en"]) for segment in stale}

    def place(segment: dict) -> int:
        match = pattern(segment["en"]).search(text)
        return match.start() if match else len(text)

    live = [segment for segment in kept if squeeze(segment["en"]) not in stale_keys]
    segments = sorted(live + [new_segment(en) for en in fresh], key=place) + stale
    merged = {key: value for key, value in (catalog or {}).items() if key != "segments"}
    merged.setdefault("source", source)
    merged["segments"] = segments
    return merged, {"proposed": len(proposals), "kept": len(kept), "new": fresh, "stale": stale,
                    "dropped": dropped, "shared": sum(1 for en in proposals if squeeze(en) in shared)}


def shared_keys(directory: str) -> set[str]:
    shared = read_json(shared_path(directory))
    return {squeeze(segment["en"]) for segment in shared["segments"]} if shared else set()


# ---------- the reader's own strings ----------

def reader_table() -> dict[str, str]:
    """Every English string the reader build holds, by key."""
    import build_reader

    table: dict[str, str] = {}
    for track_id, name, blurb in build_reader.TRACKS:
        table[f"track.{track_id}.name"] = name
        table[f"track.{track_id}.blurb"] = blurb
    for page_id, title, short_title, _ in build_reader.GUIDES:
        table[f"guide.{page_id}.title"] = title
        table[f"guide.{page_id}.shortTitle"] = short_title
    for module in build_reader.MODULES:
        table[f"module.{module[0]}.title"] = module[1]
        table[f"module.{module[0]}.shortTitle"] = module[2]
    for page_id, title, short_title, _, _ in build_reader.SECOND_PARTS.values():
        table[f"part.{page_id}.title"] = title
        table[f"part.{page_id}.shortTitle"] = short_title
    for module_id, questions in build_reader.QUIZZES.items():
        for question in questions:
            base = f"quiz.{module_id}.{question['id']}"
            table[f"{base}.prompt"] = question["prompt"]
            for index, choice in enumerate(question["choices"]):
                table[f"{base}.choice.{index}"] = choice
            table[f"{base}.explanation"] = question["explanation"]
    return table


def read_reader_strings() -> dict[str, dict]:
    data = read_json(READER_STRINGS)
    return data["strings"] if data else {}


def reader_strings(lang: str) -> dict[str, str]:
    """key -> translation, for every entry that is filled and not stale."""
    table = reader_table()
    return {
        key: entry[lang]
        for key, entry in read_reader_strings().items()
        if entry.get(lang) and table.get(key) == entry.get("en")
    }


def dump_reader_strings(strings: dict[str, dict]) -> str:
    lines = ["{", '  "strings": {']
    for index, (key, entry) in enumerate(strings.items()):
        comma = "," if index < len(strings) - 1 else ""
        lines.append(f"    {json.dumps(key)}: {json.dumps(entry, ensure_ascii=False)}{comma}")
    lines += ["  }", "}"]
    return "\n".join(lines) + "\n"


def extract_reader(write: bool) -> None:
    table = reader_table()
    old = read_reader_strings()
    done = lambda entry: any(entry.get(lang) for lang in LANGS)
    # A translated entry whose English changed, or whose key is gone, is
    # stale: it stays until someone redoes it. An empty one is just renewed.
    stale = [key for key, entry in old.items() if table.get(key) != entry.get("en") and done(entry)]
    strings = {key: old[key] if key in old and (old[key].get("en") == en or key in stale) else new_segment(en)
               for key, en in table.items()}
    strings.update({key: old[key] for key in stale if key not in table})
    added = [key for key, en in table.items() if key not in old or (old[key].get("en") != en and key not in stale)]
    print(f"reader: {len(table)} strings; {len(added)} new, {len(stale)} stale")
    for key in stale:
        print(f"  stale  {key}: catalog {old[key].get('en')!r}, build {table.get(key)!r}")
    if write:
        write_if_changed(READER_STRINGS, dump_reader_strings(strings))
        print(f"wrote {READER_STRINGS.relative_to(ROOT)}")


# ---------- lessons ----------

def module_sources() -> list[str]:
    """Every module's lesson, its second part after it when it has one."""
    import build_reader

    parts = build_reader.SECOND_PARTS
    return [path for module in build_reader.MODULES
            for path in (module[3], *(parts[module[0]][3:4] if module[0] in parts else ()))]


def lesson_sources() -> list[str]:
    import build_reader

    return [guide[3] for guide in build_reader.GUIDES] + module_sources()


def source_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def lesson_state(source: str, lang: str) -> str:
    """"missing", "ok", "stale" (the English changed) or "malformed" (line 1)."""
    path = ROOT / sibling(source, lang)
    if not path.is_file():
        return "missing"
    with path.open(encoding="utf-8") as handle:
        stamp = LESSON_STAMP.fullmatch(handle.readline().rstrip("\n"))
    if not stamp or stamp.group(1) != Path(source).name:
        return "malformed"
    return "ok" if stamp.group(2) == source_hash(ROOT / source) else "stale"


def lesson_text(source: str, lang: str) -> str | None:
    """A translated lesson without its line 1; None when there is none."""
    path = ROOT / sibling(source, lang)
    if lang == "en" or not path.is_file():
        return None
    first, _, rest = path.read_text(encoding="utf-8").partition("\n")
    return rest if first.startswith("<!-- i18n:") else f"{first}\n{rest}"


_MD_FENCE = re.compile(r"```")
_MD_HEADING = re.compile(r"(#{1,6})\s+(.+)")
_MD_RULE = re.compile(r"\|?\s*:?-+")
_MD_CODE = re.compile(r"`([^`]+)`")
_MD_TARGET = re.compile(r"""!\[[^\]]*\]\(([^)\s]+)(?:\s+"[^"]*")?\)|\[[^\]]+\]\(([^)]+)\)|<(https?://[^>\s]+)>""")


def md_slug(heading: str) -> set[str]:
    """The anchors a heading answers to: the reader's (site/app.js slugify),
    and GitHub's, which keeps one hyphen per space."""
    kept = "".join(char for char in re.sub(r"<[^>]+>", "", heading.lower())
                   if char.isalnum() or char.isspace() or char == "-").strip()
    return {re.sub(r"\s+", "-", kept), re.sub(r"\s", "-", kept)}


def md_structure(text: str) -> dict[str, list[tuple[int, object]]]:
    """What a translation must keep of a lesson, each item with its line.

    Read the way the reader reads markdown (site/app.js): headings (their
    level and text), fenced code blocks (whole), inline code spans, link and
    image targets, and tables (their number of rows).
    """
    found: dict[str, list[tuple[int, object]]] = {key: [] for key in ("headings", "fences", "codes", "targets", "tables")}
    lines = text.split("\n")
    prose: list[tuple[int, str]] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if _MD_FENCE.match(line):
            end = index + 1
            while end < len(lines) and not _MD_FENCE.match(lines[end]):
                end += 1
            found["fences"].append((index + 1, "\n".join(lines[index:end + 1])))
            index = end + 1
            continue
        if line.startswith("<!--"):
            while index < len(lines) and "-->" not in lines[index]:
                index += 1
            index += 1
            continue
        heading = _MD_HEADING.fullmatch(line)
        if heading:
            found["headings"].append((index + 1, (len(heading.group(1)), heading.group(2))))
        elif "|" in line and index + 1 < len(lines) and _MD_RULE.match(lines[index + 1]) and "|" in lines[index + 1]:
            end = index + 2
            while end < len(lines) and "|" in lines[end] and lines[end].strip():
                end += 1
            found["tables"].append((index + 1, end - index))
            prose += [(number + 1, lines[number]) for number in range(index, end)]
            index = end
            continue
        prose.append((index + 1, line))
        index += 1
    for number, line in prose:
        found["codes"] += [(number, code) for code in _MD_CODE.findall(line)]
        found["targets"] += [(number, next(part for part in match.groups() if part).strip().strip("<>"))
                             for match in _MD_TARGET.finditer(line)]
    return found


def lesson_problems(source: str, lang: str) -> list[str]:
    """Where a translated lesson no longer has the structure of its English.

    Same heading levels, same fenced code blocks byte for byte, same inline
    code spans, same link and image targets, same table sizes, all in the
    same order. A link to a heading of the same file may differ: it must
    name a heading of the translated file.
    """
    name = sibling(source, lang)
    english = md_structure(read_source(source))
    local = md_structure((ROOT / name).read_text(encoding="utf-8"))
    base = Path(source).name
    problems = []

    def compare(key: str, what: str, same, show, of: str = "") -> None:
        ours, theirs = local[key], english[key]
        for (line, mine), (their_line, other) in zip(ours, theirs):
            if not same(mine, other):
                problems.append(f"{name}:{line}: {what}{of} {show(mine)}"
                                + (" names no heading of this file"
                                   if key == "targets" and mine.startswith("#") and other.startswith("#")
                                   else f", but {base}:{their_line} has {show(other)}"))
                return
        if len(ours) != len(theirs):
            longer, where = (ours, name) if len(ours) > len(theirs) else (theirs, base)
            line, extra = longer[min(len(ours), len(theirs))]
            problems.append(f"{name}: {what}s: {len(ours)}, {base} has {len(theirs)}; "
                            f"the first with no partner is {show(extra)} at {where}:{line}")

    # Line by line, so the error names the line of a block that changed.
    for found in (local, english):
        found["fences"] = [(line + row, text) for line, block in found["fences"]
                           for row, text in enumerate(block.split("\n"))]

    slugs = {key: set().union(*(md_slug(text) for _, (_, text) in found["headings"])) if found["headings"] else set()
             for key, found in (("en", english), ("local", local))}

    def same_target(mine: str, other: str) -> bool:
        if mine.startswith("#") and other.startswith("#"):
            # A dead anchor in the English is the English file's fault.
            return mine[1:] in slugs["local"] or other[1:] not in slugs["en"]
        return mine == other

    short = lambda text: repr(text if len(text) <= 60 else text[:57] + "...")
    same = lambda mine, other: mine == other
    compare("headings", "heading", lambda mine, other: mine[0] == other[0], lambda item: f"level {item[0]}", " of")
    compare("fences", "code block line", same, short)
    compare("codes", "inline code span", same, short)
    compare("targets", "link target", same_target, short)
    compare("tables", "table", same, lambda item: f"{item} rows", " of")
    return problems


def stamp(target: str) -> None:
    """Write or refresh line 1 of a translated .md with the English file's hash."""
    path = Path(target)
    if not path.is_absolute():
        path = ROOT / target if (ROOT / target).is_file() else Path.cwd() / target
    lang = lang_of(path.name)
    if not path.is_file() or path.suffix != ".md" or not lang:
        raise SystemExit(f"i18n: stamp needs a translated .md file such as README.fr.md, not {target}")
    source = path.with_name(english_name(path.name))
    if not source.is_file():
        raise SystemExit(f"i18n: {source} does not exist")
    line = f"<!-- i18n: source={source.name} sha256={source_hash(source)} -->"
    first, _, rest = path.read_text(encoding="utf-8").partition("\n")
    body = rest if first.startswith("<!-- i18n:") else f"{first}\n{rest}"
    path.write_text(f"{line}\n{body}", encoding="utf-8")
    print(f"{path.name}: {line}")


# ---------- building a translated page ----------

LINK = re.compile(
    r"""(?P<href>href=)?(?P<quote>\\?["'`])(?P<url>(?!\w+:|/)[^"'`\s<>#?\\]*(?:\.html|/))"""
    r"""(?P<tail>[#?][^"'`\s<>\\]*)?(?P=quote)""")
# The parts of a page whose links must stay as written.
PROTECTED = re.compile(f"{SWITCHER.pattern}|{PILL.pattern}|{ALTERNATE.pattern}", re.S)


def localize_links(text: str, page: str, lang: str, exists) -> str:
    """Point local links at translated siblings.

    A quoted relative URL ending in .html that resolves, from the page's
    folder, to a page that exists in `lang` gets .<lang> before .html. An
    href to a folder goes to that folder's index page in the same way.
    """
    folder = page.rpartition("/")[0]

    def swap(match: re.Match[str]) -> str:
        url = match.group("url")
        href, quote, tail = match.group("href") or "", match.group("quote"), match.group("tail") or ""
        if url.endswith(".html") and not lang_of(url):
            if exists(normalize(f"{folder}/{url}"), lang):
                return f"{href}{quote}{sibling(url, lang)}{tail}{quote}"
        elif url.endswith("/") and href:
            if exists(normalize(f"{folder}/{url}index.html"), lang):
                return f"{href}{quote}{url}index.{lang}.html{tail}{quote}"
        return match.group()

    out = []
    position = 0
    for kept in PROTECTED.finditer(text):
        out.append(LINK.sub(swap, text[position:kept.start()]))
        out.append(kept.group())
        position = kept.end()
    out.append(LINK.sub(swap, text[position:]))
    return "".join(out)


_HTML_TAG = re.compile(r"<html\b[^>]*>", re.I)
# What may come before the <html> tag: the doctype, comments, white space.
_PROLOGUE = re.compile(r"(?:\s+|<!doctype[^>]*>|<!--.*?-->)*", re.I | re.S)
_LANG_ATTR = re.compile(r"""\slang\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)""", re.I)
_A_TAG = re.compile(r"<a\b([^>]*)>", re.I)
_PAIR = re.compile(r"""\s+([^\s=<>/"']+)(?:=("[^"]*"|'[^']*'))?""")


def outside_scripts(text: str, tag: str) -> list[int]:
    """Where a closing tag stands in a page. A script may hold the same
    letters as text; those do not count."""
    scripts = [match.span(2) for match in _SCRIPT.finditer(text)]
    return [match.start() for match in re.finditer(re.escape(tag), text, re.I)
            if not any(start <= match.start() < end for start, end in scripts)]


def set_lang(text: str, lang: str) -> str:
    """Say the page's language on its <html> tag.

    The tag is optional in HTML and many course pages leave it out: then one
    is added, after the doctype.
    """
    at = _PROLOGUE.match(text).end()
    found = _HTML_TAG.match(text, at)
    if not found:
        return f'{text[:at]}<html lang="{lang}">\n{text[at:]}'
    tag = found.group()
    if _LANG_ATTR.search(tag):
        tag = _LANG_ATTR.sub(f' lang="{lang}"', tag, count=1)
    else:
        tag = f'{tag[:-1]} lang="{lang}">'
    return text[:at] + tag + text[found.end():]


def add_alternates(text: str, name: str, available: list[str]) -> str:
    """One <link rel="alternate"> for each language the page exists in."""
    links = "".join(
        f'<link rel="alternate" hreflang="{code}" href="{sibling(name, code)}">\n' for code in available
    ) + f'<link rel="alternate" hreflang="x-default" href="{name}">\n'
    at = outside_scripts(text, "</head>")
    if at:
        return text[:at[0]] + links + text[at[0]:]
    # No </head> (it is optional): the title is always in the head.
    at = re.search(r"</title>\n?", text, re.I)
    return text[:at.end()] + links + text[at.end():] if at else text


def switcher_links(block: str, name: str, current: str, available: list[str]) -> str:
    """Rewrite the links of a hand-written switcher block for one page.

    Each <a hreflang="xx"> is one language. The tool owns its href,
    aria-current and aria-disabled: a language the page lacks loses its href,
    so it is never a dead link.
    """
    def link(match: re.Match[str]) -> str:
        pairs = _PAIR.findall(match.group(1))
        code = next((value[1:-1] for key, value in pairs if key == "hreflang"), None)
        if code not in LANGUAGES:
            return match.group()
        kept = [(key, value) for key, value in pairs if key not in ("href", "aria-current", "aria-disabled")]
        if code in available:
            kept.append(("href", f'"{sibling(name, code)}"'))
        else:
            kept.append(("aria-disabled", '"true"'))
        if code == current:
            kept.append(("aria-current", '"page"'))
        return "<a" + "".join(f" {key}={value}" if value else f" {key}" for key, value in kept) + ">"

    return _A_TAG.sub(link, block)


def refresh_switcher(text: str, name: str, current: str, available: list[str]) -> str:
    return SWITCHER.sub(
        lambda match: match.group(1) + switcher_links(match.group(2), name, current, available) + match.group(3),
        text,
    )


def switcher_problems(text: str, name: str) -> list[str]:
    """What is wrong with the switcher block of an English source.

    The block is written by hand and never rewritten: it links every
    language, and `build` writes each of those pages.
    """
    problems = []
    for block in SWITCHER.finditer(text):
        links: dict[str, dict[str, str]] = {}
        for found in _A_TAG.finditer(block.group(2)):
            pairs = {key: value[1:-1] for key, value in _PAIR.findall(found.group(1))}
            if pairs.get("hreflang") in LANGUAGES:
                links[pairs["hreflang"]] = pairs
        line = text.count("\n", 0, block.start()) + 1
        for code in LANGUAGES:
            link = links.get(code)
            if link is None:
                problems.append(f'line {line}: the switcher has no <a hreflang="{code}">')
            elif link.get("href") != sibling(name, code) or "aria-disabled" in link:
                problems.append(f'line {line}: the switcher\'s {code} link must be href="{sibling(name, code)}"')
            elif (link.get("aria-current") == "page") != (code == "en"):
                problems.append(f'line {line}: in the switcher, aria-current="page" goes on the en link only')
    return problems


def pill(name: str, current: str, available: list[str]) -> str:
    """The small switcher added to a page that has none of its own.

    Fixed at the bottom right on a wide screen. Below 1400 px it sits in the
    page flow, at the end, so it never covers a page's own controls. Dark with
    light text: it reads on a light page and on a dark one.
    """
    link = "color:#e8eeec;text-decoration:none;padding:5px 7px;border-radius:999px"
    here = "color:#1c2422;background:#e8eeec;text-decoration:none;padding:5px 7px;border-radius:999px"
    links = '<span aria-hidden="true" style="color:#9daba7">·</span>'.join(
        f'<a href="{sibling(name, code)}" hreflang="{code}" lang="{code}" title="{LANGUAGES[code]}"'
        + (f' aria-current="page" style="{here}"' if code == current else f' style="{link}"')
        + f">{code.upper()}</a>"
        for code in available
    )
    return (
        '<!-- i18n:pill --><nav data-i18n-pill aria-label="Language" style="position:fixed;right:12px;'
        "bottom:12px;z-index:2147483000;display:flex;align-items:center;gap:1px;padding:4px 6px;"
        "border-radius:999px;background:rgba(28,36,34,.9);box-shadow:0 2px 10px rgba(0,0,0,.25);"
        f"font:600 12px/1 system-ui,-apple-system,'Segoe UI',sans-serif\">{links}</nav>"
        "<style>@media (max-width:1399px){[data-i18n-pill]{position:static!important;"
        "width:max-content;margin:16px auto!important}}"
        "@media print{[data-i18n-pill]{display:none!important}}</style><!-- /i18n:pill -->\n"
    )


def body_end(text: str) -> int:
    """Where a page's body ends: at its last </body>, else at its last
    </html>, else at the end. Both tags are optional."""
    for closer in ("</body>", "</html>"):
        ends = outside_scripts(text, closer)
        if ends:
            return ends[-1]
    return len(text)


def finish_html(text: str, page: str, lang: str, exists, with_pill: bool = True) -> str:
    """Links, lang, alternates and the switcher of one translated page."""
    name = page.rpartition("/")[2]
    available = ["en"] + [code for code in LANGS if code == lang or exists(page, code)]
    text = localize_links(text, page, lang, exists)
    text = set_lang(text, lang)
    text = add_alternates(text, name, available)
    if SWITCHER.search(text):
        return refresh_switcher(text, name, lang, available)
    if with_pill:
        at = body_end(text)
        text = text[:at] + pill(name, lang, available) + text[at:]
    return text


def translated(source: str, lang: str, text: str | None = None) -> tuple[str, int]:
    """The source with its segments applied, and how many matched."""
    return apply_segments(read_source(source) if text is None else text, segments_for(source), lang)


def plan() -> dict[tuple[str, str], str]:
    """(source, lang) -> text with segments applied, for every sibling to write.

    A page is written in a language when a segment of it is translated. A
    page with a hand-written switcher block is written in every language,
    translated or not: its English source links all of them, and those links
    must never be dead.
    """
    applied = {}
    for source in catalog_sources():
        if source in SHELL or not (ROOT / source).is_file():
            continue
        text = read_source(source)
        always = source.endswith(".html") and bool(SWITCHER.search(text))
        for lang in LANGS:
            out, count = translated(source, lang, text)
            if count or always:
                applied[(source, lang)] = out
    return applied


def exists_in(applied: dict[tuple[str, str], str]):
    return lambda page, lang: (page, lang) in applied or page in ALWAYS


def render_all() -> dict[tuple[str, str], str]:
    """Every translated sibling `build` writes, by (source, lang)."""
    applied = plan()
    exists = exists_in(applied)
    return {
        (source, lang): finish_html(text, source, lang, exists) if source.endswith(".html") else text
        for (source, lang), text in applied.items()
    }


def render_shell(lang: str) -> tuple[str, str]:
    """The reader's shell in one language: (index.<lang>.html, app.<lang>.js).

    Built even from empty catalogs, so the files always exist. The page loads
    its own course-content.<lang>.js and app.<lang>.js; the app carries the
    switcher, so no pill is added.
    """
    page, _ = translated("site/index.html", lang)
    page = finish_html(page, SHELL["site/index.html"], lang, lambda path, code: path in ALWAYS, with_pill=False)
    for name in ("course-content", "app"):
        if f'src="{name}.js"' not in page:
            raise SystemExit(f"i18n: site/index.html no longer loads {name}.js")
        page = page.replace(f'src="{name}.js"', f'src="{name}.{lang}.js"')
    app, _ = translated("site/app.js", lang)
    return page, app


def build() -> None:
    """Write every translated sibling. Only build output is written or removed:
    never an English source, never a catalog."""
    rendered = render_all()
    written = removed = 0
    for source in catalog_sources():
        if source in SHELL:
            continue
        for lang in LANGS:
            target = ROOT / sibling(source, lang)
            if (source, lang) in rendered:
                written += write_if_changed(target, rendered[(source, lang)])
            elif target.is_file():
                target.unlink()
                removed += 1
    counts = ", ".join(f"{lang} {sum(1 for _, code in rendered if code == lang)}" for lang in LANGS)
    print(f"i18n: {len(rendered)} translated pages ({counts}); {written} written, {removed} stale removed")
    build_banks()


def build_banks() -> None:
    """Write the quiz banks that quizzes/review.html asks missed questions from.

    They are read out of the quiz pages, translated ones included, so they are
    made here, right after them. The pages are JavaScript: this needs node.
    """
    if not (ROOT / "quizzes" / "review.html").is_file():
        return
    node = shutil.which("node")
    if not node:
        print("banks: skipped, node not found; quizzes/review.html will miss the questions of quizzes 00a to 33")
        return
    script = Path(__file__).resolve().parent / "build_banks.mjs"
    if subprocess.run([node, str(script), str(ROOT)]).returncode:
        raise SystemExit("i18n: the quiz banks were not built")


# ---------- checks ----------

_TAG = re.compile(r"</?[A-Za-z][^<>]*>")
_UNESCAPE = (("\\u003c", "<"), ("\\u003e", ">"), ("\\x3c", "<"), ("\\x3e", ">"), ('\\"', '"'), ("\\'", "'"))
_LOCAL = re.compile(rf"\.({_CODES})(\.(?:html|json|js))")


def mask_placeholders(text: str) -> tuple[str, list[str]]:
    found = []
    out = []
    position = 0
    for start, end in placeholders(text):
        out.append(text[position:start])
        out.append("")
        found.append(squeeze(text[start:end]))
        position = end
    out.append(text[position:])
    return "".join(out), found


def tags_of(text: str) -> Counter:
    """The HTML tags of a string, without the values a translator may change."""
    for old, new in _UNESCAPE:
        text = text.replace(old, new)
    found: Counter = Counter()
    for tag in _TAG.findall(text):
        tag = re.sub(r"""\b(title|alt|placeholder|aria-label|content)=("[^"]*"|'[^']*')""", r"\1=…", tag)
        if tag.startswith("<lk-"):
            tag = re.sub(r"""\blabel=("[^"]*"|'[^']*')""", "label=…", tag)
        found[squeeze(tag)] += 1
    return found


def bare_quote(text: str, quote: str) -> bool:
    """True when the text holds the quote with no backslash before it."""
    return bool(re.search(rf"(?<!\\)(?:\\\\)*{quote}", text))


def segment_problems(segment: dict, lang: str) -> list[str]:
    """What is wrong with one translation; an empty list when it is sound."""
    en, new = segment["en"], segment[lang]
    problems = []
    if en[0] != new[0] or en[-1] != new[-1]:
        problems.append(f"lost delimiter: must start with {en[0]!r} and end with {en[-1]!r}")
    en_masked, en_holes = mask_placeholders(en)
    new_masked, new_holes = mask_placeholders(new)
    if Counter(en_holes) != Counter(new_holes):
        problems.append("its ${…} placeholders differ from the English ones")
    if tags_of(en_masked) != tags_of(new_masked):
        problems.append("its HTML tags differ from the English ones")
    # A segment that starts or ends at a quote sits in a string quoted with it:
    # the whole string ("…"), or a run of text at one end of it (>… ').
    for quote in dict.fromkeys(char for char in (en[0], en[-1]) if char in "\"'`"):
        if len(new) < 2:
            continue
        if not bare_quote(en_masked[1:-1], quote) and bare_quote(new_masked[1:-1], quote):
            problems.append(f"an unescaped {quote} inside a string quoted with {quote}"
                            + (": write ’" if quote == "'" else ""))
        if quote != "`" and "\n" in new and "\n" not in en:
            problems.append(f"a line break inside a string quoted with {quote}")
        escaped = lambda text: (len(text) - 1 - len(text[:-1].rstrip("\\"))) % 2
        if en[-1] == quote and escaped(new) and not escaped(en):
            problems.append(f"a \\ before the closing {quote}")
    if re.fullmatch(r'[\w:-]+="[^"]*"', en, re.S) and '"' in new.partition('="')[2][:-1]:
        problems.append('a " inside a quoted attribute')
    return problems


class TagSequence(HTMLParser):
    """Every tag of a page with the attributes a translation must not change."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.items: list[tuple] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        values = dict(attrs)
        if tag == "link" and values.get("rel") == "alternate" and "hreflang" in values:
            return
        meta = tag == "meta" and (values.get("name") in META or values.get("property") in META)
        kept = []
        for key, value in attrs:
            if key in ATTRS or (meta and key == "content") or (tag == "html" and key == "lang"):
                continue
            if key == "label" and tag.startswith("lk-"):
                continue  # a learnkit element reads its label out to a screen reader
            if value:
                value = _LOCAL.sub(r"\2", value)
                if key == "href":
                    # The link rule turns "reader/" into "reader/index.fr.html".
                    value = re.sub(r"(^|/)index\.html(?=$|[#?])", r"\1", value)
            kept.append((key, value))
        if tag == "html" and not kept:
            return  # only names the language: the build may have added it
        self.items.append((tag, tuple(sorted(kept, key=lambda pair: pair[0]))))

    def handle_endtag(self, tag: str) -> None:
        self.items.append((f"/{tag}",))


def tag_sequence(text: str) -> list[tuple]:
    parser = TagSequence()
    parser.feed(PILL.sub("", SWITCHER.sub("", text)))
    parser.close()
    return parser.items


_SCRIPT = re.compile(r"<script\b([^>]*)>(.*?)</script>", re.S | re.I)


def scripts_of(text: str) -> list[tuple[str, str]]:
    """(extension, code) for each inline JavaScript block of a page."""
    found = []
    for attrs, code in _SCRIPT.findall(text):
        kind = re.search(r"""\btype=["']?([^"'\s>]+)""", attrs)
        kind = kind.group(1) if kind else ""
        if kind in ("", "text/javascript", "application/javascript"):
            found.append((".js", code))
        elif kind == "module":
            found.append((".mjs", code))
    return found


def node_check(code: str, extension: str, node: str) -> str | None:
    """node's complaint about a script, or None when it parses."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"script{extension}"
        path.write_text(code, encoding="utf-8")
        result = subprocess.run([node, "--check", str(path)], capture_output=True, text=True)
    if result.returncode == 0:
        return None
    lines = [line for line in result.stderr.splitlines() if line.strip()]
    wanted = [line for line in lines if "Error" in line][:1] or lines[-1:]
    where = next((line.rsplit(":", 1)[-1] for line in lines[:1] if ":" in line), "?")
    excerpt = lines[1].strip()[:120] if len(lines) > 1 else ""
    return f"line {where} of the script: {' '.join(wanted)} near {excerpt!r}"


def output_problems(source: str, lang: str, text: str, out: str, node: str | None) -> list[str]:
    """What is wrong with one generated file."""
    problems = []
    if source.endswith(".html"):
        before, after = tag_sequence(text), tag_sequence(out)
        if before != after:
            at = next((i for i, (a, b) in enumerate(zip(before, after)) if a != b), min(len(before), len(after)))
            show = lambda items: items[at] if at < len(items) else "the end of the page"
            problems.append(f"tag {at + 1} changed: {show(before)} became {show(after)}")
        if node:
            old = {code for _, code in scripts_of(text)}
            for extension, code in scripts_of(out):
                if code not in old:
                    complaint = node_check(code, extension, node)
                    if complaint:
                        problems.append(f"a script no longer parses: {complaint}")
    elif source.endswith(".js") and node and out != text:
        complaint = node_check(out, ".js", node)
        if complaint:
            problems.append(f"the script no longer parses: {complaint}")
    elif source.endswith(".json"):
        try:
            json.loads(out)
        except ValueError as error:
            problems.append(f"no longer valid JSON: {error}")
    return [f"{sibling(source, lang)}: {problem}" for problem in problems]


def string_spans(source: str, text: str) -> list[tuple[int, int, str]]:
    """(start, end, quote) of every string and template of a source's scripts."""
    if source.endswith(".js"):
        ranges = [(0, len(text))]
    elif source.endswith(".html"):
        ranges = []
        for match in _SCRIPT.finditer(text):
            kind = re.search(r"""\btype=["']?([^"'\s>]+)""", match.group(1))
            if not kind or kind.group(1) in ("module", "text/javascript", "application/javascript"):
                ranges.append(match.span(2))
    else:
        return []
    found: list[tuple[int, int, str]] = []

    def walk(tokens: list[Tok]) -> None:
        for token in tokens:
            if token.kind == "template":
                for _, _, inner in token.parts:
                    walk(inner)
            if token.kind in ("string", "template"):
                found.append((token.start, token.end, text[token.start]))

    for start, end in ranges:
        tokens: list[Tok] = []
        lex(text, start, end, tokens)
        walk(tokens)
    return found


def string_problems(source: str, text: str, segments: list[tuple[dict, bool]], lang: str) -> list[str]:
    """Translations that would break the script string they land in.

    A run of text such as >Reset quiz< may sit inside '<b>Reset quiz</b>':
    an apostrophe in its translation closes that string. `node --check` is
    the judge of a built script; this stands in for it when node is missing.
    A segment that starts or ends at the quote is segment_problems' to check.
    """
    strings = string_spans(source, text)
    if not strings:
        return []
    problems = []
    seen = set()
    for start, end, new in choose(text, entries_for(segments, lang)):
        around = [(a, b, quote) for a, b, quote in strings if a <= start and end <= b]
        if not around or new in seen:
            continue
        a, b, quote = max(around)  # the innermost string
        if start == a or end == b:
            continue
        body = mask_placeholders(new)[0] if quote == "`" else new
        line = text.count("\n", 0, start) + 1
        if bare_quote(body, quote):
            seen.add(new)
            problems.append(f"{lang} {new[:60]!r} lands on line {line} inside a string quoted with {quote}: "
                            f"an unescaped {quote} closes it" + (" (write ’)" if quote == "'" else ""))
        elif quote != "`" and "\n" in body:
            seen.add(new)
            problems.append(f"{lang} {new[:60]!r} lands on line {line} inside a string quoted with {quote}: "
                            "a line break ends it")
    return problems


def stray_matches(source: str, text: str, segments: list[tuple[dict, bool]], lang: str | None,
                  with_long_lines: bool = False) -> list[tuple[str, int, int]]:
    """Quoted strings that also match where the extractor saw no text.

    `"step"` is a label in `fillText("step")` and a class name in
    `class="step"`; the matcher replaces both. Returns (en, line, count) for
    each such string that `lang` translates (or, with lang None, for each one
    not skipped). A hand-written segment the extractor never proposed is left
    alone: its author chose its edges.
    """
    spans = set(text_spans(source, text, with_long_lines)[0])
    proposed = {squeeze(re.sub(r"[ \t\r]*\n\s*", " ", text[start:end])) for start, end in spans}
    entries = [(segment["en"], segment["en"], own) for segment, own in segments
               if "skip" not in segment and "everywhere" not in segment and (lang is None or segment.get(lang))]
    comments = comment_spans(source, text)
    stray: dict[str, list[int]] = {}
    for start, end, en in choose(text, entries):
        if (en[:1] in "\"'`" and squeeze(en) in proposed and (start, end) not in spans
                and not any(a <= start and end <= b for a, b in comments)):
            stray.setdefault(en, []).append(text.count("\n", 0, start) + 1)
    return [(en, lines[0], len(lines)) for en, lines in stray.items()]


def comment_spans(source: str, text: str) -> list[tuple[int, int]]:
    """The comments of a source: a string changed inside one changes nothing."""
    if source.endswith(".js"):
        scripts = [(0, len(text))]
    else:
        scripts = [match.span(1) for match in re.finditer(r"<script\b[^>]*>(.*?)</script>", text, re.S | re.I)]
    found = [match.span() for match in re.finditer(r"<!--.*?-->", text, re.S)] if source.endswith(".html") else []
    for start, end in scripts:
        tokens: list[Tok] = []
        lex(text, start, end, tokens)
        found += [(token.start, token.end) for token in tokens if token.kind == "comment"]
    return found


def shell_language_problems() -> list[str]:
    """The reader names its languages in two files of its own; they must agree."""
    problems = []
    for source, found, what in (
        ("site/sw.js", r"const LANGS = \[([^\]]*)\];", "LANGS"),
        ("site/index.html", r"/\^\(([a-z|]+)\)\$/\.test\(lang\)", "the redirect test"),
    ):
        path = ROOT / source
        if not path.is_file():
            continue
        match = re.search(found, path.read_text(encoding="utf-8"))
        codes = re.findall(r"[a-z]+", match.group(1)) if match else []
        if sorted(codes) != sorted(LANGS):
            problems.append(f"{source}: {what} names {', '.join(codes) or 'no language'}; "
                            f"scripts/i18n.py has {', '.join(LANGS)}")
    return problems


def audit() -> tuple[list[str], list[str], str]:
    """Everything `check` looks at: (errors, warnings, a one-line summary)."""
    errors: list[str] = []
    warnings: list[str] = []
    segments_seen = 0
    sources = catalog_sources()
    texts: dict[str, str] = {}
    broken = False
    node = shutil.which("node")

    def check_segment(where: str, segment: dict) -> None:
        if "skip" in segment:
            return
        for lang in LANGS:
            if not segment.get(lang):
                continue
            for problem in segment_problems(segment, lang):
                errors.append(f"{where}: {lang} of {segment['en'][:60]!r}: {problem}")
            if segment[lang] == segment["en"]:
                warnings.append(f"{where}: {lang} equals the English: {segment['en'][:60]!r}")

    for source in sources:
        where = f"i18n/pages/{source}.json"
        try:
            catalog = read_json(catalog_path(source))
        except ValueError as error:
            errors.append(f"{where}: not valid JSON: {error}")
            broken = True
            continue
        if not (ROOT / source).is_file():
            errors.append(f"{where}: its source file {source} does not exist")
            continue
        if catalog.get("source") != source:
            errors.append(f"{where}: \"source\" must be {source!r}")
        text = texts[source] = read_source(source)
        keys = Counter(squeeze(segment["en"]) for segment in catalog["segments"])
        for key, count in keys.items():
            if count > 1:
                warnings.append(f"{where}: {count} segments share the same en: {key[:60]!r}")
        for segment in catalog["segments"]:
            segments_seen += 1
            if "skip" not in segment and not occurs(segment["en"], text):
                errors.append(f"{where}: en no longer occurs in the source: {segment['en'][:70]!r}"
                              + ("" if any(segment.get(lang) for lang in LANGS)
                                 else f" (never translated: `extract {source} --write` drops it)"))
            check_segment(where, segment)
        for lang in LANGS:
            if not node:
                errors += [f"{where}: {problem}" for problem in string_problems(source, text, segments_for(source), lang)]
            for en, line, count in stray_matches(source, text, segments_for(source), lang,
                                                 bool(catalog.get("long_lines"))):
                warnings.append(f"{where}: {lang} of {en[:60]!r} also lands on line {line}"
                                + (f" and {count - 1} more" if count > 1 else "")
                                + ", where it is not shown text (a class name, a key, a comparison?): use a "
                                  "longer en, or add \"everywhere\": \"<why it is safe>\"")
        proposals, _ = extract(source, text, bool(catalog.get("long_lines")))
        known = set(keys) | shared_keys(source.rpartition("/")[0])
        fresh = [en for en in proposals if squeeze(en) not in known]
        if fresh:
            warnings.append(f"{where}: {len(fresh)} new strings to extract, such as {fresh[0][:60]!r}")

    for path in sorted(CATALOGS.rglob("_shared.json")) if CATALOGS.is_dir() else []:
        directory = path.parent.relative_to(CATALOGS).as_posix().strip(".")
        where = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)
        try:
            shared = read_json(path)
        except ValueError as error:
            errors.append(f"{where}: not valid JSON: {error}")
            broken = True
            continue
        pages = [texts.get(page) or read_source(page) for page in source_pages(directory)]
        for segment in shared["segments"]:
            segments_seen += 1
            if "skip" not in segment and not any(occurs(segment["en"], page) for page in pages):
                errors.append(f"{where}: en occurs in no page of its folder: {segment['en'][:70]!r}")
            check_segment(where, segment)

    # A catalog that does not parse stops the build, so nothing is rendered.
    rendered = {} if broken else render_all()
    for (source, lang), out in sorted(rendered.items()):
        errors += output_problems(source, lang, texts[source], out, node)
    if not broken and SHELL and all((ROOT / source).is_file() for source in SHELL):
        for lang in LANGS:
            page, app = render_shell(lang)
            errors += output_problems("site/index.html", lang, read_source("site/index.html"), page, node)
            errors += output_problems("site/app.js", lang, read_source("site/app.js"), app, node)
        errors += shell_language_problems()
    for source in sources:
        if source not in SHELL and source.endswith(".html") and source in texts:
            errors += [f"{source}: {problem}" for problem in switcher_problems(texts[source], Path(source).name)]

    table = reader_table()
    strings = read_reader_strings()
    renew = [key for key in table if key not in strings]
    for key, entry in strings.items():
        where = f"i18n/reader.json: {key}"
        if table.get(key) != entry.get("en"):
            if not any(entry.get(lang) for lang in LANGS):
                renew.append(key)  # never translated: `extract reader --write` renews it
            elif key not in table:
                errors.append(f"{where}: the reader build has no such string")
            else:
                errors.append(f"{where}: stale, the build now says {table[key][:60]!r}")
        for lang in LANGS:
            if entry.get(lang) and entry[lang] == entry.get("en"):
                warnings.append(f"{where}: {lang} equals the English")
    if renew:
        warnings.append(f"i18n/reader.json: {len(renew)} new or changed strings to extract, such as {renew[0]}")

    for source in lesson_sources():
        for lang in LANGS:
            state = lesson_state(source, lang)
            if state == "malformed":
                errors.append(f"{sibling(source, lang)}: line 1 is missing or malformed; run "
                              f"`python3 scripts/i18n.py stamp {sibling(source, lang)}`")
            elif state == "stale":
                warnings.append(f"{sibling(source, lang)}: stale, {source} changed since it was translated")
            # A stale lesson is left alone: the English moved, so its
            # structure may differ until someone updates the translation.
            if state in ("ok", "malformed"):
                errors += lesson_problems(source, lang)

    js = "JavaScript checked with node" if node else "JS check skipped: node not found"
    return errors, warnings, (f"{len(sources)} catalogs, {segments_seen} segments, {len(rendered)} translated "
                              f"pages, {len(errors)} errors, {len(warnings)} warnings; {js}")


def check() -> int:
    errors, warnings, summary = audit()
    for line in warnings:
        print(f"warning: {line}")
    for line in errors:
        print(f"error: {line}", file=sys.stderr)
    print(f"i18n check: {'FAIL' if errors else 'PASS'} ({summary})")
    return 1 if errors else 0


# ---------- status, extract, shared ----------

def counts(segments: list[dict], lang: str) -> tuple[int, int]:
    live = [segment for segment in segments if "skip" not in segment]
    return sum(1 for segment in live if segment.get(lang)), len(live)


def status() -> None:
    import build_reader

    guides = [guide[3] for guide in build_reader.GUIDES]
    lessons = module_sources()
    strings = list(read_reader_strings().values())
    rows = [(f"i18n/pages/{source}.json", read_json(catalog_path(source))["segments"]) for source in catalog_sources()]
    rows += [(path.relative_to(ROOT).as_posix(), read_json(path)["segments"])
             for path in sorted(CATALOGS.rglob("_shared.json"))] if CATALOGS.is_dir() else []
    width = max([len(name) for name, _ in rows] + [20])
    for lang in LANGS:
        print(f"{lang} ({LANGUAGES[lang]})")
        for label, sources in (("lessons", lessons), ("guides", guides)):
            states = Counter(lesson_state(source, lang) for source in sources)
            print(f"  {label:<8} {states['ok'] + states['stale'] + states['malformed']} translated, "
                  f"{states['stale']} stale, {states['missing']} missing (of {len(sources)})")
        done, total = counts(strings, lang)
        print(f"  {'reader':<8} {done} / {total} strings (i18n/reader.json)")
        for name, segments in rows:
            done, total = counts(segments, lang)
            skipped = len(segments) - total
            print(f"  {name:<{width}}  {done:>4} / {total:<4} ({skipped} skipped)")
    print("A page with 0 translated segments has no sibling in that language, "
          "unless it carries a switcher block.")


def as_source(argument: str) -> str:
    path = Path(argument)
    if not path.is_absolute():
        path = ROOT / argument if (ROOT / argument).exists() else Path.cwd() / argument
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        raise SystemExit(f"i18n: {argument} is not inside the course")


def extract_command(argument: str, write: bool, with_long_lines: bool) -> None:
    if argument == "reader":
        extract_reader(write)
        return
    source = as_source(argument)
    if lang_of(source):
        raise SystemExit(f"i18n: {source} is a translated file; extract from the English source")
    text = read_source(source)
    catalog = read_json(catalog_path(source))
    with_long_lines = with_long_lines or bool(catalog and catalog.get("long_lines"))
    proposals, notes = extract(source, text, with_long_lines)
    merged, report = merge(source, text, catalog, proposals, shared_keys(source.rpartition("/")[0]))
    if with_long_lines:
        merged = {"source": merged["source"], "long_lines": True,
                  **{key: value for key, value in merged.items() if key != "source"}}
    for note in notes:
        print(note)
    print(f"{source}: {report['proposed']} strings proposed ({report['shared']} in the shared catalog); "
          f"{report['kept']} kept, {len(report['new'])} new, {len(report['stale'])} stale, "
          f"{len(report['dropped'])} dropped")
    for segment in report["stale"]:
        print(f"  stale  {segment['en'][:100]!r}  (gone from the source: redo it or delete it)")
    for segment in report["dropped"]:
        print(f"  dropped  {segment['en'][:100]!r}  (gone from the source, never translated)")
    if write:
        write_if_changed(catalog_path(source), dump_catalog(merged))
        print(f"wrote {catalog_path(source).relative_to(ROOT)}")
    else:
        for en in report["new"]:
            print(f"  new    {en[:100]!r}")
        print("(dry run; add --write to save)")


def shared_command(argument: str, write: bool) -> None:
    """Collect the strings that most pages of a folder have in common."""
    directory = as_source(argument)
    pages = source_pages(directory)
    if len(pages) < 2:
        raise SystemExit(f"i18n: {directory}/ holds fewer than two pages")
    seen: Counter = Counter()
    first: dict[str, str] = {}
    texts = []
    for page in pages:
        text = read_source(page)
        texts.append(text)
        catalog = read_json(catalog_path(page))
        for en in extract(page, text, bool(catalog and catalog.get("long_lines")))[0]:
            seen[squeeze(en)] += 1
            first.setdefault(squeeze(en), en)
    common = [first[key] for key, count in seen.items() if count * 2 > len(pages)]
    old = read_json(shared_path(directory)) or {"shared": directory, "segments": []}
    known = {squeeze(segment["en"]) for segment in old["segments"]}
    fresh = [en for en in common if squeeze(en) not in known]
    stale = [segment for segment in old["segments"] if not any(occurs(segment["en"], text) for text in texts)]
    old["segments"] = old["segments"] + [new_segment(en) for en in fresh]
    print(f"{directory}/: {len(common)} strings in more than half of {len(pages)} pages; "
          f"{len(fresh)} new, {len(stale)} stale")
    for segment in stale:
        print(f"  stale  {segment['en'][:100]!r}")
    if write:
        write_if_changed(shared_path(directory), dump_catalog(old))
        print(f"wrote {shared_path(directory).relative_to(ROOT)}")
    else:
        for en in fresh:
            print(f"  new    {en[:100]!r}")
        print("(dry run; add --write to save)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("extract", help="propose a source file's strings and merge them into its catalog")
    one.add_argument("source", help="a .html, .js or .json source file, or `reader` for i18n/reader.json")
    one.add_argument("--write", action="store_true")
    one.add_argument("--long-lines", action="store_true",
                     help="also read lines over 2,000 characters (kept in the catalog)")
    many = commands.add_parser("shared", help="strings common to most pages in a folder")
    many.add_argument("directory")
    many.add_argument("--write", action="store_true")
    commands.add_parser("build", help="write every translated sibling")
    commands.add_parser("check", help="validate everything; exit 1 on an error")
    commands.add_parser("status", help="coverage per surface and language")
    one = commands.add_parser("stamp", help="write or refresh line 1 of a translated .md")
    one.add_argument("file")
    args = parser.parse_args()
    if args.command == "extract":
        extract_command(args.source, args.write, args.long_lines)
    elif args.command == "shared":
        shared_command(args.directory, args.write)
    elif args.command == "build":
        build()
    elif args.command == "check":
        raise SystemExit(check())
    elif args.command == "status":
        status()
    elif args.command == "stamp":
        stamp(args.file)


if __name__ == "__main__":
    main()
