"""No-break spaces inside numbers, in French and Spanish.

The glossary asks for `18 000` where the English writes `18,000`. A plain
space lets a browser break the line inside the number, so the space must be
U+00A0. Translators type a plain space; this pass turns it into the right
one, in every page catalog and every translated lesson. Run it from
`course/` after a translation or a review:

    python3 scripts/i18n_nobreak.py            # dry run: counts per file
    python3 scripts/i18n_nobreak.py --write    # change the files
    python3 scripts/i18n_nobreak.py catalogs   # or `lessons`: one half only

It leaves code alone: `${…}`, `<code>…</code>`, tags and backtick spans in a
catalog; fences, indented code and headings in a lesson. A number is also
left alone when the English holds the same digits with the same space (two
token ids `257 256`, a name then a count `UCB1 228`). A number whose comma
form and plain form are both missing from the English is printed as
`suspect` and still changed: read that list, it is short.
"""
import json, re, sys, glob, pathlib

NUM = re.compile(r"(?<![\d.,])\d{1,3}(?: \d{3})+(?!\d)")
HOLE = re.compile(r"(\$\{[^}]*\}|<code>.*?</code>|<[^>]+>|`[^`]*`)", re.S)

def fix_text(text, english, where):
    parts = HOLE.split(text)
    n = 0
    def swap(m):
        nonlocal n
        tok = m.group()
        if tok in english:
            return tok
        if tok.replace(" ", ",") not in english and tok.replace(" ", "") not in english:
            print("  suspect", where, repr(tok), "|", m.string[max(0, m.start() - 30):m.end() + 20].replace("\n", " "))
        n += tok.count(" ")
        return tok.replace(" ", "\u00a0")
    for i in range(0, len(parts), 2):
        parts[i] = NUM.sub(swap, parts[i])
    return "".join(parts), n

def catalogs(write):
    total = 0
    for path in sorted(glob.glob("i18n/pages/**/*.json", recursive=True)):
        p = pathlib.Path(path); raw = p.read_text(); lines = raw.split("\n"); n = 0
        for i, line in enumerate(lines):
            body = line.strip()
            if not body.startswith('{"en"'):
                continue
            comma = body.endswith(","); seg = json.loads(body.rstrip(","))
            k = 0
            for lang in ("fr", "es"):
                if seg.get(lang):
                    seg[lang], c = fix_text(seg[lang], seg["en"], f"{path} {lang}"); k += c
            if k:
                lines[i] = line[:len(line) - len(line.lstrip())] + json.dumps(seg, ensure_ascii=False) + ("," if comma else "")
                n += k
        if n and write:
            p.write_text("\n".join(lines)); json.loads(p.read_text())
        if n: print(f"{n:5d}  {path}")
        total += n
    return total

def lessons(write):
    total = 0
    paths = sorted(glob.glob("modules/*/*.fr.md") + glob.glob("modules/*/*.es.md")) + [
        f for f in ("README.fr.md", "README.es.md", "SETUP.fr.md", "SETUP.es.md") if pathlib.Path(f).exists()]
    for path in paths:
        p = pathlib.Path(path); out = []; n = 0; fence = False
        english = pathlib.Path(re.sub(r"\.(fr|es)\.md$", ".md", path)).read_text()
        for line in p.read_text().split("\n"):
            if line.lstrip().startswith("```"):
                fence = not fence
            elif not fence and not line.startswith("    ") and not line.startswith("#"):
                line, k = fix_text(line, english, path); n += k
            out.append(line)
        if n and write: p.write_text("\n".join(out))
        if n: print(f"{n:5d}  {path}")
        total += n
    return total

write = "--write" in sys.argv
which = [a for a in sys.argv[1:] if not a.startswith("--")] or ["catalogs", "lessons"]
t = 0
if "catalogs" in which: t += catalogs(write)
if "lessons" in which: t += lessons(write)
print("total", t, "(written)" if write else "(dry run)")
