#!/usr/bin/env python3
"""Tests for scripts/i18n.py. Run: python3 -m unittest scripts/test_i18n.py"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import i18n  # noqa: E402


def seg(en: str, fr: str = "", es: str = "", **more) -> dict:
    return {"en": en, "fr": fr, "es": es, **more}


def own(*segments: dict) -> list[tuple[dict, bool]]:
    return [(segment, True) for segment in segments]


class Matcher(unittest.TestCase):
    def test_whitespace_is_flexible(self):
        text = "<p>Two halves\n      of one   idea.</p>"
        out, count = i18n.apply_segments(text, own(seg(">Two halves of one idea.<", ">Deux moitiés.<")), "fr")
        self.assertEqual(out, "<p>Deux moitiés.</p>")
        self.assertEqual(count, 1)

    def test_whitespace_in_en_needs_whitespace_in_source(self):
        out, count = i18n.apply_segments("<b>ab</b>", own(seg(">a b<", ">x<")), "fr")
        self.assertEqual((out, count), ("<b>ab</b>", 0))

    def test_every_occurrence_is_replaced(self):
        text = '<button>Reset</button> <button>Reset</button> function Reset() {}'
        out, count = i18n.apply_segments(text, own(seg(">Reset<", ">Réinitialiser<")), "fr")
        self.assertEqual(out, "<button>Réinitialiser</button> <button>Réinitialiser</button> function Reset() {}")
        self.assertEqual(count, 2)

    def test_longest_match_wins_and_nothing_overlaps(self):
        text = "<p>Open the reader now</p><i>reader</i>"
        segments = own(seg("reader", "lecteur"), seg(">Open the reader now<", ">Ouvre le lecteur<"))
        out, _ = i18n.apply_segments(text, segments, "fr")
        self.assertEqual(out, "<p>Ouvre le lecteur</p><i>lecteur</i>")

    def test_one_pass_never_translates_a_translation(self):
        # "Step" becomes "Reset" and "Reset" becomes "Zéro": the first must not chain.
        text = "<b>Step</b><b>Reset</b>"
        segments = own(seg(">Step<", ">Reset<"), seg(">Reset<", ">Zéro<"))
        self.assertEqual(i18n.apply_segments(text, segments, "fr")[0], "<b>Reset</b><b>Zéro</b>")

    def test_empty_or_skipped_stays_english(self):
        text = '<b>Step</b> id="canvas-main"'
        segments = own(seg(">Step<"), {"en": '"canvas-main"', "skip": "identifier", "fr": '"x"'})
        self.assertEqual(i18n.apply_segments(text, segments, "fr"), (text, 0))

    def test_own_segment_beats_shared(self):
        segments = [(seg(">Check<", ">Partagé<"), False), (seg(">Check<", ">Propre<"), True)]
        self.assertEqual(i18n.apply_segments("<b>Check</b>", segments, "fr")[0], "<b>Propre</b>")

    def test_strings_inside_a_placeholder_are_translated(self):
        text = 'x = `<b>Saved ${done ? "all" : "some"} files</b>`;'
        segments = own(
            seg('>Saved ${done ? "all" : "some"} files<', '>${done ? "all" : "some"} fichiers gardés<'),
            seg('"all"', '"tous"'),
        )
        out, _ = i18n.apply_segments(text, segments, "fr")
        self.assertEqual(out, 'x = `<b>${done ? "tous" : "some"} fichiers gardés</b>`;')

    def test_one_english_string_can_have_two_translations(self):
        # A longer segment, written by hand, says which place it means.
        text = "<button>Reset</button> <a>Reset</a>"
        segments = own(seg(">Reset<", ">Réinitialiser<"), seg("<a>Reset</a>", "<a>Recommencer</a>"))
        self.assertEqual(i18n.apply_segments(text, segments, "fr")[0],
                         "<button>Réinitialiser</button> <a>Recommencer</a>")

    def test_a_translation_is_text_not_a_pattern(self):
        new = r">C:\new\1 \g<0> $& ${x}<"
        self.assertEqual(i18n.apply_segments("<b>Path</b>", own(seg(">Path<", new)), "fr")[0], f"<b{new}/b>")

    def test_en_is_the_source_text_as_written(self):
        # An entity is matched as written, across a line break; its character is not.
        text = "<p>Tom &amp; Jerry\n  run</p>"
        self.assertEqual(i18n.apply_segments(text, own(seg(">Tom &amp; Jerry run<", ">Tom et Jerry<")), "fr")[0],
                         "<p>Tom et Jerry</p>")
        self.assertEqual(i18n.apply_segments(text, own(seg(">Tom & Jerry run<", ">x<")), "fr"), (text, 0))


class Lexer(unittest.TestCase):
    def kinds(self, code: str) -> list[tuple[str, str]]:
        tokens: list[i18n.Tok] = []
        i18n.lex(code, 0, len(code), tokens)
        return [(token.kind, code[token.start:token.end]) for token in tokens if token.kind not in ("ws",)]

    def test_apostrophe_inside_double_quotes(self):
        found = self.kinds('''a = "the module's own code"; b = 'say "hi"';''')
        self.assertIn(("string", '"the module\'s own code"'), found)
        self.assertIn(("string", "'say \"hi\"'"), found)

    def test_escaped_quotes(self):
        found = self.kinds(r'''a = "a \"quoted\" word"; b = 'it\'s';''')
        self.assertIn(("string", r'"a \"quoted\" word"'), found)
        self.assertIn(("string", r"'it\'s'"), found)

    def test_regex_holding_a_quote(self):
        code = '''x = s.replace(/["']/g, "") ; y = "Plain text"'''
        found = self.kinds(code)
        self.assertIn(("regex", '/["\']/g'), found)
        self.assertIn(("string", '"Plain text"'), found)

    def test_division_is_not_a_regex(self):
        found = self.kinds('a = b / c; d = "x / y"; e = (f) / 2 + "/";')
        self.assertNotIn("regex", [kind for kind, _ in found])
        self.assertIn(("string", '"x / y"'), found)

    def test_comments_hide_quotes(self):
        found = self.kinds("// don't stop\n/* it's \"fine\" */ a = 'Real one';")
        self.assertEqual([text for kind, text in found if kind == "string"], ["'Real one'"])

    def test_nested_templates(self):
        code = 'a = `<b>${n ? `${n} of ${total} labs` : "Ready when you are"}</b> ${x}`;'
        tokens: list[i18n.Tok] = []
        i18n.lex(code, 0, len(code), tokens)
        template = next(token for token in tokens if token.kind == "template")
        self.assertEqual(code[template.start:template.end], code[4:-1])
        self.assertEqual(len(template.parts), 2)
        inner = [code[t.start:t.end] for t in template.parts[0][2] if t.kind in ("template", "string")]
        self.assertEqual(inner, ["`${n} of ${total} labs`", '"Ready when you are"'])

    def test_brace_in_a_string_does_not_close_a_placeholder(self):
        self.assertEqual(i18n.placeholders('a ${f("}")} b ${c}'), [(2, 11), (14, 18)])

    def test_unclosed_string_does_not_hang(self):
        self.kinds("a = 'never closed\nb = `never closed either ${")


class Extraction(unittest.TestCase):
    def test_html_runs_keep_their_delimiters_and_inline_tags(self):
        page = (
            '<!doctype html><html lang="en"><head><title>My page</title>\n'
            '<meta name="description" content="A short description."><style>p{color:red}</style></head>\n'
            '<body><h1>Hello there</h1>\n'
            '<p class="lede">Read <b>this</b> and\n   <a href="x.html">that page</a>.</p>\n'
            '<div class="row"><span class="pill">Module 01</span><span class="val">0.08</span></div>\n'
            '<h2><span class="dot"></span>Track 0<span class="rng">optional</span></h2>\n'
            '<img src="a.png" alt="A drawing"><input placeholder="Type here" title="12">\n'
            '<p>12 + 30</p></body></html>'
        )
        found, _ = i18n.extract("page.html", page)
        self.assertEqual(found, [
            ">My page<",
            'content="A short description."',
            ">Hello there<",
            '>Read <b>this</b> and <a href="x.html">that page</a>.<',
            ">Module 01<",
            '>Track 0<span class="rng">optional</span><',
            'alt="A drawing"',
            'placeholder="Type here"',
        ])
        for en in found:
            self.assertTrue(i18n.occurs(en, page), en)

    def test_script_strings_that_read_as_prose(self):
        page = (
            "<body><script>\n"
            'const id = "canvas-main"; el.className = "big card";\n'
            'btn.textContent = "Step forward"; const url = "../modules/x.md";\n'
            'st.textContent = ok ? "correct" : "not quite";\n'
            "const sel = document.querySelector('.actions button');\n"
            'if (key === "Enter") go(); const colour = "#fde725";\n'
            "html += '<p class=\"src\">source · ' + q.src + '</p>';\n"
            "row.innerHTML = `<li><b>${saved} of ${total}</b> ${label}</li>`;\n"
            'const label = `${count} labs complete`; const play = "Play";\n'
            "</script></body>"
        )
        found, _ = i18n.extract("page.html", page)
        self.assertEqual(found, [
            '"Step forward"', '"correct"', '"not quite"', ">source · '",
            ">${saved} of ${total}<", "`${count} labs complete`", '"Play"',
        ])

    def test_a_shown_property_makes_one_word_text(self):
        code = 's.status = "diverged"; t.kind = "linear"; out.textContent = a.s.status;'
        self.assertEqual(i18n.extract("x.js", code)[0], ['"diverged"'])

    def test_a_compared_property_is_not_shown(self):
        code = 's.mode = "real"; out.textContent = s.mode === "real" ? "Real data" : "Toy data";'
        self.assertEqual(i18n.extract("x.js", code)[0], ['"Real data"', '"Toy data"'])

    def test_a_table_of_labels(self):
        # One word is a label beside others that are plainly text; a phrase is
        # text even under a key that most often holds a name.
        code = 'const KIND = {concept: "concept", predict: "predict", code: "read the code"};'
        self.assertEqual(i18n.extract("x.js", code)[0], ['"concept"', '"predict"', '"read the code"'])
        self.assertEqual(i18n.extract("x.js", 'const KIND = {concept: "concept", predict: "predict", code: "trace"};')[0], [])
        self.assertEqual(i18n.extract("x.js", 'const row = {tone: "mid", text: "Close, but not yet right."};')[0],
                         ['"Close, but not yet right."'])

    def test_set_attribute_follows_the_attribute_named(self):
        self.assertEqual(i18n.extract("x.js", 'el.setAttribute("aria-label", "Level " + n + ", cleared");')[0],
                         ['"Level "', '", cleared"'])
        self.assertEqual(i18n.extract("x.js", 'el.setAttribute("data-kind", "plain" + n + ", cleared");')[0], [])

    def test_an_inline_image_does_not_make_its_line_data(self):
        image = "data:image/png;base64," + "A" * 3000
        page = f'<body><p>Real words</p>\n<img alt="A drawing" src="{image}">\n</body>'
        self.assertEqual(i18n.extract("p.html", page), ([">Real words<", 'alt="A drawing"'], []))

    def test_long_lines_and_json_blocks_are_data(self):
        data = ", ".join(f'"Sample text number {n}"' for n in range(200))
        page = (
            f"<body><p>Real words</p><script>\nconst DATA = [{data}];\nconst t = \"Shown text\";\n</script>\n"
            '<script type="application/json">{"note": "Never proposed here"}</script></body>'
        )
        found, notes = i18n.extract("page.html", page)
        self.assertEqual(found, [">Real words<", '"Shown text"'])
        self.assertEqual(len(notes), 2)
        self.assertRegex(notes[0], r"skipped data block \(application/json\) at line 5")
        self.assertRegex(notes[1], r"skipped data line 2, \d+\.\d KB")
        self.assertIn('"Sample text number 7"', i18n.extract("page.html", page, with_long_lines=True)[0])

    def test_a_code_listing_is_left_alone(self):
        page = ('<body><p>Read this.</p><pre class="code">def merge(ids):\n    return <span class="k">ids</span>'
                " or nothing at all</pre><p>What does it return?</p></body>")
        self.assertEqual(i18n.extract("p.html", page)[0], [">Read this.<", ">What does it return?<"])

    def test_a_string_that_is_also_a_name_is_reported(self):
        page = ('<body><div class="step">One</div><script>\n// say "step" under the axis\n'
                'ctx.fillText("step", 4, 8);\nbox.innerHTML = \'<span class="step"></span>\';\n</script></body>')
        label = seg('"step"', '"étape"')
        self.assertEqual(i18n.stray_matches("p.html", page, own(label), "fr"), [('"step"', 1, 2)])
        self.assertEqual(i18n.stray_matches("p.html", page, own(label), "es"), [])
        self.assertEqual(i18n.stray_matches("p.html", page, own(seg('"step"', '"étape"', everywhere="checked")), "fr"), [])
        # A hand-written, longer segment says where the text is; it is trusted.
        self.assertEqual(i18n.stray_matches("p.html", page, own(seg('fillText("step"', 'fillText("étape"')), "fr"), [])

    def test_json_values_not_keys_or_ids(self):
        source = '{"id": "ml-course-34", "title": "Prompts as parameters", "kind": "single",\n "options": ["Too slow", "x.png"], "unit": "children"}'
        self.assertEqual(i18n.extract("q.json", source)[0],
                         ['"Prompts as parameters"', '"Too slow"', '"children"'])

    def test_prose_heuristic(self):
        for text in ("Step forward", "Reset", "▶ Play", " of ", "Saving…", "hands-on labs",
                     "Every position starts as [MASK] and the model fills them in.",
                     "It keeps the [MASK] token from being predicted."):
            self.assertTrue(i18n.prose(text), text)
        for text in ("canvas-main", "single", "../a/b.html", "https://x.org/a b", "#fde725", "snake_case",
                     "a.b.c", "use strict", ".opt.is-correct", "600 12px system-ui", "rgba(0, 0, 0, .4)",
                     "textContent", "x1", "input[type=range]", "[data-tab]", "a[href], button[disabled]",
                     ".panel [hidden]"):
            self.assertFalse(i18n.prose(text), text)

    def test_merge_keeps_translations_adds_new_reports_stale(self):
        text = "<p>Kept line</p><p>New line</p>"
        catalog = {"source": "p.html", "segments": [
            seg(">Kept line<", ">Ligne gardée<"), seg(">Gone line<", ">Partie<"), {"en": ">Old id<", "skip": "id"},
            seg(">Gone and never translated<")]}
        merged, report = i18n.merge("p.html", text, catalog, [">Kept line<", ">New line<"], set())
        self.assertEqual([s["en"] for s in report["dropped"]], [">Gone and never translated<"])
        self.assertEqual([s["en"] for s in merged["segments"]], [">Kept line<", ">New line<", ">Gone line<", ">Old id<"])
        self.assertEqual(merged["segments"][0]["fr"], ">Ligne gardée<")
        self.assertEqual(merged["segments"][2]["fr"], ">Partie<")
        self.assertEqual(report["new"], [">New line<"])
        self.assertEqual([s["en"] for s in report["stale"]], [">Gone line<", ">Old id<"])


class Links(unittest.TestCase):
    def setUp(self):
        have = {("explorables/01-a.html", "fr"), ("index.html", "fr"), ("reader/index.html", "fr")}
        self.exists = lambda page, lang: (page, lang) in have

    def localize(self, text: str, page: str = "explorables/index.html") -> str:
        return i18n.localize_links(text, page, "fr", self.exists)

    def test_links_follow_translated_siblings(self):
        self.assertEqual(self.localize('<a href="01-a.html">a</a> <a href="02-b.html">b</a>'),
                         '<a href="01-a.fr.html">a</a> <a href="02-b.html">b</a>')
        self.assertEqual(self.localize('<a href="../index.html#top">home</a>'), '<a href="../index.fr.html#top">home</a>')
        self.assertEqual(self.localize("go('01-a.html?x=1'); t = `01-a.html`;"), "go('01-a.fr.html?x=1'); t = `01-a.fr.html`;")

    def test_absolute_and_built_urls_are_left_alone(self):
        for text in ('<a href="https://x.org/01-a.html">', '<a href="/explorables/01-a.html">',
                     'u = "../explorables/" + name + ".html";', '<a href="01-a.fr.html">', "01-a.html"):
            self.assertEqual(self.localize(text), text)

    def test_folder_href_goes_to_its_index(self):
        self.assertEqual(self.localize('<a href="reader/">r</a> <a href="learn/">l</a>', "index.html"),
                         '<a href="reader/index.fr.html">r</a> <a href="learn/">l</a>')
        self.assertEqual(self.localize('const BASE = "reader/";', "index.html"), 'const BASE = "reader/";')

    def test_switcher_pill_and_alternates_are_protected(self):
        text = ('<link rel="alternate" hreflang="en" href="01-a.html">\n'
                '<!-- i18n:switcher --><a hreflang="en" href="01-a.html">EN</a><!-- /i18n:switcher -->'
                + i18n.pill("01-a.html", "fr", ["en", "fr"]) + '<a href="01-a.html">x</a>')
        out = self.localize(text)
        self.assertEqual(out[:-len('<a href="01-a.fr.html">x</a>')], text[:-len('<a href="01-a.html">x</a>')])
        self.assertTrue(out.endswith('<a href="01-a.fr.html">x</a>'))

    def test_the_shell_redirect_cannot_loop(self):
        # The French shell must keep the test that stops a second redirect.
        page, _ = i18n.render_shell("fr")
        source = (i18n.ROOT / "site/index.html").read_text(encoding="utf-8")
        script = source[source.index("<script>"):source.index("</script>")]
        self.assertIn("location.replace", script)
        self.assertIn(script, page)
        self.assertNotIn('"index.html"', script)
        self.assertIn('src="course-content.fr.js"', page)
        self.assertIn('src="app.fr.js"', page)
        self.assertNotIn("data-i18n-pill", page)


class Switcher(unittest.TestCase):
    BLOCK = ('<!-- i18n:switcher --><nav class="langs"><a class="l" hreflang="en" lang="en" href="index.html" '
             'aria-current="page">EN</a><a class="l" hreflang="fr" lang="fr" href="index.fr.html">FR</a>'
             '<a class="l" hreflang="es" lang="es" href="index.es.html">ES</a></nav><!-- /i18n:switcher -->')

    def test_block_is_rewritten_for_the_page(self):
        out = i18n.refresh_switcher(self.BLOCK, "index.html", "fr", ["en", "fr"])
        self.assertIn('<a class="l" hreflang="en" lang="en" href="index.html">EN</a>', out)
        self.assertIn('<a class="l" hreflang="fr" lang="fr" href="index.fr.html" aria-current="page">FR</a>', out)
        # No Spanish page: the link loses its href, so it cannot be dead.
        self.assertIn('<a class="l" hreflang="es" lang="es" aria-disabled="true">ES</a>', out)

    def test_refresh_is_stable_and_reversible(self):
        full = i18n.refresh_switcher(self.BLOCK, "index.html", "en", ["en", "fr", "es"])
        self.assertEqual(full, self.BLOCK)
        less = i18n.refresh_switcher(self.BLOCK, "index.html", "en", ["en"])
        self.assertNotIn('href="index.fr.html"', less)
        self.assertEqual(i18n.refresh_switcher(less, "index.html", "en", ["en", "fr", "es"]), self.BLOCK)

    def test_page_without_a_block_gets_a_pill(self):
        page = '<html lang="en"><head><title>t</title></head><body><p>x</p></body></html>'
        out = i18n.finish_html(page, "explorables/01-a.html", "fr", lambda page, lang: False)
        self.assertIn('<html lang="fr">', out)
        self.assertIn('<link rel="alternate" hreflang="en" href="01-a.html">', out)
        self.assertIn('<link rel="alternate" hreflang="fr" href="01-a.fr.html">', out)
        self.assertIn('<link rel="alternate" hreflang="x-default" href="01-a.html">', out)
        self.assertNotIn('hreflang="es"', out)
        self.assertIn('<a href="01-a.fr.html" hreflang="fr" lang="fr" title="Français" aria-current="page"', out)
        self.assertIn("@media print{[data-i18n-pill]{display:none!important}}", out)
        self.assertLess(out.index("data-i18n-pill"), out.index("</body>"))
        self.assertEqual(i18n.tag_sequence(page), i18n.tag_sequence(out))

    def test_page_without_html_head_or_body_tags(self):
        # All three tags are optional, and a script may hold their text.
        page = ('<!doctype html>\n<meta charset="utf-8">\n<title>t</title>\n<p>x</p>\n'
                '<script>const s = "</head></body></html>";</script>\n')
        out = i18n.finish_html(page, "explorables/01-a.html", "fr", lambda page, lang: False)
        self.assertTrue(out.startswith('<!doctype html>\n<html lang="fr">\n<meta charset="utf-8">'), out[:80])
        self.assertIn('<title>t</title>\n<link rel="alternate" hreflang="en" href="01-a.html">', out)
        self.assertIn('<script>const s = "</head></body></html>";</script>\n<!-- i18n:pill -->', out)
        self.assertTrue(out.endswith("<!-- /i18n:pill -->\n"))
        self.assertEqual(i18n.tag_sequence(page), i18n.tag_sequence(out))
        self.assertIn('<html class="x" lang="es">', i18n.set_lang('<!-- note -->\n<html class="x">', "es"))
        self.assertEqual(i18n.set_lang("<html lang='en'><p lang=\"en\">", "fr"), '<html lang="fr"><p lang="en">')

    def test_the_english_block_must_link_every_language(self):
        self.assertEqual(i18n.switcher_problems(f"<body>\n{self.BLOCK}", "index.html"), [])
        no_page = self.BLOCK.replace(' href="index.es.html"', ' aria-disabled="true"')
        self.assertEqual(i18n.switcher_problems(f"<body>\n{no_page}", "index.html"),
                         ['line 2: the switcher\'s es link must be href="index.es.html"'])
        self.assertEqual(i18n.switcher_problems(self.BLOCK, "hub.html")[0],
                         'line 1: the switcher\'s en link must be href="hub.html"')
        gone = self.BLOCK.replace('<a class="l" hreflang="fr" lang="fr" href="index.fr.html">FR</a>', "")
        self.assertEqual(i18n.switcher_problems(gone, "index.html"), ['line 1: the switcher has no <a hreflang="fr">'])
        moved = self.BLOCK.replace(' aria-current="page"', "").replace('href="index.fr.html"', 'href="index.fr.html" aria-current="page"')
        self.assertTrue(all("aria-current" in problem for problem in i18n.switcher_problems(moved, "index.html")))
        self.assertEqual(len(i18n.switcher_problems(moved, "index.html")), 2)

    def test_page_with_a_block_gets_no_pill(self):
        page = f'<html lang="en"><head></head><body>{self.BLOCK}</body></html>'
        out = i18n.finish_html(page, "index.html", "es", lambda page, lang: True)
        self.assertNotIn("data-i18n-pill", out)
        self.assertIn('href="index.es.html" aria-current="page">ES</a>', out)


class SegmentChecks(unittest.TestCase):
    def problems(self, en: str, fr: str) -> str:
        return " | ".join(i18n.segment_problems(seg(en, fr), "fr"))

    def test_sound_translations_pass(self):
        for en, fr in (
            (">Reset<", ">Réinitialiser<"),
            ('"Step forward"', '"Un pas en avant"'),
            ('>Read <b>this</b> and <a href="x.html" title="Go">that</a>.<',
             '>Lis <a href="x.html" title="Vas-y">cela</a> et <b>ceci</b>.<'),
            ("`${done} of ${total} labs`", "`${done} ateliers sur ${total}`"),
            ('aria-label="Course modules"', 'aria-label="Modules du cours"'),
            ('"The module\'s code"', '"Le code de l’atelier"'),
            (r'"A <b>bold</b> word"', r'"Un mot <b>gras</b>"'),
        ):
            self.assertEqual(self.problems(en, fr), "", en)

    def test_lost_delimiter(self):
        self.assertIn("lost delimiter", self.problems(">Reset<", "Réinitialiser<"))
        self.assertIn("lost delimiter", self.problems('"Step"', '"Pas'))

    def test_placeholders_must_match(self):
        self.assertIn("placeholders", self.problems("`${done} of ${total}`", "`${done} sur ${tout}`"))
        self.assertIn("placeholders", self.problems("`${a} and ${a}`", "`${a} et`"))

    def test_tags_must_match_but_text_attributes_may_differ(self):
        self.assertIn("HTML tags", self.problems(">Read <b>this</b><", ">Lis <i>ceci</i><"))
        self.assertIn("HTML tags", self.problems('>Go <a href="a.html">there</a><', '>Va <a href="b.html">là</a><'))
        self.assertIn("HTML tags", self.problems(">Read <b>this</b><", ">Lis ceci<"))

    def test_label_of_a_learnkit_element_is_text(self):
        # lk-predict reads its label out as the input's aria-label.
        page = '<lk-predict id="p" label="Best accuracy, in percent" truth="3"></lk-predict>'
        self.assertIn('label="Best accuracy, in percent"', i18n.extract("x.html", page)[0])
        self.assertEqual(i18n.tag_sequence(page),
                         i18n.tag_sequence(page.replace("Best accuracy, in percent", "Meilleure exactitude, en pourcentage")))
        self.assertNotEqual(i18n.tag_sequence('<option label="One">'), i18n.tag_sequence('<option label="Un">'))

    def test_quote_that_would_close_the_string(self):
        self.assertIn("unescaped '", self.problems("'Reset quiz'", "'Recommencer l'essai'"))
        self.assertEqual(self.problems("'Reset quiz'", r"'Recommencer l\'essai'"), "")
        self.assertIn("quoted attribute", self.problems('title="Open"', 'title="Dis "oui""'))
        self.assertEqual(self.problems(r'title=\"Open\"', r'title=\"Ouvrir\"'), "")

    def test_quote_at_one_end_only(self):
        # A run of text at the end of a string: >source · ' in '<p>source · ' + name.
        self.assertIn("unescaped '", self.problems(">source · '", ">source de l'essai · '"))
        self.assertIn("unescaped '", self.problems("'Score: <b>", "'Note de l'essai : <b>"))
        self.assertEqual(self.problems(">source · '", ">origine · '"), "")
        self.assertIn("unescaped `", self.problems("`${n} labs done`", "`${n} ateliers `finis``"))

    def test_line_break_or_backslash_that_would_break_the_string(self):
        self.assertIn("line break", self.problems('"Step forward"', '"Un pas\nen avant"'))
        self.assertEqual(self.problems("`Step forward`", "`Un pas\nen avant`"), "")
        self.assertIn("before the closing", self.problems('"Step"', '"Pas\\"'))
        self.assertEqual(self.problems('"Step"', r'"Pas\\"'), "")


PAGE = """<!doctype html>
<html lang="en">
<head><title>Leaf page</title></head>
<body>
<h1>Gradient descent</h1>
<p>Go to <a href="hub.html">the hub</a> or <a href="plain.html">a plain page</a>.</p>
<button id="reset">Reset</button>
<script>
const label = 'Reset quiz';
document.getElementById("reset").textContent = label;
</script>
</body>
</html>
"""

HUB = """<!doctype html>
<html lang="en">
<head><title>Hub</title></head>
<body>
<!-- i18n:switcher --><nav><a hreflang="en" lang="en" href="hub.html" aria-current="page">EN</a>
<a hreflang="fr" lang="fr" href="hub.fr.html">FR</a>
<a hreflang="es" lang="es" href="hub.es.html">ES</a></nav><!-- /i18n:switcher -->
<h1>All pages</h1>
<a href="page.html">Leaf</a>
</body>
</html>
"""


class Course(unittest.TestCase):
    """build and check on a small course in a temporary folder."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        (self.root / "page.html").write_text(PAGE, encoding="utf-8")
        (self.root / "plain.html").write_text("<html><body><p>Plain</p></body></html>", encoding="utf-8")
        (self.root / "hub.html").write_text(HUB, encoding="utf-8")
        (self.root / "lesson").mkdir()
        (self.root / "lesson/README.md").write_text("# Lesson\n\nText.\n", encoding="utf-8")
        self.catalog("page.html", seg(">Gradient descent<", ">Descente de gradient<"),
                     seg(">Reset<"), seg("'Reset quiz'"), seg(">Leaf page<"),
                     seg('>Go to <a href="hub.html">the hub</a> or <a href="plain.html">a plain page</a>.<'))
        self.catalog("hub.html", seg(">All pages<", ">Toutes les pages<"), seg(">Leaf<"), seg(">Hub<"))
        for patch in (
            mock.patch.object(i18n, "ROOT", self.root),
            mock.patch.object(i18n, "CATALOGS", self.root / "i18n/pages"),
            mock.patch.object(i18n, "READER_STRINGS", self.root / "i18n/reader.json"),
            mock.patch.object(i18n, "SHELL", {}),
            mock.patch.object(i18n, "reader_table", lambda: {"track.a.name": "Origins"}),
            mock.patch.object(i18n, "lesson_sources", lambda: ["lesson/README.md"]),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def catalog(self, source: str, *segments: dict) -> None:
        path = self.root / "i18n/pages" / f"{source}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(i18n.dump_catalog({"source": source, "segments": list(segments)}), encoding="utf-8")

    def build(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            i18n.build()

    def audit(self) -> tuple[list[str], list[str]]:
        errors, warnings, _ = i18n.audit()
        return errors, warnings

    def files(self) -> dict[str, bytes]:
        return {path.relative_to(self.root).as_posix(): path.read_bytes()
                for path in sorted(self.root.rglob("*")) if path.is_file()}

    def test_build_writes_siblings_and_links(self):
        self.build()
        french = (self.root / "page.fr.html").read_text(encoding="utf-8")
        self.assertIn("<h1>Descente de gradient</h1>", french)
        self.assertIn('<html lang="fr">', french)
        # The hub exists in French; the plain page has no catalog, so its link stays.
        self.assertIn('<a href="hub.fr.html">the hub</a> or <a href="plain.html">', french)
        self.assertIn("data-i18n-pill", french)
        self.assertFalse((self.root / "page.es.html").exists())
        self.assertFalse((self.root / "plain.fr.html").exists())
        hub = (self.root / "hub.fr.html").read_text(encoding="utf-8")
        self.assertIn('<a href="page.fr.html">Leaf</a>', hub)
        self.assertIn('<a hreflang="fr" lang="fr" href="hub.fr.html" aria-current="page">FR</a>', hub)
        self.assertIn('<a hreflang="es" lang="es" href="hub.es.html">ES</a>', hub)
        self.assertEqual(self.audit()[0], [])

    def test_a_page_with_a_switcher_block_exists_in_every_language(self):
        # Nothing of the hub is in Spanish, yet its English block links hub.es.html.
        self.build()
        spanish = (self.root / "hub.es.html").read_text(encoding="utf-8")
        self.assertIn('<html lang="es">', spanish)
        self.assertIn("<h1>All pages</h1>", spanish)
        self.assertIn('<a href="page.html">Leaf</a>', spanish)  # no Spanish leaf
        self.assertIn('<a hreflang="es" lang="es" href="hub.es.html" aria-current="page">ES</a>', spanish)
        self.assertIn('<a hreflang="en" lang="en" href="hub.html">EN</a>', spanish)
        self.assertNotIn("data-i18n-pill", spanish)

    def test_build_writes_no_source_and_no_catalog(self):
        before = self.files()
        self.build()
        after = self.files()
        self.assertEqual(sorted(set(after) - set(before)), ["hub.es.html", "hub.fr.html", "page.fr.html"])
        self.assertEqual({name: after[name] for name in before}, before)

    def test_check_fails_on_a_switcher_that_does_not_link_every_language(self):
        (self.root / "hub.html").write_text(
            HUB.replace(' href="hub.es.html"', ' aria-disabled="true"'), encoding="utf-8")
        self.assertIn('hub.html: line 5: the switcher\'s es link must be href="hub.es.html"', self.audit()[0])

    def test_check_fails_when_a_translation_ends_the_script(self):
        self.catalog("page.html", seg("'Reset quiz'", "'Fin </script> du script'"))
        errors, _ = self.audit()
        self.assertTrue(any(error.startswith("page.fr.html:") for error in errors), errors)

    def test_check_without_node_still_guards_script_strings(self):
        # Sound as a run of text, yet the apostrophe closes the string around it.
        (self.root / "page.html").write_text(
            PAGE.replace("const label = 'Reset quiz';", "const label = '<b>Reset quiz</b>';"), encoding="utf-8")
        self.catalog("page.html", seg(">Reset quiz<", ">Recommencer l'essai<"))
        with mock.patch.object(shutil, "which", lambda name: None):
            errors = i18n.audit()[0]
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("lands on line 9 inside a string quoted with ': an unescaped ' closes it", errors[0])
        self.catalog("page.html", seg(">Reset quiz<", ">Recommencer l’essai<"))
        with mock.patch.object(shutil, "which", lambda name: None):
            self.assertEqual(i18n.audit()[0], [])

    def test_build_is_deterministic_and_removes_stale_siblings(self):
        self.build()
        first = (self.root / "page.fr.html").read_bytes()
        self.build()
        self.assertEqual((self.root / "page.fr.html").read_bytes(), first)
        self.catalog("page.html", seg(">Gradient descent<"))
        self.build()
        self.assertFalse((self.root / "page.fr.html").exists())
        self.assertIn('<a href="page.html">Leaf</a>', (self.root / "hub.fr.html").read_text(encoding="utf-8"))

    def test_shared_catalog_applies_and_page_wins(self):
        shared = self.root / "i18n/pages/_shared.json"
        shared.write_text(i18n.dump_catalog({"shared": "", "segments": [
            seg(">Reset<", ">Partagé<"), seg(">Plain<", ">Simple<")]}), encoding="utf-8")
        self.build()
        self.assertIn(">Partagé</button>", (self.root / "page.fr.html").read_text(encoding="utf-8"))
        # A shared string the page lacks is no error; one no page holds is.
        self.assertEqual(self.audit()[0], [])
        self.catalog("page.html", seg(">Reset<", ">Propre<"))
        self.build()
        self.assertIn(">Propre</button>", (self.root / "page.fr.html").read_text(encoding="utf-8"))
        self.catalog("page.html", {"en": ">Reset<", "skip": "kept in English here"})
        self.build()
        self.assertFalse((self.root / "page.fr.html").exists())
        shared.write_text(i18n.dump_catalog({"shared": "", "segments": [seg(">On no page<", ">Nulle part<")]}),
                          encoding="utf-8")
        errors, _ = self.audit()
        self.assertEqual(len(errors), 1)
        self.assertIn("en occurs in no page of its folder: '>On no page<'", errors[0])

    def test_check_fails_when_en_no_longer_occurs(self):
        self.catalog("page.html", seg(">Gradient ascent<", ">Montée<"), {"en": ">Old name<", "skip": "gone"})
        errors, _ = self.audit()
        self.assertEqual(len(errors), 1)
        self.assertIn("en no longer occurs in the source: '>Gradient ascent<'", errors[0])

    def test_check_fails_on_a_lost_delimiter(self):
        self.catalog("page.html", seg(">Reset<", "Réinitialiser"))
        self.assertTrue(any("lost delimiter" in error for error in self.audit()[0]))

    def test_check_fails_on_a_changed_placeholder(self):
        (self.root / "page.html").write_text(PAGE.replace("'Reset quiz'", "`Reset ${n} answers`"), encoding="utf-8")
        self.catalog("page.html", seg("`Reset ${n} answers`", "`Effacer ${m} réponses`"))
        self.assertTrue(any("placeholders differ" in error for error in self.audit()[0]))

    def test_check_fails_on_changed_tags_in_a_segment(self):
        self.catalog("page.html", seg(
            '>Go to <a href="hub.html">the hub</a> or <a href="plain.html">a plain page</a>.<',
            '>Va au <a href="hub.html">hub</a> ou à <b>une page simple</b>.<'))
        self.assertTrue(any("HTML tags differ" in error for error in self.audit()[0]))

    def test_check_fails_when_the_page_structure_changes(self):
        # Each segment is sound alone, but this one closes the heading early.
        self.catalog("page.html", {"en": "<h1>Gradient descent</h1>", "fr": "<h1>Descente</h1><hr>", "es": ""})
        errors, _ = self.audit()
        self.assertTrue(any("page.fr.html: tag" in error and "changed" in error for error in errors), errors)

    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_check_fails_on_a_script_node_rejects(self):
        # A page's run of text is fine as a segment, yet it breaks the string around it.
        (self.root / "page.html").write_text(
            PAGE.replace("const label = 'Reset quiz';", "const label = '<b>Reset quiz</b>';"), encoding="utf-8")
        self.catalog("page.html", seg(">Reset quiz<", ">Recommencer l'essai<"))
        errors, _ = self.audit()
        self.assertTrue(any("page.fr.html: a script no longer parses" in error for error in errors), errors)

    def test_check_says_when_node_is_missing(self):
        with mock.patch.object(shutil, "which", lambda name: None):
            self.assertIn("JS check skipped", i18n.audit()[2])

    def test_check_fails_on_a_lesson_without_its_first_line(self):
        translated = self.root / "lesson/README.fr.md"
        translated.write_text("# Leçon\n\nTexte.\n", encoding="utf-8")
        self.assertTrue(any("lesson/README.fr.md: line 1 is missing or malformed" in e for e in self.audit()[0]))
        translated.write_text("<!-- i18n: source=README.md sha256=xyz -->\n# Leçon\n", encoding="utf-8")
        self.assertTrue(any("line 1 is missing or malformed" in e for e in self.audit()[0]))
        with contextlib.redirect_stdout(io.StringIO()):
            i18n.stamp(str(translated))
        self.assertEqual(self.audit()[0], [])
        first = translated.read_text(encoding="utf-8").split("\n")[0]
        self.assertRegex(first, r"^<!-- i18n: source=README\.md sha256=[0-9a-f]{12} -->$")
        self.assertEqual(i18n.lesson_text("lesson/README.md", "fr"), "# Leçon\n")

    def test_check_warns_on_stale_lessons_new_strings_and_untranslated_copies(self):
        translated = self.root / "lesson/README.fr.md"
        translated.write_text("# Leçon\n", encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            i18n.stamp(str(translated))
        (self.root / "lesson/README.md").write_text("# Lesson\n\nNew text.\n", encoding="utf-8")
        self.catalog("page.html", seg(">Reset<", ">Reset<"))
        errors, warnings = self.audit()
        self.assertEqual(errors, [])
        text = "\n".join(warnings)
        self.assertIn("lesson/README.fr.md: stale", text)
        self.assertIn("i18n/pages/page.html.json: 4 new strings to extract", text)
        self.assertIn("fr equals the English: '>Reset<'", text)
        # 'Reset quiz' is shown once and compared once: translating it is flagged.
        page = (self.root / "page.html").read_text(encoding="utf-8")
        (self.root / "page.html").write_text(
            page.replace("</script>", "if (label === 'Reset quiz') done();\n</script>"), encoding="utf-8")
        self.catalog("page.html", seg("'Reset quiz'", "'Recommencer'"))
        self.assertTrue(any("fr of \"'Reset quiz'\" also lands on line" in line for line in self.audit()[1]))
        self.assertEqual(i18n.lesson_state("lesson/README.md", "fr"), "stale")
        self.assertIsNotNone(i18n.lesson_text("lesson/README.md", "fr"))  # stale, still used

    LESSON = """# Lesson

Run `make test`, read [the notes](notes.md), then go to [the end](#the-end).

![A plot](figures/plot.png)

```python
print("hi")  # say hi
```

| a | b |
|---|---|
| 1 | 2 |

## The end

Done.
"""
    LEÇON = """# Leçon

Lance `make test`, lis [les notes](notes.md), puis va à [la fin](#la-fin).

![Un tracé](figures/plot.png)

```python
print("hi")  # say hi
```

| a | b |
|---|---|
| 1 | 2 |

## La fin

Fini.
"""

    def lesson(self, text: str) -> list[str]:
        """The errors of `check` for this French lesson, freshly stamped."""
        (self.root / "lesson/README.md").write_text(self.LESSON, encoding="utf-8")
        translated = self.root / "lesson/README.fr.md"
        translated.write_text(text, encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            i18n.stamp(str(translated))
        return self.audit()[0]

    def test_a_lesson_keeps_the_structure_of_its_english(self):
        # Line 1 of the translation is its stamp, so its lines run one ahead.
        self.assertEqual(self.lesson(self.LEÇON), [])
        for old, new, error in (
            ("## La fin", "### La fin",
             "lesson/README.fr.md:16: heading of level 3, but README.md:15 has level 2"),
            ("# Leçon", "# Leçon\n\n## En plus",
             "lesson/README.fr.md: headings: 3, README.md has 2; the first with no partner is level 2 at lesson/README.fr.md:18"),
            ("# say hi", "# dis bonjour",
             "lesson/README.fr.md:9: code block line 'print(\"hi\")  # dis bonjour', but README.md:8 has 'print(\"hi\")  # say hi'"),
            ("`make test`", "`make tests`",
             "lesson/README.fr.md:4: inline code span 'make tests', but README.md:3 has 'make test'"),
            ("`make test`", "make test",
             "lesson/README.fr.md: inline code spans: 0, README.md has 1; the first with no partner is 'make test' at README.md:3"),
            ("(notes.md)", "(notes.fr.md)",
             "lesson/README.fr.md:4: link target 'notes.fr.md', but README.md:3 has 'notes.md'"),
            ("(figures/plot.png)", "(figures/plot.fr.png)",
             "lesson/README.fr.md:6: link target 'figures/plot.fr.png', but README.md:5 has 'figures/plot.png'"),
            ("(#la-fin)", "(#the-end)",
             "lesson/README.fr.md:4: link target '#the-end' names no heading of this file"),
            ("| 1 | 2 |\n", "| 1 | 2 |\n| 3 | 4 |\n",
             "lesson/README.fr.md:12: table of 4 rows, but README.md:11 has 3 rows"),
        ):
            self.assertIn(old, self.LEÇON)
            self.assertEqual(self.lesson(self.LEÇON.replace(old, new)), [error], new)

    def test_a_stale_lesson_is_not_held_to_the_new_english(self):
        self.assertEqual(self.lesson(self.LEÇON), [])
        (self.root / "lesson/README.md").write_text(self.LESSON + "\n## One more\n\nNew `code`.\n", encoding="utf-8")
        errors, warnings = self.audit()
        self.assertEqual(errors, [])
        self.assertTrue(any("lesson/README.fr.md: stale" in line for line in warnings))

    def test_reader_strings_go_stale_when_the_build_renames(self):
        path = self.root / "i18n/reader.json"
        path.write_text(json.dumps({"strings": {
            "track.a.name": {"en": "Origins", "fr": "Origines", "es": ""},
        }}), encoding="utf-8")
        self.assertEqual(i18n.reader_strings("fr"), {"track.a.name": "Origines"})
        self.assertEqual(self.audit()[0], [])
        with mock.patch.object(i18n, "reader_table", lambda: {"track.a.name": "Beginnings"}):
            self.assertEqual(i18n.reader_strings("fr"), {})
            self.assertTrue(any("track.a.name: stale" in error for error in self.audit()[0]))
        # A string nobody translated is no failure: `extract reader` renews it.
        path.write_text(json.dumps({"strings": {
            "track.a.name": {"en": "Old name", "fr": "", "es": ""},
            "track.gone.name": {"en": "Gone", "fr": "", "es": ""},
        }}), encoding="utf-8")
        errors, warnings = self.audit()
        self.assertEqual(errors, [])
        self.assertTrue(any("i18n/reader.json: 2 new or changed strings" in line for line in warnings))
        with contextlib.redirect_stdout(io.StringIO()):
            i18n.extract_reader(True)
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")),
                         {"strings": {"track.a.name": {"en": "Origins", "fr": "", "es": ""}}})

    def test_a_localized_folder_link_is_no_change_of_structure(self):
        english = i18n.tag_sequence('<a class="back" href="reader/">Reader</a><a href="x.html#top">x</a>')
        french = i18n.tag_sequence('<a class="back" href="reader/index.fr.html">Lecteur</a><a href="x.fr.html#top">x</a>')
        self.assertEqual(english, french)
        self.assertNotEqual(english, i18n.tag_sequence('<a class="back" href="other/">Reader</a><a href="x.html#top">x</a>'))

    def test_the_shell_names_the_same_languages(self):
        with mock.patch.object(i18n, "ROOT", Path(i18n.__file__).resolve().parents[1]):
            self.assertEqual(i18n.shell_language_problems(), [])
            with mock.patch.object(i18n, "LANGS", ("fr", "es", "de")):
                problems = i18n.shell_language_problems()
        self.assertEqual(len(problems), 2)
        self.assertIn("site/sw.js: LANGS names fr, es; scripts/i18n.py has fr, es, de", problems)

    def test_names(self):
        self.assertEqual(i18n.sibling("a/b/x.html", "fr"), "a/b/x.fr.html")
        self.assertEqual(i18n.sibling("quizzes/34.json", "es"), "quizzes/34.es.json")
        self.assertEqual(i18n.sibling("x.html", "en"), "x.html")
        self.assertEqual(i18n.english_name("content/modules/m/README.fr.md.html"), "content/modules/m/README.md.html")
        for name, lang in (("x.fr.html", "fr"), ("app.es.js", "es"), ("README.fr.md", "fr"),
                           ("README.es.md.html", "es"), ("x.html", None), ("fr.html", None), ("a.frx.html", None)):
            self.assertEqual(i18n.lang_of(name), lang, name)


if __name__ == "__main__":
    unittest.main()
