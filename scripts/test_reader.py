"""Tests of the reader build: lessons in two parts, and the hours it announces.

    python3 -m unittest scripts/test_reader.py
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_reader  # noqa: E402
import check_offline  # noqa: E402
import i18n  # noqa: E402

MODULE = "01-autograd"
# Any lesson file will do for a second part; this one has no translation.
FILE = f"modules/{MODULE}/python/README.md"
PART = {MODULE: ("01-autograd-again", "The second half", "Second half", FILE, 45)}


class SecondParts(unittest.TestCase):
    def test_every_part_belongs_to_a_module_and_has_its_file(self):
        minutes = {module[0]: module[5] for module in build_reader.MODULES}
        folders = {module[0]: module[3].rpartition("/")[0] for module in build_reader.MODULES}
        taken = {page[0] for page in build_reader.GUIDES + build_reader.MODULES}
        for module, (part, title, short_title, path, share) in build_reader.SECOND_PARTS.items():
            with self.subTest(module=module):
                self.assertIn(module, minutes)
                self.assertNotIn(part, taken)
                self.assertTrue(title and short_title)
                self.assertEqual(path, f"{folders[module]}/PART-2.md")
                self.assertTrue((build_reader.ROOT / path).is_file(), path)
                self.assertTrue(0 < share < minutes[module], "the minutes are the part's share of the module's")

    def test_the_build_gives_a_part_its_page_and_leaves_the_module_count(self):
        plain = build_reader.page_payload("fr")
        with mock.patch.object(build_reader, "SECOND_PARTS", PART):
            payload = build_reader.page_payload("fr")
            table = i18n.reader_table()
            sources = i18n.lesson_sources()
        self.assertEqual([page["id"] for page in payload["modules"]], [page["id"] for page in plain["modules"]])
        [part] = payload["parts"]
        self.assertEqual((part["id"], part["module"], part["kind"], part["minutes"]),
                         ("01-autograd-again", MODULE, "part", 45))
        self.assertEqual(part["markdown"], (build_reader.ROOT / FILE).read_text())
        self.assertTrue(part["untranslated"])
        # The translation tool knows it: its titles, and its file after the module's.
        self.assertEqual(table["part.01-autograd-again.title"], "The second half")
        self.assertEqual(sources[sources.index(f"modules/{MODULE}/README.md") + 1], FILE)

    def test_a_link_in_a_bundled_page_opens_the_part(self):
        def routed(link: str) -> str:
            return build_reader.MODULE_LINK.sub(build_reader.module_target, link)

        with mock.patch.object(build_reader, "SECOND_PARTS", PART):
            self.assertEqual(routed(f'href="../{FILE}"'), 'href="../index.html#/01-autograd-again"')
            self.assertEqual(routed(f'href="../modules/{MODULE}/README.md"'), f'href="../index.html#/{MODULE}"')

    def test_a_link_to_a_heading_that_moved_is_dead(self):
        def page(page_id: str, path: str, markdown: str) -> dict:
            return {"id": page_id, "path": path, "markdown": markdown}

        payload = {
            "lang": "fr", "guides": [],
            "modules": [page("m", "modules/m/README.md", "## Un\n\n[a](PART-2.md#two) [b](#un) [c](#two)\n")],
            "parts": [{**page("m-2", "modules/m/PART-2.md", "## Deux\n\n[d](README.md#one)\n"), "anchors": {"two": "deux"}}],
        }
        checked, dead = check_offline.check_lesson_links(Path("nowhere"), payload)
        self.assertEqual(checked, 4)
        self.assertEqual(dead, ["fr m link #two -> no such heading", "fr m-2 link README.md#one -> no such heading"])


class Hours(unittest.TestCase):
    def test_the_front_door_gives_the_hours_of_the_table(self):
        def hours(tracks: set[str]) -> int:
            minutes = sum(module[5] for module in build_reader.MODULES if module[4] in tracks)
            return math.ceil(minutes / 60 - 0.5)  # as home() in site/app.js

        total = hours({track[0] for track in build_reader.TRACKS})
        part_one = hours({"foundations", "transformers", "breadth"})
        for name, said in {
            "README.md": f"about {total} hours, {part_one} of them",
            "README.fr.md": f"environ {total} heures, dont {part_one} ",
            "README.es.md": f"unas {total} horas, {part_one} de ellas",
            "index.html": f"about {total} hours, or {part_one} for part one",
        }.items():
            text = " ".join((build_reader.ROOT / name).read_text().split())
            self.assertIn(said, text, name)


if __name__ == "__main__":
    unittest.main()
