#!/usr/bin/env python3
"""Verify the reader and selected labs with network access disabled."""

from __future__ import annotations

import argparse
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import i18n  # noqa: E402
from build_reader import heading_slugs  # noqa: E402

STRAY_MODULE_LINK = re.compile(r'href="(?:\.\./)*/?modules/[^"]*"')
# GitHub Pages serves the reader from /ml-course/reader/, so a root-absolute
# URL escapes the reader and 404s. Every internal reference must be relative.
ROOT_ABSOLUTE_URL = re.compile(r'(?:href|src)="(/(?!/)[^"]*)"')
PAGE_REFERENCE = re.compile(r'(?:href|src)="([^"]*)"')
MARKDOWN_IMAGE = re.compile(r'!\[[^\]]*\]\(([^)\s]+)(?:\s+"[^"]*")?\)')
MARKDOWN_LINK = re.compile(r'(?<!!)\[[^\]]+\]\(([^)]+)\)')
# Kept in step with VIEWABLE in build_reader.py and app.js.
VIEWABLE = re.compile(r"\.(cfg|csv|ini|json|lock|md|py|sh|toml|txt|ya?ml|zig|zon)$", re.I)
ASSET_ROOTS = ("explorables", "quizzes", "research", "moves", "palace", "games")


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


def resolves(reader: Path, target: str) -> bool:
    """True when a reader-relative path is something a browser can open."""
    if not target:
        return True
    destination = reader / target
    if destination.is_dir():
        return (destination / "index.html").is_file()
    return destination.is_file()


def read_payload(reader: Path, lang: str = "en") -> dict:
    """One language's course text, as its shell loads it."""
    text = (reader / i18n.sibling("course-content.js", lang)).read_text()
    return json.loads(text.split("=", 1)[1].rstrip().rstrip(";"))


def local_page(path: str, payload: dict) -> str:
    """app.js localPage(): a bundled page's sibling in the payload's language."""
    lang = payload.get("lang", "en")
    if lang == "en":
        return path
    if path.endswith(".html"):
        file = path
    elif re.search(r"\.[a-z0-9]+$", path, re.I):
        return path
    else:
        file = f"{path.rstrip('/')}/index.html"
    local = i18n.sibling(file, lang)
    return local if local in payload.get("pages", []) else path


def check_links(reader: Path) -> int:
    """Every link the reader can present must land on a file or a folder page.

    This replays what app.js does with a markdown link and what the browser does
    with an href in a bundled page, then resolves the result on disk. It is the
    check that folder links need: a link to exercises/ is only alive because
    build_reader.py writes an index.html into it. Each language's course text
    is replayed the same way, with its own translated pages.
    """
    dead: list[str] = []
    checked = 0
    for lang in i18n.LANGUAGES:
        count, lost = check_lesson_links(reader, read_payload(reader, lang))
        checked += count
        dead += lost

    for html in sorted(reader.rglob("*.html")):
        directory = html.parent.relative_to(reader).as_posix()
        for raw in PAGE_REFERENCE.findall(html.read_text()):
            href = raw.split("#")[0].split("?")[0]
            if not href or re.match(r"^(https?:|mailto:|data:|//)", href):
                continue
            if re.search(r"['\"]\s*\+|\$\{", raw) or "\n" in raw:
                continue  # a JavaScript-built href, not a literal one
            checked += 1
            if not resolves(reader, normalize(f"{directory}/{href}")):
                dead.append(f"{html.relative_to(reader)} -> {href}")

    if dead:
        raise RuntimeError(
            f"{len(dead)} reader links resolve to nothing: {dead[:5]}"
        )
    return checked


def check_lesson_links(reader: Path, payload: dict) -> tuple[int, list[str]]:
    """The links and figures of one language's lessons: (checked, dead)."""
    label = payload.get("lang", "en")
    pages = payload["guides"] + payload["modules"] + payload["parts"]
    dead: list[str] = []
    checked = 0
    # app.js opens an id that is not there with its runs of dashes made one.
    headings = {page["id"]: set(heading_slugs(page["markdown"])) for page in pages}

    def page_for(path: str):
        for candidate in pages:
            if candidate["path"] in (path, f"{path.rstrip('/')}/README.md"):
                return candidate
        return None

    for page in pages:
        base = "/".join(page["path"].split("/")[:-1])
        if page.get("explorable"):
            checked += 1
            if not resolves(reader, local_page(page["explorable"], payload)):
                dead.append(f"{label} {page['id']} explorable -> {page['explorable']}")
        for source in MARKDOWN_IMAGE.findall(page["markdown"]):
            if re.match(r"^(https?:|data:|/)", source):
                continue
            target = f"content/{normalize(f'{base}/{source}')}"
            checked += 1
            if not resolves(reader, target):
                dead.append(f"{label} {page['id']} image {source} -> {target}")
        for raw in MARKDOWN_LINK.findall(page["markdown"]):
            href = raw.strip().strip("<>")
            if re.match(r"^(https?:|mailto:)", href):
                continue
            file, _, anchor = href.partition("#")
            resolved = normalize(f"{base}/{file}")
            target_page = page_for(resolved) if file else page
            if target_page:  # an in-app lesson route, not a file
                heading = target_page.get("anchors", {}).get(anchor, anchor) if file else anchor
                if anchor:
                    checked += 1
                    if not {heading, re.sub("-+", "-", heading)} & headings[target_page["id"]]:
                        dead.append(f"{label} {page['id']} link {href} -> no such heading")
                continue
            bundled = any(
                resolved == root or resolved.startswith(f"{root}/")
                for root in ASSET_ROOTS
            )
            if bundled:
                target = local_page(resolved, payload)
            else:
                target = f"content/{resolved}"
                if VIEWABLE.search(resolved):
                    target += ".html"
            checked += 1
            if not resolves(reader, target):
                dead.append(f"{label} {page['id']} link {href} -> {target}")
    return checked, dead


# The service worker warms offline-assets.json in this order; explorables,
# quizzes, research, moves, the palace and games must come straight after the shell.
OFFLINE_GROUPS = ["core", *ASSET_ROOTS, "lessons", "rest"]
OFFLINE_BLOB = re.compile(r"\.(bin|ckpt|gguf|npz|pt|pth|safetensors)$|(^|/)uv\.lock$|\.lock$")
# What a phone has to hold; the old list was 127 MB.
OFFLINE_MAX_MB = 100


def check_offline_list(reader: Path) -> list[str]:
    """The offline list is small, in priority order, and saves every page that matters."""
    manifest = json.loads((reader / "offline-assets.json").read_text())
    if not isinstance(manifest, dict) or "groups" not in manifest:
        raise RuntimeError("offline-assets.json must hold priority groups")
    # The groups the service worker warms come first, in priority order; then
    # one group per language, which the reader fetches in that language.
    order = [group["id"] for group in manifest["groups"] if not group.get("lang")]
    if order != OFFLINE_GROUPS:
        raise RuntimeError(f"offline groups out of order: {order}")
    local = [group["lang"] for group in manifest["groups"] if group.get("lang")]
    if local != list(i18n.LANGS) or [group["id"] for group in manifest["groups"]] != order + local:
        raise RuntimeError(f"offline list needs one group per language, after the others: {local}")
    groups = {group["id"]: group["urls"] for group in manifest["groups"]}
    for lang in i18n.LANGS:
        strays = [asset for asset in groups[lang] if i18n.lang_of(asset) != lang]
        if strays:
            raise RuntimeError(f"files in the {lang} offline group that are not {lang}: {strays[:5]}")
    for group in OFFLINE_GROUPS:
        strays = [asset for asset in groups[group] if i18n.lang_of(asset)]
        if strays:
            raise RuntimeError(f"translated files in the {group} offline group: {strays[:5]}")
    assets = [url for group in manifest["groups"] for url in group["urls"]]
    if len(assets) < 250:
        raise RuntimeError(f"offline asset list is unexpectedly small ({len(assets)})")
    if len(set(assets)) != len(assets):
        raise RuntimeError("offline asset list repeats entries")
    listed = set(assets)

    for root in ASSET_ROOTS:
        pages = sorted(
            path.relative_to(reader).as_posix() for path in (reader / root).rglob("*.html")
        )
        missing = [page for page in pages if page not in listed]
        if missing:
            raise RuntimeError(f"{root} pages left out of the offline list: {missing[:5]}")
        files = sorted(
            path.relative_to(reader).as_posix()
            for path in (reader / root).rglob("*")
            if path.is_file()
        )
        misplaced = [
            path for path in files
            if path in listed and path not in groups[i18n.lang_of(path) or root]
        ]
        if misplaced:
            raise RuntimeError(f"{root} files outside their priority group: {misplaced[:5]}")

    # The model house is one page and the scripts it loads; offline it needs them all.
    palace_page = (reader / "palace" / "index.html").read_text()
    scripts = [
        normalize(f"palace/{src}") for src in re.findall(r'<script[^>]*\ssrc="([^"]+)"', palace_page)
        if not re.match(r"^(https?:|//)", src)
    ]
    missing = [path for path in ["palace/index.html", *scripts] if path not in groups["palace"]]
    if missing:
        raise RuntimeError(f"model house files left out of the offline list: {missing}")

    # <lk-review> reloads a quiz by its JSON path, so every quiz must have one in
    # each language, and every one must be saved.
    pages = [path for path in (reader / "quizzes").glob("*.html") if re.fullmatch(r"\d\w+", path.stem)]
    missing = [name for path in pages for lang in i18n.LANGUAGES
               if not (path.parent / (name := i18n.sibling(f"{path.stem}.json", lang))).is_file()]
    if missing and shutil.which("node"):
        raise RuntimeError(f"quizzes without a question bank (scripts/build_banks.mjs): {missing[:5]}")
    if missing:
        print("note: no node here, so \"Due today\" misses the questions of quizzes 00a to 33")
    quiz_files = sorted(path.relative_to(reader).as_posix() for path in (reader / "quizzes").glob("*.json"))
    missing = [path for path in quiz_files if path not in groups[i18n.lang_of(path) or "quizzes"]]
    if missing:
        raise RuntimeError(f"quiz JSON files left out of the offline list: {missing}")

    for core in ("index.html", "app.js", "styles.css", "course-content.js", "sw.js",
                 "learnkit/lk.js", "learnkit/lk.css"):
        if core not in groups["core"]:
            raise RuntimeError(f"the reader shell is missing {core} from the offline list")

    # Each language: its shell, its app and its course text, and every page
    # the course text says exists in that language.
    for lang in i18n.LANGS:
        for name in ("index.html", "app.js", "course-content.js"):
            if i18n.sibling(name, lang) not in groups[lang]:
                raise RuntimeError(f"the {lang} shell is missing {i18n.sibling(name, lang)} from the offline list")
        local_payload = read_payload(reader, lang)
        if local_payload.get("lang") != lang:
            raise RuntimeError(f"course-content.{lang}.js says its language is {local_payload.get('lang')!r}")
        for page in local_payload["pages"]:
            if not (reader / page).is_file():
                raise RuntimeError(f"course-content.{lang}.js lists a page the reader lacks: {page}")
            if page not in groups[lang]:
                raise RuntimeError(f"{lang} page left out of the offline list: {page}")
        ids = [(page["id"], page.get("track")) for page in local_payload["modules"]]
        if ids != [(page["id"], page.get("track")) for page in read_payload(reader)["modules"]]:
            raise RuntimeError(f"course-content.{lang}.js does not hold the same modules as the English one")

    lessons = manifest.get("lessons", {})
    payload = read_payload(reader)
    tracks = {track["id"] for track in payload["tracks"]}
    strays = [module["id"] for module in payload["modules"] if module["track"] not in tracks]
    if strays:
        raise RuntimeError(f"modules whose track is not in the track list: {strays[:5]}")
    for module in payload["modules"]:
        if module["id"] not in lessons:
            raise RuntimeError(f"lesson {module['id']} has no entry in the offline list")
        if module["explorable"] not in groups["explorables"]:
            raise RuntimeError(f"explorable {module['explorable']} is not saved offline")
    for module in payload["modules"] + payload["parts"]:
        base = "/".join(module["path"].split("/")[:-1])
        figures = [
            f"content/{normalize(f'{base}/{source}')}"
            for source in MARKDOWN_IMAGE.findall(module["markdown"])
            if not re.match(r"^(https?:|data:|/)", source)
        ]
        lost = [figure for figure in figures if (reader / figure).is_file() and figure not in listed]
        if lost:
            raise RuntimeError(f"lesson {module['id']} figures left out of the offline list: {lost[:3]}")

    blobs = [asset for asset in assets if OFFLINE_BLOB.search(asset.removesuffix(".html"))]
    if blobs:
        raise RuntimeError(f"weights, data blobs or lockfiles in the offline list: {blobs[:5]}")
    hidden = [asset for asset in assets if any(part.startswith(".") for part in asset.split("/")[:-1])]
    if hidden:
        raise RuntimeError(f"hidden folders in the offline list: {hidden[:5]}")
    stale = [asset for asset in assets if not (reader / asset).is_file()]
    if stale:
        raise RuntimeError(f"offline list names files the reader does not have: {stale[:5]}")
    megabytes = sum((reader / asset).stat().st_size for asset in assets) / 1e6
    if megabytes > OFFLINE_MAX_MB:
        raise RuntimeError(f"offline list is {megabytes:.0f} MB, over the {OFFLINE_MAX_MB} MB budget")
    return assets


class DependencyParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.remote_dependencies: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        values = dict(attrs)
        dependency = None
        if tag in {"script", "img", "audio", "video", "source"}:
            dependency = values.get("src")
        elif tag == "link" and values.get("rel") != "canonical":
            dependency = values.get("href")
        if dependency and dependency.startswith(("http://", "https://", "//")):
            self.remote_dependencies.append(dependency)


def check_build_stamp(reader: Path) -> str:
    """The page and the worker carry the same build id; no placeholder is left.

    The page tells a new version from its own by comparing the worker's id with
    its <meta name="build">, so a mismatch would announce an update forever.
    """
    page = (reader / "index.html").read_text()
    build = re.search(r'<meta name="build" content="([0-9a-f]{12})">', page)
    if not build:
        raise RuntimeError("reader/index.html has no 12-hex <meta name=\"build\">")
    if not re.search(r'<meta name="build-date" content="\d{4}-\d{2}-\d{2} \d{2}:\d{2}">', page):
        raise RuntimeError("reader/index.html has no build-date meta (YYYY-MM-DD HH:MM)")
    if f'const BUILD = "{build[1]}";' not in (reader / "sw.js").read_text():
        raise RuntimeError(f"reader/sw.js does not carry the page's build id {build[1]}")
    for lang in i18n.LANGS:
        name = i18n.sibling("index.html", lang)
        if f'<meta name="build" content="{build[1]}">' not in (reader / name).read_text():
            raise RuntimeError(f"reader/{name} does not carry the build id {build[1]}")
    unstamped = [
        path.relative_to(reader).as_posix()
        for path in sorted(reader.rglob("*"))
        if path.is_file() and b"__BUILD" in path.read_bytes()
    ]
    if unstamped:
        raise RuntimeError(f"build placeholders left in the reader: {unstamped[:5]}")
    return build[1]


def check_reader() -> None:
    reader = ROOT / "reader"
    required = [
        reader / "index.html",
        reader / "sw.js",
        reader / "offline-assets.json",
        reader / "explorables" / "01-gradient-descent.html",
        reader / "explorables" / "05a-evaluation-lab.html",
        reader / "explorables" / "05b-architecture-explorer.html",
        reader / "quizzes" / "index.html",
        reader / "quizzes" / "review.html",
        reader / "quizzes" / "00a.html",
        reader / "quizzes" / "01.html",
        reader / "quizzes" / "05a.html",
        reader / "content" / "modules" / "33-text-by-denoising" / "README.md",
        reader / "explorables" / "33-text-by-denoising.html",
        reader / "quizzes" / "33.html",
        reader / "content" / "modules" / "34-prompts-as-parameters" / "README.md",
        reader / "explorables" / "34-prompts-as-parameters.html",
        reader / "quizzes" / "34.html",
        reader / "quizzes" / "34.json",
        reader / "explorables" / "35-evolution-with-an-llm-mutator.html",
        reader / "quizzes" / "35.html",
        reader / "quizzes" / "35.json",
        reader / "content" / "modules" / "36-proofs-a-machine-can-check" / "README.md",
        reader / "explorables" / "36-proofs-a-machine-can-check.html",
        reader / "quizzes" / "36.html",
        reader / "quizzes" / "36.json",
        reader / "learnkit" / "lk.js",
        reader / "research" / "agenda.html",
        reader / "research" / "index.html",
        reader / "research" / "why-atlas.html",
        reader / "research" / "jepa-field-map.html",
        reader / "research" / "assets" / "fonts.css",
        reader / "moves" / "index.html",
        reader / "palace" / "index.html",
        reader / "games" / "index.html",
        reader / "favicon.svg",
        reader / "favicon.ico",
        reader / "apple-touch-icon.png",
        *(
            reader / i18n.sibling(name, lang)
            for lang in i18n.LANGS
            for name in ("index.html", "app.js", "course-content.js")
        ),
    ]
    missing = [str(path.relative_to(ROOT)) for path in required if not path.exists()]
    if missing:
        raise RuntimeError("missing reader artifacts: " + ", ".join(missing))

    assets = check_offline_list(reader)

    quizzes = sorted((reader / "quizzes").glob("*.html"))
    if len(quizzes) < len(list((ROOT / "quizzes").glob("*.html"))):
        raise RuntimeError("the reader is missing quizzes bundled at the source")
    english_quizzes = [quiz for quiz in quizzes if not i18n.lang_of(quiz.name)]

    absolute = [asset for asset in assets if asset.startswith("/")]
    if absolute:
        raise RuntimeError(
            "the offline asset list must stay relative to the reader root so the "
            f"service worker works under a subpath: {absolute[:3]}"
        )

    shells = [reader / i18n.sibling("index.html", lang) for lang in i18n.LANGUAGES]
    for html in [
        *shells,
        *(reader / "explorables").glob("*.html"),
        *quizzes,
        *(reader / "research").glob("*.html"),
        *(reader / "moves").glob("*.html"),
        *(reader / "palace").rglob("*.html"),
        *(reader / "games").glob("*.html"),
    ]:
        text = html.read_text()
        parser = DependencyParser()
        parser.feed(text)
        if parser.remote_dependencies:
            raise RuntimeError(
                f"{html.name} loads remote runtime assets: {parser.remote_dependencies}"
            )
        stray = STRAY_MODULE_LINK.findall(text)
        if stray:
            raise RuntimeError(
                f"{html.name} links the module tree, which the reader serves from "
                f"../content/modules/ and its lesson routes: {stray}"
            )
    # Generated folder indexes and source views are checked too: they are the
    # newest pages in the reader and the easiest place for an absolute path to
    # creep back in.
    for html in sorted(reader.rglob("*.html")):
        rooted = ROOT_ABSOLUTE_URL.findall(html.read_text())
        if rooted:
            raise RuntimeError(
                f"{html.relative_to(reader)} uses root-absolute URLs, which break "
                f"when the reader is served under /ml-course/reader/: {rooted[:3]}"
            )

    shell = (reader / "sw.js").read_text() + "".join(
        (reader / i18n.sibling("app.js", lang)).read_text() for lang in i18n.LANGUAGES
    )
    if re.search(r'(?:register|fetch|match)\(\s*"/', shell):
        raise RuntimeError("the reader shell still resolves URLs from the domain root")
    # A language's shell must load its own course text and its own app.
    for lang in i18n.LANGS:
        page = (reader / i18n.sibling("index.html", lang)).read_text()
        loaded = re.findall(r'<script defer src="([^"]+)"', page)
        if loaded != [i18n.sibling("course-content.js", lang), i18n.sibling("app.js", lang)]:
            raise RuntimeError(f"reader/index.{lang}.html loads {loaded}, not its own course text and app")
        if f'<html lang="{lang}"' not in page:
            raise RuntimeError(f"reader/index.{lang}.html does not declare lang=\"{lang}\"")

    links = check_links(reader)
    build = check_build_stamp(reader)
    print(
        f"reader: PASS (build {build}, {len(assets)} offline assets, "
        f"{sum((reader / asset).stat().st_size for asset in assets) / 1e6:.1f} MB, "
        f"{len(english_quizzes) - 2} quizzes, "
        f"{links} links resolved, no remote dependencies, no unrouted module "
        "links, no root-absolute URLs; "
        + ", ".join(f"{lang} {len(read_payload(reader, lang)['pages'])} pages" for lang in i18n.LANGS)
        + ")"
    )


def run_offline(
    command: list[str], env: dict[str, str], *, cwd: Path = ROOT
) -> None:
    print("+", " ".join(command))
    subprocess.run(command, cwd=cwd, env=env, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", choices=["reader", "core", "full"], default="reader")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".offline-cache")
    args = parser.parse_args()

    check_reader()
    if args.pack == "reader":
        return

    cache = args.cache_dir.expanduser().resolve()
    env = os.environ.copy()
    env.update(
        {
            "UV_CACHE_DIR": str(cache / "uv"),
            "UV_PYTHON_INSTALL_DIR": str(cache / "python"),
            "UV_OFFLINE": "1",
            "HF_HOME": str(cache / "huggingface"),
            "HF_DATASETS_CACHE": str(cache / "huggingface" / "datasets"),
            "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "MLCOURSE_OFFLINE": "1",
        }
    )

    manifest = json.loads((ROOT / "offline" / "manifest.json").read_text())
    for project in manifest["packs"][args.pack]["projects"]:
        run_offline(["uv", "sync", "--locked", "--offline", "--project", project], env)

    run_offline(
        [
            "uv",
            "run",
            "--offline",
            "--frozen",
            "pytest",
            "-q",
        ],
        env,
        cwd=ROOT / "modules/05a-data-evaluation/python",
    )
    run_offline(
        [
            "uv",
            "run",
            "--offline",
            "--frozen",
            "pytest",
            "-q",
        ],
        env,
        cwd=ROOT / "modules/07-inference-internals/python",
    )
    if args.pack == "full":
        run_offline(
            [
                "uv",
                "run",
                "--offline",
                "--frozen",
                "pytest",
                "-q",
            ],
            env,
            cwd=ROOT / "modules/10-agents/python",
        )
        run_offline(
            [
                "uv",
                "run",
                "--offline",
                "--frozen",
                "pytest",
                "-q",
            ],
            env,
            cwd=ROOT / "modules/11-inside-a-language-model/python",
        )
        run_offline(
            [
                "uv",
                "run",
                "--offline",
                "--frozen",
                "pytest",
                "-q",
            ],
            env,
            cwd=ROOT / "modules/12-features-and-dictionaries/python",
        )
        for module in (
            "13-inside-vision-and-jepa",
            "14-how-training-finds-a-solution",
            "15-geometry-of-representations",
            "16-self-supervised-and-jepa",
            "17-learning-from-preferences",
            "18-beyond-attention",
            "19-scaling-laws",
            "20-in-context-learning",
            "21-retrieval-and-memory",
            "22-reasoning-at-test-time",
            "23-compression",
            "24-reinforcement-learning",
            "25-world-models-and-planning",
            "26-rl-with-a-checker",
            "27-memory-as-a-matrix",
            "28-fewer-bits-trained-in",
            "29-learning-new-keeping-old",
            "30-learning-without-a-backward-pass",
            "31-world-model-from-pixels",
            "32-is-the-explanation-real",
            "33-text-by-denoising",
            "34-prompts-as-parameters",
            "35-evolution-with-an-llm-mutator",
            "36-proofs-a-machine-can-check",
        ):
            run_offline(
                ["uv", "run", "--offline", "--frozen", "pytest", "-q"],
                env,
                cwd=ROOT / "modules" / module / "python",
            )
    print(f"{args.pack} pack: PASS with network disabled")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, subprocess.CalledProcessError) as error:
        print(f"offline verification failed: {error}", file=sys.stderr)
        raise SystemExit(1)
