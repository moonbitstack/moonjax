#!/usr/bin/env python3
"""Check the documentation site against the project's site rules.

Run from the repository root: python3 scripts/check_site.py

Checks that a reader or a browser can observe: required pages and navigation,
pure-English content, the two-state theme switch, bespoke scrollbars, the
selection and drag guards, the API reference being complete and fresh, and the
generated engine build exposing the demo entry points when present.
"""

import html
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
PAGES = ["index.html", "guide.html", "api.html", "lab.html"]
CSS = DOCS / "assets" / "site.css"
JS = DOCS / "assets" / "site.js"
REPO = "github.com/moonbitstack/moonjax"

problems = []


def fail(message):
    problems.append(message)


def read(path):
    return path.read_text(encoding="utf-8")


def check_pages():
    for name in PAGES:
        path = DOCS / name
        if not path.is_file():
            fail(f"{name}: missing")
            continue
        text = read(path)
        if '<html lang="en">' not in text:
            fail(f'{name}: must declare <html lang="en">')
        if not re.search(r'<link rel="icon" href="data:image/svg\+xml,[^"]*xmlns=\'', text):
            fail(f"{name}: favicon must be a data URI with xmlns and single quotes")
        for asset in ("assets/site.css", "assets/site.js"):
            if asset not in text:
                fail(f"{name}: does not reference {asset}")
        if 'class="brand-mark"' not in text or '<g fill="currentColor">' not in text:
            fail(f"{name}: header mark must be an inline SVG that follows the theme ink")
        if text.count(REPO) < 2:
            fail(f"{name}: repository link must appear in header and footer")
        for target in ('href="./"', "href=\"guide.html\"", "href=\"api.html\"", "href=\"lab.html\""):
            if target not in text:
                fail(f"{name}: navigation is missing {target}")
        if "data-theme-toggle" not in text:
            fail(f"{name}: no two-state theme toggle")
        if "data-zh" in text or "data-lang-toggle" in text:
            fail(f"{name}: must be pure English with no translation hooks")
        if re.search(r"[\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uff00-\uffef]", text):
            fail(f"{name}: contains CJK text")
        if re.search(r"scheduled|tz-input|timezone", text, re.I):
            fail(f"{name}: must not expose scheduled/timezone theme controls")
        if re.search("[\U0001F300-\U0001FAFF\U00002600-\U000027BF]", text):
            fail(f"{name}: emoji in the page text")
        for href in re.findall(r'href="(?!https?:|mailto:|#|data:)([^"]+)"', text):
            path_part = href.split("#", 1)[0].split("?", 1)[0]
            if not path_part:
                continue
            target = (DOCS / path_part).resolve()
            if not target.exists():
                fail(f"{name}: broken local link {href}")

    home = read(DOCS / "index.html")
    for piece in ('id="field-canvas"', "moonjax_field", "moonjax_point", "engine/moonjax.js"):
        if piece not in home:
            fail(f"index.html: live gradient field is incomplete (missing {piece})")
    for piece in ('id="packages"', 'data-copy="moon add moonbitstack/moonjax"', 'class="sig-table"'):
        if piece not in home:
            fail(f"index.html: homepage section is missing {piece}")
    guide = read(DOCS / "guide.html")
    blocks = len(re.findall(r'<pre[^>]*data-lang="mbt"', guide))
    if blocks < 12:
        fail(f"guide.html: expected at least 12 MoonBit blocks, found {blocks}")
    if guide.count('class="out"') < 12:
        fail("guide.html: expected an output block for each chapter")
    lab = read(DOCS / "lab.html")
    for piece in ("moonjax_run_at", "engine/moonjax.js", 'id="graph-host"', 'id="out-jaxpr"', 'data-zoom="fit"', 'data-zoom="raw"', 'id="graph-deriv"'):
        if piece not in lab:
            fail(f"lab.html: interactive demo is incomplete (missing {piece})")
    api = read(DOCS / "api.html")
    if 'id="api-filter"' not in api:
        fail("api.html: no filter field")
    if api.count('class="entry"') < 100:
        fail(f"api.html: only {api.count('class=\"entry\"')} entries; the reference looks truncated")
    if api.count('<details class="pkg"') != 9:
        fail("api.html: expected nine package sections")


def check_css():
    css = read(CSS)
    marker = "@supports not selector(::-webkit-scrollbar)"
    if marker not in css:
        fail("site.css: no webkit-free scrollbar fallback")
        return
    start = css.index(marker)
    depth, i = 0, css.index("{", start)
    end = len(css) - 1
    for idx in range(i, len(css)):
        if css[idx] == "{":
            depth += 1
        elif css[idx] == "}":
            depth -= 1
            if depth == 0:
                end = idx
                break
    outside = css[:start] + css[end + 1:]
    for prop in ("scrollbar-width", "scrollbar-color"):
        if prop in outside:
            fail(f"site.css: `{prop}` appears outside the fallback block")
    if "@supports selector(::-webkit-scrollbar)" not in css:
        fail("site.css: no ::-webkit-scrollbar styles")
    for needle in (
        "user-select: none",
        "user-select: text",
        "-webkit-user-drag: none",
        "font-variant-ligatures: no-contextual",
        "prefers-reduced-motion: reduce",
    ):
        if needle not in css:
            fail(f"site.css: missing {needle}")
    for block in re.findall(r"\{[^{}]*\}", css):
        rounded = re.search(r"border-radius:\s*(?!0(?:[;\s}]|$))([^;}]+)", block)
        side = re.search(r"border-(?:left|right|top|bottom)\s*:\s*([^;}]+)", block)
        if rounded and side and side.group(1).strip() not in ("0", "none"):
            fail(f"site.css: single-side border with a radius: {block[:80]}")
    if "font-family: var(--sans)" not in css or "--mono" not in css or "--serif" not in css:
        fail("site.css: missing the site typography variables")
    for needle in (".page-scroll-thumb", ".pkg-list", ".install-band", ".sig-table", ".header-utils"):
        if needle not in css:
            fail(f"site.css: missing {needle}")


def check_brand():
    logo = DOCS / "assets" / "logo.svg"
    if not logo.is_file():
        fail("assets/logo.svg: missing")
    else:
        svg = read(logo)
        if 'viewBox="0 0 1024 1024"' not in svg or "mj-ink" not in svg:
            fail("assets/logo.svg: unexpected logo markup")
        if "<rect" not in svg:
            fail("assets/logo.svg: the crossbar-to-x seam bridge is missing")
    for name in ("logo-egg-ink.svg", "logo-egg-slab.svg"):
        if not (DOCS / "assets" / name).is_file():
            fail(f"assets/{name}: missing easter egg mark")


def check_js():
    js = read(JS)
    if "prefers-color-scheme: dark" not in js:
        fail("site.js: does not resolve the system colour scheme")
    for forbidden in ("Intl.DateTimeFormat", "scheduled", "sessionStorage", "localStorage", "timeZone"):
        if forbidden in js:
            fail(f"site.js: must stay a two-state theme without {forbidden}")
    for needle in ("dragstart", "keydown", "preventDefault", "data-theme-toggle", "page-scroll-thumb"):
        if needle not in js:
            fail(f"site.js: missing behaviour {needle}")
    for needle in ("logo-egg-ink.svg", "logo-egg-slab.svg", "0.02", "brand-mark"):
        if needle not in js:
            fail(f"site.js: missing the rare-mark behaviour for {needle}")


def check_api_fresh():
    before = read(DOCS / "api.html")
    subprocess.run([sys.executable, "scripts/gen_api.py"], cwd=ROOT, check=True, capture_output=True)
    after = read(DOCS / "api.html")
    if before != after:
        fail("api.html: not regenerated after the last interface change")
        (DOCS / "api.html").write_text(before, encoding="utf-8", newline="\n")

    sys.path.insert(0, str(ROOT / "scripts"))
    import gen_api  # noqa: E402

    expected_fields = {"moonjax": "src", "spec": "src/spec", "ir": "src/ir", "trace": "src/trace",
                       "tree": "src/tree", "ast": "src/ast", "jit": "src/jit", "opt": "src/opt", "laws": "src/laws"}
    for pkg, folder in expected_fields.items():
        for name in gen_api.declared_names(folder):
            if html.escape(name) not in before and html.escape(name.split("::")[-1]) not in before:
                fail(f"api.html: interface item {pkg}::{name} is not listed")
    for pkg, _ in expected_fields.items():
        if f'id="pkg-{pkg}"' not in before:
            fail(f"api.html: package section {pkg} is missing")


def check_engine():
    engine = DOCS / "engine" / "moonjax.js"
    if engine.is_file():
        text = read(engine)
        for name in ("moonjax_run", "moonjax_run_at", "moonjax_point", "moonjax_field"):
            if name not in text:
                fail(f"docs/engine/moonjax.js: missing export {name}")
    if "docs/engine/" not in read(ROOT / ".gitignore"):
        fail(".gitignore: docs/engine/ is not ignored")
    if "src/examples/" not in read(ROOT / ".moonignore"):
        fail(".moonignore: src/examples/ is not ignored")
    browser_pkg = (ROOT / "src" / "examples" / "browser" / "moon.pkg")
    if not browser_pkg.is_file():
        fail("src/examples/browser/moon.pkg: missing browser demo package")


def main():
    check_pages()
    check_css()
    check_brand()
    check_js()
    check_api_fresh()
    check_engine()
    if problems:
        for item in problems:
            print("FAIL:", item)
        return 1
    print("site check passed: 4 pages, pure English, two-state theme, bespoke scrollbars, fresh API reference")
    return 0


if __name__ == "__main__":
    sys.exit(main())
