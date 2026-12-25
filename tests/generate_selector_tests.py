"""Generate offline selector fixtures by agreement of three browser engines."""

import argparse
import json
import random
from itertools import product
from pathlib import Path

from playwright.sync_api import sync_playwright

from justhtml import JustHTML
from tests.test_selector_conformance import elements

OUTPUT = Path(__file__).with_name("selector_cases.json")

TREE = """<main class="a"><div class="b"><i></i><i class="a"></i>gap<!--x--><i></i>
<div class="a"><span class="b"><span><i></i></span></span><i></i></div></div>
<div><div class="b"><div><span></span></div></div><i></i><i></i></div>
<ul class="menu"><li><ul><li><a>inner</a></li></ul></li><li><a>outer</a></li></ul>
<section></section><i></i><i></i><span></span></main>"""
ATTRS = """<div id="Alpha" class="a b" lang="EN-us" data-k="a B" title=")"></div>
<div class="B" data-k="" title="("></div><input disabled type="TEXT">
<a rel="NEXT alternate" href="AbC"></a><p class="a&#9;b" data-k="a-b"><!--x--></p>
<p data-k="a" title="ab">text</p><p data-k="A" class="é"></p><x-É data-É="ok" lang="É"></x-É>
<svg viewBox="0 0 1 1"><linearGradient/><path type="TEXT"/></svg>"""


def chains():
    for length in range(1, 4):
        for ops in product((" ", " > ", " + ", " ~ "), repeat=length):
            for parts in (
                ("*",) * 4,
                (".a", "*", "*", "*"),
                ("div", "div", "*", "i"),
                (":not(.a)", ".b", "*", ":not(i)"),
                ("*", "i", "i", "*"),
            ):
                yield parts[0] + "".join(op + part for op, part in zip(ops, parts[1 : length + 1], strict=True))
    for name in ("child", "of-type"):
        for prefix in ("first", "last", "only"):
            yield f":{prefix}-{name}"
        for prefix in ("nth", "nth-last"):
            for arg in ("1", "2n", "-2n + 5", "odd", "even", "n+2", "0n+2", "+3n-1", "-n", "N"):
                yield f":{prefix}-{name}({arg})"
    yield from (
        ":root",
        ":empty",
        "ul ul",
        "li li",
        "ul *",
        "ul.menu > li a",
        "section + i ~ span",
        ":not(div > *, i + i)",
        ":not(:not(.a))",
        "i, .a, div *, i",
        "DIV",
        ":not(.a) > html",
        "main > div:first-child i:last-of-type",
        "div:not(:empty) ~ div > :nth-child(odd)",
    )


def attributes():
    yield from (
        "#Alpha",
        "#alpha",
        ".a",
        ".b",
        ".B",
        ".é",
        "[disabled]",
        '[disabled=""]',
        "[DATA-K]",
        "div.a.b[data-k]",
        ":empty",
        ":not([title=')'])",
        ":not([title='('])",
        "[href=abc]",
        "x-É",
        "x-é",
        "[data-É]",
        "[data-é]",
        "[lang=é]",
        "linearGradient",
        "lineargradient",
        "svg > linearGradient",
        "svg > lineargradient",
        "[viewBox]",
        "[viewbox]",
        "SVG",
        "svg path[type=text]",
    )
    for name, value in (
        ("data-k", "a"),
        ("data-k", ""),
        ("class", "b"),
        ("lang", "en"),
        ("type", "text"),
        ("rel", "next"),
    ):
        for op in ("=", "~=", "|=", "^=", "$=", "*="):
            yield f'[{name}{op}"{value}"]'


# HTML §4.16.2 requires exact foreign names. Chromium also accepts the
# incorrectly cased forms. Require both other engines to agree on no match.
FOREIGN_CASE = {"lineargradient", "svg > lineargradient", "[viewbox]", "SVG"}


def mixed_queries(rng):
    parts = (
        "*",
        "div",
        ".a",
        "section.b",
        "span",
        "[data-k]",
        '[data-k^="A"]',
        '[data-k$="b"]',
        '[data-k*="a"]',
        '[class~="b"]',
        '[lang|="en"]',
        '[title=")"]',
        "svg",
        "path",
        "linearGradient",
        "[viewBox]",
        ":root",
        ":empty",
        ":first-child",
        ":last-child",
        ":only-of-type",
        ":nth-child(2n+1)",
        ":nth-last-child(-n+3)",
        ":nth-of-type(even)",
        ":nth-last-of-type(1)",
        ":not(.b)",
        ":not(:not(.a))",
        ":not(section > *, .c + *)",
        ":not([title=')'])",
    )

    def chain():
        selector = rng.choice(parts)
        for _ in range(rng.randrange(4)):
            selector += rng.choice((" ", " > ", " ~ ", " + ")) + rng.choice(parts)
        return selector

    queries = []
    for _ in range(500):
        selector = chain()
        if rng.randrange(3) == 0:
            selector = f"{rng.choice(parts)}:not({selector})"
        if rng.randrange(4) == 0:
            selector += ", " + chain()
        queries.append(selector)
    return queries


def random_cases(seed, *, mixed=False):
    rng = random.Random(seed)  # noqa: S311 - reproducible test inputs

    def tree(i):
        tag = rng.choice(("div", "span", "section"))
        cls = rng.choice("abc")
        children = "".join(map(tree, kids[i]))
        attrs = ""
        if mixed:
            attrs = rng.choice(("", ' data-k="Ab"', ' data-k="a-b"', ' title=")"', ' lang="EN-us"'))
            children += rng.choice(("", "", "text", "<!--gap-->"))
        return f'<{tag} id="n{i}" class="{cls}"{attrs}>{children}</{tag}>'

    def part():
        return rng.choice(("div", "section", "span", "*", ".a", ".b", ":not(.b)", ":first-child"))

    for _ in range(40):
        kids = [[] for _ in range(51)]
        for i in range(1, 51):
            kids[rng.randrange(i)].append(i)
        body = "".join(map(tree, kids[0]))
        if mixed:
            body += '<svg viewBox="0 0 1 1"><linearGradient/><path class="a"/><path/></svg>'
            yield body, mixed_queries(rng)
            continue
        queries = [
            part() + "".join(rng.choice((" ", " > ", " ~ ", " + ")) + part() for _ in range(rng.randint(1, 4)))
            for _ in range(500)
        ]
        yield body, queries


def browser_results(pages, html, queries):
    answers = []
    for page in pages:
        page.set_content(html)
        answers.append(
            page.evaluate(
                """queries => {
            const nodes = [...document.querySelectorAll('*')];
            return queries.map(q => [...document.querySelectorAll(q)].map(n => nodes.indexOf(n)));
        }""",
                queries,
            )
        )
    for q, chromium, firefox, webkit in zip(queries, *answers, strict=True):
        if firefox != webkit or (chromium != firefox and (q not in FOREIGN_CASE or firefox)):
            raise ValueError((html, q, chromium, firefox, webkit))
        yield q, firefox


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, help="Compare 20,000 generated cases live instead of writing fixtures")
    parser.add_argument("--mixed", action="store_true", help="Include attributes, SVG, structural pseudos and groups")
    args = parser.parse_args()
    if args.mixed and args.seed is None:
        parser.error("--mixed requires --seed")
    cases = []
    count = 0
    positive = 0
    with sync_playwright() as engines:
        browsers = [engine.launch() for engine in (engines.chromium, engines.firefox, engines.webkit)]
        for browser in browsers:
            print(browser.browser_type.name, browser.version)
        pages = [browser.new_page() for browser in browsers]
        inputs = (
            random_cases(args.seed, mixed=args.mixed)
            if args.seed is not None
            else ((TREE, list(chains())), (ATTRS, list(attributes())))
        )
        for body, queries in inputs:
            html = "<!doctype html><html><head></head><body>" + body + "</body></html>"
            count += len(queries)
            results = browser_results(pages, html, queries)
            if args.seed is not None:
                positive += check_queries(html, results)
            else:
                cases.append({"html": html, "results": dict(results)})
        for browser in browsers:
            browser.close()
    if not cases:
        print(f"{count} live comparisons passed ({positive} nonempty)")
    if cases:
        # Keep each selector and its expected indices together in diffs.
        lines = []
        for case in cases:
            entries = [f"    {json.dumps(q)}: {indices}" for q, indices in case["results"].items()]
            lines.append(
                '  {"html": ' + json.dumps(case["html"]) + ', "results": {\n' + ",\n".join(entries) + "\n  }}"
            )
        OUTPUT.write_text("[\n" + ",\n".join(lines) + "\n]\n", encoding="utf-8")


def check_queries(html, results):
    doc = JustHTML(html, sanitize=False)
    nodes = list(elements(doc.root))
    positive = 0
    for q, expected in results:
        positive += bool(expected)
        actual = [nodes.index(n) for n in doc.query(q)]
        if actual != expected:
            raise ValueError((html, q, actual, expected))
    return positive


if __name__ == "__main__":
    main()
