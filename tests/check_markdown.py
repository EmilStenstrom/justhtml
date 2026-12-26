"""Semantic HTML -> Markdown -> HTML comparisons. See tests/README.md."""

import argparse
import hashlib
import json
import random
import re
from itertools import product
from pathlib import Path
from urllib.request import urlopen

import markdown
import mistune
from cmarkgfm import github_flavored_markdown_to_html, markdown_to_html
from cmarkgfm.cmark import Options
from markdown_it import MarkdownIt

from justhtml import JustHTML
from tests.test_markdown_conformance import CASES


def corpus(filename, url, digest):
    path = Path(".cache/markdown") / filename
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(url, timeout=30) as response:  # noqa: S310 - fixed HTTPS sources and verified digests
            data = response.read(1_000_000)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected {filename} from {url} or {path}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return data.decode()


def examples():
    spec = corpus(
        "spec.json",
        "https://spec.commonmark.org/0.31.2/spec.json",
        "d431b29d97b6f73e69d547109cf5081578fac931e72afe95639ebe766c1b2a20",
    )
    for case in json.loads(spec):
        yield case["example"], case["html"]

    gfm = corpus(
        "gfm.txt",
        "https://raw.githubusercontent.com/github/cmark-gfm/7fe8904ee31fa24b772ae565c4908b1394850de6/test/spec.txt",
        "7d8e5814befec287ac116786d81ff14e0adc9b13295b4494649e995408fd871c",
    )
    # The named examples exercise GFM extensions, including disabled task inputs.
    fence = "`" * 32
    for number, example in enumerate(gfm.split(fence + " example")[1:], 1):
        extension, _, body = example.partition("\n")
        if extension:
            yield f"GFM {number}", body.split("\n.\n", 1)[1].split(fence, 1)[0]


# Explicit projections for markup outside the conversion contract. These still
# have to render to the specified result, including links and text.
PROJECTED = {
    16: "<p>foo bar</p>",
    226: "<p>aaa bbb</p>",
    633: "<p>foo baz</p>",
    634: "<p>foo baz</p>",
    635: "<p>foo baz</p>",
    636: "<p>foo bar</p>",
    637: "<p>foo bar</p>",
    638: "<p>foo bar</p>",
    639: "<p>foo bar</p>",
    # Raw HTML, including unclosed tags repaired by the HTML parser.
    21: "<p>[]</p>",
    31: '<p><a href="%C3%B6%C3%B6.html"></a></p>',
    150: "<p>*hello* []</p>",
    151: "<p>*foo*</p>",
    152: "<p><em>Markdown</em></p>",
    153: "",
    154: "",
    155: "<p>*foo*</p><p><em>bar</em></p>",
    159: '<p><a href="bar">*foo*</a></p>',
    161: "<p>``` c int x = 33; ```</p>",
    162: '<p><a href="foo">*bar*</a></p>',
    163: "<p>*bar*</p>",
    164: "<p><em>*bar*</em></p>",
    165: "<p>*bar*</p>",
    166: "<p>*foo*</p>",
    171: "<p>*foo* _bar_</p>",
    174: "<blockquote><p>foo</p></blockquote><p>bar</p>",
    175: "<ul><li></li><li>foo</li></ul>",
    177: "<p>*bar*</p><p><em>baz</em></p>",
    178: "<p>1. *bar*</p>",
    180: "<p>'; ?&gt;</p><p>okay</p>",
    184: "<pre><code>&lt;div&gt;\n</code></pre>",
    185: "<p>Foo</p><p>bar</p>",
    186: "<p>bar</p><p>*foo*</p>",
    187: '<p>Foo <a href="bar">baz</a></p><p><a href="bar"></a></p>',
    188: "<p><em>Emphasized</em> text.</p>",
    189: "<p>*Emphasized* text.</p>",
    344: '<p><a href="%60">`</a></p><p><a href="%60"></a></p>',
    476: '<p>**<a href="**"></a></p><p><a href="**"></a></p>',
    477: '<p>__<a href="__"></a></p><p><a href="__"></a></p>',
    494: "<p>[a](&lt;b)c [a](&lt;b)c&gt; [a](<strong>c)</strong></p>",
    613: "<p>[]</p><p>[]</p>",
    614: "<p>[]</p><p>[]</p>",
    615: "<p>[]</p><p>[]</p>",
    616: "<p>[]</p><p>[]</p>",
    630: '<p>foo <a href="%C3%B6"></a></p><p><a href="%C3%B6"></a></p>',
    631: "<p>foo []</p><p>[]</p>",
    642: "<p>[]</p><p>[]</p>",
    643: "<p>[]</p><p>[]</p>",
    "GFM 652": "<p><strong>&lt;title&gt; &lt;style&gt;</strong></p><p><strong><em>&gt; &lt;xmp&gt; is disallowed. &lt;XMP&gt; is also disallowed.</em></strong></p>",
}

CONTAINERS = {"#document-fragment", "ul", "ol", "li", "blockquote", "table", "thead", "tbody", "tr"}


def collapse_spaces(tag, children):
    result = []
    for i, child in enumerate(children):
        if not isinstance(child, str):
            result.append(child)
            continue
        text = re.sub(r"[ \t\n\r\f]+", " ", child)
        if tag in CONTAINERS and text == " ":
            continue
        if tag in CONTAINERS or tag == "p":
            if i == 0:
                text = text.lstrip(" ")
            if i == len(children) - 1:
                text = text.rstrip(" ")
        if text:
            result.append(text)
    return result


def list_paragraphs(children):
    # Tight lists omit the paragraph around each inline run. Restore it
    # without flattening separate paragraphs or losing inline spaces.
    blocks = {"p", "ul", "ol", "pre", "blockquote", "hr", "table", "h1", "h2", "h3", "h4", "h5", "h6"}
    inline = []
    for child in children:
        if isinstance(child, tuple) and child[0] in blocks:
            if content := collapse_spaces("p", inline):
                yield "p", {}, content
            inline.clear()
            yield child
        else:
            inline.append(child)
    if content := collapse_spaces("p", inline):
        yield "p", {}, content


def tree(node, *, source=False):
    """Compare elements, attributes and text, retaining literal code whitespace."""
    tag = node.name
    if tag == "#comment" and node.data == " ":
        return None  # Invisible separator between adjacent backtick runs.
    if tag == "#text":
        return node.data
    if tag == "table":
        # Tables pass through as HTML, including empty paragraphs and titles.
        source = False
    attrs = dict(node.attrs or {})
    if source and tag == "a":
        attrs.pop("title", None)
    if source and tag == "code":
        attrs.pop("class", None)
    children = []
    for child in node.children or ():
        part = tree(child, source=source)
        if isinstance(part, str) and children and isinstance(children[-1], str):
            children[-1] += part
        elif part:
            children.append(part)
    if tag == "li":
        children = list_paragraphs(children)
    if tag not in ("code", "pre"):
        children = collapse_spaces(tag, children)
    if source:
        if tag == "a" and "href" not in attrs:
            return "[" + "".join(children) + "]"
        if tag in ("p", "blockquote") and not children:
            return None
    if tag == "p" and len(children) == 1 and isinstance(children[0], tuple) and children[0][0] == "img":
        return children[0]
    return tag, attrs, children


def rendered(html):
    # Re-sanitizing would hide unexpected elements or attributes.
    return tree(JustHTML(html, fragment=True, sanitize=False).root)


def cmark(text):
    return markdown_to_html(text, options=Options.CMARK_OPT_UNSAFE)


def gfm(text):
    return github_flavored_markdown_to_html(text, options=Options.CMARK_OPT_UNSAFE)


def portable_inline(rng):
    word = rng.choice(["café", "字", "fox", "Ångström", "Ω", "東京", "x9", "🍎"])
    punctuation = rng.choice(["!", " &amp; ", " * ", " # ", " [x] ", r" \ ", " &lt; ", " _ ", " ` ", "   "])
    text = word + punctuation + rng.choice(["x", "字", "42"])
    inline = rng.choice(
        ["<em>{}</em>", "<strong>{}</strong>", '<a href="/abc?q=1&amp;x=2">{}</a>', "<code>{}</code>", "{}"]
    )
    if inline == "<code>{}</code>":
        text = word + rng.choice([" x", "  a", " &amp; b", " ` b"])
    return inline.format(text)


def generated(seed, count):
    rng = random.Random(seed)  # noqa: S311 - reproducible test inputs
    for _ in range(count):
        block = rng.choice(
            [
                "<p>{}</p>",
                "<h3>{}</h3>",
                "<blockquote><p>{}</p></blockquote>",
                "<ul><li>{}</li></ul>",
                "<ol><li>{}</li></ol>",
            ]
        )
        # Combine independent runs so repeated seeds exercise new pairs.
        separator = rng.choice((" ", " — ", ", ", " / ", " &amp; ", "   "))
        yield block.format(portable_inline(rng) + separator + portable_inline(rng))


def mixed_inline(rng):
    # Each tag occurs at most once in a run. Code is always innermost and
    # links cannot nest. Independent adjacent runs can still share edges.
    text = rng.choice(
        (
            "字",
            "apple",
            "A",
            "42",
            "🍎",
            "é",
            "a.b",
            "x!",
            "!x",
            "&amp;",
            "*",
            "_",
            "[]",
            "(a)",
            "a:b",
            "x#",
            "foo bar",
            "東京",
            "cafe\u0301",
            "x|y",
            "~a~",
            "&lt;",
            "a`b",
            "Ω",
        )
    )
    if rng.randrange(4) == 0:
        text = f"<code>{text}</code>"
    for tag in rng.sample(("em", "strong", "a"), rng.randrange(4)):
        attrs = ' href="/path"' if tag == "a" else ""
        text = f"<{tag}{attrs}>{text}</{tag}>"
    return text


def mixed(seed, count):
    rng = random.Random(seed)  # noqa: S311 - reproducible test inputs
    for _ in range(count):
        separator = rng.choice(("", "", " ", " - ", ". ", " / "))
        text = separator.join(mixed_inline(rng) for _ in range(rng.randint(2, 5)))
        block = rng.choice(
            (
                "<p>{}</p>",
                "<h2>{}</h2>",
                "<blockquote><p>{}</p></blockquote>",
                "<ul><li>{}</li></ul>",
                "<ol><li>{}</li></ol>",
                "<blockquote><ol><li>{}</li></ol></blockquote>",
                "<ul><li>one<ul><li>{}</li></ul></li></ul>",
            )
        )
        yield block.format(text)


def boundaries():
    # Formatting flanked by letters, punctuation and other formatted runs.
    for tag, left, body, right in product(
        ("em", "strong"),
        ("", "a", "字", "!", "<strong>x</strong>"),
        (
            "a",
            "!",
            "*",
            "_",
            "x!",
            "!x",
            "&lt;",
            "<code>x</code>",
            "<em>x</em>",
            "<strong>x</strong>",
            '<a href="/foo">x</a>',
        ),
        ("", "b", "字", "!", "<strong>y</strong>"),
    ):
        yield f"<p>{left}<{tag}>{body}</{tag}>{right}</p>"


# cmark-gfm coalesces repeated strong emphasis even on the original
# CommonMark input. Check that specific output only for that implementation.
CMARK_STRONG = {389: "<p><strong>foo, bar, baz</strong></p>", 425: "<p><strong>foo bar baz</strong></p>"}


def compare(label, source, renderers):
    doc = JustHTML(source, fragment=True)
    expected = rendered(PROJECTED[label]) if label in PROJECTED else tree(doc.root, source=True)
    output = doc.to_markdown()
    for name, render in renderers.items():
        html = render(output)
        wanted = rendered(CMARK_STRONG[label]) if render is cmark and label in CMARK_STRONG else expected
        actual = rendered(html)
        if actual != wanted:
            raise AssertionError(
                f"{label} via {name}\n{source!r} -> {output!r} -> {html!r}\nexpected {wanted!r}\ngot {actual!r}"
            )
    return len(renderers)


def check(seed, count):
    commonmark = MarkdownIt().render
    common = {"markdown-it": commonmark, "cmark": cmark}
    extended = {"markdown-it": commonmark, "GFM": gfm}
    portable = {**extended, "Mistune": mistune.create_markdown(escape=False), "Python-Markdown": markdown.markdown}
    total = 0
    numbers = set()
    for number, source in examples():
        numbers.add(number)
        total += compare(number, source, common if isinstance(number, int) else extended)
    assert numbers.issuperset(range(1, 653)) and len(numbers) == 676
    assert PROJECTED.keys() <= numbers
    for i, (source, _) in enumerate(CASES):
        total += compare(f"regression {i}", source, extended)
    for i, source in enumerate(boundaries()):
        total += compare(f"boundary {i}", source, extended)
    for i, source in enumerate(generated(seed, count)):
        total += compare(f"seed {seed} case {i}", source, portable)
    for i, source in enumerate(mixed(seed, count)):
        total += compare(f"mixed seed {seed} case {i}", source, extended)
    print(
        f"{total:,} Markdown comparisons passed (652 CommonMark, 24 GFM examples, regressions, boundaries, {count:,} portable and {count:,} mixed inputs, seed {seed})."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=110)
    parser.add_argument("--count", type=int, default=2000)
    args = parser.parse_args()
    check(args.seed, args.count)
