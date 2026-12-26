"""Round-trip ATX heading text through four Markdown renderers (see tests/README.md)."""

import html
import re
from itertools import product

import markdown
import mistune
from cmarkgfm import github_flavored_markdown_to_html
from markdown_it import MarkdownIt

from justhtml import JustHTML

PREFIXES = {
    "": "",
    "Topic ": "Topic ",
    "C": "C",
    "A&#9;": "A ",
    "字 ": "字 ",
    "A&#160;": "A\u00a0",
    "<em>Hi</em> ": "Hi ",
    "<code>x</code> ": "x ",
    "X\\": "X\\",
}
HASHES = {
    "#": "#",
    "##": "##",
    "###": "###",
    "#######": "#######",
    "&#35;": "#",
    "<span>#</span>#": "##",
    "#<!--gap-->#": "##",
}
SUFFIXES = ("", " ", "<br>", "<br>next", "<br>next ##", "<div>after</div>")
WRAPPERS = ("{}", "<blockquote>{}</blockquote>", "<ul><li>{}</li></ul>")


def main():
    renderers = {
        "markdown-it-py": MarkdownIt().render,
        "cmark-gfm": github_flavored_markdown_to_html,
        "Mistune": mistune.create_markdown(),
        "Python-Markdown": markdown.markdown,
    }
    count = 0
    for level, prefix, hashes, suffix, wrapper in product(range(1, 7), PREFIXES, HASHES, SUFFIXES, WRAPPERS):
        source = wrapper.format(f"<h{level}>{prefix}{hashes}{suffix}</h{level}>")
        expected = PREFIXES[prefix] + HASHES[hashes]
        output = JustHTML(source, fragment=True).to_markdown()
        for name, render in renderers.items():
            rendered = render(output)
            # These fixtures contain only emphasis and code inside the rendered heading.
            headings = re.findall(rf"<h{level}>(.*?)</h{level}>", rendered, re.DOTALL)
            texts = [html.unescape(re.sub(r"</?(?:em|code)>", "", text)) for text in headings]
            if texts != [expected]:
                raise AssertionError((name, source, output, rendered, expected))
            count += 1
    print(f"{count:,} heading comparisons passed across {len(renderers)} renderers.")


if __name__ == "__main__":
    main()
