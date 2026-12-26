"""Reviewed Markdown regressions replayed without external renderers."""

import unittest

from justhtml import JustHTML
from tests.harness.scaling import assert_scales_linearly

# Also exercised against real renderers in check_markdown.py.
CASES = (
    ("<p><em><em>x</em></em></p>", "<em>*x*</em>"),
    ("<p><strong><em>x</em></strong></p>", "<strong>*x*</strong>"),
    ("<p><em>a</em><em>b</em></p>", "*a*<em>b</em>"),
    ("<p>字<strong>!a</strong></p>", r"字<strong>\!a</strong>"),
    ("<p><em>x!</em>字</p>", r"<em>x\!</em>字"),
    ("<p><em>x!</em> tail</p>", r"*x\!* tail"),
    ("<p><em>x!</em><code>a</code>b</p>", r"*x\!*`a`b"),
    ("<p><em>x!</em>🍎</p>", r"<em>x\!</em>🍎"),
    ("<p>🍎<strong>!x</strong></p>", r"🍎<strong>\!x</strong>"),
    ("<p><code>a</code><code>b</code></p>", "`a`<!-- -->`b`"),
    ("<p><code>a</code> <code>b</code></p>", "`a` `b`"),
    ("<p><code> x </code></p>", "`  x  `"),
    ("<p><code>   </code></p>", "`   `"),
    ("<p><code> `` </code></p>", "```  ``  ```"),
    ("<pre><code>x  \n\n</code></pre>", "```\nx  \n\n```"),
    ("<ul><li><pre><code>x   \n\n</code></pre></li></ul>", "- ```\n  x   \n\n  ```"),
    ("<blockquote><pre><code>x   \n\n</code></pre></blockquote>", "> ```\n> x   \n>\n> ```"),
    ("<ul><li><hr></li></ul>", "- ***"),
    ("<ul><li>a</li></ul><ul><li>b</li></ul><ul><li>c</li></ul>", "- a\n\n+ b\n\n- c"),
    ("<ol><li>a</li></ol><ol><li>b</li></ol>", "1. a\n\n1) b"),
    ("<p>Maps: now. News: www.example.org</p>", "Maps: now. News: www&#46;example.org"),
    ("<p>~~x~~ | y</p>", "&#126;&#126;x&#126;&#126; &#124; y"),
    ('<p><a href="ftp://example.org">ftp://example.org</a></p>', r"\[ftp&#58;//example.org\]"),
    ("<p>https://www.example.org</p>", "https&#58;//www&#46;example.org"),
    ("<p>&lt;em&gt; &amp; [text](/path)</p>", r"&lt;em> &amp; \[text\](/path)"),
)


class TestMarkdownConformance(unittest.TestCase):
    def test_markdown_source(self):
        for source, expected in CASES:
            with self.subTest(source=source):
                assert JustHTML(source, fragment=True).to_markdown() == expected

    def test_literal_urls_across_nodes(self):
        doc = JustHTML("<p>ht<span>tp</span>://x.test w<!-- -->ww.example.org</p>", fragment=True, sanitize=False)
        assert doc.to_markdown() == "http&#58;//x.test www&#46;example.org"

    def test_ambiguous_boundaries_scale_linearly(self):
        assert_scales_linearly(
            lambda size: JustHTML("<p>" + "<em>x!</em>字<strong>y</strong>www.example.org " * size + "</p>"),
            lambda doc: doc.to_markdown(),
            label="adjacent Markdown punctuation and emphasis",
        )
