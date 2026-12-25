"""Browser expectations from tests/generate_selector_tests.py."""

import json
import unittest
from pathlib import Path

from justhtml import EditAttrs, Element, JustHTML
from justhtml.selector import matches
from justhtml.transforms import apply_compiled_transforms, compile_transforms


def elements(root):
    for child in root.children:
        if isinstance(child, Element):
            yield child
            yield from elements(child)


class TestBrowserSelectors(unittest.TestCase):
    def test_browser_results(self):
        cases = json.loads(Path(__file__).with_name("selector_cases.json").read_text(encoding="utf-8"))
        for case in cases:
            doc = JustHTML(case["html"], sanitize=False)
            nodes = list(elements(doc.root))
            for selector, indices in case["results"].items():
                with self.subTest(selector=selector):
                    expected = [nodes[i] for i in indices]
                    assert doc.query(selector) == expected, (selector, indices)
                    assert doc.query_one(selector) is (expected[0] if expected else None)
                    assert [n for n in nodes if matches(n, selector)] == expected
                    visited = []
                    apply_compiled_transforms(doc.root, compile_transforms([EditAttrs(selector, visited.append)]))
                    assert visited == expected
