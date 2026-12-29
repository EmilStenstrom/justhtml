"""Run renderer comparisons and verify release-critical output and scaling properties."""

from cmarkgfm import github_flavored_markdown_to_html, markdown_to_html

from justhtml import JustHTML
from tests import check_markdown
from tests.harness.scaling import assert_scales_linearly


def check_boundaries():
    # Use inert text and local paths. Inspect the renderer's actual output
    # before any second sanitization pass could hide a serialization error.
    failures = []
    cases = {}
    for tag, limit in (("ol", 42), ("ul", 64)):
        for depth in (limit - 1, limit, limit + 1, limit + 10):
            for wrapper in ("", "<em>"):
                source = (f"<{tag}><li>" + wrapper) * depth + "<pre>sample</pre>"
                cases[f"{tag} depth {depth} {wrapper}"] = (source, "<pre><code>sample\n</code></pre>")
    for tag in ("b", "strong", "em", "i"):
        for prefix in ("", "<ul><li>", "<blockquote><strong>"):
            source = f'{prefix}<{tag}>intro<p></p><img alt="photo"></{tag}><br><code>sample</code>'
            cases[f"image in {prefix}<{tag}>"] = (source, "<code>sample</code>")
    for label, (source, expected) in cases.items():
        output = JustHTML(source, fragment=True).to_markdown()
        failures.extend(
            f"{render.__name__}: {label}"
            for render in (check_markdown.cmark, check_markdown.gfm)
            if expected not in render(output)
        )

    source = '<a href="/outer"><table><a href="/inner">sample</a></table></a>'
    output = JustHTML(source, fragment=True).to_markdown()
    for render in (check_markdown.cmark, check_markdown.gfm, markdown_to_html, github_flavored_markdown_to_html):
        doc = JustHTML(render(output), fragment=True, sanitize=False)
        destinations = [link.attrs["href"] for link in doc.query("a")]
        text = doc.to_text()
        if destinations != ["/outer"] or "sample" not in text or "/inner" in text or "/outer" in text:
            failures.append(f"{render.__name__}: nested link")

    try:
        assert_scales_linearly(
            lambda size: "<math><mi><a>" * size,
            JustHTML,
            label="nested MathML with HTML integration points",
            small_size=32,
            large_size=256,
        )
    except AssertionError as error:
        failures.append(str(error))
    if failures:
        raise AssertionError("Release checks failed:\n" + "\n".join(failures))


if __name__ == "__main__":
    check_boundaries()
