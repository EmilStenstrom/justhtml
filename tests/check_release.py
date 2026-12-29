"""Run renderer comparisons and verify release-critical output and scaling properties."""

from justhtml import JustHTML
from tests import check_markdown
from tests.harness.scaling import assert_scales_linearly


def check_boundaries():
    # Use inert text and local paths. Inspect the renderer's actual output
    # before any second sanitization pass could hide a serialization error.
    cases = {
        "list continuation": ("<ol><li>" * 43 + "<pre>sample</pre>", "<pre><code>sample\n</code></pre>"),
        "image in emphasis": ('<b>intro<p></p><img alt="photo"></b><br><code>sample</code>', "<code>sample</code>"),
        "nested link": ('<a href="/outer"><table><a href="/inner">sample</a></table></a>', None),
    }
    failures = []
    for label, (source, expected) in cases.items():
        output = JustHTML(source, fragment=True).to_markdown()
        for render in (check_markdown.cmark, check_markdown.gfm):
            rendered = render(output)
            if expected is None:
                # A nested link may be flattened, but its destination must
                # never become visible label text.
                text = JustHTML(rendered, fragment=True, sanitize=False).to_text()
                ok = "sample" in text and "/outer" not in text and "/inner" not in text
            else:
                ok = expected in rendered
            if not ok:
                failures.append(f"{render.__name__}: {label}")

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
