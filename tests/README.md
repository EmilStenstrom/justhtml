# Running the tests

JustHTML uses the web platform html5 treebuilder tests to ensure parser compliance. These tests live in [web-platform-tests/wpt](https://github.com/web-platform-tests/wpt/tree/master/html/syntax/parsing/resources); serializer and encoding tests remain in [html5lib-tests](https://github.com/html5lib/html5lib-tests). These tests are not included in the repository to keep it lightweight and to make updates easy.

## Setup

1.  Clone the test repositories next to your `justhtml` directory:

    ```bash
    cd ..
    git clone --filter=blob:none --sparse https://github.com/web-platform-tests/wpt.git
    cd wpt
    git sparse-checkout set html/syntax/parsing/resources
    cd ..
    git clone https://github.com/html5lib/html5lib-tests.git
    cd justhtml
    ```

2.  Create symlinks in the `tests/` directory:

    ```bash
    cd tests
    ln -s ../../wpt/html/syntax/parsing/resources html5lib-tests-tree
    ln -s ../../html5lib-tests/serializer html5lib-tests-serializer
    ln -s ../../html5lib-tests/encoding html5lib-tests-encoding
    ```

## Running tests

Once the symlinks are set up, you can run the tests using:

```bash
python run_tests.py
```

To run only one suite:

```bash
python run_tests.py --suite tree
python run_tests.py --suite justhtml
python run_tests.py --suite serializer
python run_tests.py --suite encoding
python run_tests.py --suite unit
```

Documentation examples run in separate Python processes, with up to four
examples running concurrently. Each example has a five-second timeout, and
failures are reported in documentation order.

Complexity tests default to inputs of 500 and 1,000 elements using five timing
samples per size. Tests for repeated string copying use larger sizes to expose
superlinear growth beyond fixed traversal costs. Short operations are batched
to keep samples measurable.

The pre-commit coverage hook runs all fixture suites and shards unit tests
across up to 10 Python processes. It combines fresh coverage data only
after every worker passes, then enforces 100% coverage. Run it directly with:

```bash
python tests/check_coverage.py
python tests/check_coverage.py --jobs 4
```

Successful runs save test durations in `.cache/coverage-timings.json` to balance
worker loads. Test results and coverage are recomputed on every run.

## CSS selector conformance

Run `python -m unittest tests.test_selector_conformance` to replay the checked-in
browser results. Normal test discovery also runs these cases. Each expected
list contains zero-based element positions in document order. The test walks
the DOM independently and checks `query`, `query_one`, per-element `matches`
and the nodes visited by an attribute transform.

The corpus covers every sequence of one to three supported combinators, nested
lists, repeated candidates, negation, groups, structural pseudo-classes, HTML
and SVG names, and all attribute operators. It targets the documented subset
in standards-mode HTML. JustHTML extensions and whitespace-only `:empty`
behavior have separate tests in `test_selector.py`.

To refresh the fixtures or run a larger differential, install Playwright in a
development environment with JustHTML installed. Run from the repository root.

```bash
python -m pip install playwright
python -m playwright install chromium firefox webkit
python -m tests.generate_selector_tests
python -m tests.generate_selector_tests --seed 109
python -m tests.generate_selector_tests --seed 301 --mixed
```

The first generation command writes `selector_cases.json`. Review its diff.
Each seeded run checks 500 queries on each of 40 generated trees without
writing files. Add `--mixed` to combine attributes, positional selectors,
nested negation, selector groups and SVG with text and comments. The generator
compares the three engines and stops on disagreement
except for four SVG case tests where Firefox and WebKit follow
[HTML §4.16.2](https://html.spec.whatwg.org/multipage/semantics-other.html#case-sensitivity-of-selectors)
and Chromium also accepts the wrong case. The initial fixtures used Chromium
153.0.8010.12, Firefox 155.0 and WebKit 26.6.

## Markdown heading round trips

Run the optional renderer comparison from the repository root in an environment
with JustHTML installed. The normal unit suite checks the Markdown source
without requiring any renderer dependencies.

```bash
python -m pip install markdown-it-py cmarkgfm mistune Markdown
python -m tests.check_markdown_headings
```

The check compares the rendered heading level and text for 6,804 inputs per
renderer. It covers trailing hashes, inline markup, line breaks, lists and
blockquotes. Content after a line break is outside the ATX heading.
