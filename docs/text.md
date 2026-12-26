[← Back to docs](index.md)

# Extracting text

Use `to_text()` to concatenate text from a parsed document, or `to_markdown()` to preserve structure as Markdown.

## 1) `to_text()` (concatenated text)

Use `to_text()` when you want the concatenated text from a whole subtree:

- Traverses descendants.
- Joins text nodes using `separator` (default: a single space).
- Strips each text node by default (`strip=True`) and drops empty segments.
- Includes `<template>` contents (via `template_content`).
- Reads the DOM, which `JustHTML(...)` sanitizes by default during construction.

```python
from justhtml import JustHTML

doc = JustHTML("<div><h1>Title</h1><p>Hello <b>world</b></p></div>", fragment=True)
print(doc.to_text())
# => Title Hello world
```

```python
from justhtml import JustHTML

untrusted = JustHTML("<p>Hello<script>alert(1)</script>World</p>", fragment=True)
print(untrusted.to_text())
# => Hello World
```

```python
from justhtml import JustHTML

untrusted = JustHTML("<p>Hello<script>alert(1)</script>World</p>", fragment=True, sanitize=False)
print(untrusted.to_text())
# => Hello alert(1) World
```

```python
from justhtml import JustHTML

doc = JustHTML("<p>Hello <b>world</b></p>", fragment=True)
print(doc.to_text(separator="", strip=False))
# => Hello world
```

The default `separator=" "` inserts spaces between text nodes, keeping words separate when HTML splits them across nodes:

```python
from justhtml import JustHTML

doc = JustHTML("<p>Hello<b>world</b></p>")

print(doc.to_text())
print(doc.to_text(separator="", strip=True))
# => Hello world
# => Helloworld
```

### Block-only separators

If you use a separator like `"\n"` to get one “line” per block element, inline elements can split text into multiple nodes and produce extra separators:

```python
from justhtml import JustHTML

doc = JustHTML("<p>hi</p><p>Hello <b>world</b></p>")

print(doc.to_text(separator="\n"))
# => hi
# => Hello
# => world
```

Use `separator_blocks_only=True` to apply `separator` only between block-level elements:

```python
from justhtml import JustHTML

doc = JustHTML("<p>hi</p><p>Hello <b>world</b></p>")

print(doc.to_text(separator="\n", separator_blocks_only=True))
# => hi
# => Hello world
```

## 2) `to_markdown()` (GitHub Flavored Markdown)

`to_markdown()` converts common HTML elements to a subset of GitHub Flavored Markdown (GFM).

- Converts common elements like headings, paragraphs, lists, emphasis, links, and code.
- Keeps tables (`<table>`) and images (`<img>`) as raw HTML.
- Uses fixed `<em>` and `<strong>` tags when adjacent Markdown delimiters could change the formatting. Renderers that disable inline HTML can lose that formatting.
- Separates adjacent code spans with a blank HTML comment to keep their backticks distinct without adding visible spaces.
- Converts `<br>` to a newline. A renderer may display it as a space. Multiline emphasis is flattened.
- Omits link titles, fenced code language hints and empty paragraphs or blockquotes. A link without an allowed destination becomes a literal bracketed label.
- Drops `<script>`, `<style>`, and `<textarea>` by default; pass
  `html_passthrough=True` to include them and their contents.
- When the document was built with `JustHTML(..., sanitize=True)` (the default), the Markdown is generated from the sanitized DOM.
- Use a CommonMark-compatible renderer with fenced code block support. For Python-Markdown, enable its `fenced_code` extension or an equivalent extension.
- When the original HTML is untrusted, sanitize the rendered HTML before inserting it into a page.
- The returned Markdown string is Markdown source, not escaped HTML. If you want to embed the raw Markdown source into an HTML page, escape it first.
- Renderer extensions can create new links, including automatic email links. Disable autolinking if you need to preserve an exact set of destinations.

```python
from justhtml import JustHTML

doc = JustHTML("<h1>Title</h1><p>Hello <b>world</b></p>")
print(doc.to_markdown())
# => # Title
# =>
# => Hello **world**
```

Example:

```python
from justhtml import JustHTML

html = """
<div>
  <h1>Title</h1>
  <p>Hello <b>world</b> and <a href="https://example.com">links</a>.</p>
  <ul>
    <li>First item</li>
    <li>Second item</li>
  </ul>
  <pre>code block</pre>
</div>
"""

doc = JustHTML(html)
print(doc.to_markdown())
```

<!-- justhtml: output -->

````html
# Title

Hello **world** and [links](https://example.com).

- First item
- Second item

```
code block
```
````

<a id="which-should-i-use"></a>

## Choosing an output format
- Use `to_text()` for the raw concatenated text of a subtree (textContent semantics).
- Use `to_markdown()` when you want readable, structured Markdown from the sanitized DOM.
- Use `to_text()` when you need plain text with no HTML in the output.
