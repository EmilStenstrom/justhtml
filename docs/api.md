[← Back to docs](index.md)

# API reference

Classes, methods, and functions in the JustHTML public API.

## JustHTML

The main parser class.

```python
from justhtml import JustHTML
```
### Constructor

```python
JustHTML(
    html,
    *,
    sanitize=True,
    policy=None,
    collect_errors=False,
    track_node_locations=False,
    debug=False,
    encoding=None,
    fragment=False,
    fragment_context=None,
    iframe_srcdoc=False,
    strict=False,
    transforms=None,
)
```
| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `html` | `str \| bytes \| bytearray \| memoryview \| Node \| Text` | required | HTML input to parse, or a built node to normalize by serializing and reparsing. Bytes are decoded using HTML encoding sniffing. |
| `sanitize` | `bool` | `True` | Sanitize untrusted HTML during construction |
| `policy` | `SanitizationPolicy \| None` | `None` | Override the default sanitization policy |
| `collect_errors` | `bool` | `False` | Collect all parse errors (enables `errors` property) |
| `track_node_locations` | `bool` | `False` | Track line/column positions for nodes (slower) |
| `debug` | `bool` | `False` | Enable debug mode (internal) |
| `encoding` | `str \| None` | `None` | Transport-supplied encoding label used as an override for byte input. See [Encoding & Byte Input](encoding.md). |
| `fragment` | `bool` | `False` | Parse as a fragment in a default `<div>` context (convenience). |
| `fragment_context` | `FragmentContext` | `None` | Parse as fragment inside this context element |
| `scripting_enabled` | `bool` | `True` | While this library does not support executing javascript inside `<script>` tags, this flag controls how the HTML5 algorithm parses `noscript` tags. Do NOT set this flag to `False` while sanitizing untrusted input; disabling scripting increases [mXSS risk](https://www.sonarsource.com/blog/mxss-the-vulnerability-hiding-in-your-code/). |
| `strict` | `bool` | `False` | Raise `StrictModeError` on the earliest parse error by source position |
| `transforms` | `list[Transform] \| None` | `None` | Optional DOM transforms applied after parsing. See [Transforms](transforms.md). |
| `iframe_srcdoc` | `bool` | `False` | Parse whole document as if it's inside an iframe `srcdoc` (HTML parsing quirk) |

### Properties

| Property | Type | Description |
|----------|------|-------------|
| `root` | `Document \| DocumentFragment` | The document root |
| `errors` | `list[ParseError]` | Parse errors, ordered by source position (only if `collect_errors=True`) |

### Methods

#### `to_html(pretty=True, indent_size=2, context=None, quote='"')`

Serialize the document to HTML.

```python
from justhtml import HTMLContext, JustHTML

doc = JustHTML("<p>Hello</p>")
doc.to_html()  # Pretty-printed HTML
doc.to_html(pretty=False)  # Compact HTML
doc.to_html(context=HTMLContext.JS_STRING)  # HTML -> JS string literal

# With enum:
# from justhtml import HTMLContext
# doc.to_html(context=HTMLContext.JS_STRING)
```

Parameters:

- `pretty` (default: `True`): pretty-print with newlines/indent
- `indent_size` (default: `2`): indent size for pretty output
- `context` (default: `None`/`HTMLContext.HTML`): output encoding context
- `quote` (default: `"`): quote used for JS string escaping

#### `escape_js_string(value, quote='"')`

Escape a value for safe inclusion in a JavaScript string literal.

```python
from justhtml import JustHTML

JustHTML.escape_js_string('He said "hi"')
# => He said \"hi\"
```

#### `escape_attr_value(value, quote='"')`

Escape a value for safe inclusion in a quoted HTML attribute value.

```python
from justhtml import JustHTML

JustHTML.escape_attr_value('" onerror="alert(1)')
# => &quot; onerror=&quot;alert(1)
```

#### `escape_url_value(value)`

Percent-encode a URL value.

```python
from justhtml import JustHTML

JustHTML.escape_url_value('/path with space?x=1&y=2')
# => /path%20with%20space?x=1&y=2
```

#### `escape_url_in_js_string(value, quote='"')`

Convenience helper: URL-encode, then JS-string escape.

```python
from justhtml import JustHTML

JustHTML.escape_url_in_js_string('/path with space?x=1&y=2')
# => /path%20with%20space?x=1&y=2
```

#### `clean_url_value(value, url_rule)`

Validate and rewrite a URL value using an explicit `UrlRule`.
Returns `None` if the URL is disallowed.

```python
from justhtml import JustHTML, UrlRule

url_rule = UrlRule(allowed_schemes={"https"})
JustHTML.clean_url_value(value="https://example.com/", url_rule=url_rule)
# => https://example.com/
```

#### `clean_url_in_js_string(value, url_rule, quote='"')`

Convenience helper: clean a URL, then percent-encode it and JS-string escape it.
Returns `None` if the URL is disallowed.

```python
from justhtml import JustHTML, UrlRule

url_rule = UrlRule(allowed_schemes={"https"})
JustHTML.clean_url_in_js_string(value="https://example.com/a b", url_rule=url_rule)
# => https://example.com/a%20b
```

#### `to_text()`

Return the document's concatenated text.

```python
doc = JustHTML("<p>Hello <b>world</b></p>")
doc.to_text()  # => Hello world
```

Parameters:

- `separator` (default: `" "`): join string between text nodes
- `strip` (default: `True`): strip each text node and drop empties
- `separator_blocks_only` (default: `False`): only apply `separator` between block-level elements (avoid separators inside inline tags)

Sanitization happens at construction time. Use `JustHTML(..., sanitize=False)` for trusted input or `JustHTML(..., policy=...)` to customize the policy.
If you use explicit transform pipelines, note that `Sanitize(...)` only guarantees safety at its position in the pipeline; later transforms can reintroduce unsafe content. See [Transforms](transforms.md#safety-model).

Built node inputs are normalized through the same parser path as string inputs.
This means `JustHTML(...)` serializes the attempted node tree to HTML and reparses
it using the normal HTML5 parser.

#### `to_markdown(html_passthrough=False)`

Return a pragmatic subset of GitHub Flavored Markdown (GFM).

Tables (`<table>`) and images (`<img>`) are preserved as raw HTML. Raw HTML tags like
`<script>`, `<style>`, and `<textarea>` are dropped by default; pass
`html_passthrough=True` to preserve them (including their contents).

```python
doc = JustHTML("<h1>Title</h1><p>Hello <b>world</b></p>")
doc.to_markdown()  # => # Title
# =>
# => Hello **world**
doc.to_markdown(html_passthrough=True)
```

Sanitization runs during construction. By default, `JustHTML(..., sanitize=True)` sanitizes the DOM before Markdown serialization. Transforms after an explicit `Sanitize(...)` can reintroduce unsafe content.

Render the result with a CommonMark-compatible renderer that supports fenced code blocks. When the original HTML is untrusted, sanitize the rendered HTML before inserting it into a page. To display the Markdown source inside HTML, escape it first. See [Markdown rendering](text.md#2-to_markdown-github-flavored-markdown).

When converting nested anchors to Markdown links, JustHTML keeps the outer
destination and includes the inner label as text. List markers that would push
continuation indentation past 128 columns are omitted. Their content stays
inside the enclosing item.

Markdown output may contain sanitized tables and images as raw HTML, plus fixed tags for ambiguous emphasis. Use `to_text()` when you need plain text with no HTML.

Use `JustHTML(..., sanitize=False)` only for trusted input. To customize the policy, use `JustHTML(..., policy=...)`.

#### `query(selector)`

Find all nodes matching a CSS selector. Type hint: `list[QueryMatch]`, where
`QueryMatch` is `Element | Comment`.

```python
doc.query("div.container > p")  # Returns list of matching nodes
doc.query(":comment")           # Returns comment nodes
```

#### `query_one(selector)`

Return the first matching descendant for a CSS selector, or `None`. Type hint:
`QueryMatch | None`.

```python
node = doc.query_one("div.container > p")
```

---

## Node

Base type for all DOM nodes.

Public node type aliases:

- `NodeType`: any DOM node accepted by JustHTML public helpers (`Node | Text`).
- `QueryMatch`: nodes returned by selector queries (`Element | Comment`).

Node types:

- `Document`: the root for full-document parses
- `DocumentFragment`: the root for fragment parses
- `Element`: normal HTML/SVG/MathML elements
- `Text`: text nodes (`#text`)
- `Comment`: comment nodes (`#comment`)
- `Template`: `<template>` elements with `template_content`

`Template` nodes expose a `template_content` document fragment (HTML namespace only),
which holds the template’s children.

---

## Builder

The optional builder API lives in a separate submodule so programmatic HTML
construction is explicit at the import site.

For a tutorial-style guide, see [Building HTML](building.md).

```python
from justhtml.dom.builder import comment, doctype, element, text
```

The builder constructs nodes directly. To normalize built nodes using HTML5
parsing rules, pass them to `JustHTML(...)`.

```python
from justhtml import JustHTML
from justhtml.dom.builder import element

doc = JustHTML(element("p", "Hello"), fragment=True)
```

### `element(name, attrs=None, *children, namespace="html")`

Create an element node.

- `name`: tag name, for example `"div"` or `"a"`
- `attrs`: optional attribute dictionary
- `children`: zero or more child values
- `namespace`: optional namespace, default `"html"`; allowed values are `"html"`, `"svg"`, and `"mathml"` (`"math"` is also accepted as the internal alias)

`attrs` is optional. If the second positional argument is not a mapping, it is
treated as the first child.

Examples:

```python
element("p", "Hello")
element("a", {"href": "/docs"}, "Docs")
element("input[type=email][required]")
```

The `name` parameter supports a restricted attribute shorthand:

- `tag[attr]`
- `tag[attr=value]`
- `tag[attr="value"]`
- `tag[attr='value']`

This shorthand is optional convenience. The explicit attrs dict remains the
canonical form.

### `text(value)`

Create a text node.

### `comment(value)`

Create a comment node.

### `doctype(name="html", public_id=None, system_id=None, *, force_quirks=False)`

Create a doctype node.

`JustHTML(...)` preserves the doctype name and identifiers when it normalizes a
built document tree.

### Recommended mutation path

Direct DOM edits are supported, but transforms are the preferred way to make
changes because they preserve ordering semantics and make sanitization explicit.
See [Transforms](transforms.md) for the recommended workflow. If you mutate the
DOM after construction, sanitization has already happened; re-sanitize by using
`sanitize_dom(...)` or rebuild the document with a `Sanitize(...)` transform in
the construction pipeline.

### Properties

| Property | Type | Description |
|----------|------|-------------|
| `name` | `str` | Tag name (e.g., `"div"`) or `"#text"`, `"#comment"`, `"#document"` |
| `attrs` | `dict \| None` | Attribute dictionary (None for comments/doctypes) |
| `children` | `list \| None` | Child nodes (None for comments/doctypes) |
| `parent` | `Node` | Parent node (or `None` for root) |
| `text` | `str` | Node-local text value. For text nodes this is the node data, otherwise `""`. Use `to_text()` for textContent semantics. |
| `namespace` | `str \| None` | Namespace for the node (`"html"` by default for elements). |

### Methods

#### `to_html(indent=0, indent_size=2, pretty=True, context=None, quote='"')`

Serialize the node to HTML string.

```python
from justhtml import HTMLContext

node.to_html()                      # Pretty-printed HTML
node.to_html(pretty=False)          # Compact HTML
node.to_html(indent_size=4)         # 4-space indent
node.to_html(indent=2, indent_size=4)  # Start with 2 indents
node.to_html(context=HTMLContext.JS_STRING)  # HTML -> JS string literal

# Or use the enum from the public namespace:
# from justhtml import HTMLContext
# node.to_html(context=HTMLContext.JS_STRING)

# Context options:
# - HTMLContext.HTML (default): no extra escaping
# - HTMLContext.JS_STRING: JS-string escape (serialized HTML markup)
# - HTMLContext.HTML_ATTR_VALUE: escape the serialized HTML for a quoted HTML attribute value
#
# If you need to put plain text into `innerHTML` via a JS string, use:
# - JustHTML.escape_html_text_in_js_string(...)
#
# For escaping plain strings (no DOM required), use:
# - JustHTML.escape_js_string(...)
# - JustHTML.escape_attr_value(...)
# - JustHTML.escape_url_value(...)
# - JustHTML.escape_url_in_js_string(...)
# - JustHTML.clean_url_value(...)
# - JustHTML.clean_url_in_js_string(...)

# Safety happens at construction time:
# - default: JustHTML(..., sanitize=True)
# - raw/trusted: JustHTML(..., sanitize=False)
# - custom policy: JustHTML(..., policy=policy)
```

#### `query(selector)`

Find descendants matching a CSS selector. Type hint: `list[QueryMatch]`.

```python
div.query("p.intro")  # Search within this node
```

#### `query_one(selector)`

Return the first matching descendant for a CSS selector, or `None`. Type hint:
`QueryMatch | None`.

```python
p = div.query_one("p.intro")
```

#### `to_text()`

Return the node's concatenated text.

```python
node.to_text()
```

Parameters:

- `separator` (default: `" "`): join string between text nodes
- `strip` (default: `True`): strip each text node and drop empties
- `separator_blocks_only` (default: `False`): only apply `separator` between block-level elements (avoid separators inside inline tags)

Text extraction is safe-by-default when you build documents with `JustHTML(..., sanitize=True)` (the default), unless later transforms run after an explicit `Sanitize(...)`. Use `sanitize=False` at construction for trusted input.

#### `to_markdown(html_passthrough=False)`

Return a pragmatic subset of GitHub Flavored Markdown (GFM) for this subtree.

```python
node.to_markdown()
node.to_markdown(html_passthrough=True)
```

By default, `JustHTML(..., sanitize=True)` generates Markdown from the sanitized DOM. Transforms after an explicit `Sanitize(...)` can reintroduce unsafe content.

The safety guarantee applies when a compliant Markdown renderer renders the output. Before inserting the returned string into a page, render it or escape it to display the raw Markdown source.

The output may include sanitized tables and images as raw HTML, plus fixed tags for ambiguous emphasis. Use `to_text()` when you need plain text with no HTML.

#### `append_child(node)`

Append a child node to this node.

If `node` already has a parent, it is moved from that parent to this node. Use
`node.clone_node(deep=True)` before appending when you want to keep the source
DOM unchanged.

Passing a `DocumentFragment` to `append_child`, `insert_before`, or `replace_child` inserts its children in order and leaves the fragment empty. Replacing a node with an empty fragment removes the node.

#### `insert_before(node, reference_node)`

Insert `node` before `reference_node` (or append if `reference_node` is `None`).

If `node` already has a parent, it is moved from that parent to this node.

#### `remove_child(node)`

Remove a direct child node.

#### `replace_child(new_node, old_node)`

Replace a direct child node with a new node.

If `new_node` already has a parent, it is moved from that parent before it
replaces `old_node`.

#### `clone_node(deep=False, override_attrs=None)`

Clone this node. If `deep=True`, children are cloned recursively.

#### `has_child_nodes()`

Return `True` if this node has children.

---

## Sanitization

JustHTML includes a built-in, policy-driven HTML sanitizer.

Guides:

- [Sanitization overview](sanitization.md)
- [HTML Cleaning](html-cleaning.md)
- [URL Cleaning](url-cleaning.md)
- [Unsafe Handling](unsafe-handling.md)

```python
from justhtml import DEFAULT_POLICY, SanitizationPolicy, UrlPolicy, UrlProxy, UrlRule, sanitize_dom
from justhtml.selector import SelectorLimits
```

### Sanitizing output vs sanitizing the DOM

`JustHTML(..., sanitize=True)` sanitizes during construction by default. If your transform list has no `Sanitize()`, JustHTML appends it at the end. Otherwise, sanitization runs at each explicit `Sanitize()` position.

To sanitize after other transforms, place `Sanitize(...)` after them. For direct DOM edits, use `sanitize_dom(...)` as described below.

Use [`Stage([...])`](transforms.md#advanced-stages) to group transforms into separate passes. See [Transforms](transforms.md#sanitizepolicynone-enabledtrue) for the operations that `Sanitize(...)` performs.

```python
from justhtml import JustHTML, Sanitize

doc = JustHTML(user_html, fragment=True, transforms=[Sanitize()])
clean_root = doc.root
```

### `sanitize_dom(node, *, policy=None, errors=None)`

Re-sanitize a DOM tree after direct edits. For document roots (`#document` or
`#document-fragment`), this mutates the tree in place. For other nodes, the
node is sanitized as if it were the only child of a document fragment; the
returned node may need to be reattached by the caller.

```python
from justhtml import sanitize_dom

sanitize_dom(doc.root)  # In-place for document roots
```


### `DEFAULT_POLICY`

Conservative built-in policy used for safe-by-default sanitization.

### `DEFAULT_DOCUMENT_POLICY`

Conservative built-in policy used when sanitizing full documents (preserves `<html>`, `<head>`, and `<body>` wrappers).

### `SanitizationPolicy`

Defines allowlists for tags and attributes, URL validation rules, and optional inline-style allowlisting.

The sanitizer is HTML-only for output safety: SVG and MathML are parsed and represented in the DOM when sanitization is disabled, but sanitizer output always drops foreign-namespace content.

Notable options:

- `unsafe_handling`: "strip" (default), "raise", or "collect"
- `disallowed_tag_handling`: "unwrap" (default), "escape", or "drop"
- `strip_invisible_unicode`: `True` by default; strips invisible Unicode commonly abused for obfuscation, including variation selectors, zero-width/bidi controls, and private-use characters
- `allowed_attributes`: maps tags to collections of attribute names or mappings from attribute names to sets of literal strings and `Regex(pattern)` whole-value rules; see [attribute value rules](html-cleaning.md#restrict-attribute-values)
- `allowed_css_properties`: a collection of property names using normal CSS checks, or a mapping from property names to sets of literal strings and `Regex(pattern)` whole-value rules; see [CSS value rules](html-cleaning.md#restrict-css-values)
- `url_policy`: controls URL validation and URL handling ("allow", "strip", or "proxy")
- `selector_limits`: resource limits used when parsing and matching selectors in sanitization transform pipelines

For trusted pipelines that exceed the default selector limits, configure `selector_limits`. A pipeline with `Sanitize(policy=policy)` uses `policy.selector_limits` to parse and match transform selectors.

If the pipeline has multiple enabled `Sanitize(...)` transforms, the last one controls the limits. Without an enabled `Sanitize(...)`, default limits apply.

```python
from justhtml import JustHTML, SanitizationPolicy, Sanitize, SetAttrs
from justhtml.selector import SelectorLimits

policy = SanitizationPolicy(
    allowed_tags={"div"},
    allowed_attributes={"*": {"class", "id"}},
    selector_limits=SelectorLimits(max_length=20_000, max_match_bytes=200_000_000),
)

doc = JustHTML(
    html,
    fragment=True,
    transforms=[
        SetAttrs(".long-generated-class-name", id="matched"),
        Sanitize(policy=policy),
    ],
)
```

Selector limits are not a substitute for input size controls. Prefer raising only the specific limit your trusted workload needs.

### `UrlPolicy`

Wraps URL rules and controls what happens to URL-valued attributes.

```python
UrlPolicy(
    default_handling="allow",  # or "strip" / "proxy"
    default_allow_relative=True,
    allow_rules={},
    url_filter=None,
    proxy=None,
)
```

### `UrlProxy`

Proxy rewrite configuration used when effective URL handling is `"proxy"`.

```python
UrlProxy(
    url="/proxy",
    param="url",
)
```

### `UrlRule`

Controls how URL-valued attributes like `a[href]` and `img[src]` are validated.

```python
UrlRule(
    allow_fragment=True,
    resolve_protocol_relative="https",
    allowed_schemes=set(),
    allowed_hosts=None,
    handling=None,
    proxy=None,
)
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `allow_fragment` | `bool` | `True` | Allow fragment-only URLs (e.g. `#anchor`) |
| `resolve_protocol_relative` | `str \| None` | `"https"` | Scheme to resolve protocol-relative URLs (`//...`) to before checking. If `None`, they are dropped. |
| `allowed_schemes` | `set[str]` | `set()` | Allowed schemes for absolute URLs (e.g. `{"https", "mailto"}`) |
| `allowed_hosts` | `set[str] \| None` | `None` | If set, only allow these hosts (e.g. `{"example.com"}`) |
| `handling` | `"allow" \| "strip" \| "proxy" \| None` | `None` | Per-rule override. If `None`, `UrlPolicy.default_handling` is used. |
| `proxy` | `UrlProxy \| None` | `None` | Per-rule proxy override used when effective handling is `"proxy"` |

---

## stream

Memory-efficient streaming parser.

```python
from justhtml import stream

for event, data in stream(html):
    ...
```

`stream()` accepts the same input types as `JustHTML`. If you pass bytes, it will decode using HTML encoding sniffing.
To override the encoding for byte input, pass `encoding=...`.

### Events

| Event | Data | Description |
|-------|------|-------------|
| `"start"` | `(tag_name, attrs_dict)` | Opening tag |
| `"end"` | `tag_name` | Closing tag |
| `"text"` | `text_content` | Text content |
| `"comment"` | `comment_text` | HTML comment |
| `"doctype"` | `(name, public_id, system_id)` | DOCTYPE declaration fields |

---

## FragmentContext

Specifies the context element for fragment parsing. See [Fragment Parsing](fragments.md) for detailed usage.

```python
from justhtml.parser.context import FragmentContext
```

### Constructor

```python
FragmentContext(tag_name, namespace=None)
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `tag_name` | `str` | required | Context element tag name (e.g., `"div"`, `"tbody"`) |
| `namespace` | `str \| None` | `None` | `None` for HTML, `"svg"` for SVG, `"math"` for MathML |

### Example

```python
from justhtml import JustHTML
from justhtml.parser.context import FragmentContext

# Parse table rows in correct context
ctx = FragmentContext("tbody")
doc = JustHTML("<tr><td>cell</td></tr>", fragment_context=ctx)
```

---

## ParseError

Represents a parse error with location information.

```python
from justhtml import ParseError
```

### Properties

| Property | Type | Description |
|----------|------|-------------|
| `code` | `str` | Error code (e.g., `"eof-in-tag"`) |
| `line` | `int` | Line number (1-indexed) |
| `column` | `int` | Column number (1-indexed) |
| `message` | `str` | Human-readable error message |

### Methods

#### `as_exception()`

Convert to a `SyntaxError` with source highlighting (Python 3.11+).

```python
error.as_exception()  # Returns SyntaxError
```

---

## StrictModeError

Exception raised when parsing with `strict=True`.

```python
from justhtml import StrictModeError
```

Inherits from `SyntaxError`, so it displays source location in tracebacks.

---

## Standalone functions

### `query(node, selector)`

Query a node without using the method syntax.
Type hint: `(node: NodeType, selector: str) -> list[QueryMatch]`.

```python
from justhtml import query
results = query(doc.root, "div.main")
```

### `matches(node, selector)`

Check if a node matches a selector.
Type hint: `(node: NodeType, selector: str) -> bool`.

```python
from justhtml import matches
if matches(node, "div.active"):
    ...
```

### `to_html(node, indent=0, indent_size=2, pretty=True, context=None, quote='"')`

Serialize a node to HTML.

```python
from justhtml import HTMLContext, to_html
html_string = to_html(node)
escaped = to_html(node, context=HTMLContext.JS_STRING)

# With enum:
# from justhtml import HTMLContext
# escaped = to_html(node, context=HTMLContext.JS_STRING)

# Context options:
# - HTMLContext.HTML (default)
# - HTMLContext.JS_STRING
# - HTMLContext.HTML_ATTR_VALUE
#
# For escaping plain strings (no DOM required), use:
# - JustHTML.escape_js_string(...)
# - JustHTML.escape_attr_value(...)
# - JustHTML.escape_url_value(...)
# - JustHTML.escape_url_in_js_string(...)
# - JustHTML.clean_url_value(...)
# - JustHTML.clean_url_in_js_string(...)
```

---

## SelectorError

Exception raised for invalid CSS selectors.

```python
from justhtml import SelectorError

try:
    doc.query("div[invalid")
except SelectorError as e:
    print(e)
```
