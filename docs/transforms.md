[← Back to docs](index.md)

# Transforms

Transforms modify the DOM tree after parsing. They also provide a migration path for Bleach/html5lib filter pipelines, using the parsed HTML5 tree.

Transforms are the recommended way to mutate the DOM. Direct node edits are supported,
but transforms provide clearer ordering guarantees and make it explicit when sanitization
should run.

If you're migrating an existing Bleach setup, see [Migrating from Bleach](bleach-migration.md).

Transforms are applied during construction via the `transforms` keyword argument:

```python
from justhtml import JustHTML

doc = JustHTML("<p>Hello</p>", transforms=[...])
```

## Quick example

```python
from justhtml import JustHTML, Drop, SetAttrs

doc = JustHTML(
    "<p>Hello</p><script>alert(1)</script>",
    transforms=[
        SetAttrs("p", id="greeting"),
        Drop("script"),
    ],
)

# The tree is transformed in memory
print(doc.to_html())

# Output is still safe by default
print(doc.to_html(pretty=False))
```

## Safety model

- Transforms run **once**, right after parsing, and mutate `doc.root`.
- JustHTML is safe-by-default by sanitizing at construction (`JustHTML(..., sanitize=True)`).
- Serialization (`to_html`/`to_text`/`to_markdown`) reads the DOM without sanitizing it. Configure sanitization at construction time.

> **Important:** When `sanitize=True`, JustHTML appends a final `Sanitize(...)` step **only if your transform list does not already include `Sanitize()`**.
>
> This means your transforms usually see the *unsanitized* tree, and sanitization may rewrite it afterwards (for example, stripping unsafe `href`/`src` values).
> If you include `Sanitize()` explicitly, that explicit position becomes the sanitize point and JustHTML does **not** append another implicit final sanitize step. Any transforms after it can reintroduce unsafe content.
> If you want a transform to operate on the sanitized tree, include `Sanitize()` explicitly in your transform list and place later transforms after it:
>
> ```python
> from justhtml import JustHTML, Sanitize, Unwrap
>
> doc = JustHTML(
>     'Hello <a href="javascript:alert(1)">x</a>',
>     transforms=[
>         Sanitize(),
>         Unwrap("a:not([href])"),
>     ],
> )
> print(doc.to_html())
> # => Hello
> ```
>
> If you need both a sanitized intermediate tree and sanitized final output, place `Sanitize()` twice: once where later transforms should see clean DOM, and once again at the end.

Raw output is available by disabling sanitization:

```python
doc = JustHTML("<p>Hello</p><script>alert(1)</script>", fragment=True, sanitize=False)
print(doc.to_html(pretty=False))
# => <p>Hello</p><script>alert(1)</script>
```

Sanitization can remove or rewrite transform results (for example, unsafe tags, event handler attributes, or unsafe URLs in `href`).

## Ordering

Transforms run left-to-right, but JustHTML may **batch compatible transforms** into a single tree walk for performance.

Batching applies transforms in left-to-right order during a single tree walk. The cursor tracks the current position in that walk.
If a transform inserts or moves nodes **before** the current cursor, later transforms in the same walk may not visit those nodes.

To create separate tree walks, use `Stage([...])`. This makes pass boundaries explicit and avoids batching effects between stages. See [Advanced: stages](#advanced-stages).

```python
from justhtml import JustHTML, Drop, SetAttrs

doc = JustHTML(
    "<p>Hello</p>",
    transforms=[
        SetAttrs("p", id="x"),
        Drop("p"),
    ],
)

```

## Advanced: stages

`Stage([...])` groups transforms into separate tree walks. Later stages visit the updated tree, including nodes that earlier stages inserted or moved before the walk cursor. Use stages when later transforms must visit those nodes.

- Stages can be nested; nested stages are flattened.
- If at least one `Stage` is present at the top level, any top-level transforms around it are automatically grouped into implicit stages.

Example: create nodes with an `Edit()` transform, then set their attributes in a separate stage:

```python
from justhtml import Edit, JustHTML, SetAttrs, Stage
from justhtml.dom import Node, Text


def insert_marker(p):
    # Insert a new sibling *before* the current node.
    # Without an explicit stage boundary, later transforms in the same walk
    # may not visit nodes inserted before the current cursor.
    marker = Node("span")
    marker.append_child(Text("NEW "))
    # If this was insert_after, SetAttrs would have seen the node.
    p.parent.insert_before(marker, p)

doc = JustHTML(
    "<p>one</p><p>two</p>",
    fragment=True,
    transforms=[
        # Without Stage, SetAttrs will miss the inserted <span>.
        Edit("p:first-child", insert_marker),
        SetAttrs("span", id="marker"),
    ],
)

# With Stage, the second pass sees the inserted <span>:
doc2 = JustHTML(
    "<p>one</p><p>two</p>",
    fragment=True,
    sanitize=False,
    transforms=[
        Stage([Edit("p:first-child", insert_marker)]),
        Stage([SetAttrs("span", id="marker")]),
    ],
)

print(doc.to_html(pretty=False))
print(doc2.to_html(pretty=False))
```

<!-- justhtml: output -->

```html
<span>NEW </span><p>one</p><p>two</p>
<span id="marker">NEW </span><p>one</p><p>two</p>
```


## Tree shape

Transforms operate on the parsed HTML5 tree, not the original source stream.

This means elements may already be inserted, moved, or normalized according to HTML parsing rules (for example, `<template>` elements end up in `<head>` in a full document).

## Performance

JustHTML **compiles transforms before applying them**:

- CSS selectors are parsed once up front.
- The tree is then walked with the compiled transforms.

Transforms are applied with a single in-place traversal that supports structural edits.

Transforms are optional; omitting `transforms` keeps constructor behavior unchanged.

## Validation

Transform selectors are validated during construction.
Unsupported pseudo-classes and malformed arguments raise `SelectorError` before
any transform runs, even if the document has no matching elements. For example,
`Drop("li:nth-child(bad)")` raises instead of silently keeping every list item.

Selector parsing and matching have resource limits to bound work on complex selectors and large attribute or text values.

If a trusted sanitization pipeline needs higher limits, set `SanitizationPolicy(selector_limits=...)`. Include that policy with `Sanitize(policy=...)` in the transform list. The last enabled `Sanitize(...)` controls the pipeline's selector limits. Without an enabled `Sanitize(...)`, default limits apply.

```python
from justhtml import JustHTML, SanitizationPolicy, Sanitize, SetAttrs
from justhtml.selector import SelectorLimits

policy = SanitizationPolicy(
    allowed_tags={"div"},
    allowed_attributes={"*": {"class", "id"}},
    selector_limits=SelectorLimits(max_length=20_000),
)

doc = JustHTML(
    html,
    fragment=True,
    transforms=[
        SetAttrs(".generated-selector-that-exceeds-the-default", id="x"),
        Sanitize(policy=policy),
    ],
)
```

Only the built-in transform objects are supported.
Unsupported transform objects raise `TypeError`.

## Scope

Selector-based transforms (`SetAttrs`, `Drop`, `Unwrap`, `Empty`, `Edit`) apply only to element nodes.
They never match document containers, text nodes, comments, or doctypes.

`Linkify` is different: it scans **text nodes** and wraps detected URLs/emails in `<a>` elements.
It never touches attributes, existing tags, comments, or doctypes.

## Enabling/disabling transforms

All built-in transforms have an `enabled` flag.

- If `enabled=False`, the transform is skipped at compile time (it does not run and does not affect ordering).
- `Stage([...], enabled=False)` is treated as if it was not present.

## Hooks

All built-in transforms share the same optional keyword parameters:

- `enabled=True`: if false, the transform is skipped at compile time (it does not run and does not affect ordering).
- `callback=None`: a node hook, invoked as `callback(node)` when the transform performs its action for a node.
- `report=None`: a reporting hook, invoked as `report(msg, node=...)` with a human-readable description of what happened.

Some transforms require an additional function argument (for example `Edit(..., func)`), which is documented in their signatures below.

## Built-in transforms

- [`Linkify(...)`](linkify.md): Scan text nodes and convert URLs/emails into `<a>` elements.
- `CollapseWhitespace(skip_tags=(...))`: Collapse whitespace runs in text nodes (html5lib-like).
- `Sanitize(policy=None)`: Sanitize the in-memory tree (reviewable pipeline).
- `PruneEmpty(selector, strip_whitespace=True)`: Recursively drop empty elements.
- `Stage([...])`: Split transforms into explicit passes (advanced).

Core selector transforms:

- `SetAttrs(selector, attributes=None, **attrs)`: Set/overwrite attributes on matching elements.
- `Drop(selector)`: Remove matching nodes.
- `Unwrap(selector)`: Remove the element but keep its children.
- `Escape(selector)`: Escape the element's tags but keep its children.
- `Empty(selector)`: Remove all children of matching elements.
- `Edit(selector, func)`: Run custom logic for matching elements.

Advanced building blocks (useful for policy-driven pipelines):

- `EditDocument(func)`: Run once on the root container.
- `Decide(selector, func)`: Keep/drop/unwrap/empty based on a callback.
- `EditAttrs(selector, func)`: Rewrite attributes based on a callback.
- `DropComments()`: Drop `#comment` nodes.
- `DropDoctype()`: Drop `!doctype` nodes.
- `DropForeignNamespaces()`: Drop elements in foreign namespaces (SVG/MathML).
- `DropAttrs(selector, patterns=())`: Drop attributes matching glob-like patterns.
- `AllowlistAttrs(selector, allowed_attributes=...)`: Keep only allowlisted attributes.
- `DropUrlAttrs(selector, url_policy=...)`: Validate/rewrite/drop URL-valued attributes.
- `AllowStyleAttrs(selector, allowed_css_properties=...)`: Sanitize inline `style` attributes.
- `MergeAttrs(tag, attr=..., tokens=...)`: Merge tokens into a whitespace-delimited attribute.

### `Linkify(...)`

See [`Linkify(...)`](linkify.md) for full documentation and examples.

### `CollapseWhitespace(skip_tags=(...), trim_blocks=True, block_tags=(...), enabled=True, callback=None, report=None)`

Collapses runs of HTML whitespace characters in text nodes to a single space.
By default, it also trims leading and trailing whitespace at the edges of block
containers such as `<p>`, `<div>`, and `<li>`.

Pass `trim_blocks=False` for html5lib-like whitespace filtering without edge
trimming. Use `block_tags=(...)` to define which containers trim their edge
whitespace; `skip_tags` still wins and preserves whitespace inside matching
tags.

By default it skips `<pre>`, `<textarea>`, `<code>`, `<title>`, `<script>`, and `<style>`.

```python
from justhtml import CollapseWhitespace, JustHTML

doc = JustHTML(
    "<p>\n  Hello \n\t world\n</p><pre>a  b</pre>",
    fragment=True,
    transforms=[CollapseWhitespace()],
)

print(doc.to_html(pretty=False))
# => <p>Hello world</p><pre>a  b</pre>
```

### `Sanitize(policy=None, enabled=True, callback=None, report=None)`

Sanitizes the in-memory DOM tree using the same sanitizer as construction-time sanitization.

- This is useful if you want to traverse/modify a clean DOM.
- `Sanitize(...)` runs at its position in the pipeline. If you add transforms after it, be careful not to reintroduce unsafe content.

#### Reviewability (security argument)

`Sanitize(...)` is implemented as an explicit pipeline of smaller, focused transforms (like `DropComments`, `DropAttrs`, `DropUrlAttrs`, …).
Each operation can be reviewed separately when auditing the sanitizer.

The `Sanitize(...)` pipeline follows this ordered set of operations (some may be disabled by policy):

- `Drop("tag1, tag2, ...", callback=..., report=...)`: Drops dangerous content containers like `script`/`style` (drops the *entire* subtree).
- `DropComments(callback=..., report=...)`: Drops comments.
- `DropDoctype(callback=..., report=...)`: Drops doctypes.
- Foreign namespace dropping: equivalent to `DropForeignNamespaces(callback=..., report=...)`; `Sanitize(...)` always drops SVG/MathML and other non-HTML namespace content.
- `Unwrap(":not(allowed_tags)", callback=..., report=...)`: Unwraps disallowed elements (keeps their children) for non-container tags.
- `DropAttrs("*", patterns=("on*", "srcdoc", "*:*"), callback=..., report=...)`: Drops dangerous attributes (`on*`, `srcdoc`, and namespaced attributes like `xlink:href`).
- `AllowlistAttrs("*", allowed_attributes=..., callback=..., report=...)`: Applies tag/attribute allowlists.
- `DropUrlAttrs("*", url_policy=..., callback=..., report=...)`: Validates and rewrites URL-valued attributes (`href`, `src`, `srcset`, …) according to `UrlPolicy`.
- `AllowStyleAttrs("[style]", allowed_css_properties=..., callback=..., report=...)`: Optionally sanitizes inline styles using an allowlist of CSS properties.
- `MergeAttrs("a", attr="rel", tokens=..., callback=..., report=...)`: Optionally enforces `rel` tokens on links.

For policy details, see [Sanitization & Security](sanitization.md).

`PruneEmpty(...)` after `Sanitize(...)` is useful if sanitization removes unsafe children (for example `<script>`) and leaves a now-empty wrapper element.

`CollapseWhitespace(...)` after `Sanitize(...)` is useful if you want an already-sanitized in-memory tree, but still normalize whitespace (similar to `html5lib.filters.whitespace.Filter`).

### `PruneEmpty(selector, strip_whitespace=True, enabled=True, callback=None, report=None)`

Recursively drops elements that are empty after transforms have run.

"Empty" means there are no element children and no text other than HTML whitespace (TAB, LF, FF, CR, and SPACE). Nonbreaking spaces and other Unicode space characters count as content.

Note: HTML void elements (like `img`, `br`, `hr`, …) are never considered empty by `PruneEmpty(...)` and will not be removed by pruning.
If you want to remove “empty images”, use `Drop(...)` (for example `Drop('img:not([src]), img[src=""]')`) and then prune any now-empty wrapper elements.

If you want whitespace-only text nodes to count as content (so `<p> </p>` is kept), pass `strip_whitespace=False`.

`PruneEmpty(...)` runs as a post-order walk over the tree and removes elements that are empty at that point in the transform pipeline.

If you want to prune after all other transforms, put `PruneEmpty(...)` at the end (or immediately before `Sanitize(...)`).

Example: remove empty paragraphs after dropping unwanted tags:

```python
from justhtml import Drop, JustHTML, PruneEmpty

doc = JustHTML(
    "<p></p><p><img></p><p><img src=\"/x\"></p>",
    fragment=True,
    transforms=[
        Drop('img:not([src]), img[src=""]'),
        PruneEmpty("p"),
    ],
)

print(doc.to_html(pretty=False))
```

<!-- justhtml: output -->

```html
<p><img src="/x"></p>
```

### `SetAttrs(selector, enabled=True, callback=None, report=None, attributes=None, **attrs)`

Sets/overwrites attributes on matching elements.

Attribute values are converted to strings.
Passing `None` creates a boolean attribute (serialized in minimized form by default).

`enabled` controls whether the transform runs.

If you need to set an attribute that collides with a keyword-only parameter name (like `enabled`, `callback`, or `report`), use the `attributes=` dict.

```python
SetAttrs("a", rel="nofollow", target="_blank")
SetAttrs("input", disabled=None)
SetAttrs("div", attributes={"enabled": "true"})
```

### `Drop(selector, enabled=True, callback=None, report=None)`

Removes matching elements and their contents.

Optional: pass `callback(node)` / `report(msg, node=...)` to run hooks right before the node is dropped.

`Drop(...)` supports any selector that the JustHTML selector engine supports, including comma-separated selectors and attribute selectors.

Example: remove scripts and styles:

```python
from justhtml import JustHTML, Drop

doc = JustHTML(
    "<p>Hello</p><script>alert(1)</script><style>p{}</style>",
    fragment=True,
    transforms=[Drop("script, style")],
)

print(doc.to_html(pretty=False))
```

<!-- justhtml: output -->

```html
<p>Hello</p>
```

Example: drop elements by class:

```python
from justhtml import JustHTML, Drop

doc = JustHTML(
    '<p>One</p><div class="ad">Buy</div><p>Two</p>',
    fragment=True,
    transforms=[Drop(".ad")],
)

print(doc.to_html(pretty=False))
```

<!-- justhtml: output -->

```html
<p>One</p><p>Two</p>
```

Example: drop only some elements based on attributes:

```python
from justhtml import JustHTML, Drop

doc = JustHTML(
    '<p><img><img src=""><img src="/x"></p>',
    fragment=True,
    transforms=[Drop('img:not([src]), img[src=""]')],
)

print(doc.to_html(pretty=False))
```

<!-- justhtml: output -->

```html
<p><img src="/x"></p>
```

### `Unwrap(selector, enabled=True, callback=None, report=None)`

Removes the element but keeps its children (hoists contents).

Optional: pass `callback(node)` / `report(msg, node=...)` to run hooks right before the node is unwrapped.

```python
Unwrap("span")
Unwrap("div.wrapper")
```

### `Escape(selector, enabled=True, callback=None, report=None)`

Escapes a matching element's start/end tags by turning them into text nodes, but keeps the element's children.

Example:

```python
from justhtml import Escape, JustHTML

doc = JustHTML(
    "<p><x>hi</x></p>",
    fragment=True,
    sanitize=False,
    transforms=[Escape("x")],
)
print(doc.to_html(pretty=False))
# => <p>&lt;x&gt;hi&lt;/x&gt;</p>
```

### `Empty(selector, enabled=True, callback=None, report=None)`

Keeps the element but removes its children.

This also clears `<template>` contents.

Optional: pass `callback(node)` / `report(msg, node=...)` to run hooks when a node is emptied.

```python
Empty("pre")
Empty("template")
```

### `Edit(selector, func, enabled=True, callback=None, report=None)`

Runs your `func(node)` callback for each matching element.

Optional: pass `callback(node)` / `report(msg, node=...)` to run hooks when the transform is applied.

## Advanced transform building blocks

These are lower-level transforms that are primarily useful for building policy-driven pipelines (including the built-in `Sanitize(...)` pipeline).

### `EditDocument(func, enabled=True, callback=None, report=None)`

Runs `func(root)` exactly once with the document root (`#document` or `#document-fragment`).

Use this for transforms that need access to the root container node (which selector-based transforms do not visit).

### `Decide(selector, func, enabled=True, callback=None, report=None)`

General-purpose structural transform.

- For a normal selector (not `"*"`), the callback is invoked only for matching element/template nodes.
- For selector `"*"`, the callback is invoked for every node type (including text/comment/doctype and document containers).

The callback must return one of:

- `Decide.KEEP`: keep node
- `Decide.DROP`: drop node
- `Decide.UNWRAP`: remove node but keep its children (and template contents)
- `Decide.EMPTY`: keep node but remove its children (and template contents)

### `EditAttrs(selector, func, enabled=True, callback=None, report=None)`

Rewrite element attributes using a callback.

- Return `None` to leave attributes unchanged.
- Return a `dict[str, str | None]` to replace the node’s attributes.

### `DropComments(enabled=True, callback=None, report=None)`

Drops comment nodes (`#comment`).

### `DropDoctype(enabled=True, callback=None, report=None)`

Drops doctype nodes (`!doctype`).

### `DropForeignNamespaces(enabled=True, callback=None, report=None)`

Drops elements in non-HTML namespaces (for example SVG/MathML).

This is useful for custom transform pipelines that want HTML-only output without applying the full `Sanitize(...)` operation.

If provided, `callback(node)` / `report(msg, node=...)` is called when a foreign element is dropped.

### `DropAttrs(selector, patterns=(), enabled=True, callback=None, report=None)`

Drops attributes whose names match patterns like `"on*"` or `"*:*"`.

Patterns support `*` and `?` wildcards.
If provided, `callback(node)` / `report(msg, node=...)` is called for each dropped attribute.

### `AllowlistAttrs(selector, allowed_attributes=..., enabled=True, callback=None, report=None)`

Keeps only allowlisted attributes.

`allowed_attributes` is a mapping like:

- `{"*": {"id", "class"}, "a": {"href", "rel"}}`
- `{"p": {"id": {Regex(r"note-[0-9]+")}, "dir": {"ltr", "rtl"}}}`

The mapping form restricts whole attribute values using literal strings and
`Regex(...)` rules, with the same [attribute value semantics](html-cleaning.md#restrict-attribute-values)
as `SanitizationPolicy`. `AllowlistAttrs` alone does not validate URLs or CSS;
use `Sanitize` for the complete sanitizer pipeline.

If provided, `callback(node)` / `report(msg, node=...)` is called when an attribute is dropped for not being allowlisted.

### `DropUrlAttrs(selector, url_policy=..., enabled=True, callback=None, report=None)`

Validates and rewrites/drops URL-valued attributes (`href`, `src`, `srcset`, …) according to a `UrlPolicy`.

If provided, `callback(node)` / `report(msg, node=...)` is called when a URL is dropped.

### `AllowStyleAttrs(selector, allowed_css_properties=..., enabled=True, callback=None, report=None)`

Sanitizes inline `style` attributes using an allowlist of CSS properties.
`allowed_css_properties` accepts the same collection or mapping of literal and
`Regex(...)` value rules as `SanitizationPolicy`; see [CSS value rules](html-cleaning.md#restrict-css-values).

If provided, `callback(node)` / `report(msg, node=...)` is called when a `style` attribute is dropped.

### `MergeAttrs(tag, attr=..., tokens=..., enabled=True, callback=None, report=None)`

Merges tokens into a whitespace-delimited attribute without removing existing tokens.

This is used by the sanitizer to enforce `rel` tokens on links (e.g. `noopener`).

`Edit` is useful for transformations that don’t fit the built-ins, such as removing attributes, rewriting URLs, or conditionally dropping nodes.

```python
from justhtml import JustHTML, Edit


def strip_tracking_params(a):
    href = a.attrs.get("href")
    if href:
        a.attrs["href"] = href.split("?", 1)[0]


doc = JustHTML(
    "<a href=\"https://e.com/?utm_source=x\">x</a>",
    transforms=[Edit("a", strip_tracking_params)],
)
```

Removing attributes is typically done via `Edit`:

```python
from justhtml import JustHTML, Edit


def drop_inline_handlers(node):
    node.attrs.pop("onclick", None)
    node.attrs.pop("onload", None)


doc = JustHTML("<a onclick=\"x()\">x</a>", transforms=[Edit("a", drop_inline_handlers)])
```

## Recipes

### Add `rel` to all links

```python
from justhtml import JustHTML, SetAttrs

doc = JustHTML(
    "<p><a href=\"https://example.com\">Example</a></p>",
    transforms=[
        SetAttrs("a", rel="nofollow noreferrer"),
    ],
)
```

### Strip elements but keep their text

```python
from justhtml import JustHTML, Unwrap

doc = JustHTML(
    "<p>Hello <span class=\"x\">world</span></p>",
    transforms=[Unwrap("span.x")],
)
```

### Drop unsafe elements early, while still keeping safe-by-default sanitization

```python
from justhtml import JustHTML, Drop

doc = JustHTML(
    "<p>ok</p><script>alert(1)</script>",
    transforms=[Drop("script")],
)
print(doc.to_html(pretty=False))
```

## Acknowledgements

JustHTML's Linkify behavior is validated against the upstream `linkify-it` fixture suite (MIT licensed).

- Fixtures: `tests/linkify-it/fixtures/`
- License: `tests/linkify-it/LICENSE.txt`
