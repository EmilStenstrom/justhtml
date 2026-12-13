"""HTML serialization utilities for JustHTML DOM nodes."""

# ruff: noqa: PERF401

from __future__ import annotations

import re
from enum import Enum
from functools import lru_cache, partial
from typing import TYPE_CHECKING, Any
from urllib.parse import quote as url_quote

from justhtml.core.constants import (
    FOREIGN_ATTRIBUTE_ADJUSTMENTS,
    HTML_FORMATTING_SPACE_CHARACTERS,
    HTML_SPACE_CHARACTERS,
    SPECIAL_ELEMENTS,
    VOID_ELEMENTS,
    WHITESPACE_PRESERVING_ELEMENTS,
)
from justhtml.core.rawtext import neutralize_rawtext_end_tag_sequences
from justhtml.core.text import unicode_scalar_text
from justhtml.core.whitespace import split_html_whitespace

if TYPE_CHECKING:
    from collections.abc import Collection

    from justhtml.dom import NodeType

# Matches characters that prevent an attribute value from being unquoted.
# Note: This matches the logic of the previous loop-based implementation.
# It checks for space characters, quotes, equals sign, and greater-than.
_UNQUOTED_ATTR_VALUE_INVALID = re.compile(r'[ \t\n\f\r"\'=>]')
_FORMATTING_WHITESPACE_RE = re.compile(r"[\t\n\f\r]")
_LITERAL_TEXT_SERIALIZATION_ELEMENTS = frozenset(
    {"iframe", "noembed", "noframes", "plaintext", "script", "style", "xmp"}
)
_NEUTRALIZED_RAWTEXT_ELEMENTS = _LITERAL_TEXT_SERIALIZATION_ELEMENTS - {"plaintext"}
_SERIALIZABLE_TAG_NAME_RE = re.compile(r"[A-Za-z][^\t\n\f\r />]*")
_SERIALIZABLE_ATTR_NAME_RE = re.compile(r"[^\t\n\f\r />=]+")
# Keep both the entry count and retained key sizes bounded.
_MAX_CACHED_NAME_LENGTH = 128
_BOOLEAN_ATTRIBUTES = {
    "*": frozenset({"autofocus", "headingreset", "inert", "itemscope"}),
    "audio": frozenset({"autoplay", "controls", "loop", "muted"}),
    "button": frozenset({"disabled", "formnovalidate"}),
    "details": frozenset({"open"}),
    "dialog": frozenset({"open"}),
    "fieldset": frozenset({"disabled"}),
    "form": frozenset({"novalidate"}),
    "iframe": frozenset({"allowfullscreen"}),
    "img": frozenset({"controls", "ismap"}),
    "input": frozenset({"alpha", "checked", "disabled", "formnovalidate", "multiple", "readonly", "required"}),
    "link": frozenset({"disabled"}),
    "ol": frozenset({"reversed"}),
    "optgroup": frozenset({"disabled"}),
    "option": frozenset({"disabled", "selected"}),
    "script": frozenset({"async", "defer", "nomodule"}),
    "select": frozenset({"disabled", "multiple", "required"}),
    "template": frozenset(
        {
            "shadowrootclonable",
            "shadowrootcustomelementregistry",
            "shadowrootdelegatesfocus",
            "shadowrootserializable",
        }
    ),
    "textarea": frozenset({"disabled", "readonly", "required"}),
    "track": frozenset({"default"}),
    "video": frozenset({"autoplay", "controls", "loop", "muted", "playsinline"}),
}


class HTMLContext(str, Enum):
    HTML = "html"
    # Serialize node to HTML markup, then JS-string escape the resulting HTML.
    # Use this when embedding HTML markup into a JavaScript string literal.
    JS_STRING = "js_string"
    # Serialize node to HTML markup, then escape it for a quoted HTML attribute value.
    # This is useful for attributes that are later parsed as HTML (e.g. iframe[srcdoc]).
    HTML_ATTR_VALUE = "html_attr_value"
    # Serialize node to text, then percent-encode it.
    # Use this for URL attributes like href or src.
    URL = "url"


def _escape_html_chars(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _escape_text(text: str | None) -> str:
    if not text:
        return ""
    if "&" not in text and "<" not in text and ">" not in text:
        return text
    # Minimal, but matches html5lib serializer expectations in core cases.
    return _escape_html_chars(text)


def _validate_serializable_name(name: str, pattern: re.Pattern[str], kind: str) -> str:
    if not pattern.fullmatch(name):
        raise ValueError(f"Unsafe {kind} name for serialization: {name!r}")
    return name


@lru_cache(maxsize=4096)
def _validate_short_tag_name(name: str) -> str:
    return _validate_serializable_name(name, _SERIALIZABLE_TAG_NAME_RE, "element")


@lru_cache(maxsize=8192)
def _validate_short_attr_name(name: str) -> str:
    return _validate_serializable_name(name, _SERIALIZABLE_ATTR_NAME_RE, "attribute")


def _validate_serializable_tag_name(name: str) -> str:
    if len(name) <= _MAX_CACHED_NAME_LENGTH:
        return _validate_short_tag_name(name)
    return _validate_serializable_name(name, _SERIALIZABLE_TAG_NAME_RE, "element")


def _validate_serializable_attr_name(name: str) -> str:
    if len(name) <= _MAX_CACHED_NAME_LENGTH:
        return _validate_short_attr_name(name)
    return _validate_serializable_name(name, _SERIALIZABLE_ATTR_NAME_RE, "attribute")


def _safe_doctype_name(name: str) -> str:
    if not name:
        return ""
    if not _SERIALIZABLE_TAG_NAME_RE.fullmatch(name):
        return ""
    return name


def _serialize_comment_data(data: str | None) -> str:
    if not data:
        return ""

    out = data
    while "--" in out:
        out = out.replace("--", "- -")

    if out.startswith((">", "->")):
        out = " " + out

    if out.endswith("<!-"):
        out += " "

    if out.endswith("-"):
        out += " "

    return out


def _neutralize_rawtext_end_tag_sequences(text: str, tag_name: str) -> str:
    return neutralize_rawtext_end_tag_sequences(text, tag_name)[0]


def _serialize_pi_data(data: str | None) -> str:
    if not data:
        return ""
    # A browser parses "<?...>" as a bogus comment that terminates at the first
    # ">". The data cannot be entity-escaped in this context, so any interior
    # ">" would close the token early and let following markup execute. Replace
    # them so the whole processing instruction stays contained.
    if ">" in data:
        return data.replace(">", " ")
    return data


def _serialize_text_for_parent(text: str | None, parent: Any) -> str:
    if not text:
        return ""
    if parent is not None and parent.namespace == "html":
        parent_name = parent.name
        normalized_parent_name = parent_name if parent_name.islower() else parent_name.lower()
        if normalized_parent_name in _LITERAL_TEXT_SERIALIZATION_ELEMENTS:
            if normalized_parent_name == "plaintext":
                return text
            return _neutralize_rawtext_end_tag_sequences(text, normalized_parent_name)
    return _escape_text(text)


def _escape_js_string(value: str, *, quote: str = '"') -> str:
    if quote not in {'"', "'"}:
        raise ValueError("quote must be ' or \"")

    if not value:
        return ""

    out: list[str] = []
    for ch in value:
        if ch == "\\":
            out.append("\\\\")
        elif ch == quote:
            out.append("\\" + quote)
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif ch == "\b":
            out.append("\\b")
        elif ch == "\f":
            out.append("\\f")
        elif ch == "<":
            out.append("\\u003c")
        elif ch == ">":
            out.append("\\u003e")
        elif ch == "\u2028":
            out.append("\\u2028")
        elif ch == "\u2029":
            out.append("\\u2029")
        elif "\ud800" <= ch <= "\udfff":
            # Keep the JavaScript code unit without emitting non-UTF-8 source.
            out.append(f"\\u{ord(ch):04x}")
        else:
            out.append(ch)
    return "".join(out)


def _escape_url_value(value: str) -> str:
    if not value:
        return ""
    # Preserve common URL separators while percent-encoding other characters.
    # "&" is kept literal to preserve multi-parameter query strings and real
    # URL semantics for non-HTML consumers (e.g. a JS string assigned to
    # location.href). Callers embedding the result directly into an HTML
    # attribute must still HTML-escape it, same as any other attribute value;
    # see _escape_url_value_for_html_attr for that case.
    return url_quote(unicode_scalar_text(value), safe="/:@?&=#+-._~")


def _escape_url_value_for_html_attr(value: str) -> str:
    """Percent-encode a URL value for direct embedding in an HTML attribute.

    Unlike `_escape_url_value`, this also HTML-escapes any literal "&" left by
    percent-encoding, so it can't combine with adjacent text to form an
    unintended character reference when the attribute is parsed (e.g. a
    legacy no-semicolon named entity such as "&amp;shy..."). "a=1&amp;b=2" is
    also the spec-correct way to write a multi-parameter URL inside an HTML
    attribute, so this doesn't change how the URL is interpreted.
    """
    return _escape_url_value(value).replace("&", "&amp;")


def _choose_attr_quote(value: str | None, forced_quote_char: str | None = None) -> str:
    if forced_quote_char in {'"', "'"}:
        return forced_quote_char
    if value is None:
        return '"'
    # value is assumed to be a string
    if '"' in value and "'" not in value:
        return "'"
    return '"'


def _escape_attr_value(value: str | None, quote_char: str) -> str:
    if value is None:
        return ""
    if "&" not in value and "<" not in value and ">" not in value and quote_char not in value:
        return value
    escaped = _escape_html_chars(value)
    if quote_char == '"':
        return escaped.replace('"', "&quot;")
    return escaped.replace("'", "&#39;")


def _can_unquote_attr_value(value: str | None) -> bool:
    if value is None:
        return False
    # Optimization: use regex instead of loop
    return not _UNQUOTED_ATTR_VALUE_INVALID.search(value)


def _serialize_doctype(node: Any) -> str:
    doctype = node.data
    name = "html"
    public_id = None
    system_id = None

    if isinstance(doctype, str):
        name = doctype
    elif doctype is not None:
        name = doctype.name or ""
        public_id = doctype.public_id
        system_id = doctype.system_id

    name = _safe_doctype_name(name)

    parts: list[str] = ["<!DOCTYPE"]
    if name:
        parts.extend((" ", name))

    if public_id is not None:
        parts.extend((' PUBLIC "', _escape_attr_value(public_id, '"'), '"'))
        if system_id is not None:
            parts.extend((' "', _escape_attr_value(system_id, '"'), '"'))
    elif system_id is not None:
        parts.extend((' SYSTEM "', _escape_attr_value(system_id, '"'), '"'))

    parts.append(">")
    return "".join(parts)


def serialize_start_tag(
    name: str,
    attrs: dict[str, str | None] | None,
    *,
    quote_attr_values: bool = True,
    minimize_boolean_attributes: bool = True,
    quote_char: str | None = None,
    use_trailing_solidus: bool = False,
    is_void: bool = False,
    namespace: str | None = "html",
    value_translation: dict[int, str] | None = None,
) -> str:
    name = _validate_serializable_tag_name(name)
    if not attrs:
        return f"<{name} />" if use_trailing_solidus and is_void else f"<{name}>"

    parts: list[str] = ["<", name]
    parts_extend = parts.extend
    for raw_key, value in attrs.items():
        key = _validate_serializable_attr_name(raw_key)
        if minimize_boolean_attributes:
            if value is None or value == "":
                parts_extend((" ", key))
                continue
            if namespace in {None, "html"}:
                key_lower = key.lower()
                boolean_attrs = _BOOLEAN_ATTRIBUTES.get(name.lower(), ())
                if (
                    (key_lower in _BOOLEAN_ATTRIBUTES["*"] or key_lower in boolean_attrs)
                    and value.isascii()
                    and value.lower() == key_lower
                ):
                    parts_extend((" ", key))
                    continue

        if value is None or value == "":
            parts_extend((" ", key, '=""'))
            continue

        if value_translation is None and not quote_attr_values and _can_unquote_attr_value(value):
            escaped = value.replace("&", "&amp;").replace("<", "&lt;")
            parts_extend((" ", key, "=", escaped))
            continue

        quote = _choose_attr_quote(value, quote_char)
        escaped = _escape_attr_value(value, quote)
        if value_translation is not None:
            escaped = escaped.translate(value_translation)
        parts_extend((" ", key, "=", quote, escaped, quote))

    if use_trailing_solidus and is_void:
        parts.append(" />")
    else:
        parts.append(">")
    return "".join(parts)


def serialize_end_tag(name: str) -> str:
    name = _validate_serializable_tag_name(name)
    return f"</{name}>"


def _node_to_html_compact(
    node: Any,
    *,
    omit_tags: frozenset[str] = frozenset(),
    value_translation: dict[int, str] | None = None,
) -> str:
    """Serialize a node subtree to compact HTML (no newlines/indentation).

    This is a hot path for `to_html(..., pretty=False)`, so it is implemented
    iteratively to avoid recursion overhead and per-node list allocations.
    """

    parts: list[str] = []
    append = parts.append
    stack: list[Any] = [node]
    _end = object()
    _rawtext_end = object()
    in_rawtext = False
    stack_append = stack.append
    stack_pop = stack.pop

    void_elements = VOID_ELEMENTS
    serialize_text = _serialize_text_for_parent
    serialize_start_tag_ = (
        serialize_start_tag
        if value_translation is None
        else partial(serialize_start_tag, value_translation=value_translation)
    )

    while stack:
        item = stack_pop()
        if type(item) is tuple:
            if item[0] is _end:
                append("</" + item[1] + ">")
            else:
                _, start, rawtext_tag = item
                content = "".join(parts[start:])
                parts[start:] = [_neutralize_rawtext_end_tag_sequences(content, rawtext_tag)]
                in_rawtext = False
            continue

        name: str = item.name

        if omit_tags and name.lower() in omit_tags:
            continue

        if name == "#text":
            data = item.data
            if data:
                parent = item.parent
                serialized = serialize_text(data, parent)
                append(serialized if value_translation is None else serialized.translate(value_translation))
            continue

        if name == "#comment":
            append(f"<!--{_serialize_comment_data(item.data)}-->")
            continue

        if name == "#processing-instruction":
            append(f"<?{_serialize_pi_data(item.data)}?>")
            continue

        if name == "!doctype":
            append(_serialize_doctype(item))
            continue

        if name == "#document" or name == "#document-fragment":
            doc_children = item.children
            if doc_children:
                for child in reversed(doc_children):
                    if child is not None:  # pragma: no branch
                        stack_append(child)
            continue

        # Element node.
        append(serialize_start_tag_(name, item.attrs, namespace=item.namespace))

        if name in void_elements:
            continue

        # Template special handling: HTML templates store contents in `template_content`.
        children: list[Any] = item.children
        if name == "template":
            tc = item.template_content
            ns = item.namespace
            if tc is not None and (ns is None or ns == "html"):
                children = tc.children

        # Push an end-tag marker, then children in reverse so they serialize
        # left-to-right.
        stack_append((_end, name))
        if children:
            if (
                not in_rawtext
                and item.namespace == "html"
                and (rawtext_tag := name.lower()) in _NEUTRALIZED_RAWTEXT_ELEMENTS
            ):
                # Check the emitted content as one unit. Individual children
                # may each contain only part of a raw-text closing tag.
                stack_append((_rawtext_end, len(parts), rawtext_tag))
                in_rawtext = True
            for child in reversed(children):
                if child is not None:  # pragma: no branch
                    stack_append(child)

    return "".join(parts)


def to_html(
    node: NodeType,
    indent: int = 0,
    indent_size: int = 2,
    *,
    pretty: bool = True,
    context: HTMLContext | None = None,
    quote: str = '"',
) -> str:
    """Convert node to HTML string."""
    if pretty:
        html = _node_to_html(node, indent, indent_size, in_pre=False)
    else:
        html = _node_to_html_compact(node)

    if context is None:
        context = HTMLContext.HTML

    if not isinstance(context, HTMLContext):
        raise TypeError(f"Unknown serialization context: {context}")

    if context == HTMLContext.HTML:
        return html

    if context == HTMLContext.JS_STRING:
        return _escape_js_string(html, quote=quote)

    if context == HTMLContext.HTML_ATTR_VALUE:
        if quote not in {'"', "'"}:
            raise ValueError("quote must be ' or \"")
        return _escape_attr_value(html, quote)

    if context == HTMLContext.URL:
        # For URL context, we assume the node content is the URL.
        # We strip surrounding whitespace and percent-encode.

        # First get text content (URLs shouldn't have markup)
        text = node.to_text()
        return _escape_url_value_for_html_attr(text.strip(HTML_SPACE_CHARACTERS))

    raise TypeError(f"Unknown serialization context: {context}")  # pragma: no cover


def _collapse_html_whitespace(text: str) -> str:
    """Collapse HTML whitespace runs to a single space and trim edges.

    This matches how HTML rendering treats most whitespace in text nodes, and is
    used only for pretty-printing in non-preformatted contexts.
    """
    if not text:
        return ""

    return " ".join(split_html_whitespace(text))


def _normalize_formatting_whitespace(
    text: str,
    *,
    preserve_leading: bool = False,
    preserve_trailing: bool = False,
) -> str:
    """Normalize formatting whitespace within a text node.

    Converts newlines/tabs/CR/FF to regular spaces and collapses runs that
    include such formatting whitespace to a single space.

    Pure space runs are preserved as-is (so existing double-spaces remain).
    """
    if not text:
        return ""

    if not _FORMATTING_WHITESPACE_RE.search(text):
        return text

    starts_with_formatting = text[0] in HTML_FORMATTING_SPACE_CHARACTERS
    ends_with_formatting = text[-1] in HTML_FORMATTING_SPACE_CHARACTERS

    out: list[str] = []
    in_ws = False
    saw_formatting_ws = False

    for ch in text:
        if ch == " ":
            if in_ws:
                # Only collapse if this whitespace run included formatting whitespace.
                if saw_formatting_ws:
                    continue
                out.append(" ")
                continue
            in_ws = True
            saw_formatting_ws = False
            out.append(" ")
            continue

        if ch in HTML_FORMATTING_SPACE_CHARACTERS:
            if in_ws:
                saw_formatting_ws = True
                continue
            in_ws = True
            saw_formatting_ws = True
            out.append(" ")
            continue

        in_ws = False
        saw_formatting_ws = False
        out.append(ch)

    normalized = "".join(out)
    if starts_with_formatting and normalized.startswith(" ") and not preserve_leading:
        normalized = normalized[1:]
    if ends_with_formatting and normalized.endswith(" ") and not preserve_trailing:
        normalized = normalized[:-1]
    return normalized


def _is_whitespace_text_node(node: Any) -> bool:
    return node.name == "#text" and (node.data or "").strip(HTML_SPACE_CHARACTERS) == ""


_NON_ELEMENT_NODE_NAMES = {"#text", "#comment", "!doctype"}

#: How many nodes a single subtree may be walked directly before the answer is
#: folded for every node beneath it instead. Nearly every subtree in a real
#: document settles well inside this, and a block usually turns up in the first
#: few nodes; only the large ones are worth memoizing.
_BLOCK_SCAN_BUDGET = 48


class _BlockMemo:
    """Per-serialization-run record of which subtrees hold a block element.

    Pretty-printing asks this of a node and then of each of its ancestors, so a
    direct walk re-visits everything beneath it once per ancestor -- quadratic
    in depth. One memo per run keeps the total work proportional to the tree.
    """

    __slots__ = ("layout", "special")

    def __init__(self) -> None:
        self.special: dict[Any, bool] = {}
        self.layout: dict[Any, bool] = {}


def _fill_block_descendants(root: Any, blocks: Collection[str], memo: dict[Any, bool]) -> bool:
    """Record, for `root` and every element beneath it, whether it holds a block.

    The fold is post-order, so a node's answer is composed from answers already
    recorded for its children rather than from another traversal. `root` is only
    reached with children present; the caller below guards that.
    """
    stack: list[tuple[Any, bool]] = [(root, False)]
    while stack:
        node, expanded = stack.pop()
        if expanded:
            result = False
            for child in node.children:
                if child is None:
                    continue
                if child.name in blocks or memo.get(child, False):
                    result = True
                    break
            memo[node] = result
            continue
        # Only nodes with children are ever pushed, and a tree reaches each of
        # them once, so neither an empty node nor a repeat needs handling here.
        stack.append((node, True))
        for child in node.children:
            if child is None or child.name in _NON_ELEMENT_NODE_NAMES:
                continue
            if child.children:
                stack.append((child, False))
    return memo[root]


def _has_block_descendant(node: Any, blocks: Collection[str], memo: dict[Any, bool] | None) -> bool:
    try:
        children = node.children
    except AttributeError:
        return False
    if not children:
        return False
    cache = memo if memo is not None else {}
    cached = cache.get(node)
    if cached is not None:
        return cached

    # Answer small subtrees directly and record only this node, which is cheaper
    # than folding a result for every descendant.
    stack: list[Any] = list(children)
    budget = _BLOCK_SCAN_BUDGET
    while stack and budget:
        child = stack.pop()
        if child is None:
            continue
        budget -= 1
        child_name = child.name
        if child_name in blocks:
            cache[node] = True
            return True
        if child_name in _NON_ELEMENT_NODE_NAMES:
            continue
        grand_children = child.children
        if grand_children:
            stack.extend(grand_children)
    if not stack:
        cache[node] = False
        return False
    # Too large to settle cheaply, and an ancestor is likely to ask about the
    # same nodes next. Fold an answer for all of them so that walk happens once.
    return _fill_block_descendants(node, blocks, cache)


def _is_blocky_element(node: Any, memo: _BlockMemo | None = None) -> bool:
    # Treat elements as block-ish if they are block-level *or* contain any block-level
    # descendants. This keeps pretty-printing readable for constructs like <a><div>...</div></a>.
    try:
        name = node.name
    except AttributeError:
        return False
    if name in _NON_ELEMENT_NODE_NAMES:
        return False
    if name in SPECIAL_ELEMENTS:
        return True
    return _has_block_descendant(node, SPECIAL_ELEMENTS, None if memo is None else memo.special)


_LAYOUT_BLOCK_ELEMENTS = {
    "address",
    "article",
    "aside",
    "blockquote",
    "body",
    "caption",
    "center",
    "dd",
    "details",
    "dialog",
    "dir",
    "div",
    "dl",
    "dt",
    "fieldset",
    "figcaption",
    "figure",
    "footer",
    "form",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "header",
    "hgroup",
    "hr",
    "html",
    "iframe",
    "li",
    "listing",
    "main",
    "marquee",
    "menu",
    "nav",
    "noframes",
    "noscript",
    "ol",
    "p",
    "plaintext",
    "pre",
    "search",
    "section",
    "summary",
    "table",
    "tbody",
    "td",
    "tfoot",
    "th",
    "thead",
    "tr",
    "ul",
}


_FORMAT_SEP = object()


def _is_layout_blocky_element(node: Any, memo: _BlockMemo | None = None) -> bool:
    # Similar to _is_blocky_element(), but limited to actual layout blocks.
    # This avoids turning inline-ish "special" elements like <script> into
    # multiline pretty-print breaks in contexts like <p>.
    try:
        name = node.name
    except AttributeError:
        return False
    if name in _NON_ELEMENT_NODE_NAMES:
        return False
    if name in _LAYOUT_BLOCK_ELEMENTS:
        return True
    return _has_block_descendant(node, _LAYOUT_BLOCK_ELEMENTS, None if memo is None else memo.layout)


def _pretty_renders_nonempty(node: Any, *, in_pre: bool) -> bool:
    stack: list[tuple[Any, bool]] = [(node, in_pre)]

    while stack:
        current, current_in_pre = stack.pop()
        name = current.name
        if name == "#text":
            data = current.data or ""
            if data if current_in_pre else data.strip(HTML_SPACE_CHARACTERS):
                return True
            continue

        if name in {"#comment", "!doctype"}:
            return True

        if name in {"#document", "#document-fragment"}:
            for child in reversed(current.children or []):
                stack.append((child, current_in_pre))
            continue

        return True

    return False


def _is_formatting_whitespace_text(data: str) -> bool:
    # Formatting whitespace is something users typically don't intend to preserve
    # exactly (e.g. newlines/indentation, or large runs of spaces).
    if not data:
        return False
    if "\n" in data or "\r" in data or "\t" in data or "\f" in data:
        return True
    return len(data) > 2


def _should_pretty_indent_children(children: list[Any], memo: _BlockMemo | None = None) -> bool:
    for child in children:
        if child is None:
            continue
        name = child.name
        if name == "#comment":
            return False
        if name == "#text" and (child.data or "").strip(HTML_SPACE_CHARACTERS):
            return False

    element_children: list[Any] = [
        child for child in children if child is not None and child.name not in {"#text", "#comment"}
    ]
    if not element_children:
        return True
    if len(element_children) == 1:
        only_child = element_children[0]
        if _is_blocky_element(only_child, memo):
            return True
        return False

    # Safe indentation rule: only insert inter-element whitespace when we won't
    # be placing it between two adjacent inline/phrasing elements.
    prev_is_blocky = _is_blocky_element(element_children[0], memo)
    for child in element_children[1:]:
        current_is_blocky = _is_blocky_element(child, memo)
        if not prev_is_blocky and not current_is_blocky:
            return False
        prev_is_blocky = current_is_blocky
    return True


_HTML_FRAGMENT = str | tuple["_HTML_FRAGMENT", ...]
_MAX_PRETTY_INDENT_DEPTH = 64


def _pretty_indent(depth: int, indent_size: int) -> str:
    """Return bounded indentation so deep untrusted trees cannot amplify output."""
    return " " * (min(depth, _MAX_PRETTY_INDENT_DEPTH) * indent_size)


def _join_html_fragments(parts: list[_HTML_FRAGMENT], separator: str = "") -> _HTML_FRAGMENT:
    """Join fragments without repeatedly copying nested serialized output."""
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    if not separator:
        return tuple(parts)
    joined: list[_HTML_FRAGMENT] = []
    for index, part in enumerate(parts):
        if index:
            joined.append(separator)
        joined.append(part)
    return tuple(joined)


def _html_fragment_is_nonempty(fragment: _HTML_FRAGMENT) -> bool:
    if isinstance(fragment, str):
        return bool(fragment)
    return any(_html_fragment_is_nonempty(part) for part in fragment)


def _html_fragment_to_string(fragment: _HTML_FRAGMENT) -> str:
    parts: list[str] = []
    stack: list[_HTML_FRAGMENT] = [fragment]
    while stack:
        current = stack.pop()
        if isinstance(current, str):
            parts.append(current)
        else:
            stack.extend(reversed(current))
    return "".join(parts)


def _node_to_html(node: Any, indent: int = 0, indent_size: int = 2, *, in_pre: bool) -> str:
    """Helper to convert a node to HTML using an explicit stack."""
    memo = _BlockMemo()
    tasks: list[Any] = [("visit", node, indent, in_pre)]
    results: list[_HTML_FRAGMENT] = []

    while tasks:
        task = tasks.pop()
        kind = task[0]

        if kind == "visit":
            current, current_indent, current_in_pre = task[1], task[2], task[3]
            name: str = current.name

            if name == "#document":
                child_specs = [(child, current_indent, False) for child in current.children if child is not None]
                tasks.append(("collect_join", "\n", False, child_specs, 0, []))
                continue

            prefix = _pretty_indent(current_indent, indent_size) if not current_in_pre else ""
            content_pre = current_in_pre or name in WHITESPACE_PRESERVING_ELEMENTS
            newline = "\n" if not content_pre else ""

            if name == "#text":
                text: str | None = current.data
                parent = current.parent
                if not current_in_pre:
                    text = text.strip(HTML_SPACE_CHARACTERS) if text else ""
                    results.append(f"{prefix}{_serialize_text_for_parent(text, parent)}" if text else "")
                else:
                    results.append(_serialize_text_for_parent(text, parent))
                continue

            if name == "#comment":
                results.append(f"{prefix}<!--{_serialize_comment_data(current.data)}-->")
                continue

            if name == "#processing-instruction":
                results.append(f"{prefix}<?{_serialize_pi_data(current.data)}?>")
                continue

            if name == "!doctype":
                results.append(f"{prefix}{_serialize_doctype(current)}")
                continue

            if name == "#document-fragment":
                child_specs = [
                    (child, current_indent, current_in_pre) for child in current.children if child is not None
                ]
                tasks.append(("collect_join", newline, True, child_specs, 0, []))
                continue

            open_tag = serialize_start_tag(name, current.attrs, namespace=current.namespace)

            if name in VOID_ELEMENTS:
                results.append(f"{prefix}{open_tag}")
                continue

            close_tag = f"</{name}>"

            children: list[Any] = (
                current.template_content.children
                if name == "template" and current.namespace in {None, "html"} and current.template_content is not None
                else current.children
            )

            if not children:
                results.append(f"{prefix}{open_tag}{close_tag}")
                continue

            if current.namespace == "html" and name.lower() in _NEUTRALIZED_RAWTEXT_ELEMENTS:
                results.append(prefix + _node_to_html_compact(current))
                continue

            if not content_pre:
                all_text = True
                for child in children:
                    if child is None:
                        continue
                    if child.name != "#text":
                        all_text = False
                        break
                if all_text:
                    text_content = (
                        children[0].data or ""
                        if len(children) == 1 and children[0] is not None
                        else "".join(child.data or "" for child in children if child is not None)
                    )
                    text_content = _collapse_html_whitespace(text_content)
                    results.append(f"{prefix}{open_tag}{_serialize_text_for_parent(text_content, current)}{close_tag}")
                    continue

            if content_pre:
                child_specs = [(child, current_indent + 1, True) for child in children if child is not None]
                tasks.append(("collect_wrap_join", prefix, open_tag, close_tag, "", child_specs, 0, []))
                continue

            if name in SPECIAL_ELEMENTS:
                can_indent = True
                for child in children:
                    if child is None:
                        continue
                    if child.name == "#text" and (child.data or "").strip(HTML_SPACE_CHARACTERS):
                        can_indent = False
                        break

                visible_children = [
                    child
                    for child in children
                    if child is not None
                    and not _is_whitespace_text_node(child)
                    and _pretty_renders_nonempty(child, in_pre=content_pre)
                ]
                if can_indent and visible_children:
                    child_specs = [(child, current_indent + 1, False) for child in visible_children]
                    line_templates = [("", [("child", idx)], False) for idx in range(len(child_specs))]
                    tasks.append(
                        ("collect_wrap_lines", prefix, open_tag, close_tag, line_templates, True, child_specs, 0, [])
                    )
                    continue

                has_comment = any(child is not None and child.name == "#comment" for child in children)
                if not has_comment:
                    non_none_children = [child for child in children if child is not None]
                    has_separator = False
                    for child in non_none_children[1:-1]:
                        if child.name != "#text":
                            continue
                        data = child.data or ""
                        if data.strip(HTML_SPACE_CHARACTERS) == "" and _is_formatting_whitespace_text(data):
                            has_separator = True
                            break

                    if has_separator:
                        items: list[Any] = []
                        last_was_sep = False
                        for child in non_none_children:
                            if child.name == "#text":
                                data = child.data or ""
                                if data.strip(HTML_SPACE_CHARACTERS) == "" and _is_formatting_whitespace_text(data):
                                    if not last_was_sep:
                                        items.append(_FORMAT_SEP)
                                        last_was_sep = True
                                    continue
                            items.append(child)
                            last_was_sep = False

                        while items and items[0] is _FORMAT_SEP:
                            items.pop(0)
                        while items and items[-1] is _FORMAT_SEP:
                            items.pop()

                        runs: list[list[Any]] = []
                        current_run: list[Any] = []
                        for item in items:
                            if item is _FORMAT_SEP:
                                runs.append(current_run)
                                current_run = []
                                continue
                            current_run.append(item)
                        runs.append(current_run)
                        runs = [run for run in runs if run]

                        run_child_specs: list[tuple[Any, int, bool]] = []
                        run_line_templates: list[tuple[str, list[tuple[str, Any]], bool]] = []
                        can_apply = True
                        for run in runs:
                            blocky_elements = [
                                child
                                for child in run
                                if child.name not in {"#text", "#comment"} and _is_blocky_element(child, memo)
                            ]
                            if blocky_elements and len(run) != 1:
                                can_apply = False
                                break

                            if len(run) == 1 and run[0].name != "#text":
                                idx = len(run_child_specs)
                                run_child_specs.append((run[0], current_indent + 1, False))
                                run_line_templates.append(("", [("child", idx)], False))
                                continue

                            parts_template: list[tuple[str, Any]] = []
                            for run_index, child in enumerate(run):
                                if child.name == "#text":
                                    data = child.data or ""
                                    if not data.strip(HTML_SPACE_CHARACTERS):
                                        parts_template.append(("lit", data))
                                    else:
                                        parts_template.append(
                                            (
                                                "lit",
                                                _escape_text(
                                                    _normalize_formatting_whitespace(
                                                        data,
                                                        preserve_leading=run_index > 0,
                                                        preserve_trailing=run_index < len(run) - 1,
                                                    )
                                                ),
                                            )
                                        )
                                    continue

                                idx = len(run_child_specs)
                                run_child_specs.append((child, 0, False))
                                parts_template.append(("child", idx))

                            run_line_templates.append(
                                (_pretty_indent(current_indent + 1, indent_size), parts_template, False)
                            )

                        if can_apply and run_line_templates:
                            tasks.append(
                                (
                                    "collect_wrap_lines",
                                    prefix,
                                    open_tag,
                                    close_tag,
                                    run_line_templates,
                                    True,
                                    run_child_specs,
                                    0,
                                    [],
                                )
                            )
                            continue

            if not _should_pretty_indent_children(children, memo):
                if name in SPECIAL_ELEMENTS:
                    has_comment = any(child is not None and child.name == "#comment" for child in children)
                    if not has_comment:
                        has_blocky_child = any(
                            child is not None
                            and child.name not in {"#text", "#comment"}
                            and _is_layout_blocky_element(child, memo)
                            for child in children
                        )
                        has_non_whitespace_text = any(
                            child is not None
                            and child.name == "#text"
                            and (child.data or "").strip(HTML_SPACE_CHARACTERS)
                            for child in children
                        )

                        if has_blocky_child and has_non_whitespace_text:
                            child_specs = []
                            mixed_line_templates: list[tuple[str, list[tuple[str, Any]], bool]] = []
                            inline_parts: list[tuple[str, Any]] = []

                            first_non_none_index = None
                            last_non_none_index = None
                            for i, child in enumerate(children):
                                if child is None:
                                    continue
                                if first_non_none_index is None:
                                    first_non_none_index = i
                                last_non_none_index = i

                            inline_line_prefix = _pretty_indent(current_indent + 1, indent_size)

                            def flush_inline_parts(
                                target_lines: list[tuple[str, list[tuple[str, Any]], bool]] = mixed_line_templates,
                                line_prefix: str = inline_line_prefix,
                            ) -> None:
                                nonlocal inline_parts
                                if inline_parts:
                                    target_lines.append((line_prefix, inline_parts, True))
                                    inline_parts = []

                            for i, child in enumerate(children):
                                if child is None:
                                    continue

                                if child.name == "#text":
                                    data = child.data or ""
                                    if not data.strip(HTML_SPACE_CHARACTERS):
                                        if i == first_non_none_index or i == last_non_none_index:
                                            continue
                                        if "\n" in data or "\r" in data or "\t" in data or len(data) > 2:
                                            flush_inline_parts()
                                        else:
                                            inline_parts.append(("lit", data))
                                        continue

                                    inline_parts.append(
                                        (
                                            "lit",
                                            _escape_text(
                                                _normalize_formatting_whitespace(
                                                    data,
                                                    preserve_leading=i != first_non_none_index,
                                                    preserve_trailing=i != last_non_none_index,
                                                )
                                            ),
                                        )
                                    )
                                    continue

                                if _is_layout_blocky_element(child, memo):
                                    flush_inline_parts()
                                    idx = len(child_specs)
                                    child_specs.append((child, current_indent + 1, False))
                                    mixed_line_templates.append(("", [("child", idx)], False))
                                    continue

                                idx = len(child_specs)
                                child_specs.append((child, 0, False))
                                inline_parts.append(("child", idx))

                            flush_inline_parts()

                            if mixed_line_templates:  # pragma: no branch
                                tasks.append(
                                    (
                                        "collect_wrap_lines",
                                        prefix,
                                        open_tag,
                                        close_tag,
                                        mixed_line_templates,
                                        True,
                                        child_specs,
                                        0,
                                        [],
                                    )
                                )
                                continue

                    has_comment = False
                    has_element = False
                    has_whitespace_between_elements = False
                    first_element_index = None
                    last_element_index = None
                    previous_was_element = False
                    saw_whitespace_since_last_element = False
                    for i, child in enumerate(children):
                        if child is None:
                            continue
                        if child.name == "#comment":
                            has_comment = True
                            break
                        if child.name == "#text":
                            if previous_was_element and not (child.data or "").strip(HTML_SPACE_CHARACTERS):
                                saw_whitespace_since_last_element = True
                            continue

                        has_element = True
                        if first_element_index is None:
                            first_element_index = i
                        last_element_index = i
                        if previous_was_element and saw_whitespace_since_last_element:
                            has_whitespace_between_elements = True
                        previous_was_element = True
                        saw_whitespace_since_last_element = False

                    can_indent_non_whitespace_text = True
                    if has_element and first_element_index is not None and last_element_index is not None:
                        for i, child in enumerate(children):
                            if (
                                child is None
                                or child.name != "#text"
                                or not (child.data or "").strip(HTML_SPACE_CHARACTERS)
                            ):
                                continue
                            if i < first_element_index or first_element_index < i < last_element_index:
                                can_indent_non_whitespace_text = False
                                break

                    if (
                        has_element
                        and has_whitespace_between_elements
                        and not has_comment
                        and can_indent_non_whitespace_text
                    ):
                        child_specs = []
                        element_line_templates: list[tuple[str, list[tuple[str, Any]], bool]] = []
                        for child in children:
                            if child is None:
                                continue
                            if child.name == "#text":
                                text = _collapse_html_whitespace(child.data or "")
                                if text:
                                    element_line_templates.append(
                                        (
                                            _pretty_indent(current_indent + 1, indent_size),
                                            [("lit", _escape_text(text))],
                                            False,
                                        )
                                    )
                                continue
                            if not _pretty_renders_nonempty(child, in_pre=content_pre):
                                continue
                            idx = len(child_specs)
                            child_specs.append((child, current_indent + 1, False))
                            element_line_templates.append(("", [("child", idx)], False))

                        if element_line_templates:
                            tasks.append(
                                (
                                    "collect_wrap_lines",
                                    prefix,
                                    open_tag,
                                    close_tag,
                                    element_line_templates,
                                    True,
                                    child_specs,
                                    0,
                                    [],
                                )
                            )
                            continue

                child_specs = []
                compact_parts_template: list[tuple[str, Any]] = []
                first_non_none_index = None
                last_non_none_index = None
                for i, child in enumerate(children):
                    if child is None:
                        continue
                    if first_non_none_index is None:
                        first_non_none_index = i
                    last_non_none_index = i

                for i, child in enumerate(children):
                    if child is None:
                        continue
                    if child.name == "#text":
                        data = child.data or ""
                        if not data.strip(HTML_SPACE_CHARACTERS):
                            if i == first_non_none_index or i == last_non_none_index:
                                continue
                            if "\n" in data or "\r" in data or "\t" in data or len(data) > 2:
                                compact_parts_template.append(("lit", " "))
                                continue
                        data = _normalize_formatting_whitespace(
                            data,
                            preserve_leading=i != first_non_none_index,
                            preserve_trailing=i != last_non_none_index,
                        )
                        compact_parts_template.append(("lit", _escape_text(data)))
                        continue

                    idx = len(child_specs)
                    child_specs.append((child, 0, False))
                    compact_parts_template.append(("child", idx))

                tasks.append(
                    ("collect_wrap_parts", prefix, open_tag, close_tag, compact_parts_template, child_specs, 0, [])
                )
                continue

            child_specs = [
                (child, current_indent + 1, content_pre)
                for child in children
                if child is not None and (content_pre or not _is_whitespace_text_node(child))
            ]
            line_templates = [("", [("child", idx)], False) for idx in range(len(child_specs))]
            tasks.append(
                ("collect_wrap_lines", prefix, open_tag, close_tag, line_templates, False, child_specs, 0, [])
            )
            continue

        if kind == "collect_join":
            sep, filter_empty, child_specs, index, child_results = task[1], task[2], task[3], task[4], task[5]
            if index:
                child_results.append(results.pop())
            if index < len(child_specs):
                child, child_indent, child_in_pre = child_specs[index]
                tasks.append(("collect_join", sep, filter_empty, child_specs, index + 1, child_results))
                tasks.append(("visit", child, child_indent, child_in_pre))
                continue
            if filter_empty:
                child_results = [value for value in child_results if _html_fragment_is_nonempty(value)]
            results.append(_join_html_fragments(child_results, sep))
            continue

        if kind == "collect_wrap_join":
            prefix, open_tag, close_tag, sep, child_specs, index, child_results = (
                task[1],
                task[2],
                task[3],
                task[4],
                task[5],
                task[6],
                task[7],
            )
            if index:
                child_results.append(results.pop())
            if index < len(child_specs):
                child, child_indent, child_in_pre = child_specs[index]
                tasks.append(
                    ("collect_wrap_join", prefix, open_tag, close_tag, sep, child_specs, index + 1, child_results)
                )
                tasks.append(("visit", child, child_indent, child_in_pre))
                continue
            results.append(
                _join_html_fragments([prefix, open_tag, _join_html_fragments(child_results, sep), close_tag])
            )
            continue

        if kind == "collect_wrap_parts":
            prefix, open_tag, close_tag, parts_template, child_specs, index, child_results = (
                task[1],
                task[2],
                task[3],
                task[4],
                task[5],
                task[6],
                task[7],
            )
            if index:
                child_results.append(results.pop())
            if index < len(child_specs):
                child, child_indent, child_in_pre = child_specs[index]
                tasks.append(
                    (
                        "collect_wrap_parts",
                        prefix,
                        open_tag,
                        close_tag,
                        parts_template,
                        child_specs,
                        index + 1,
                        child_results,
                    )
                )
                tasks.append(("visit", child, child_indent, child_in_pre))
                continue
            parts: list[_HTML_FRAGMENT] = []
            for part_kind, value in parts_template:
                if part_kind == "lit":
                    parts.append(value)
                else:
                    parts.append(child_results[value])
            results.append(_join_html_fragments([prefix, open_tag, _join_html_fragments(parts), close_tag]))
            continue

        if kind != "collect_wrap_lines":  # pragma: no cover
            raise RuntimeError(f"Unknown serialization task kind: {kind}")
        prefix, open_tag, close_tag, line_templates, skip_empty, child_specs, index, child_results = (
            task[1],
            task[2],
            task[3],
            task[4],
            task[5],
            task[6],
            task[7],
            task[8],
        )
        if index:
            child_results.append(results.pop())
        if index < len(child_specs):
            child, child_indent, child_in_pre = child_specs[index]
            tasks.append(
                (
                    "collect_wrap_lines",
                    prefix,
                    open_tag,
                    close_tag,
                    line_templates,
                    skip_empty,
                    child_specs,
                    index + 1,
                    child_results,
                )
            )
            tasks.append(("visit", child, child_indent, child_in_pre))
            continue
        lines: list[_HTML_FRAGMENT] = []
        for line_prefix, parts_template, strip_spaces in line_templates:
            line_parts: list[_HTML_FRAGMENT] = []
            for part_kind, value in parts_template:
                if part_kind == "lit":
                    line_parts.append(value)
                else:
                    line_parts.append(child_results[value])
            line = _join_html_fragments(line_parts)
            if strip_spaces:
                line = _html_fragment_to_string(line).strip(" ")
            if _html_fragment_is_nonempty(line) or not skip_empty:
                lines.append(_join_html_fragments([line_prefix, line]))
        results.append(_join_html_fragments([f"{prefix}{open_tag}", *lines, f"{prefix}{close_tag}"], "\n"))

    return _html_fragment_to_string(results[-1]) if results else ""


def to_test_format(node: NodeType, indent: int = 0) -> str:
    """Convert node to html5lib test format string.

    This format is used by html5lib-tests for validating parser output.
    Uses '| ' prefixes and specific indentation rules.
    """
    if node.name in {"#document", "#document-fragment"}:
        parts = [_node_to_test_format(child, 0) for child in node.children or ()]
        return "\n".join(parts)
    return _node_to_test_format(node, indent)


def _node_to_test_format(node: Any, indent: int) -> str:
    """Helper to convert a node to test format."""
    if node.name == "#comment":
        comment: str = node.data or ""
        return f"| {' ' * indent}<!-- {comment} -->"

    if node.name == "#processing-instruction":
        data: str = node.data or ""
        return f"| {' ' * indent}<?{data}?>"

    if node.name == "!doctype":
        return _doctype_to_test_format(node)

    if node.name == "#text":
        text: str = node.data or ""
        return f'| {" " * indent}"{text}"'

    # Regular element
    line = f"| {' ' * indent}<{_qualified_name(node)}>"
    attribute_lines = _attrs_to_test_format(node, indent)

    # Template special handling (only HTML namespace templates have template_content)
    if node.name == "template" and node.namespace in {None, "html"} and node.template_content is not None:
        sections: list[str] = [line]
        if attribute_lines:
            sections.extend(attribute_lines)
        content_line = f"| {' ' * (indent + 2)}content"
        sections.append(content_line)
        sections.extend(_node_to_test_format(child, indent + 4) for child in node.template_content.children)
        return "\n".join(sections)

    # Regular element with children
    child_lines = [_node_to_test_format(child, indent + 2) for child in node.children] if node.children else []

    sections = [line]
    if attribute_lines:
        sections.extend(attribute_lines)
    sections.extend(child_lines)
    return "\n".join(sections)


def _qualified_name(node: Any) -> str:
    """Get the qualified name of a node (with namespace prefix if needed)."""
    if node.namespace and node.namespace not in {"html", None}:
        return f"{node.namespace} {node.name}"
    return str(node.name)


def _attrs_to_test_format(node: Any, indent: int) -> list[str]:
    """Format element attributes for test output."""
    if not node.attrs:
        return []

    formatted: list[str] = []
    padding = " " * (indent + 2)

    # Prepare display names for sorting
    display_attrs: list[tuple[str, str]] = []
    namespace: str | None = node.namespace
    for attr_name, attr_value in node.attrs.items():
        value = attr_value or ""
        display_name = attr_name
        if namespace and namespace not in {None, "html"}:
            lower_name = attr_name.lower()
            if lower_name in FOREIGN_ATTRIBUTE_ADJUSTMENTS:
                display_name = attr_name.replace(":", " ")
        display_attrs.append((display_name, value))

    # Sort by display name for canonical test output
    display_attrs.sort(key=lambda x: x[0])

    for display_name, value in display_attrs:
        formatted.append(f'| {padding}{display_name}="{value}"')
    return formatted


def _doctype_to_test_format(node: Any) -> str:
    """Format DOCTYPE node for test output."""
    doctype = node.data

    name: str = doctype.name or ""
    public_id: str | None = doctype.public_id
    system_id: str | None = doctype.system_id

    parts: list[str] = ["| <!DOCTYPE"]
    if name:
        parts.append(f" {name}")
    else:
        parts.append(" ")

    if public_id is not None or system_id is not None:
        pub = public_id if public_id is not None else ""
        sys = system_id if system_id is not None else ""
        parts.append(f' "{pub}"')
        parts.append(f' "{sys}"')

    parts.append(">")
    return "".join(parts)
