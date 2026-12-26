"""Markdown rendering for JustHTML DOM nodes."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from justhtml.core.constants import HTML_SPACE_CHARACTERS
from justhtml.core.text import unicode_scalar_text
from justhtml.dom import Element, _to_text_collect
from justhtml.serializer.html import _node_to_html_compact

if TYPE_CHECKING:
    from justhtml.dom import NodeType


_MARKDOWN_OMITTED_TAGS = frozenset({"script", "style", "textarea"})
_MARKDOWN_RAW_HTML_OMITTED = _MARKDOWN_OMITTED_TAGS | {"#comment", "#processing-instruction", "!doctype"}
_LINK_REFERENCE_AMPERSAND = re.compile(r"&(?=#|[A-Za-z][A-Za-z0-9]*;)")
# Blank lines end Markdown HTML blocks. Inline HTML can also share a line
# with Markdown syntax. The HTML parser restores these characters in values.
_MARKDOWN_HTML_VALUE_TRANSLATION = {ord(ch): f"&#{ord(ch)};" for ch in "\r\n[]()!`*_\\|~"}


def _markdown_code_text(node: NodeType) -> str:
    parts: list[str] = []
    _to_text_collect(node, parts, strip=False, omit_tags=_MARKDOWN_OMITTED_TAGS)
    return "".join(parts)


def _markdown_escape_text(s: str) -> str:
    if not s:
        return ""
    # Keep text literal when rendered from Markdown. In particular, a literal
    # exclamation mark must not turn a following link into an image.
    out: list[str] = []
    for ch in s:
        if ch == "&":
            out.append("&amp;")
            continue
        if ch == "<":
            out.append("&lt;")
            continue
        if ch in "\\`*_[]!":
            out.append("\\")
        out.append(ch)
    return "".join(out)


def _markdown_code_span(s: str | None) -> str:
    if s is None:
        s = ""
    if not s:
        return ""
    # Inline code spans are inline Markdown constructs; line breaks can create
    # block boundaries in compliant renderers, so keep this representation
    # single-line.
    if "\n" in s or "\r" in s:
        s = " ".join(s.splitlines())
    # Use a backtick fence longer than any run of backticks inside.
    fence = _markdown_backtick_fence(s, minimum=1)
    # CommonMark requires a space if the content starts/ends with backticks.
    needs_space = s.startswith("`") or s.endswith("`")
    if needs_space:
        return f"{fence} {s} {fence}"
    return f"{fence}{s}{fence}"


def _markdown_backtick_fence(s: str | None, *, minimum: int) -> str:
    if s is None:
        s = ""
    longest = 0
    run = 0
    for ch in s:
        if ch == "`":
            run += 1
            if run > longest:
                longest = run
        else:
            run = 0
    return "`" * max(minimum, longest + 1)


def _markdown_thematic_or_setext_line(s: str, marker: str, *, minimum_markers: int) -> bool:
    count = 0
    for ch in s:
        if ch in HTML_SPACE_CHARACTERS:
            continue
        if ch != marker:
            return False
        count += 1
    return count >= minimum_markers


def _markdown_escape_line_start(s: str) -> tuple[str, int] | None:
    if not s:
        return None

    first = s[0]
    if first == "#":
        hashes = 1
        limit = min(len(s), 7)
        while hashes < limit and s[hashes] == "#":
            hashes += 1
        if hashes <= 6 and (hashes == len(s) or s[hashes] in HTML_SPACE_CHARACTERS):
            return r"\#", 1
        return None

    if first == ">":
        return r"\>", 1

    if first == "-":
        if (
            len(s) == 1
            or s[1] in HTML_SPACE_CHARACTERS
            or _markdown_thematic_or_setext_line(s, "-", minimum_markers=3)
        ):
            return r"\-", 1
        return None

    if first == "+":
        if len(s) == 1 or s[1] in HTML_SPACE_CHARACTERS:
            return r"\+", 1
        return None

    if first == "=":
        if _markdown_thematic_or_setext_line(s, "=", minimum_markers=1):
            return r"\=", 1
        return None

    if first == "~":
        if len(s) >= 3 and s.startswith("~~~"):
            return r"\~", 1
        return None

    if first == "`":
        if len(s) >= 3 and s.startswith("```"):
            return r"\`", 1
        return None

    if first in "0123456789":
        end = 1
        while end < len(s) and s[end] in "0123456789":
            end += 1
        if end < len(s) and s[end] in ".)" and (end + 1 == len(s) or s[end + 1] in HTML_SPACE_CHARACTERS):
            return f"{s[:end]}\\{s[end]}", end + 1

    return None


def _markdown_link_destination(url: str) -> str:
    """Return a Markdown-safe link destination.

    We primarily care about avoiding Markdown formatting injection and broken
    parsing for URLs that contain whitespace, parentheses, or backslashes.

    CommonMark supports destinations wrapped in angle brackets:
    `[text](<https://example.com/a(b)c>)`
    """

    u = unicode_scalar_text((url or "").strip())
    if not u:
        return ""

    # Renderers can decode character references in destinations, changing the
    # URL after sanitization. Ordinary query separators stay literal.
    u = _LINK_REFERENCE_AMPERSAND.sub("%26", u)

    # If the destination contains characters that can terminate or confuse
    # the Markdown destination parser, wrap in <...> and percent-encode
    # whitespace, angle brackets, and backslashes.
    if any(ch in u for ch in (" ", "\t", "\n", "\r", "(", ")", "<", ">", "\\")):
        u = quote(u, safe=":/?#[]@!$&'*+,;=%-._~()")
        return f"<{u}>"

    return u


_MAX_BLOCKQUOTE_DEPTH = 64
_MAX_LIST_DEPTH = 64


class _MarkdownFragment:
    """Completed, boundary-trimmed content whose children remain unflattened."""

    __slots__ = ("first", "has_newline", "indent", "last", "parts")

    first: str
    last: str
    has_newline: bool

    def __init__(self, parts: tuple[str | _MarkdownFragment, ...], *, indent: int = 0) -> None:
        self.parts = parts
        self.indent = indent
        first, last = parts[0], parts[-1]
        self.first = first[0] if isinstance(first, str) else first.first
        self.last = last[-1] if isinstance(last, str) else last.last
        self.has_newline = any("\n" in part if isinstance(part, str) else part.has_newline for part in parts)

    def render(self) -> str:
        out: list[str] = []
        # Each indentation transform starts after its fragment's first newline.
        # Compose transforms while walking, rather than revisiting every leaf
        # once per enclosing inline element or list.
        tasks: list[tuple[str | _MarkdownFragment, int, int]] = [(self, 0, 0)]
        pending_spaces: list[str] = []
        prefix = 0
        blank_prefix = 0
        while tasks:
            part, indent, outer_indent = tasks.pop()
            if not isinstance(part, str):
                if part.indent:
                    indent = min(indent + part.indent, 2 * _MAX_LIST_DEPTH)
                    outer_indent = outer_indent or part.indent
                tasks.extend((child, indent, outer_indent) for child in reversed(part.parts))
                continue
            if not indent:
                out.append(part)
                continue
            for index, line in enumerate(part.split("\n")):
                if index:
                    # raw() indents nonempty lines and strips their trailing
                    # horizontal whitespace before the following newline.
                    if pending_spaces and prefix:
                        out.append(" " * blank_prefix)
                    pending_spaces.clear()
                    out.append("\n")
                    prefix, blank_prefix = indent, outer_indent
                content = line.rstrip(" \t")
                if content:
                    if prefix:
                        out.append(" " * prefix)
                        prefix = 0
                    out.extend(pending_spaces)
                    pending_spaces.clear()
                    out.append(content)
                if len(content) != len(line):
                    pending_spaces.append(line[len(content) :])
        return "".join(out)


class _MarkdownBuilder:
    __slots__ = (
        "_blockquote_depth",
        "_buf",
        "_item_start",
        "_leading_space",
        "_list_indent",
        "_newline_count",
        "_pending_space",
    )

    _buf: list[str | _MarkdownFragment]
    _blockquote_depth: int
    _item_start: bool
    _list_indent: int
    _newline_count: int
    _pending_space: bool
    _leading_space: bool

    def __init__(self, blockquote_depth: int = 0) -> None:
        self._buf = []
        self._blockquote_depth = blockquote_depth
        self._leading_space = False
        self._newline_count = 0
        self._pending_space = False
        self._list_indent = 0
        self._item_start = False

    def _rstrip_last_segment(self) -> None:
        if not self._buf:
            return
        last = self._buf[-1]
        if isinstance(last, str):
            self._buf[-1] = last.rstrip(" \t")

    def _last_character(self) -> str:
        last = self._buf[-1]
        return last[-1:] if isinstance(last, str) else last.last

    def escape_closing_hashes(self) -> None:
        """Keep a trailing run of ``#`` from becoming an ATX heading closing sequence."""
        self._rstrip_last_segment()
        run_start = len(self._buf)
        # The heading marker is always followed by a space segment, which ends the run.
        while True:
            segment = self._buf[run_start - 1]
            if not isinstance(segment, str) or not segment or segment.strip("#"):
                break
            run_start -= 1
        if run_start < len(self._buf):
            before = self._buf[run_start - 1]
            first = self._buf[run_start]
            if isinstance(before, str) and before[-1:] in {" ", "\t"} and isinstance(first, str):
                self._buf[run_start] = "\\" + first

    def newline(self, count: int = 1) -> None:
        self._item_start = False
        for _ in range(count):
            self._pending_space = False
            self._rstrip_last_segment()
            self._buf.append("\n")
            # Track newlines to make it easy to insert blank lines.
            if self._newline_count < 2:
                self._newline_count += 1

    def ensure_newlines(self, count: int) -> None:
        if self._item_start:
            return
        while self._newline_count < count:
            self.newline(1)

    def _start_content(self) -> None:
        if self._newline_count and self._list_indent:
            self._buf.append(" " * self._list_indent)
        self._item_start = False

    def raw(self, s: str | _MarkdownFragment) -> None:
        if not s:
            return

        if isinstance(s, str):
            has_newline = "\n" in s
            first = s[0]
        else:
            has_newline = s.has_newline
            first = s.first
        if self._list_indent and has_newline and isinstance(s, str):
            for index, line in enumerate(s.split("\n")):
                if index:
                    self.newline()
                self.raw(line)
            return

        # If we've collapsed whitespace and the next output is raw (e.g. "**"),
        # we still need to emit a single separating space.
        if self._pending_space:
            if (
                first not in HTML_SPACE_CHARACTERS
                and self._buf
                and self._newline_count == 0
                and self._last_character() not in {" ", "\t"}
            ):
                self._buf.append(" ")
            self._pending_space = False

        # Adjacent raw backtick runs can merge into a different Markdown code
        # span delimiter and expose code text as ordinary Markdown/HTML.
        if self._buf and self._newline_count == 0 and self._last_character() == "`" and first == "`":
            self._buf.append(" ")

        self._start_content()
        if isinstance(s, _MarkdownFragment) and self._list_indent and has_newline:
            s = _MarkdownFragment((s,), indent=self._list_indent)
        self._buf.append(s)
        if isinstance(s, str) and has_newline:
            # Count trailing newlines (cap at 2 for blank-line semantics).
            trailing = 0
            i = len(s) - 1
            while i >= 0 and s[i] == "\n":
                trailing += 1
                i -= 1
            self._newline_count = min(2, trailing)
            if trailing:
                self._pending_space = False
        else:
            self._newline_count = 0

    def text(self, s: str, preserve_whitespace: bool = False) -> None:
        if not s:
            return

        if preserve_whitespace:
            self.raw(s)
            return

        index = 0
        length = len(s)
        while index < length:
            ch = s[index]
            if ch in HTML_SPACE_CHARACTERS:
                if not self._buf:
                    self._leading_space = True
                self._pending_space = True
                index += 1
                continue

            if self._pending_space:
                if self._buf and self._newline_count == 0 and self._last_character() not in {" ", "\t"}:
                    self._buf.append(" ")
                self._pending_space = False

            line_start = not self._buf or self._newline_count > 0 or self._item_start
            if line_start:
                self._start_content()
                escaped_prefix = _markdown_escape_line_start(s[index:])
                if escaped_prefix is not None:
                    replacement, consumed = escaped_prefix
                    self._buf.append(replacement)
                    self._newline_count = 0
                    index += consumed
                    continue

            self._buf.append(ch)
            self._newline_count = 0
            index += 1

    def fragment(self) -> _MarkdownFragment | None:
        # Nested fragments already have trimmed boundaries. Only this builder's
        # own boundary strings need inspection; never descend into children.
        parts = self._buf.copy()
        while parts:
            last_part = parts[-1]
            if not isinstance(last_part, str):
                break
            last = last_part.rstrip(" \t\n")
            if last:
                parts[-1] = last
                break
            parts.pop()
        start = 0
        while start < len(parts):
            first_part = parts[start]
            if not isinstance(first_part, str):
                break
            first = first_part.lstrip(" \t\n")
            if first:
                parts[start] = first
                break
            start += 1
        if start == len(parts):
            return None
        compact: list[str | _MarkdownFragment] = []
        strings: list[str] = []
        for part in parts[start:]:
            if isinstance(part, str):
                strings.append(part)
            else:
                if strings:
                    compact.append("".join(strings))
                    strings.clear()
                compact.append(part)
        if strings:
            compact.append("".join(strings))
        return _MarkdownFragment(tuple(compact))

    def finish(self) -> str:
        fragment = self.fragment()
        return fragment.render() if fragment is not None else ""


_MARKDOWN_BLOCK_ELEMENTS: frozenset[str] = frozenset(
    {
        "p",
        "div",
        "section",
        "article",
        "header",
        "footer",
        "main",
        "nav",
        "aside",
        "blockquote",
        "pre",
        "ul",
        "ol",
        "li",
        "hr",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "table",
    }
)


def _to_markdown_walk(
    node: NodeType,
    builder: _MarkdownBuilder,
    preserve_whitespace: bool,
    list_depth: int,
    in_link: bool = False,
    html_passthrough: bool = False,
) -> None:
    tasks: list[Any] = [("visit", node, builder, preserve_whitespace, list_depth, in_link)]

    while tasks:
        task = tasks.pop()
        kind = task[0]

        if kind == "visit":
            current, current_builder, current_preserve, current_list_depth, current_in_link = (
                task[1],
                task[2],
                task[3],
                task[4],
                task[5],
            )
            name: str = current.name

            if name == "#text":
                if current_preserve:
                    current_builder.raw(current.data or "")
                else:
                    current_builder.text(_markdown_escape_text(current.data or ""), preserve_whitespace=False)
                continue

            if name == "br":
                if current_in_link:
                    current_builder.text(" ", preserve_whitespace=False)
                else:
                    current_builder.newline(1)
                continue

            if name == "#comment" or name == "!doctype":
                continue

            if name.startswith("#"):
                tasks.extend(
                    ("visit", child, current_builder, current_preserve, current_list_depth, current_in_link)
                    for child in reversed(current.children or [])
                )
                continue

            tag = name.lower()

            if tag == "head" or tag == "title":
                continue

            if tag == "img":
                translation = None if html_passthrough else _MARKDOWN_HTML_VALUE_TRANSLATION
                current_builder.raw(_node_to_html_compact(current, value_translation=translation))
                continue

            if tag == "table" or tag in _MARKDOWN_OMITTED_TAGS:
                if not current_in_link:
                    current_builder.ensure_newlines(2 if current_builder._buf else 0)
                if html_passthrough:
                    current_builder.raw(current.to_html(indent=0, indent_size=2, pretty=False))
                elif tag == "table":
                    current_builder.raw(
                        _node_to_html_compact(
                            current,
                            omit_tags=_MARKDOWN_RAW_HTML_OMITTED,
                            value_translation=_MARKDOWN_HTML_VALUE_TRANSLATION,
                        )
                    )
                if not current_in_link:
                    current_builder.ensure_newlines(2)
                continue

            if tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
                if not current_in_link:
                    current_builder.ensure_newlines(2 if current_builder._buf else 0)
                    current_builder.raw("#" * int(tag[1]))
                    current_builder.raw(" ")
                tasks.append(("after_heading", current_builder, current_in_link))
                tasks.extend(
                    ("visit", child, current_builder, False, current_list_depth, current_in_link)
                    for child in reversed(current.children or [])
                )
                continue

            if tag == "hr":
                if not current_in_link:
                    current_builder.ensure_newlines(2 if current_builder._buf else 0)
                    current_builder.raw("---")
                    current_builder.ensure_newlines(2)
                continue

            if tag == "pre":
                code = _markdown_code_text(current)
                if current_in_link:
                    current_builder.raw(_markdown_code_span(code))
                else:
                    fence = _markdown_backtick_fence(code, minimum=3)
                    current_builder.ensure_newlines(2 if current_builder._buf else 0)
                    current_builder.raw(fence)
                    current_builder.newline(1)
                    if code:
                        current_builder.raw(code.rstrip("\n"))
                        current_builder.newline(1)
                    current_builder.raw(fence)
                    current_builder.ensure_newlines(2)
                continue

            if tag == "code" and not current_preserve:
                current_builder.raw(_markdown_code_span(_markdown_code_text(current)))
                continue

            if tag == "p":
                if not current_in_link:
                    current_builder.ensure_newlines(2 if current_builder._buf else 0)
                tasks.append(("after_paragraph", current_builder, current_in_link))
                tasks.extend(
                    ("visit", child, current_builder, False, current_list_depth, current_in_link)
                    for child in reversed(current.children or [])
                )
                continue

            if tag == "blockquote":
                if current_in_link:
                    tasks.extend(
                        ("visit", child, current_builder, False, current_list_depth, current_in_link)
                        for child in reversed(current.children or [])
                    )
                elif current_builder._blockquote_depth < _MAX_BLOCKQUOTE_DEPTH:
                    inner_builder = _MarkdownBuilder(current_builder._blockquote_depth + 1)
                    tasks.append(("after_blockquote", current_builder, inner_builder))
                    tasks.extend(
                        ("visit", child, inner_builder, False, current_list_depth, current_in_link)
                        for child in reversed(current.children or [])
                    )
                else:
                    tasks.extend(
                        ("visit", child, current_builder, False, current_list_depth, current_in_link)
                        for child in reversed(current.children or [])
                    )
                continue

            if tag in {"ul", "ol"}:
                items = [child for child in current.children or () if child.name.lower() == "li"]
                if current_in_link:
                    tasks.extend(
                        ("flatten_list_item", child, current_builder, current_list_depth, html_passthrough)
                        for child in reversed(items)
                    )
                else:
                    current_builder.ensure_newlines(2 if current_builder._buf else 0)
                    ordered = tag == "ol"
                    tasks.append(("after_list", current_builder))
                    for index, child in reversed(list(enumerate(items, start=1))):
                        tasks.append(("visit_list_item", child, current_builder, current_list_depth, ordered, index))
                        if index != 1:
                            tasks.append(("list_separator", current_builder))
                continue

            if tag in {"em", "i"}:
                inner_builder = _MarkdownBuilder(current_builder._blockquote_depth)
                tasks.append(("after_marker", current_builder, inner_builder, "*"))
                tasks.extend(
                    ("visit", child, inner_builder, False, current_list_depth, current_in_link)
                    for child in reversed(current.children or [])
                )
                continue

            if tag in {"strong", "b"}:
                inner_builder = _MarkdownBuilder(current_builder._blockquote_depth)
                tasks.append(("after_marker", current_builder, inner_builder, "**"))
                tasks.extend(
                    ("visit", child, inner_builder, False, current_list_depth, current_in_link)
                    for child in reversed(current.children or [])
                )
                continue

            if tag == "a":
                href = ""
                if current.attrs and "href" in current.attrs and current.attrs["href"] is not None:
                    href = str(current.attrs["href"])
                inner_builder = _MarkdownBuilder(current_builder._blockquote_depth)
                tasks.append(("after_link", current_builder, inner_builder, href))
                tasks.extend(
                    ("visit", child, inner_builder, False, current_list_depth, True)
                    for child in reversed(current.children or [])
                )
                continue

            next_preserve = current_preserve or (tag in {"textarea", "script", "style"})
            if tag in _MARKDOWN_BLOCK_ELEMENTS:
                if not current_in_link:
                    current_builder.ensure_newlines(2 if current_builder._buf else 0)
                tasks.append(("after_block_container", current_builder, current_in_link))
            if isinstance(current, Element) and current.template_content:
                tasks.append(
                    (
                        "visit",
                        current.template_content,
                        current_builder,
                        next_preserve,
                        current_list_depth,
                        current_in_link,
                    )
                )
            tasks.extend(
                ("visit", child, current_builder, next_preserve, current_list_depth, current_in_link)
                for child in reversed(current.children or [])
            )
            continue

        if kind == "after_heading":
            if not task[2]:
                task[1].escape_closing_hashes()
                task[1].ensure_newlines(2)
            continue

        if kind == "after_paragraph":
            if task[2]:
                task[1].text(" ", preserve_whitespace=False)
            else:
                task[1].ensure_newlines(2)
            continue

        if kind == "after_blockquote":
            parent_builder, inner_builder = task[1], task[2]
            parent_builder.ensure_newlines(2 if parent_builder._buf else 0)
            text = inner_builder.finish()
            if text:
                for index, line in enumerate(text.split("\n")):
                    if index:
                        parent_builder.newline(1)
                    parent_builder.raw("> ")
                    parent_builder.raw(line)
            parent_builder.ensure_newlines(2)
            continue

        if kind == "after_list":
            task[1].ensure_newlines(2)
            continue

        if kind == "list_separator":
            task[1].ensure_newlines(1)
            continue

        if kind == "visit_list_item":
            li_node, current_builder, current_list_depth, ordered, index = task[1], task[2], task[3], task[4], task[5]
            indent = current_builder._list_indent
            marker = f"{index}. " if ordered else "- "
            current_builder.raw(marker)
            # Bound total continuation indentation, including ordered marker widths.
            current_builder._list_indent = min(indent + len(marker), 2 * _MAX_LIST_DEPTH)
            current_builder._item_start = True
            tasks.append(("after_list_item", current_builder, indent))
            tasks.extend(
                ("visit", child, current_builder, False, current_list_depth + 1, False)
                for child in reversed(li_node.children or [])
            )
            continue

        if kind == "after_list_item":
            task[1]._list_indent = task[2]
            task[1]._item_start = False
            continue

        if kind == "flatten_list_item":
            li_node, current_builder, current_list_depth = task[1], task[2], task[3]
            current_builder.raw(" ")
            tasks.extend(
                ("visit", child, current_builder, False, current_list_depth + 1, True)
                for child in reversed(li_node.children or [])
            )
            continue

        if kind == "after_marker":
            parent_builder, inner_builder, marker = task[1], task[2], task[3]
            content = inner_builder.fragment()
            if inner_builder._leading_space:
                parent_builder.text(" ")
            if content:
                if content.has_newline:
                    parent_builder.ensure_newlines(2 if parent_builder._buf else 0)
                    parent_builder.raw(content)
                    continue
                parent_builder.raw(marker)
                parent_builder.raw(content)
                parent_builder.raw(marker)
            if inner_builder._pending_space:
                parent_builder.text(" ")
            continue

        if kind == "after_link":
            parent_builder, inner_builder, href = task[1], task[2], task[3]
            link_text = inner_builder.fragment()
            if inner_builder._leading_space:
                parent_builder.text(" ")
            # A label without a destination must stay literal next to text.
            parent_builder.raw("[" if href else r"\[")
            if link_text is not None:
                parent_builder.raw(link_text)
            parent_builder.raw("]" if href else r"\]")
            if href:
                parent_builder.raw("(")
                parent_builder.raw(_markdown_link_destination(href))
                parent_builder.raw(")")
            if inner_builder._pending_space:
                parent_builder.text(" ")
            continue

        if kind != "after_block_container":  # pragma: no cover
            raise RuntimeError(f"Unknown markdown task kind: {kind}")
        if task[2]:
            task[1].text(" ", preserve_whitespace=False)
        else:
            task[1].ensure_newlines(2)


def to_markdown(node: NodeType, *, html_passthrough: bool = False) -> str:
    builder = _MarkdownBuilder()
    _to_markdown_walk(
        node,
        builder,
        preserve_whitespace=False,
        list_depth=0,
        html_passthrough=html_passthrough,
    )
    return builder.finish()
