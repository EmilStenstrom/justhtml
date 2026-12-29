"""Markdown rendering for JustHTML DOM nodes."""

from __future__ import annotations

import re
from string import punctuation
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


# Keep text literal, including GFM table and strikethrough markers and
# exclamation marks that could convert a following link into an image.
_MARKDOWN_TEXT_TRANSLATION = str.maketrans(
    {
        **{ch: "\\" + ch for ch in "\\`*_[]!"},
        "&": "&amp;",
        "<": "&lt;",
        "~": "&#126;",
        "|": "&#124;",
    }
)


def _markdown_code_span(s: str | None) -> str:
    # Inline code spans are inline Markdown constructs; line breaks can create
    # block boundaries in compliant renderers, so keep this representation
    # single-line.
    if s and ("\n" in s or "\r" in s):
        s = " ".join(s.splitlines())
    if not s:
        return ""
    # Use a backtick fence longer than any run of backticks inside.
    fence = _markdown_backtick_fence(s, minimum=1)
    # CommonMark requires a space if the content starts/ends with backticks.
    # CommonMark removes one surrounding space when both are present.
    needs_space = (
        s.startswith("`") or s.endswith("`") or (s.startswith(" ") and s.endswith(" ") and bool(s.strip(" ")))
    )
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


def _may_touch_word(ch: str) -> bool:
    # Renderers disagree on Unicode symbols such as emoji next to a
    # delimiter. Only whitespace and ASCII punctuation are reliable breaks.
    return bool(ch) and not ch.isspace() and ch not in punctuation


_EMPHASIS_TAGS = {"*": ("<em>", "</em>"), "**": ("<strong>", "</strong>")}
_MAX_BLOCKQUOTE_DEPTH = 64
_MAX_LIST_INDENT = 128


class _MarkdownFragment:
    """Completed, boundary-trimmed content whose children remain unflattened."""

    __slots__ = ("first", "has_newline", "indent", "last", "needs_blank_line", "parts")

    first: str
    last: str
    has_newline: bool
    needs_blank_line: bool

    def __init__(
        self, parts: tuple[str | _MarkdownFragment, ...], *, indent: int = 0, needs_blank_line: bool = False
    ) -> None:
        self.parts = parts
        self.indent = indent
        first, last = parts[0], parts[-1]
        self.first = first[0] if isinstance(first, str) else first.first
        self.last = last[-1] if isinstance(last, str) else last.last
        # Trimming or indenting a fragment must preserve the block boundary
        # required by its last child, even across nested inline builders.
        self.needs_blank_line = needs_blank_line or (isinstance(last, _MarkdownFragment) and last.needs_blank_line)
        self.has_newline = any("\n" in part if isinstance(part, str) else part.has_newline for part in parts)

    def render(self) -> str:
        out: list[str] = []
        # Each indentation transform starts after its fragment's first newline.
        # Compose transforms while walking, rather than revisiting every leaf
        # once per enclosing inline element or list.
        tasks: list[tuple[str | _MarkdownFragment, int]] = [(self, 0)]
        prefix = 0
        while tasks:
            part, indent = tasks.pop()
            if not isinstance(part, str):
                if part.indent:
                    indent += part.indent
                tasks.extend((child, indent) for child in reversed(part.parts))
                continue
            if not indent:
                out.append(part)
                continue
            for index, line in enumerate(part.split("\n")):
                if index:
                    out.append("\n")
                    prefix = indent
                if line:
                    if prefix:
                        out.append(" " * prefix)
                        prefix = 0
                    out.append(line)
        return "".join(out)


class _MarkdownBuilder:
    __slots__ = (
        "_blockquote_depth",
        "_buf",
        "_heading_line",
        "_item_start",
        "_last_list",
        "_leading_space",
        "_list_indent",
        "_newline_count",
        "_pending_marker",
        "_pending_space",
    )

    _buf: list[str | _MarkdownFragment]
    _blockquote_depth: int
    _heading_line: bool
    _item_start: bool
    _list_indent: int
    _newline_count: int
    _pending_space: bool
    _leading_space: bool

    def __init__(self, blockquote_depth: int = 0) -> None:
        self._buf = []
        self._blockquote_depth = blockquote_depth
        self._last_list: tuple[int, str] | None = None
        self._pending_marker: tuple[int, str] | None = None
        self._leading_space = False
        self._newline_count = 0
        self._pending_space = False
        self._heading_line = False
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

    def start_heading(self, level: int) -> None:
        self.ensure_newlines(2 if self._buf else 0)
        self.raw("#" * level + " ")
        self._heading_line = True

    def newline(self, count: int = 1, *, trim: bool = True) -> None:
        self._item_start = False
        if self._buf and isinstance(self._buf[-1], _MarkdownFragment) and self._buf[-1].needs_blank_line:
            count = max(count, 2)
        if self._heading_line and count > 0:
            # A break can end the ATX line before the heading element closes.
            # Escaping the final literal hash protects the entire closing run.
            if self._buf[-1] == "#":
                self._buf[-1] = r"\#"
            self._heading_line = False
        for _ in range(count):
            self._pending_space = False
            if trim:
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
                    self.newline(trim=False)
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
            # A space would introduce visible text between adjacent spans.
            self._buf.append("<!-- -->")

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

    def _text_suffix(self, size: int) -> str:
        # Literal text is appended one character at a time. Never flatten a
        # nested fragment or copy an arbitrarily large raw string here.
        return "".join(part if isinstance(part, str) and len(part) == 1 else " " for part in self._buf[-size:]).lower()

    def emphasis(self, content: _MarkdownFragment, marker: str) -> None:
        # Delimiters can coalesce or fail to open against a word. Use only
        # constant tags, never copy attributes from the source element.
        previous = self._last_character() if self._buf and not self._pending_space else ""
        if (
            content.first in "*<"
            or content.last in "*>"
            or previous == "*"
            or (_may_touch_word(previous) and not content.first.isalnum())
        ):
            opening, closing = _EMPHASIS_TAGS[marker]
            self.raw(opening)
            self.raw(content)
            self.raw(closing)
            return
        self.raw(marker)
        self.raw(content)
        self.raw(marker)
        if not content.last.isalnum():
            # A closing delimiter after punctuation depends on the next
            # character. Only this three-part run can still need adjustment.
            self._pending_marker = (len(self._buf), marker)

    def text(self, s: str, preserve_whitespace: bool = False) -> None:
        if not s:
            return

        if preserve_whitespace:
            self.raw(s)
            return

        if self._pending_marker:
            end, marker = self._pending_marker
            if end == len(self._buf) and not self._pending_space and _may_touch_word(s[0]):
                self._buf[-3], self._buf[-1] = _EMPHASIS_TAGS[marker]
            self._pending_marker = None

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

            # GFM can turn a literal URL (including a stripped link label)
            # back into a link. Look across text nodes, but only at the
            # longest possible prefix. Link destinations use raw() instead.
            if ch == ":" and self._buf and self._buf[-1] in ("p", "P", "s", "S"):
                if self._text_suffix(5).endswith(("http", "https", "ftp")):
                    ch = "&#58;"
            elif ch == "." and self._buf and self._buf[-1] in ("w", "W") and self._text_suffix(3) == "www":
                ch = "&#46;"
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
    list_columns: int,
    in_link: bool = False,
    html_passthrough: bool = False,
) -> None:
    tasks: list[Any] = [("visit", node, builder, preserve_whitespace, list_columns, in_link)]

    while tasks:
        task = tasks.pop()
        kind = task[0]

        if kind == "visit":
            current, current_builder, current_preserve, current_list_columns, current_in_link = (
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
                    current_builder.text(
                        (current.data or "").translate(_MARKDOWN_TEXT_TRANSLATION), preserve_whitespace=False
                    )
                continue

            if name == "br":
                if current_in_link:
                    current_builder.text(" ", preserve_whitespace=False)
                else:
                    current_builder.newline()
                continue

            if name == "#comment" or name == "!doctype":
                continue

            if name.startswith("#"):
                tasks.extend(
                    ("visit", child, current_builder, current_preserve, current_list_columns, current_in_link)
                    for child in reversed(current.children or [])
                )
                continue

            tag = name.lower()

            if tag == "head" or tag == "title":
                continue

            if tag == "img":
                translation = None if html_passthrough else _MARKDOWN_HTML_VALUE_TRANSLATION
                line_start = (
                    not current_builder._buf or current_builder._newline_count > 0 or current_builder._item_start
                )
                image = _node_to_html_compact(current, value_translation=translation)
                # A standalone tag opens a CommonMark HTML block until a blank line.
                current_builder.raw(_MarkdownFragment((image,), needs_blank_line=True) if line_start else image)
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
                    current_builder.start_heading(int(tag[1]))
                tasks.append(("after_heading", current_builder, current_in_link))
                tasks.extend(
                    ("visit", child, current_builder, False, current_list_columns, current_in_link)
                    for child in reversed(current.children or [])
                )
                continue

            if tag == "hr":
                if not current_in_link:
                    current_builder.ensure_newlines(2 if current_builder._buf else 0)
                    # "- ---" is a thematic break outside the list.
                    current_builder.raw("***" if current_builder._item_start else "---")
                    current_builder.ensure_newlines(2)
                continue

            if tag == "pre":
                code = _markdown_code_text(current)
                if current_in_link:
                    current_builder.raw(_markdown_code_span(code))
                else:
                    # Quote prefixes and list indentation use LF boundaries.
                    code = code.replace("\r\n", "\n").replace("\r", "\n")
                    fence = _markdown_backtick_fence(code, minimum=3)
                    current_builder.ensure_newlines(2 if current_builder._buf else 0)
                    current_builder.raw(fence)
                    current_builder.newline(1)
                    if code:
                        # Keep trailing blank lines and spaces inside the fence.
                        current_builder.raw(code if code.endswith("\n") else code + "\n")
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
                    ("visit", child, current_builder, False, current_list_columns, current_in_link)
                    for child in reversed(current.children or [])
                )
                continue

            if tag == "blockquote":
                if current_in_link:
                    tasks.extend(
                        ("visit", child, current_builder, False, current_list_columns, current_in_link)
                        for child in reversed(current.children or [])
                    )
                elif current_builder._blockquote_depth < _MAX_BLOCKQUOTE_DEPTH:
                    inner_builder = _MarkdownBuilder(current_builder._blockquote_depth + 1)
                    tasks.append(("after_blockquote", current_builder, inner_builder))
                    tasks.extend(
                        ("visit", child, inner_builder, False, current_list_columns, current_in_link)
                        for child in reversed(current.children or [])
                    )
                else:
                    tasks.extend(
                        ("visit", child, current_builder, False, current_list_columns, current_in_link)
                        for child in reversed(current.children or [])
                    )
                continue

            if tag in {"ul", "ol"}:
                items = [child for child in current.children or () if child.name.lower() == "li"]
                if current_in_link:
                    tasks.extend(
                        ("flatten_list_item", child, current_builder, current_list_columns, html_passthrough)
                        for child in reversed(items)
                    )
                else:
                    current_builder.ensure_newlines(2 if current_builder._buf else 0)
                    # CommonMark joins adjacent lists with matching delimiters,
                    # even across a blank line. Alternate only at that boundary.
                    delimiter, alternate = (".", ")") if tag == "ol" else ("-", "+")
                    if current_builder._last_list == (len(current_builder._buf), delimiter):
                        delimiter = alternate
                    tasks.append(("after_list", current_builder, delimiter))
                    for index, child in reversed(list(enumerate(items, start=1))):
                        tasks.append(
                            ("visit_list_item", child, current_builder, current_list_columns, delimiter, index)
                        )
                        if index != 1:
                            tasks.append(("list_separator", current_builder))
                continue

            if tag in {"em", "i"}:
                inner_builder = _MarkdownBuilder(current_builder._blockquote_depth)
                tasks.append(("after_marker", current_builder, inner_builder, "*"))
                tasks.extend(
                    ("visit", child, inner_builder, False, current_list_columns, current_in_link)
                    for child in reversed(current.children or [])
                )
                continue

            if tag in {"strong", "b"}:
                inner_builder = _MarkdownBuilder(current_builder._blockquote_depth)
                tasks.append(("after_marker", current_builder, inner_builder, "**"))
                tasks.extend(
                    ("visit", child, inner_builder, False, current_list_columns, current_in_link)
                    for child in reversed(current.children or [])
                )
                continue

            # CommonMark cannot nest links. Keep the outer destination and
            # walk any inner anchor as ordinary label content.
            if tag == "a" and not current_in_link:
                href = ""
                if current.attrs and "href" in current.attrs and current.attrs["href"] is not None:
                    href = str(current.attrs["href"])
                inner_builder = _MarkdownBuilder(current_builder._blockquote_depth)
                tasks.append(("after_link", current_builder, inner_builder, href))
                tasks.extend(
                    ("visit", child, inner_builder, False, current_list_columns, True)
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
                        current_list_columns,
                        current_in_link,
                    )
                )
            tasks.extend(
                ("visit", child, current_builder, next_preserve, current_list_columns, current_in_link)
                for child in reversed(current.children or [])
            )
            continue

        if kind == "after_heading":
            if not task[2]:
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
                        parent_builder.newline(trim=False)
                    parent_builder.raw("> " if line else ">")
                    parent_builder.raw(line)
            parent_builder.ensure_newlines(2)
            continue

        if kind == "after_list":
            task[1].ensure_newlines(2)
            task[1]._last_list = (len(task[1]._buf), task[2])
            continue

        if kind == "list_separator":
            task[1].ensure_newlines(1)
            continue

        if kind == "visit_list_item":
            li_node, current_builder, current_list_columns, delimiter, index = (
                task[1],
                task[2],
                task[3],
                task[4],
                task[5],
            )
            indent = current_builder._list_indent
            marker = f"{index}{delimiter} " if delimiter in (".", ")") else f"{delimiter} "
            # Budget the entire marker before emitting it. A continuation
            # must reach every column we opened, including across fragments.
            if current_list_columns + len(marker) <= _MAX_LIST_INDENT:
                current_list_columns += len(marker)
                current_builder.raw(marker)
                current_builder._list_indent = indent + len(marker)
                current_builder._item_start = True
                tasks.append(("after_list_item", current_builder, indent))
            tasks.extend(
                ("visit", child, current_builder, False, current_list_columns, False)
                for child in reversed(li_node.children or [])
            )
            continue

        if kind == "after_list_item":
            task[1]._list_indent = task[2]
            task[1]._item_start = False
            continue

        if kind == "flatten_list_item":
            li_node, current_builder, current_list_columns = task[1], task[2], task[3]
            current_builder.raw(" ")
            tasks.extend(
                ("visit", child, current_builder, False, current_list_columns, True)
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
                    # fragment() trims the blank line terminating a block.
                    if inner_builder._newline_count == 2:
                        parent_builder.ensure_newlines(2)
                    continue
                parent_builder.emphasis(content, marker)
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
        list_columns=0,
        html_passthrough=html_passthrough,
    )
    return builder.finish()
