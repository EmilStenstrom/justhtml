"""Sanitizer policy types, defaults, sealing, and compilation."""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib import import_module
from typing import TYPE_CHECKING, Any, cast

from justhtml.core.types import ParseError
from justhtml.core.whitespace import split_html_whitespace
from justhtml.selector import DEFAULT_SELECTOR_LIMITS, SelectorLimits

from .attributes import _allowed_attributes_signature, _AllowedAttributes, _normalize_allowed_attributes
from .css import _css_properties_signature, _CssProperties, _normalize_css_properties
from .url import (
    DisallowedTagHandling,
    UnsafeHandling,
    UnsafeHtmlError,
    UrlPolicy,
    _url_policy_signature,
)
from .values import _policy_names

if TYPE_CHECKING:
    from collections.abc import Collection


@dataclass(slots=True)
class UnsafeHandler:
    """Centralized handler for security findings.

    This is intentionally a small stateful object so multiple sanitization-
    related passes/transforms can share the same unsafe-handling behavior and
    (in collect mode) append into the same error list.
    """

    unsafe_handling: UnsafeHandling

    # Optional external sink (e.g. a JustHTML document's .errors list).
    # When set and unsafe_handling == "collect", security findings are written
    # into that list so multiple components can share a single sink.
    sink: list[ParseError] | None = None

    _errors: list[ParseError] | None = None

    def reset(self) -> None:
        if self.unsafe_handling != "collect":
            self._errors = None
            return

        if self.sink is None:
            self._errors = []
            return

        # Remove previously collected security findings from the shared sink to
        # avoid accumulating duplicates across multiple runs.
        errors = self.sink
        write_i = 0
        for e in errors:
            if e.category == "security":
                continue
            errors[write_i] = e
            write_i += 1
        del errors[write_i:]

    def collected(self) -> list[ParseError]:
        src = self.sink if self.sink is not None else self._errors
        if not src:
            return []

        if self.sink is not None:
            out = [e for e in src if e.category == "security"]
        else:
            out = list(src)
        out.sort(
            key=lambda e: (
                e.line if e.line is not None else 1_000_000_000,
                e.column if e.column is not None else 1_000_000_000,
            )
        )
        return out

    def handle(self, msg: str, *, node: Any | None = None) -> None:
        mode = self.unsafe_handling
        if mode == "strip":
            return
        if mode == "raise":
            raise UnsafeHtmlError(msg)
        if mode == "collect":
            dest = self.sink
            if dest is None:
                if self._errors is None:
                    self._errors = []
                dest = self._errors

            line: int | None = None
            column: int | None = None
            if node is not None:
                # Best-effort: use node origin metadata when enabled.
                # This stays allocation-light and avoids any input re-parsing.
                line = node.origin_line
                column = node.origin_col

            dest.append(
                ParseError(
                    "unsafe-html",
                    line=line,
                    column=column,
                    category="security",
                    message=msg,
                )
            )
            return
        raise AssertionError(f"Unhandled unsafe_handling: {mode!r}")


@dataclass(frozen=True, slots=True)
class CompiledSanitizationPolicy:
    """Cached sanitizer execution plan for a normalized policy."""

    policy: SanitizationPolicy
    signature: tuple[Any, ...]
    transforms: tuple[Any, ...]

    def apply_to(self, node: Any, *, errors: list[ParseError] | None = None) -> None:
        from justhtml.transforms import apply_compiled_transforms  # noqa: PLC0415

        apply_compiled_transforms(node, self.transforms, errors=errors)


@dataclass(frozen=True, slots=True)
class SanitizationPolicy:
    """An allow-list driven policy for sanitizing a parsed DOM.

    This API is intentionally small. The implementation will interpret these
    fields strictly.

    - Tags not in `allowed_tags` are disallowed.
    - Attributes not in `allowed_attributes[tag]` (or `allowed_attributes["*"]`)
      are disallowed.
    - Attribute mappings constrain whole values with literals or `Regex` rules.
    - URL-valued attributes also undergo `url_policy` checks.

    All tag and attribute names are expected to be ASCII-lowercase.
    """

    allowed_tags: frozenset[str]
    allowed_attributes: _AllowedAttributes

    if TYPE_CHECKING:

        def __init__(
            self,
            allowed_tags: Collection[str],
            allowed_attributes: _AllowedAttributes,
            url_policy: UrlPolicy = ...,
            drop_comments: bool = True,
            drop_doctype: bool = True,
            drop_content_tags: Collection[str] = ...,
            allowed_css_properties: _CssProperties = ...,
            force_link_rel: Collection[str] = ...,
            unsafe_handling: UnsafeHandling = "strip",
            disallowed_tag_handling: DisallowedTagHandling = "unwrap",
            strip_invisible_unicode: bool = True,
            selector_limits: SelectorLimits = DEFAULT_SELECTOR_LIMITS,
        ) -> None: ...

    # URL handling.
    url_policy: UrlPolicy = field(default_factory=UrlPolicy)

    drop_comments: bool = True
    drop_doctype: bool = True

    # Dangerous containers whose text payload should not be preserved.
    drop_content_tags: Collection[str] = field(default_factory=lambda: {"script", "style"})

    # Inline style allowlist.
    # Only applies when the `style` attribute is allowed for a tag.
    # If empty, inline styles are effectively disabled (style attributes are dropped).
    allowed_css_properties: _CssProperties = field(default_factory=set)

    # Link hardening.
    # If non-empty, ensure these tokens are present in <a rel="...">.
    # (The sanitizer will merge tokens; it will not remove existing ones.)
    force_link_rel: Collection[str] = field(default_factory=set)

    # Determines how unsafe input is handled.
    #
    # - "strip": Default. Remove/drop unsafe constructs and keep going.
    # - "raise": Raise UnsafeHtmlError on the first unsafe construct.
    #
    # This is intentionally a string mode (instead of a boolean) so we can add
    # more behaviors over time without changing the API shape.
    unsafe_handling: UnsafeHandling = "strip"

    # Determines how disallowed tags are handled.
    #
    # - "unwrap": Default. Drop the tag but keep/sanitize its children.
    # - "escape": Emit original tag tokens as text, keep/sanitize children.
    # - "drop": Drop the entire disallowed subtree.
    disallowed_tag_handling: DisallowedTagHandling = "unwrap"

    # Strip invisible Unicode commonly abused for obfuscation in text and
    # attribute values, such as variation selectors, zero-width/bidi controls,
    # and private-use characters.
    strip_invisible_unicode: bool = True

    # Resource limits used by selector parsing and matching in sanitization
    # transform pipelines. Applications with known-large documents/selectors
    # can raise these while keeping conservative defaults for untrusted input.
    selector_limits: SelectorLimits = DEFAULT_SELECTOR_LIMITS

    _unsafe_handler: UnsafeHandler = field(
        default_factory=lambda: UnsafeHandler("strip"),
        init=False,
        repr=False,
        compare=False,
    )

    # Internal caches to avoid per-node allocations in hot paths.
    _allowed_attrs_global: frozenset[str] = field(
        default_factory=frozenset,
        init=False,
        repr=False,
        compare=False,
    )
    _allowed_attrs_by_tag: dict[str, frozenset[str]] = field(
        default_factory=dict,
        init=False,
        repr=False,
        compare=False,
    )

    # Cache for the compiled `Sanitize(policy=...)` execution plan.
    _compiled_sanitize_policy: CompiledSanitizationPolicy | None = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        if not isinstance(self.url_policy, UrlPolicy):
            raise TypeError("SanitizationPolicy.url_policy must be a UrlPolicy")
        normalized_tags = frozenset(_policy_names(self.allowed_tags, "allowed_tags"))
        object.__setattr__(self, "allowed_tags", normalized_tags)
        object.__setattr__(self, "allowed_attributes", _normalize_allowed_attributes(self.allowed_attributes))

        normalized_drop_content_tags = _policy_names(self.drop_content_tags, "drop_content_tags")
        object.__setattr__(self, "drop_content_tags", normalized_drop_content_tags)

        object.__setattr__(self, "allowed_css_properties", _normalize_css_properties(self.allowed_css_properties))

        rel_values = _policy_names(self.force_link_rel, "force_link_rel")
        rel_tokens = {token for value in rel_values for token in split_html_whitespace(value)}
        object.__setattr__(self, "force_link_rel", rel_tokens)

        unsafe_handling = str(self.unsafe_handling)
        if unsafe_handling not in {"strip", "raise", "collect"}:
            raise ValueError("Invalid unsafe_handling. Expected one of: 'strip', 'raise', 'collect'")
        object.__setattr__(self, "unsafe_handling", unsafe_handling)

        disallowed_tag_handling = str(self.disallowed_tag_handling)
        if disallowed_tag_handling not in {"unwrap", "escape", "drop"}:
            raise ValueError("Invalid disallowed_tag_handling. Expected one of: 'unwrap', 'escape', 'drop'")
        object.__setattr__(self, "disallowed_tag_handling", disallowed_tag_handling)
        object.__setattr__(self, "strip_invisible_unicode", bool(self.strip_invisible_unicode))
        if not isinstance(self.selector_limits, SelectorLimits):
            raise TypeError("SanitizationPolicy.selector_limits must be a SelectorLimits instance")

        # Centralize unsafe-handling logic so multiple passes can share it.
        handler = UnsafeHandler(cast("UnsafeHandling", unsafe_handling))
        handler.reset()
        object.__setattr__(self, "_unsafe_handler", handler)

        style_allowed = any("style" in attrs for attrs in self.allowed_attributes.values())
        if style_allowed and not self.allowed_css_properties:
            raise ValueError(
                "SanitizationPolicy allows the 'style' attribute but allowed_css_properties is empty. "
                "Either remove 'style' from allowed_attributes or set allowed_css_properties (for example CSS_PRESET_TEXT)."
            )

        allowed_attributes = self.allowed_attributes
        allowed_global = frozenset(allowed_attributes.get("*", ()))
        by_tag: dict[str, frozenset[str]] = {}
        for tag, attrs in allowed_attributes.items():
            if tag == "*":
                continue
            by_tag[tag] = frozenset(allowed_global.union(attrs))
        object.__setattr__(self, "_allowed_attrs_global", allowed_global)
        object.__setattr__(self, "_allowed_attrs_by_tag", by_tag)

    def reset_collected_security_errors(self) -> None:
        self._unsafe_handler.reset()

    def collected_security_errors(self) -> list[ParseError]:
        return self._unsafe_handler.collected()

    def handle_unsafe(self, msg: str, *, node: Any | None = None) -> None:
        self._unsafe_handler.handle(msg, node=node)

    @property
    def _compiled_sanitize_transforms(self) -> tuple[Any, ...] | None:
        compiled_policy = self._compiled_sanitize_policy
        if compiled_policy is None:
            return None
        return compiled_policy.transforms

    @property
    def _compiled_sanitize_signature(self) -> Any:
        compiled_policy = self._compiled_sanitize_policy
        if compiled_policy is None:
            return None
        return compiled_policy.signature

    def compile(self) -> CompiledSanitizationPolicy:
        return _compiled_sanitization_policy_for_policy(self)


def _compiled_sanitization_policy_for_policy(policy: SanitizationPolicy) -> CompiledSanitizationPolicy:
    from justhtml.transforms import Sanitize, compile_transforms  # noqa: PLC0415

    signature = _sanitization_policy_signature(policy)
    compiled_policy = policy._compiled_sanitize_policy
    if compiled_policy is None or compiled_policy.signature != signature:
        compiled_transforms = tuple(
            compile_transforms(
                (Sanitize(policy=policy),),
            )
        )
        compiled_policy = CompiledSanitizationPolicy(
            policy=policy,
            signature=signature,
            transforms=compiled_transforms,
        )
        object.__setattr__(policy, "_compiled_sanitize_policy", compiled_policy)
    return compiled_policy


def _sanitization_policy_signature(policy: SanitizationPolicy) -> tuple[Any, ...]:
    allowed_attributes_sig = _allowed_attributes_signature(policy.allowed_attributes)

    return (
        tuple(sorted(str(tag).lower() for tag in policy.allowed_tags)),
        allowed_attributes_sig,
        tuple(sorted(str(tag).lower() for tag in policy.drop_content_tags)),
        _css_properties_signature(policy.allowed_css_properties),
        tuple(sorted(str(token).lower() for token in policy.force_link_rel)),
        policy.disallowed_tag_handling,
        policy.strip_invisible_unicode,
        policy.selector_limits,
        _url_policy_signature(policy.url_policy),
    )


_policy_defaults = import_module(".policy_defaults", __package__)

CSS_PRESET_TEXT: frozenset[str] = _policy_defaults.CSS_PRESET_TEXT
DEFAULT_DOCUMENT_POLICY: SanitizationPolicy = _policy_defaults.DEFAULT_DOCUMENT_POLICY
DEFAULT_POLICY: SanitizationPolicy = _policy_defaults.DEFAULT_POLICY
_seal_url_policy = cast("Any", _policy_defaults._seal_url_policy)


def _default_policy_for_root_name(name: str) -> SanitizationPolicy:
    return DEFAULT_DOCUMENT_POLICY if name == "#document" else DEFAULT_POLICY
