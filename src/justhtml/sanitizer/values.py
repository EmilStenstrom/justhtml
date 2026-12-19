"""Literal and regular-expression rules for trusted sanitization policies."""

from __future__ import annotations

import re
from collections.abc import Collection
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class Regex:
    """A trusted whole-value regular expression in a sanitization allowlist."""

    pattern: str
    _compiled: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.pattern, str):
            raise TypeError("Regex.pattern must be a string")
        object.__setattr__(self, "_compiled", re.compile(self.pattern))


def _policy_name(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("Policy names must be strings")
    return value.strip().lower()


def _policy_names(values: Collection[str], field_name: str) -> set[str]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{field_name} must be a collection of names")
    return {name for value in values if (name := _policy_name(value))}


_ValueRules = Collection[str | Regex]


def _matches_value_rules(rules: _ValueRules, value: str) -> bool:
    return any(
        rule._compiled.fullmatch(value) is not None if isinstance(rule, Regex) else value == rule for rule in rules
    )


def _value_rules_signature(rules: _ValueRules) -> tuple[tuple[str, str], ...]:
    return tuple(sorted(("regex", rule.pattern) if isinstance(rule, Regex) else ("literal", rule) for rule in rules))
