"""Parsing of numbers with SPICE-style engineering suffixes (1k, 10u, 2meg, ...)."""
from __future__ import annotations

import re

from .errors import NetlistError

_SUFFIXES = {
    "t": 1e12,
    "g": 1e9,
    "k": 1e3,
    "m": 1e-3,
    "u": 1e-6,
    "n": 1e-9,
    "p": 1e-12,
    "f": 1e-15,
}
_NUMBER = re.compile(r"^([+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)([a-z]*)$", re.IGNORECASE)


def parse_value(text: str) -> float:
    """Convert text such as ``'4.7k'``, ``'100n'``, ``'1meg'`` or ``'5V'`` to a float.

    Letters after the scale factor are ignored (so ``10pF`` is 10e-12), as in SPICE.
    """
    match = _NUMBER.match(text.strip())
    if not match:
        raise NetlistError(f"invalid number '{text}'")
    number, suffix = match.groups()
    value = float(number)
    suffix = suffix.lower()
    if suffix.startswith("meg"):
        return value * 1e6
    if suffix and suffix[0] in _SUFFIXES:
        return value * _SUFFIXES[suffix[0]]
    return value
