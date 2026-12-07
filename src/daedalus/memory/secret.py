"""A secret said in a sentence (#316).

techne redacts what has a credential's shape when it stores: a vendor's token
prefix, `password=...`, a `--token` flag. It does not see "the password for
the label printer is Tr0ub4dor&3". Until it does, what daedalus writes into
the store goes through redact() first, and the memory filter asks
names_a_secret() before it takes a row out of memory.

This is a pattern and no more. It sees a value that looks made up (letters
with digits or symbols) after a word that names a secret. A password made of
plain words is not seen here; the filter's reader is the net for that one.
English only. Nothing is imported: no store, no model.
"""

from __future__ import annotations

import re

# The marker techne writes for `password=value`, so a reader that knows
# techne's markers knows this one.
MARK = "<redacted:lowered-credential>"

_NAMES = (
    r"pass(?:word|code|phrase)|passwd|pwd|pin|secret|api[ _-]?key|access[ _-]?key"
    r"|private[ _-]?key|token|credentials?|login"
)
_NAMED = re.compile(rf"(?i)\b(?:{_NAMES})s?\b")
# The name, up to five words that are not a second verb ("for the label
# printer"), then "is" or a colon, then one run of characters. The quote
# before the colon is a tool call's arguments: {"password": "..."}.
_SAID = re.compile(
    rf"(?i)(\b({_NAMES})s?\b"
    r"(?:[ \t]+(?!(?:is|was|are|and|but|or|so)\b)[^\s.,;:!?=]+){0,5}?"
    r"(?:[ \t]+(?:is|was|are)[ \t]+|[\"']?[ \t]*[:=][ \t]*))"
    r"(\S+)"
)
# "300k/day", "4096", "200,000": a count, as in "the token limit is ...".
_COUNT = re.compile(r"\d[\d,.]*[A-Za-z%/]{0,8}")
_DIGITS_ARE_SECRET = frozenset({"pin", "passcode", "password", "passwd", "pwd"})
# What may stand around a value and is not part of it: quotes, and the closing
# of the JSON a recorded tool call is written in.
_OPENS = "\"'`\\"
_CLOSES = _OPENS + ")]},"
_ENDS = ".;!?"


def _hide(found: re.Match) -> str:
    said = found.group(3)
    value = said.lstrip(_OPENS).rstrip(_CLOSES + _ENDS)
    opened = said[: len(said) - len(said.lstrip(_OPENS))]
    closed = "".join(c for c in said[len(said.rstrip(_CLOSES + _ENDS)) :] if c in _CLOSES)
    if value.startswith(("<redacted:", "$", "http://", "https://")):
        return found.group(0)
    if value.isdigit():
        secret = len(value) >= 4 and found.group(2).casefold() in _DIGITS_ARE_SECRET
    else:
        secret = (
            len(value) >= 6
            and not _COUNT.fullmatch(value)
            and re.search(r"[A-Za-z]", value) is not None
            and re.search(r"[\d!@#$%^&*+=~]", value) is not None
        )
    return found.group(1) + opened + MARK + closed if secret else found.group(0)


def redact(text: str) -> str:
    """`text` with the value of a secret said in a sentence replaced by MARK:
    "the password for the printer is Tr0ub4dor&3" keeps everything up to
    "is". Quotes and closing brackets around the value stay, so the arguments
    of a recorded tool call still read as what they were. Text with no such
    value comes back unchanged."""
    return _SAID.sub(_hide, text)


def names_a_secret(text: str) -> bool:
    """True when `text` has a word that names a secret (password, passcode,
    key, token, ...). It does not say the text holds one."""
    return _NAMED.search(text) is not None
