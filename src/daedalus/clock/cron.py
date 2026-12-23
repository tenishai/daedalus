"""Five-field cron expressions, read the way cron reads them.

`minute hour day-of-month month day-of-week`, each a `*`, a number, a range
`a-b`, a step `*/n` or `a-b/n`, or a list of those; months and weekdays also by
their three-letter names; `@hourly`, `@daily`, `@weekly` and `@monthly` as
shorthands. Sunday is 0 or 7. As in cron, when both the day-of-month and the
day-of-week are restricted a day matching either one counts.

No dependency: the base install carries pydantic, pyyaml, click and litellm and
nothing else (ARCHITECTURE.md), and a bundle's schedules are few.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

_ALIASES = {
    "@hourly": "0 * * * *",
    "@daily": "0 0 * * *",
    "@midnight": "0 0 * * *",
    "@weekly": "0 0 * * 0",
    "@monthly": "0 0 1 * *",
}
_MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
_DAYS = ["sun", "mon", "tue", "wed", "thu", "fri", "sat"]
#: Field name, lowest, highest, names (if any) in order from the lowest.
_FIELDS = (
    ("minute", 0, 59, None),
    ("hour", 0, 23, None),
    ("day of the month", 1, 31, None),
    ("month", 1, 12, _MONTHS),
    ("day of the week", 0, 7, _DAYS),
)
#: How far ahead `next_after` looks before giving up: a year covers every
#: expression that can fire at all except ones naming the 30th of February.
_HORIZON = timedelta(days=366)


@dataclass(frozen=True)
class Cron:
    minutes: frozenset[int]
    hours: frozenset[int]
    days: frozenset[int]
    months: frozenset[int]
    weekdays: frozenset[int]  # 0 = Sunday … 6 = Saturday
    any_day: bool  # the day-of-month field was `*`
    any_weekday: bool  # the day-of-week field was `*`
    text: str

    def matches(self, when: datetime) -> bool:
        return (
            when.minute in self.minutes
            and when.hour in self.hours
            and when.month in self.months
            and self._day_ok(when)
        )

    def next_after(self, now: float, zone: ZoneInfo) -> float:
        """The first minute strictly after `now` (unix seconds) this expression
        names, in `zone`, as unix seconds. Raises ValueError past a year."""
        start = datetime.fromtimestamp(now, zone).replace(second=0, microsecond=0)
        when = start + timedelta(minutes=1)
        end = start + _HORIZON
        while when <= end:
            if when.month not in self.months:
                # Skip to the first day of the next month.
                first = when.replace(day=1, hour=0, minute=0)
                when = (first + timedelta(days=32)).replace(day=1)
                continue
            if not self._day_ok(when):
                when = (when + timedelta(days=1)).replace(hour=0, minute=0)
                continue
            if when.hour not in self.hours:
                when = (when + timedelta(hours=1)).replace(minute=0)
                continue
            if when.minute not in self.minutes:
                when += timedelta(minutes=1)
                continue
            return when.timestamp()
        raise ValueError(f"{self.text!r} names no minute in the coming year")

    def _day_ok(self, when: datetime) -> bool:
        day_ok = when.day in self.days
        weekday_ok = (when.weekday() + 1) % 7 in self.weekdays
        if self.any_day:
            return weekday_ok
        if self.any_weekday:
            return day_ok
        return day_ok or weekday_ok


def parse(text: str) -> Cron:
    """A Cron from its expression; ValueError says which field is wrong and why."""
    expr = _ALIASES.get(text.strip().lower(), text.strip())
    fields = expr.split()
    if len(fields) != 5:
        raise ValueError(
            f"a schedule has five fields (minute hour day month weekday), "
            f"{text!r} has {len(fields)}"
        )
    values = []
    for field, (name, low, high, names) in zip(fields, _FIELDS, strict=True):
        try:
            values.append(frozenset(_field(field, low, high, names)))
        except ValueError as exc:
            raise ValueError(f"{text!r}: the {name} field {field!r} {exc}") from None
    weekdays = {0 if d == 7 else d for d in values[4]}
    return Cron(
        minutes=values[0],
        hours=values[1],
        days=values[2],
        months=values[3],
        weekdays=frozenset(weekdays),
        any_day=fields[2] == "*",
        any_weekday=fields[4] == "*",
        text=text.strip(),
    )


def _field(field: str, low: int, high: int, names: list[str] | None) -> set[int]:
    out: set[int] = set()
    for part in field.split(","):
        if not part:
            raise ValueError("has an empty entry")
        step = 1
        if "/" in part:
            part, step_text = part.split("/", 1)
            step = _number(step_text, 1, high, None)
        if part == "*":
            first, last = low, high
        elif "-" in part:
            a, b = part.split("-", 1)
            first, last = _number(a, low, high, names), _number(b, low, high, names)
            if first > last:
                raise ValueError(f"runs backwards ({first} to {last})")
        else:
            first = _number(part, low, high, names)
            last = high if step > 1 else first
        out.update(range(first, last + 1, step))
    return out


def _number(text: str, low: int, high: int, names: list[str] | None) -> int:
    if names and text.lower() in names:
        return names.index(text.lower()) + (1 if names is _MONTHS else 0)
    if not text.isdigit():
        raise ValueError(f"has {text!r}, which is not a number")
    value = int(text)
    if not low <= value <= high:
        raise ValueError(f"has {value}, outside {low} to {high}")
    return value


def zone(name: str) -> ZoneInfo:
    """A ZoneInfo, or ValueError naming the bad zone (the bundle validator calls it)."""
    try:
        return ZoneInfo(name)
    except Exception:
        raise ValueError(
            f"{name!r} is not a time zone name (try UTC or America/New_York)"
        ) from None


def describe(when: float, zone: ZoneInfo | None = None) -> str:
    """A time for a sentence: `2026-12-22 09:00 UTC`."""
    stamp = datetime.fromtimestamp(when, zone or ZoneInfo("UTC"))
    return stamp.strftime("%Y-%m-%d %H:%M %Z")


def now() -> float:
    return time.time()
