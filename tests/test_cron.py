"""clock/cron.py reads five-field cron expressions the way cron does."""

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from daedalus.clock import cron

UTC = ZoneInfo("UTC")


def at(year, month, day, hour=0, minute=0, zone=UTC) -> float:
    return datetime(year, month, day, hour, minute, tzinfo=zone).timestamp()


def next_of(expr: str, start: float, zone=UTC) -> datetime:
    return datetime.fromtimestamp(cron.parse(expr).next_after(start, zone), zone)


SATURDAY_NOON = at(2026, 12, 26, 12, 0)  # 2026-12-26 is a Saturday


def test_every_minute_is_the_next_minute():
    assert next_of("* * * * *", SATURDAY_NOON) == datetime(2026, 12, 26, 12, 1, tzinfo=UTC)


def test_a_weekday_range_by_name_skips_the_weekend():
    assert next_of("30 8 * * mon-fri", SATURDAY_NOON) == datetime(2026, 12, 28, 8, 30, tzinfo=UTC)


def test_steps_and_an_hour_range():
    assert next_of("*/15 9-17 * * *", SATURDAY_NOON) == datetime(2026, 12, 26, 12, 15, tzinfo=UTC)
    late = at(2026, 12, 26, 17, 50)
    assert next_of("*/15 9-17 * * *", late) == datetime(2026, 12, 27, 9, 0, tzinfo=UTC)


def test_a_day_and_a_weekday_both_given_match_either_as_cron_does():
    # The 1st of the month OR a Monday: Monday the 28th comes before January 1st.
    assert next_of("0 9 1 * 1", SATURDAY_NOON) == datetime(2026, 12, 28, 9, 0, tzinfo=UTC)
    assert next_of("0 9 1 * *", SATURDAY_NOON) == datetime(2027, 1, 1, 9, 0, tzinfo=UTC)


def test_a_day_no_month_has_waits_for_a_month_that_has_it():
    assert next_of("0 9 31 * *", at(2026, 2, 1)) == datetime(2026, 3, 31, 9, 0, tzinfo=UTC)


def test_the_zone_is_the_schedules_and_the_answer_is_an_instant():
    ny = ZoneInfo("America/New_York")
    when = cron.parse("0 9 * * *").next_after(SATURDAY_NOON, ny)
    assert datetime.fromtimestamp(when, ny).hour == 9
    assert datetime.fromtimestamp(when, UTC).hour == 14  # 09:00 EST


def test_the_shorthands_and_sunday_as_seven():
    assert next_of("@monthly", SATURDAY_NOON) == datetime(2027, 1, 1, 0, 0, tzinfo=UTC)
    assert next_of("@hourly", SATURDAY_NOON) == datetime(2026, 12, 26, 13, 0, tzinfo=UTC)
    assert cron.parse("0 0 * * 7").weekdays == frozenset({0})
    assert cron.parse("0 0 * * sun,sat").weekdays == frozenset({0, 6})


def test_matches_agrees_with_next_after():
    expr = cron.parse("5 4 * * *")
    assert expr.matches(datetime(2026, 1, 1, 4, 5, tzinfo=UTC))
    assert not expr.matches(datetime(2026, 1, 1, 4, 6, tzinfo=UTC))


@pytest.mark.parametrize(
    ("expr", "says"),
    [
        ("* * * *", "has 4"),
        ("60 * * * *", "minute field '60' has 60, outside 0 to 59"),
        ("* * * * 8", "day of the week field '8' has 8, outside 0 to 7"),
        ("5-1 * * * *", "runs backwards"),
        ("x * * * *", "'x', which is not a number"),
        ("* * * foo *", "'foo', which is not a number"),
        ("1,,2 * * * *", "empty entry"),
    ],
)
def test_a_bad_expression_says_which_field_and_why(expr, says):
    with pytest.raises(ValueError, match=says):
        cron.parse(expr)


def test_an_expression_that_never_fires_within_a_year_is_refused():
    with pytest.raises(ValueError, match="names no minute in the coming year"):
        cron.parse("0 0 30 feb *").next_after(SATURDAY_NOON, UTC)


def test_zone_names_the_bad_zone():
    assert str(cron.zone("UTC")) == "UTC"
    with pytest.raises(ValueError, match="'Mars/Olympus' is not a time zone name"):
        cron.zone("Mars/Olympus")


def test_describe_reads_as_a_time():
    assert cron.describe(SATURDAY_NOON) == "2026-12-26 12:00 UTC"
