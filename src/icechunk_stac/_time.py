"""Instants as integer nanoseconds since the Unix epoch, and STAC datetime intervals.

The ``timestamp`` indexes hold nanoseconds and ``ic.Range`` is half-open, so a closed
STAC interval ``[a, b]`` becomes ``a <= v < b + 1ns``. Python datetimes stop at
microseconds; these helpers keep nanoseconds exact.
"""

import calendar
import datetime
import re
from typing import Any

__all__ = ["DatetimeLike", "Interval", "format_ns", "parse_instant", "parse_interval"]

type DatetimeLike = str | datetime.datetime | datetime.date | None
# closed interval [lo, hi] in nanoseconds; None is an open end
type Interval = tuple[int | None, int | None]

NS = 1_000_000_000
UTC = datetime.UTC

_RFC3339 = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})[Tt ](\d{2}):(\d{2}):(\d{2})(\.\d+)?"
    r"([Zz]|[+-]\d{2}:\d{2})?$"
)
_PARTIAL = re.compile(r"^(\d{4})(?:-(\d{2})(?:-(\d{2}))?)?$")


def _epoch_ns(y: int, mo: int, d: int, h: int = 0, mi: int = 0, s: int = 0) -> int:
    datetime.datetime(y, mo, d, h, mi, min(s, 59), tzinfo=UTC)  # validates the fields
    return calendar.timegm((y, mo, d, h, mi, s, 0, 0, 0)) * NS


def _offset_ns(tz: str | None) -> int:
    if tz is None or tz in "Zz":
        return 0  # a missing offset is UTC, as in pystac-client
    sign = -1 if tz[0] == "-" else 1
    hh, mm = tz[1:].split(":")
    return sign * (int(hh) * 3600 + int(mm) * 60) * NS


def _datetime_ns(dt: datetime.datetime) -> int:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    dt = dt.astimezone(UTC)
    whole = calendar.timegm(dt.timetuple()) * NS
    return whole + dt.microsecond * 1000


def _period(value: Any) -> Interval:
    """The closed interval a single value stands for: an instant, or a whole year,
    month or day for a partial date."""
    if isinstance(value, datetime.datetime):
        t = _datetime_ns(value)
        return t, t
    if isinstance(value, datetime.date):
        start = _epoch_ns(value.year, value.month, value.day)
        return start, start + 86400 * NS - 1
    if not isinstance(value, str):
        raise TypeError(f"unsupported datetime value: {value!r}")
    s = value.strip()
    if m := _RFC3339.match(s):
        y, mo, d, h, mi, sec = (int(g) for g in m.groups()[:6])
        frac = (m.group(7) or ".")[1:]
        if len(frac) > 9:
            raise ValueError(f"{value!r}: finer than nanoseconds")
        t = _epoch_ns(y, mo, d, h, mi, sec) + int(frac.ljust(9, "0")) - _offset_ns(m[8])
        return t, t
    if m := _PARTIAL.match(s):
        y = int(m[1])
        if m[3] is not None:
            start = _epoch_ns(y, int(m[2]), int(m[3]))
            return start, start + 86400 * NS - 1
        if m[2] is not None:
            mo = int(m[2])
            nxt = (y + 1, 1) if mo == 12 else (y, mo + 1)
            return _epoch_ns(y, mo, 1), _epoch_ns(*nxt, 1) - 1
        return _epoch_ns(y, 1, 1), _epoch_ns(y + 1, 1, 1) - 1
    raise ValueError(f"not an RFC 3339 datetime: {value!r}")


def parse_instant(value: str | datetime.datetime) -> int:
    """An RFC 3339 datetime (string or `datetime`; naive means UTC) in nanoseconds."""
    lo, hi = _period(value)
    if lo != hi:
        raise ValueError(f"not a full datetime: {value!r}")
    assert lo is not None
    return lo


def _is_open(v: Any) -> bool:
    return v is None or (isinstance(v, str) and v.strip() in ("", ".."))


def parse_interval(value: Any) -> Interval:
    """A STAC ``datetime`` search parameter as a closed interval in nanoseconds.

    Accepts what pystac-client accepts: an RFC 3339 instant, ``"a/b"`` with ``".."``
    or an empty string for an open end, a `datetime` or `date`, a 2-sequence of those
    (``None`` for an open end), and partial dates (``"2024"``, ``"2024-06"``,
    ``"2024-06-01"``) standing for the whole period.
    """
    if isinstance(value, str) and "/" in value:
        parts: list[Any] = value.split("/")
        if len(parts) != 2:
            raise ValueError(f"datetime interval {value!r}: expected 'start/end'")
    elif isinstance(value, (list, tuple)):
        parts = list(value)
        if len(parts) == 1:
            parts = [parts[0], parts[0]]
        if len(parts) != 2:
            raise ValueError(f"datetime interval {value!r}: expected 2 items")
    else:
        if _is_open(value):
            raise ValueError("datetime: an instant must not be open")
        return _period(value)
    start, end = parts
    if _is_open(start) and _is_open(end):
        raise ValueError(f"datetime interval {value!r}: both ends are open")
    lo = None if _is_open(start) else _period(start)[0]
    hi = None if _is_open(end) else _period(end)[1]
    if lo is not None and hi is not None and lo > hi:
        raise ValueError(f"datetime interval {value!r}: start is after end")
    return lo, hi


def format_ns(t: int) -> str:
    """Nanoseconds as an RFC 3339 UTC string with nine fraction digits."""
    secs, frac = divmod(t, NS)
    dt = datetime.datetime.fromtimestamp(secs, UTC)
    return f"{dt:%Y-%m-%dT%H:%M:%S}.{frac:09d}Z"
