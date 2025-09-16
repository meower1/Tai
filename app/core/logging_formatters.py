"""Custom logging formatters that render Hijri dates and Tehran time."""
from __future__ import annotations

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from uvicorn.logging import AccessFormatter, DefaultFormatter

_TEHRAN_TZ = ZoneInfo("Asia/Tehran")



_GREGORIAN_DAY_OFFSETS = (0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334)


def _gregorian_to_jalali(year: int, month: int, day: int) -> tuple[int, int, int]:
    """Convert a Gregorian date to its Jalali (Solar Hijri) equivalent."""
    if year > 1600:
        jalali_year = 979
        year -= 1600
    else:
        jalali_year = 0
        year -= 621

    if month > 2:
        year_adjusted = year + 1
    else:
        year_adjusted = year

    days = (
        (365 * year)
        + ((year_adjusted + 3) // 4)
        - ((year_adjusted + 99) // 100)
        + ((year_adjusted + 399) // 400)
        - 80
        + day
        + _GREGORIAN_DAY_OFFSETS[month - 1]
    )

    jalali_year += 33 * (days // 12053)
    days %= 12053
    jalali_year += 4 * (days // 1461)
    days %= 1461

    if days > 365:
        jalali_year += (days - 1) // 365
        days = (days - 1) % 365

    if days < 186:
        jalali_month = 1 + days // 31
        jalali_day = 1 + days % 31
    else:
        jalali_month = 7 + (days - 186) // 30
        jalali_day = 1 + (days - 186) % 30

    return jalali_year, jalali_month, jalali_day


class _HijriTimeMixin:
    """Shared implementation for providing Hijri date and Tehran time."""

    def formatTime(self, record, datefmt=None):  # type: ignore[override]
        moment_utc = datetime.fromtimestamp(record.created, tz=timezone.utc)
        moment_local = moment_utc.astimezone(_TEHRAN_TZ)
        jy, jm, jd = _gregorian_to_jalali(
            moment_local.year, moment_local.month, moment_local.day
        )
        jalali_date = f"{jy:04d}-{jm:02d}-{jd:02d}"
        time_component = moment_local.strftime("%H:%M:%S")

        return f"{jalali_date} {time_component}"


class HijriDefaultFormatter(_HijriTimeMixin, DefaultFormatter):
    """Default formatter that emits timestamps in Hijri and Tehran local time."""


class HijriAccessFormatter(_HijriTimeMixin, AccessFormatter):
    """Access log formatter with Hijri dates and Tehran local time."""


__all__ = [
    "HijriDefaultFormatter",
    "HijriAccessFormatter",
]
