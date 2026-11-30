"""Day-level calendar features for any date, the same rules as colab_kit features.calendar_table
(US federal holidays by rule with observed weekdays, NYC events, pre-holiday flag). Pure Python so
the dashboard container does not need PySpark."""
from datetime import date, timedelta


def _nth_weekday(y, m, weekday, n):
    """n-th (1-based) given weekday (Mon=0) of a month; n = -1 for the last one."""
    if n > 0:
        d = date(y, m, 1)
        d += timedelta(days=(weekday - d.weekday()) % 7)
        return d + timedelta(weeks=n - 1)
    d = date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1)
    return d - timedelta(days=(d.weekday() - weekday) % 7)


def federal_holidays(year):
    days = {
        date(year, 1, 1): "new_year", _nth_weekday(year, 1, 0, 3): "mlk_day",
        _nth_weekday(year, 2, 0, 3): "presidents_day", _nth_weekday(year, 5, 0, -1): "memorial_day",
        date(year, 6, 19): "juneteenth", date(year, 7, 4): "independence_day",
        _nth_weekday(year, 9, 0, 1): "labor_day", _nth_weekday(year, 10, 0, 2): "columbus_day",
        date(year, 11, 11): "veterans_day", _nth_weekday(year, 11, 3, 4): "thanksgiving",
        date(year, 12, 25): "christmas",
    }
    for d, name in list(days.items()):
        if d.weekday() == 5:
            days.setdefault(d - timedelta(days=1), name + "_observed")
        elif d.weekday() == 6:
            days.setdefault(d + timedelta(days=1), name + "_observed")
    return days


def local_events(year):
    thanksgiving = _nth_weekday(year, 11, 3, 4)
    return {
        date(year, 10, 31): "halloween", _nth_weekday(year, 6, 6, -1): "pride",
        _nth_weekday(year, 11, 6, 1): "nyc_marathon", date(year, 12, 31): "nye",
        thanksgiving - timedelta(days=1): "thanksgiving_eve", date(year, 12, 24): "christmas_eve",
    }


def day_features(d: date) -> dict:
    """dow (Mon=1), is_weekend, is_holiday, is_pre_holiday, special_day, day_type, month for one date."""
    hol, ev = {}, {}
    for y in (d.year - 1, d.year, d.year + 1):
        hol.update(federal_holidays(y))
        ev.update(local_events(y))
    is_hol = d in hol
    pre = (d + timedelta(days=1)) in hol
    special = hol.get(d) or ev.get(d) or "none"
    day_type = "holiday" if is_hol else "event" if d in ev else "pre_holiday" if pre else "normal"
    return {"dow": d.isoweekday(), "month": d.month, "is_weekend": int(d.weekday() >= 5), "is_holiday": int(is_hol),
            "is_pre_holiday": int(pre), "special_day": special, "day_type": day_type}
