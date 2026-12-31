"""F81 -- a real event garage's plan is checked well inside the time a save waits.

`validate-plan` probes every space class on every date a plan names, at every
entry time and stay length its rules make interesting. A garage with a hundred
event dates was probed on each of them one by one, so a plan an owner would really
write was refused, or took longer to check than the platform waits for a plan to be
saved. Now:

* the plan is probed on one date of each KIND -- alike in weekday, in the windows
  that name it, and in what the clock does over the days a probe stay reaches --
  in one space class of each kind, covered by the same rules, and at one occupancy
  figure of each kind, reaching the same fill rules; a window's own conditions are
  asked once for all the classes and figures of one entry and exit; and it finds
  exactly what walking every date, class and figure in probe order finds, each
  finding with the same first probe;
* a check's budget is its WORK, worked out before a probe is built from what each
  part of a probe was measured to cost (`check_work`), not a count of probes times
  rules: two plans with the same count took times a factor of two apart;
* a busy event garage's plan -- with busy pricing, an EV class or a second event
  series too -- a big arena garage with all of them and games, concerts and
  holidays on up to 229 dates, and a seven-class garage with an event on 160 dates
  are checked in a few seconds, well inside the budget;
* a plan far past any garage's is refused before a probe is built, in the words a
  rate screen already shows ("These rates could not be read. Check what you
  entered and try again.").

`scripts/fail_controls.py` takes out each part and requires red.
"""

from __future__ import annotations

import dataclasses
import time
from datetime import date, timedelta

import pytest

from rate_engine import engine, validator
from rate_engine.contract import run_validate
from rate_engine.engine import Stay
from rate_engine.plan import load_plan

#: The most seconds a plan below may take to check: half of the platform's
#: PLAN_SAVE_CHECK_MS, the thirty seconds it waits for the engine's check when a
#: plan is saved. Measured as the processor time of the check itself, not the
#: time on the clock: on a shared machine the clock also counts every other
#: program's turn, so the same check read anywhere from 4 to 14 seconds there,
#: while the work it does stays the same. Seconds still depend on the machine;
#: the guard that holds on any machine is the work share below
#: (`test_every_real_garage_plan_here_sits_well_inside_the_budget`: each plan's
#: `check_work` at most 0.5 of `MAX_CHECK_WORK`, the big arena garages 0.6).
WELL_INSIDE_A_SAVE = 15.0

#: The most processor seconds a plan far past any garage's may take to be
#: refused: it is refused before one probe is built (about 0.07 s measured).
REFUSED_AT_ONCE = 1.0

#: Made-up event days, as days after 2027-01-01.
ARENA_DAYS = [
    1, 3, 11, 13, 15, 19, 20, 21, 23, 24, 25, 26, 29, 30, 31, 32, 33, 35, 37, 38, 39, 41, 42,
    44, 45, 46, 47, 48, 49, 52, 55, 59, 60, 63, 67, 68, 71, 72, 73, 77, 81, 84, 86, 91, 92, 94,
    96, 97, 100, 101, 102, 105, 106, 107, 109, 110, 113, 114, 116, 123, 124, 127, 131, 136,
    138, 140, 143, 144, 145, 147, 148, 150, 153, 156, 157, 158, 160, 165, 167, 168, 173, 174,
    175, 176, 177, 179, 180, 181, 185, 187, 189, 190, 196, 197, 202, 203, 209, 212, 214, 215,
    217, 218, 219, 221, 222, 223, 224, 226, 228, 229, 232, 233, 234, 236, 237, 238, 239, 242,
    244, 246, 247, 249, 250, 252, 253, 254, 256, 259, 262, 265, 267, 268, 271, 272, 274, 275,
    276, 278, 280, 282, 285, 286, 287, 288, 289, 290, 292, 295, 297, 298, 299, 302, 303, 306,
    310, 313, 316, 318, 321, 322, 324, 325, 333, 334, 335, 336, 337, 338, 339, 340, 342, 345,
    346, 347, 348, 353, 355, 359, 361, 363,
]
CONCERT_DAYS = [
    0, 11, 13, 14, 26, 31, 34, 36, 41, 43, 46, 51, 52, 56, 59, 62, 73, 75, 76, 77, 82, 83, 85,
    97, 99, 102, 105, 106, 112, 114, 116, 122, 129, 132, 133, 135, 143, 152, 159, 168, 174,
    175, 176, 177, 178, 182, 185, 186, 187, 192, 205, 225, 228, 238, 241, 242, 245, 247, 249,
    252, 257, 264, 265, 270, 272, 274, 277, 278, 288, 290, 293, 296, 302, 303, 306, 307, 308,
    314, 315, 323, 324, 328, 334, 344, 345, 346, 352, 359, 363, 364,
]
HOLIDAY_DAYS = [82, 83, 100, 114, 173, 182, 206, 215, 220, 263, 341, 361]
EVENT_DAYS = [
    0, 1, 2, 9, 12, 13, 14, 16, 18, 19, 21, 22, 23, 24, 25, 26, 27, 28, 31, 35, 36, 38, 39, 40,
    41, 44, 45, 46, 47, 50, 51, 52, 54, 55, 58, 60, 61, 62, 63, 64, 65, 66, 73, 80, 89, 91, 92,
    94, 96, 97, 100, 101, 102, 105, 106, 107, 111, 113, 114, 116, 120, 122, 123, 125, 127, 128,
    132, 134, 135, 138, 142, 145, 148, 150, 153, 155, 157, 161, 163, 164, 165, 166, 168, 172,
    174, 175, 176, 178, 179, 184, 190, 191, 192, 193, 194, 197, 199, 211, 214, 215, 216, 217,
    218, 219, 220, 221, 228, 229, 235, 237, 241, 242, 246, 247, 250, 254, 257, 261, 263, 264,
    265, 266, 269, 271, 272, 273, 274, 277, 284, 286, 287, 289, 290, 291, 294, 295, 300, 309,
    315, 316, 318, 319, 320, 321, 322, 325, 329, 330, 331, 334, 337, 340, 341, 342, 344, 353,
    355, 358, 359, 363,
]
WEEKDAYS = {"kind": "days_of_week", "days": ["mon", "tue", "wed", "thu", "fri"]}
WEEKEND = {"kind": "days_of_week", "days": ["sat", "sun"]}
EVERY_DAY = {"kind": "days_of_week", "days": ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]}


def _on(days: list[int]) -> dict:
    return {"kind": "dates",
            "dates": [(date(2027, 1, 1) + timedelta(days=d)).isoformat() for d in days]}


def _band(rule_id, classes, first, minor, repeat, repeat_minor, cap):
    return {"id": rule_id, "type": "increment", "stage": "ACCUMULATE", "space_classes": classes,
            "first_period_minutes": first, "first_period_minor": minor,
            "repeat_period_minutes": repeat, "repeat_period_minor": repeat_minor,
            "rounding": "ceil", "max_duration_minutes": cap}


def _window(rule_id, classes, label, applies, enter_from, enter_by, exit_by, span, effect,
            stage="QUALIFY"):
    return {"id": rule_id, "type": "time_window", "stage": stage, "space_classes": classes,
            "label": label, "applies_on": applies, "enter_from": enter_from,
            "enter_by": enter_by, "exit_by": exit_by, "day_span": span, "effect": effect}


def _flat(minor):
    return {"kind": "flat", "price_minor": minor}


def _off(percent_bp):
    return {"kind": "adjust", "direction": "discount",
            "amount": {"kind": "percent", "percent_bp": percent_bp}, "rounding": "down"}


def _plan(version, classes, rules, adjust_order):
    return {"plan_version": version, "effective_from": "2027-01-01T00:00:00-05:00",
            "timezone": "America/New_York", "currency": "USD", "space_classes": classes,
            "resolution": {"QUALIFY": {"mode": "cheapest_wins"},
                           "ACCUMULATE": {"mode": "cheapest_wins"}},
            "adjust_order": adjust_order, "rules": rules, "decisions": []}


def event_garage(ev: bool = False, concert: bool | list = False, fills: tuple = (),
                 arena: list | None = None, holidays: list | None = None) -> dict:
    """Three space classes and 47 rules: a grace period, an hourly rate and nine
    bands and a daily maximum for each class, early bird, Saturday early bird,
    lunch, evening, overnight and weekend specials, four validations, a large-space
    surcharge, and an arena event on a hundred dates of the year.

    `ev` adds an EV class with its own early bird and surcharge; `concert` puts the
    arena on 180 dates and adds a concert series on 90 (or on the days listed);
    `fills` adds busy pricing at each occupancy threshold given; `arena` and
    `holidays` name the arena's days and add a holiday series."""
    std = ["standard", "ev"] if ev else ["standard"]
    everyone = std + ["oversize", "vip"]
    rules = [{"id": "grace", "type": "grace", "stage": "QUALIFY", "space_classes": everyone,
              "minutes": 15}]
    for name, classes, base in (("std", std, 600), ("over", ["oversize"], 900),
                                ("vip", ["vip"], 1200)):
        rules.append(_band(f"{name}-hourly", classes, 30, base, 30, base // 2, 1440))
        for k, length in enumerate((30, 60, 120, 180, 240, 360, 480, 720, 1440)):
            rules.append(_band(f"{name}-band-{length}", classes, length, base + 300 * k,
                               length, base + 300 * k, length))
        rules.append({"id": f"{name}-daily", "type": "daily_max", "stage": "CAP",
                      "space_classes": classes, "max_minor": base * 6,
                      "day_boundary": "calendar_day"})
    validations = [
        _window("val-theater", std, "Theater validation", EVERY_DAY, "17:00", "20:00", "23:59",
                "same_day", _off(2500), "ADJUST"),
        _window("val-restaurant", std, "Restaurant validation", EVERY_DAY, "11:00", "22:00",
                "23:59", "same_day", _off(2000), "ADJUST"),
        _window("val-office", std, "Office validation", WEEKDAYS, "07:00", "10:00", "19:00",
                "same_day", _off(1500), "ADJUST"),
        _window("val-hotel", everyone, "Hotel validation", EVERY_DAY, "14:00", "23:59", "12:00",
                "next_day", _off(3000), "ADJUST"),
    ]
    busy = [{"id": f"fill-{threshold}", "type": "fill_level", "stage": "ADJUST",
             "space_classes": std, "threshold_bp": threshold, "percent_bp": 1000,
             "rounding": "up", "raises_specials": "no", "raises_vip_extra": "no"}
            for threshold in fills]
    if arena is None:
        arena = ARENA_DAYS if concert else ARENA_DAYS[:100]
    concerts = concert if isinstance(concert, list) else CONCERT_DAYS
    rules += [
        _window("eb-weekday", std, "Early bird", WEEKDAYS, "05:00", "09:30", "19:00", "same_day",
                _flat(1400)),
        *([_window("eb-ev", ["ev"], "Early bird EV", WEEKDAYS, "05:30", "09:00", "18:30",
                   "same_day", _flat(1300))] if ev else []),
        _window("eb-sat", std, "Saturday early bird", {"kind": "days_of_week", "days": ["sat"]},
                "06:00", "10:00", "20:00", "same_day", _flat(1100)),
        _window("lunch", std, "Lunch", WEEKDAYS, "11:00", "13:00", "14:30", "same_day",
                _flat(800)),
        _window("evening", std, "Evening", EVERY_DAY, "16:00", "23:59", "06:00", "next_day",
                _flat(1200)),
        _window("overnight", [*std, "oversize"], "Overnight", EVERY_DAY, "20:00", "23:59",
                "09:00", "next_day", _flat(1800)),
        _window("weekend", std, "Weekend day", WEEKEND, "00:00", "23:59", "23:59", "same_day",
                _flat(1500)),
        _window("arena-std", std, "Arena", _on(arena), "15:00", "21:00", "02:00",
                "next_day", _flat(3000)),
        _window("arena-big", ["oversize", "vip"], "Arena large", _on(arena), "15:00",
                "21:00", "02:00", "next_day", _flat(4500)),
        *([_window("concert-std", std, "Concert", _on(concerts), "16:00", "20:30", "01:30",
                   "next_day", _flat(3500)),
           _window("concert-big", ["oversize", "vip"], "Concert large", _on(concerts),
                   "16:00", "20:30", "01:30", "next_day", _flat(5000))] if concert else []),
        *([_window("holiday-std", std, "Holiday", _on(holidays), "00:00", "23:59", "23:59",
                   "same_day", _flat(1000)),
           _window("holiday-big", ["oversize", "vip"], "Holiday large", _on(holidays),
                   "00:00", "23:59", "23:59", "same_day", _flat(2500))] if holidays else []),
        *validations,
        *busy,
        *([{"id": "ev-extra", "type": "space_surcharge", "stage": "SURCHARGE",
            "space_classes": ["ev"], "surcharge_minor": 300}] if ev else []),
        {"id": "over-extra", "type": "space_surcharge", "stage": "SURCHARGE",
         "space_classes": ["oversize"], "surcharge_minor": 500},
    ]
    classes = ["standard", "oversize", "vip"] + (["ev"] if ev else [])
    return _plan("big-garage-2027", classes, rules, [r["id"] for r in validations + busy])


def arena_garage(games: int, concerts: int) -> dict:
    """A big arena garage: four classes (standard, oversize, VIP, EV) and 56 rules --
    the busy event garage with an EV early bird and surcharge, three nine-band
    cards, four validations, busy pricing at 80, 90 and 95 % full -- and games,
    concerts and holidays, each on dates of their own."""
    arena = ARENA_DAYS[:games]
    taken = set(arena)
    concert = [day for day in CONCERT_DAYS if day not in taken][:concerts]
    taken.update(concert)
    holidays = [day for day in HOLIDAY_DAYS if day not in taken][:12]
    return event_garage(ev=True, concert=concert, fills=(8000, 9000, 9500), arena=arena,
                        holidays=holidays)


def seven_class_garage() -> dict:
    """Seven space classes and 17 rules: nine bands, a daily maximum, early bird,
    evening and weekend specials, two validations, a surcharge, and an event on 160
    dates of the year."""
    classes = ["standard", "oversize", "compact", "ev", "motorcycle", "reserved", "vip"]
    std = ["standard"]
    rules = [_band(f"band-{length}", classes, length, 500 + 250 * k, length, 500 + 250 * k,
                   length)
             for k, length in enumerate((30, 60, 120, 180, 240, 360, 480, 720, 1440))]
    rules += [
        {"id": "daily", "type": "daily_max", "stage": "CAP", "space_classes": classes,
         "max_minor": 4000, "day_boundary": "calendar_day"},
        _window("eb", std, "Early bird", WEEKDAYS, "05:00", "09:30", "19:00", "same_day",
                _flat(1400)),
        _window("evening", std, "Evening", EVERY_DAY, "16:00", "23:59", "06:00", "next_day",
                _flat(1200)),
        _window("weekend", std, "Weekend", WEEKEND, "00:00", "23:59", "23:59", "same_day",
                _flat(1500)),
        _window("event", classes, "Event", _on(EVENT_DAYS), "15:00", "21:00", "02:00",
                "next_day", _flat(3000)),
        _window("val-a", std, "Theater validation", EVERY_DAY, "17:00", "20:00", "23:59",
                "same_day", _off(2500), "ADJUST"),
        _window("val-b", std, "Restaurant validation", EVERY_DAY, "11:00", "22:00", "23:59",
                "same_day", _off(2000), "ADJUST"),
        {"id": "over-extra", "type": "space_surcharge", "stage": "SURCHARGE",
         "space_classes": ["oversize"], "surcharge_minor": 500},
    ]
    return _plan("modest-160", classes, rules, ["val-a", "val-b"])


def _timed(document: dict) -> tuple[int, dict, float]:
    """The check's answer and the processor seconds it took (see WELL_INSIDE_A_SAVE)."""
    started = time.process_time()
    status, body = run_validate({"plan": document})
    return status, body, time.process_time() - started


@pytest.mark.guarantee("F81")
def test_a_busy_event_garage_is_checked_well_inside_a_save():
    """Three space classes, 47 rules and an arena event on a hundred dates."""
    document = event_garage()
    plan = load_plan(document)
    assert len(plan.rules) == 47 and len(validator._entry_dates(plan)) > 100

    status, body, took = _timed(document)
    assert status == 200, str(body)[:300]
    assert took < WELL_INSIDE_A_SAVE, f"{took:.1f} s to check"
    assert validator.check_work(plan) <= validator.MAX_CHECK_WORK // 2
    # The hundred event dates are probed as a handful of kinds.
    assert len(validator._probe_dates(plan)) <= 30, validator._probe_dates(plan)


@pytest.mark.guarantee("F81")
def test_seven_classes_and_160_event_dates_are_checked_well_inside_a_save():
    document = seven_class_garage()
    plan = load_plan(document)
    assert len(validator._entry_dates(plan)) > 160

    status, body, took = _timed(document)
    assert status == 200, str(body)[:300]
    assert took < WELL_INSIDE_A_SAVE, f"{took:.1f} s to check"
    assert len(validator._probe_dates(plan)) <= 30, validator._probe_dates(plan)
    # Five of the seven classes are covered by the same rules: one of them is probed.
    assert validator._probe_classes(plan) == ["standard", "oversize", "compact"]


@pytest.mark.guarantee("F81")
@pytest.mark.parametrize("fills", [(9000,), (8000, 9000, 9500)], ids=["one fill rule", "three"])
def test_a_busy_event_garage_with_busy_pricing_is_checked_well_inside_a_save(fills):
    document = event_garage(fills=fills)
    plan = load_plan(document)
    status, body, took = _timed(document)
    assert status == 200, str(body)[:300]
    assert took < WELL_INSIDE_A_SAVE, f"{took:.1f} s to check"
    # The figures that reach the same fill rules are one kind: the other classes are
    # probed at one figure, the class the rules cover at one each side of each.
    figures = validator._probe_figures(plan)
    assert figures["oversize"] == figures["vip"] == [fills[0] - 1]
    assert figures["standard"] == [fills[0] - 1, *fills]


@pytest.mark.guarantee("F81")
@pytest.mark.parametrize("games, concerts", [(82, 38), (180, 45)], ids=["126 dates", "229 dates"])
def test_a_big_arena_garage_is_checked_well_inside_a_save(games, concerts):
    """Four classes, 56 rules, busy pricing at three levels, an EV early bird, and
    games, concerts and holidays on dates of their own."""
    document = arena_garage(games, concerts)
    plan = load_plan(document)
    assert len(plan.rules) == 56 and len(plan.space_classes) == 4
    status, body, took = _timed(document)
    assert status == 200, str(body)[:300]
    assert took < WELL_INSIDE_A_SAVE, f"{took:.1f} s to check"


@pytest.mark.guarantee("F81")
def test_every_real_garage_plan_here_sits_well_inside_the_budget():
    """Real use, sized with a wide margin: no real-shaped plan sits near the limit --
    the big arena garages under 0.6 of it, every smaller one under half."""
    for document, share in ((event_garage(), 0.5), (event_garage(ev=True), 0.5),
                            (event_garage(fills=(9000,)), 0.5),
                            (event_garage(fills=(8000, 9000, 9500)), 0.5),
                            (event_garage(concert=True), 0.5), (seven_class_garage(), 0.5),
                            (arena_garage(82, 38), 0.6), (arena_garage(180, 45), 0.6)):
        plan = load_plan(document)
        assert validator.check_work(plan) <= share * validator.MAX_CHECK_WORK, (
            plan.plan_version, validator.check_work(plan) / validator.MAX_CHECK_WORK
        )


class _Built(AssertionError):
    pass


@pytest.fixture
def no_stay_built(monkeypatch):
    def refuse(**fields):
        raise _Built("a probe stay was built for a plan that should have been refused first")

    monkeypatch.setattr(validator, "Stay", refuse)


def _far_past_any_garage() -> dict:
    """A hundred space classes, each with a rate of its own, and two hundred specials
    each on dates and times of its own: no garage states anything like it."""
    classes = [f"class-{i:03d}" for i in range(100)]
    rules = [_band(f"rate-{i:03d}", [name], 30 + i, 500, 30 + i, 500, 1440)
             for i, name in enumerate(classes)]
    rules += [
        _window(f"special-{i:03d}", classes[:10], f"Special {i}",
                _on([(7 * i + k) % 365 for k in range(30)]),
                f"{i % 20:02d}:{(i * 7) % 60:02d}", f"{i % 20 + 1:02d}:{(i * 11) % 60:02d}",
                "23:59", "same_day", _flat(1000 + i))
        for i in range(200)
    ]
    return _plan("far-past-any-garage", classes, rules, None)


@pytest.mark.guarantee("F81")
def test_a_plan_far_past_any_garage_is_refused_at_once_in_plain_words(no_stay_built):
    status, body, took = _timed(_far_past_any_garage())
    assert status == 400 and body.get("invalid") is True, (status, str(body)[:300])
    assert body["error"] == (
        "These rates could not be read. Check what you entered and try again."
    ), body["error"]
    assert took < REFUSED_AT_ONCE, f"{took:.2f} s to refuse"
    # The control: it really is far past the budget, measured.
    plan = load_plan(_far_past_any_garage())
    assert validator.check_work(plan) > 3 * validator.MAX_CHECK_WORK


# --- one date and one class of each kind ---------------------------------------


def _every(plan) -> list:
    """The findings of the whole matrix walked in probe order: every date, every class
    and every figure, every rule asked on every probe, and the first probe that finds
    a finding is the one kept -- the check as it was before any of this."""
    import unittest.mock as mock

    every_figure = {name: validator._occupancy_marks(plan) for name in plan.space_classes}
    with mock.patch.object(validator, "_probe_dates",
                           lambda p: sorted(validator._entry_dates(p))), \
         mock.patch.object(validator, "_probe_classes", lambda p: list(p.space_classes)), \
         mock.patch.object(validator, "_probe_figures", lambda p: every_figure):
        seen: dict = {}
        for stay in validator.probe_stays(plan):
            asked = engine._Qualified(plan, stay)
            for finding in (engine.find_gaps(plan, stay, asked, seen)
                            + engine.find_conflicts(plan, stay, asked, seen)):
                found_by = (stay.entry_at.isoformat(), stay.exit_at.isoformat())
                if stay.occupancy_at_entry_bp is not None:
                    found_by += (stay.occupancy_at_entry_bp,)
                seen.setdefault((finding.code, finding.rule_ids),
                                dataclasses.replace(finding, probe=found_by))
    return [(f.code, f.rule_ids, f.text, f.probe) for f in (seen[k] for k in sorted(seen))]


def _of_each_kind(plan) -> list:
    return [(f.code, f.rule_ids, f.text, f.probe) for f in validator.validate_plan(plan)]


def _kinds_plan(zone: str) -> dict:
    """Findings that turn on the weekday, on the windows naming a date, on the length
    of a stay, on its class and on how full the garage is: two discounts that collide
    only on Saturdays, two that collide only on the named dates, rates that stop at 2
    and 10 hours, two fill rules that collide only when the garage is busy, a class
    nothing prices, and one priced only by specials -- first left unpriced in a later
    entry than the class after it, so the earlier class's finding is the one kept.
    Named dates sit next to clock changes too."""
    classes = ["standard", "compact", "vip", "unpriced"]
    named = _on([71, 72, 73, 74, 75, 160, 161, 162, 309, 310, 311, 312, 313])
    saturday = {"kind": "days_of_week", "days": ["sat"]}
    fixed = {"kind": "adjust", "direction": "discount", "amount": {"kind": "fixed", "minor": 100},
             "rounding": "down"}
    rules = [
        _band("short", ["standard", "compact"], 30, 400, 30, 400, 120),
        _band("long", ["standard"], 60, 600, 60, 600, 600),
        {"id": "day", "type": "daily_max", "stage": "CAP",
         "space_classes": ["standard", "compact", "vip"], "max_minor": 3000,
         "day_boundary": "calendar_day"},
        _window("sat-a", ["standard"], "Saturday A", saturday, "08:00", "12:00", "23:59",
                "same_day", fixed, "ADJUST"),
        _window("sat-b", ["standard"], "Saturday B", saturday, "09:00", "11:00", "23:59",
                "same_day", fixed, "ADJUST"),
        _window("event-a", ["compact"], "Event A", named, "18:00", "20:00", "02:00", "next_day",
                fixed, "ADJUST"),
        _window("event-b", ["compact"], "Event B", named, "19:00", "21:00", "02:00", "next_day",
                fixed, "ADJUST"),
        _window("night", ["vip"], "Night", EVERY_DAY, "22:00", "23:59", "06:00", "next_day",
                _flat(2000)),
        _window("vip-early", ["vip"], "Early", EVERY_DAY, "00:00", "00:01", "06:00",
                "same_day", _flat(900)),
        *[{"id": f"busy-{threshold}", "type": "fill_level", "stage": "ADJUST",
           "space_classes": ["compact"], "threshold_bp": threshold, "percent_bp": 1000,
           "rounding": "up", "raises_specials": "no", "raises_vip_extra": "no"}
          for threshold in (8000, 9000)],
    ]
    document = _plan(f"kinds-{zone}", classes, rules, None)
    document["timezone"] = zone
    return document


@pytest.mark.guarantee("F81")
@pytest.mark.parametrize("zone", ["America/Phoenix", "America/New_York", "Europe/London"])
def test_one_date_and_one_class_of_each_kind_find_what_every_one_finds(zone):
    plan = load_plan(_kinds_plan(zone))
    every = _every(plan)
    codes = {code for code, *_ in every}
    # The plan really does have findings that turn on each axis.
    assert {"CONFLICT_UNORDERED_ADJUSTMENTS", "GAP_NO_ACCUMULATE_RULE",
            "GAP_STAY_EXCEEDS_MAX_DURATION", "CONFLICT_OVERLAPPING_FILL_RULES"} <= codes, codes
    assert {rule_ids for code, rule_ids, *_ in every
            if code == "CONFLICT_UNORDERED_ADJUSTMENTS"} >= {("sat-a", "sat-b"),
                                                            ("event-a", "event-b")}
    [unpriced] = [text for code, _ids, text, _probe in every if code == "GAP_NO_ACCUMULATE_RULE"]
    assert "'vip'" in unpriced, unpriced
    assert _of_each_kind(plan) == every
    assert len(validator._probe_classes(plan)) == 4
    # Only the class the fill rules cover is probed at more than one figure.
    assert validator._probe_figures(plan) == {
        "standard": [7999], "compact": [7999, 8000, 9000], "vip": [7999], "unpriced": [7999]
    }
    if zone == "America/Phoenix":
        # No clock changes there: the thirteen named dates and the reference week's
        # seven are fourteen kinds, each weekday named and not.
        assert len(validator._entry_dates(plan)) == 20
        assert len(validator._probe_dates(plan)) == 14


@pytest.mark.guarantee("F81")
def test_a_dates_kind_is_its_weekday_the_windows_naming_it_and_its_clock():
    """Saturdays 13, 20 and 27 March 2027 and Tuesday 23 March, all named, and a
    Saturday special; the clocks in New York go forward on Sunday 14 March 2027, and
    on Sunday 8 March 2026, the day after the reference week's Saturday."""
    named = {"kind": "dates", "dates": ["2027-03-13", "2027-03-20", "2027-03-23", "2027-03-27"]}
    document = _plan("kinds", ["standard"], [
        _band("hourly", ["standard"], 60, 400, 60, 400, None),
        _window("event", ["standard"], "Event", named, "18:00", "20:00", "23:59", "same_day",
                _flat(2000)),
        _window("saturday", ["standard"], "Saturday", {"kind": "days_of_week", "days": ["sat"]},
                "07:00", "10:00", "23:59", "same_day", _flat(1500)),
    ], None)
    kept = validator._probe_dates(load_plan(document))
    # 20 and 27 March are alike (Saturdays, named, no clock change within reach):
    # only the earlier is probed.
    assert date(2027, 3, 20) in kept and date(2027, 3, 27) not in kept
    # The day before the clocks change is a kind of its own.
    assert date(2027, 3, 13) in kept
    # A named Tuesday is not a named Saturday.
    assert date(2027, 3, 23) in kept
    # And a named date is not the same weekday unnamed: the reference week's
    # Saturday, also the day before a clock change, is kept beside 13 March 2027.
    assert date(2026, 3, 7) in kept


# --- the work, worked out before a probe is built ------------------------------


def _work_of(plan, place, stay) -> int:
    """What `check_work` says one probe stay costs, worked out from the stay itself:
    a window's own conditions are paid for by the first class and figure of each
    date, entry and length; every probe pays for itself and for its rules."""
    day = stay.entry_at.astimezone(plan.timezone).date()
    first_of_its_group = place[0] == 0 and place[4] == 0
    work = validator.PROBE_WORK + validator.RULE_WORK * len(plan.rules)
    for rule in plan.rules:
        if rule.type == "time_window":
            if first_of_its_group:
                work += (validator.WINDOW_WORK if validator._applies_on(rule, day)
                         else validator.WINDOW_OFF_DAY_WORK)
        elif rule.type not in engine.SAME_ON_EVERY_DAY:
            work += validator.WINDOW_WORK
    return work


@pytest.mark.guarantee("F81")
def test_the_work_is_what_its_probes_cost_summed():
    for document in (_kinds_plan("America/New_York"), seven_class_garage(),
                     event_garage(fills=(8000, 9000, 9500))):
        plan = load_plan(document)
        assert validator.check_work(plan) == sum(
            _work_of(plan, place, stay) for place, stay in validator._probe_groups(plan)
        )


def test_the_stay_is_still_the_engines():
    assert validator.Stay is Stay
