"""F81 -- a plan is bounded when it loads, and its check is measured before it starts.

`validate-plan` probes every boundary a plan states (F19): every space class, on
every date and at every entry time its rules name, for every stay length they
make interesting, at every occupancy figure a fill rule makes interesting. The
probes are the product of those axes, every probe asks every rule, and nothing
bounded any of it; every probe stay was built in one list before the first was
checked.

Now, and each of these is what a test below holds:

* a plan names at most `MAX_SPACE_CLASSES` space classes, holds at most
  `MAX_RULES` rules and `MAX_FILL_RULES` fill rules, and a window lists at most
  `MAX_DATES_PER_RULE` dates. One over is refused at load, naming the field, on
  every door; exactly the limit loads. Each limit is far above any garage's
  plan -- the heaviest plan the tests price holds 803 rules (F64);
* the size of a plan's check -- its probe stays times its rules -- is worked out
  from the axes, as a product, before a single probe is built, and so is its work
  (`check_work`); a plan whose work is over `MAX_CHECK_WORK` is refused, a 400,
  with no probe built. At the budget it is checked;
* the probes are made one at a time, so a check holds one in memory however many
  it tries, in the order they always came in;
* one request probes the plan once: the split between what the owner has still to
  look at and what they have settled reuses the findings;
* a window's dates are checked against a stay as a set, and the line that names
  them still lists them in the order the plan states them;
* a probe costs what the budget counts: each rule is asked once a probe, whether
  it qualifies is asked without the sentence that would say why not, a rule's
  space classes are one lookup however many it lists, and a finding's sentence is
  written once, for the first probe that found it. So the work of a check, counted
  in calls rather than timed, is the same per check for a window stating a
  thousand dates as for one stating one, at a plan just under the budget.

`scripts/fail_controls.py` removes each limit, the budget, the one-at-a-time
probes, the reuse and each part of what a probe costs, one at a time, and
requires red.
"""

from __future__ import annotations

import copy
import dataclasses
import itertools
import json
import sys
import time
import weakref
from datetime import date, timedelta

import pytest

from rate_engine import engine, validator
from rate_engine.contract import run_quote, run_validate
from rate_engine.engine import Stay, find_conflicts, find_gaps, make_stay, quote
from rate_engine.findings import Finding
from rate_engine.plan import load_plan, parse_instant

PLANS = ("downtown_v2", "lot_c_with_gaps", "simple_no_gaps")

HOURLY = {
    "id": "hourly", "type": "increment", "stage": "ACCUMULATE",
    "space_classes": ["standard"], "first_period_minutes": 60,
    "first_period_minor": 800, "repeat_period_minutes": 60,
    "repeat_period_minor": 400, "rounding": "ceil", "max_duration_minutes": None,
}


def _plan(rules: list[dict], classes: list[str] | None = None, adjust_order=None) -> dict:
    return {
        "plan_version": "size-2026-11", "effective_from": "2026-01-01T00:00:00-05:00",
        "timezone": "America/New_York", "currency": "USD",
        "space_classes": classes or ["standard"],
        "resolution": {"QUALIFY": {"mode": "cheapest_wins"},
                       "ACCUMULATE": {"mode": "cheapest_wins"}},
        "adjust_order": adjust_order, "rules": copy.deepcopy(rules), "decisions": [],
    }


def _dated(rule_id: str, count: int, first: date = date(2026, 1, 1)) -> dict:
    """A flat special on `count` stated dates, one a day from `first`."""
    return {
        "id": rule_id, "type": "time_window", "stage": "QUALIFY",
        "space_classes": ["standard"], "label": "Event",
        "applies_on": {"kind": "dates",
                       "dates": [(first + timedelta(days=k)).isoformat() for k in range(count)]},
        "enter_from": "15:00", "enter_by": "20:00", "exit_by": "23:59",
        "day_span": "same_day", "effect": {"kind": "flat", "price_minor": 2000},
    }


def _fill(rule_id: str, threshold_bp: int) -> dict:
    return {"id": rule_id, "type": "fill_level", "stage": "ADJUST",
            "space_classes": ["standard"], "threshold_bp": threshold_bp,
            "percent_bp": 1000, "rounding": "up",
            "raises_specials": "no", "raises_vip_extra": "no"}


def _rate(i: int) -> dict:
    return {**HOURLY, "id": f"rate-{i:04d}", "first_period_minor": 800 + i}


def _classes(count: int) -> dict:
    return _plan([HOURLY], classes=["standard"] + [f"class-{i:03d}" for i in range(count - 1)])


def _rules(count: int) -> dict:
    return _plan([_rate(i) for i in range(count)])


def _fills(count: int) -> dict:
    fills = [_fill(f"fill-{i:03d}", 5000 + i) for i in range(count)]
    return _plan([HOURLY] + fills, adjust_order=[f["id"] for f in fills])


def _dates(count: int) -> dict:
    return _plan([HOURLY, _dated("event", count)])


#: (what is bounded, the limit's module and name, a document holding `n` of it,
#: the field a refusal names)
LIMITS = [
    ("space classes", "rate_engine.plan", "MAX_SPACE_CLASSES", _classes,
     "request.plan.space_classes"),
    ("rules", "rate_engine.plan", "MAX_RULES", _rules, "request.plan.rules"),
    ("fill rules", "rate_engine.plan", "MAX_FILL_RULES", _fills, "request.plan.rules"),
    ("dates", "rate_engine.rules.time_window", "MAX_DATES_PER_RULE", _dates,
     "request.plan.rules[1].applies_on.dates"),
]


def _limit(module: str, name: str, fallback: int) -> int:
    """The limit, or -- on a tree that has none -- the number this round set, so
    the test still builds its documents there and fails on the refusal alone."""
    import importlib

    return getattr(importlib.import_module(module), name, fallback)


FALLBACKS = {"MAX_SPACE_CLASSES": 100, "MAX_RULES": 1_000, "MAX_FILL_RULES": 100,
             "MAX_DATES_PER_RULE": 1_000}


@pytest.mark.guarantee("F81")
@pytest.mark.parametrize(("what", "module", "name", "build", "field"), LIMITS,
                         ids=[limit[0] for limit in LIMITS])
def test_one_over_each_load_limit_is_refused_by_name_on_every_door(what, module, name,
                                                                    build, field):
    limit = _limit(module, name, FALLBACKS[name])
    assert limit >= 100, f"the {what} limit is {limit}, not far above any garage's plan"

    status, body = run_validate({"plan": build(limit + 1)})
    assert status == 400 and body.get("invalid") is True, (status, str(body)[:300])
    assert body["error"].startswith(field), body["error"][:300]
    assert "findings" not in body

    request = {"plans": [build(limit + 1)], "entry_at": "2026-03-03T09:00:00-05:00",
               "exit_at": "2026-03-03T10:00:00-05:00", "space_class": "standard",
               "currency": "USD"}
    status, body = run_quote(request)
    assert status == 400 and body.get("invalid") is True, (status, str(body)[:300])
    assert field.replace("request.plan", "request.plans[0]") in body["error"]


@pytest.mark.guarantee("F81")
@pytest.mark.parametrize(("what", "module", "name", "build", "field"), LIMITS,
                         ids=[limit[0] for limit in LIMITS])
def test_exactly_each_load_limit_loads(what, module, name, build, field):
    plan = load_plan(build(_limit(module, name, FALLBACKS[name])))
    assert plan.rules


@pytest.mark.guarantee("F81")
def test_the_heaviest_plan_the_tests_price_still_loads():
    """F64's 803 rules: the rule limit sits above every plan this repository prices."""
    plan = load_plan(_rules(803))
    assert len(plan.rules) == 803


class _Built(AssertionError):
    pass


@pytest.fixture
def stays_built(monkeypatch):
    """Every probe stay the validator builds, each held only as long as the
    validator holds it -- and a stop after ten thousand, so a tree that builds the
    whole check fails here quickly instead of filling the memory."""
    live: weakref.WeakSet = weakref.WeakSet()
    count = {"built": 0, "most_alive": 0}

    def counted(**fields):
        count["built"] += 1
        if count["built"] > 10_000:
            raise _Built("more than ten thousand probe stays were built, for a plan "
                         "whose check should have been refused before one was")
        stay = Stay(**fields)
        live.add(stay)
        count["most_alive"] = max(count["most_alive"], len(live))
        return stay

    monkeypatch.setattr(validator, "Stay", counted)
    return count


def _oversized() -> dict:
    """Inside every load limit, with a check far over the budget: a hundred space
    classes, each with a rate of its own, windows on a thousand dates and a fill
    rule."""
    classes = ["standard"] + [f"class-{i:03d}" for i in range(99)]
    rates = [{**HOURLY, "id": f"rate-{i:03d}", "space_classes": [name],
              "first_period_minutes": 30 + i, "max_duration_minutes": 1440}
             for i, name in enumerate(classes)]
    windows = [_dated(f"event-{i}", 1_000, date(2026, 1, 1) + timedelta(days=i)) for i in range(5)]
    for i, window in enumerate(windows):
        window["enter_from"], window["enter_by"] = f"{10 + i:02d}:00", f"{11 + i:02d}:30"
    document = _plan([*rates, *windows, _fill("busy", 9000)], adjust_order=["busy"])
    document["space_classes"] = classes
    return document


@pytest.mark.guarantee("F81")
def test_a_plan_whose_check_is_over_the_budget_is_refused_before_one_probe_is_built(
    stays_built,
):
    started = time.perf_counter()
    status, body = run_validate({"plan": _oversized()})
    took = time.perf_counter() - started

    assert status == 400 and body.get("invalid") is True, (status, str(body)[:300])
    assert body["error"] == validator.TOO_LARGE_TO_CHECK
    assert stays_built["built"] == 0
    assert took < 5, f"{took:.2f} s to refuse"

    # The control: the plan really is far over the budget, measured.
    plan = load_plan(_oversized())
    assert validator.check_work(plan) > 3 * validator.MAX_CHECK_WORK


@pytest.mark.guarantee("F81")
def test_the_check_size_is_the_product_of_the_axes_exactly():
    """Counted, not estimated: the count is the number of stays the probes yield."""
    fixtures = [json.loads((validator_plans() / f"{name}.json").read_text()) for name in PLANS]
    fixtures += [_dates(12), _fills(3), _classes(5)]
    for document in fixtures:
        plan = load_plan(document)
        made = sum(1 for _ in validator.probe_stays(plan))
        assert validator.probe_count(plan) == made
        assert validator.probe_checks(plan) == made * len(plan.rules)


def validator_plans():
    from fixtures import PLANS_DIR

    return PLANS_DIR


@pytest.mark.guarantee("F81")
def test_at_the_budget_the_plan_is_checked_and_one_check_over_it_is_refused(monkeypatch):
    document = json.loads((validator_plans() / "downtown_v2.json").read_text())
    work = validator.check_work(load_plan(document))
    assert validator.probe_checks(load_plan(document)) == 830 * 4  # its probes, its rules

    monkeypatch.setattr(validator, "MAX_CHECK_WORK", work)
    status, body = run_validate({"plan": copy.deepcopy(document)})
    assert status == 200 and body["gaps"] == 1, (status, str(body)[:300])

    monkeypatch.setattr(validator, "MAX_CHECK_WORK", work - 1)
    status, body = run_validate({"plan": copy.deepcopy(document)})
    assert status == 400 and body.get("invalid") is True, (status, str(body)[:300])


@pytest.mark.guarantee("F81")
def test_the_probes_are_made_one_at_a_time_in_the_order_they_always_came(stays_built):
    plan = load_plan(_plan([HOURLY, _dated("event", 5)], classes=["standard", "vip"]))
    findings = validator.validate_plan(plan)
    built = stays_built["built"]
    assert built > 100, built
    # The validator held no more than a stay or two at a time, never the list.
    assert stays_built["most_alive"] <= 2, stays_built

    # The order F49's "first probe that found it" depends on: class as the plan
    # lists them, then date, entry time, stay length and figure, each ascending.
    def position(stay):
        local = stay.entry_at.astimezone(plan.timezone)
        return (plan.space_classes.index(stay.space_class), local.date(), local.time(),
                stay.exit_at - stay.entry_at, stay.occupancy_at_entry_bp or -1)

    made = list(validator.probe_stays(plan))
    assert made == sorted(made, key=position)
    assert len({position(stay) for stay in made}) == len(made) == built
    assert findings and all(f.probe for f in findings)


@pytest.mark.guarantee("F81")
def test_one_request_probes_the_plan_once(monkeypatch):
    document = json.loads((validator_plans() / "downtown_v2.json").read_text())
    asked = {"gaps": 0, "qualified": 0}
    original = validator.find_gaps

    def counting(plan, stay, *rest):
        asked["gaps"] += 1
        return original(plan, stay, *rest)

    made = engine._Qualified.__init__

    def qualified(self, plan, stay, *rest):
        asked["qualified"] += 1
        made(self, plan, stay, *rest)

    monkeypatch.setattr(validator, "find_gaps", counting)
    monkeypatch.setattr(engine._Qualified, "__init__", qualified)
    status, body = run_validate({"plan": document})
    assert status == 200, body
    assert asked["gaps"] == 830, (
        f"the plan's 830 probe stays were asked about {asked['gaps']} times in one request"
    )
    # And each probe asks its rules once: one answer to which rules qualify, shared
    # by the gaps and the conflicts.
    assert asked["qualified"] == 830, (
        f"the plan's 830 probe stays were qualified {asked['qualified']} times"
    )
    assert body["outstanding"] == 1 and body["settled"] == 0


@pytest.mark.guarantee("F81")
def test_a_windows_dates_are_a_set_and_its_line_names_them_as_stated():
    stated = ["2026-12-25", "2026-01-01", "2026-07-04"]
    rule = _dated("holidays", 1)
    rule["applies_on"]["dates"] = list(stated)
    plan = load_plan(_plan([HOURLY, rule]))
    window = next(r for r in plan.rules if r.id == "holidays")
    assert isinstance(window.params["applies_on"]["dates"], frozenset)

    on_a_tuesday = make_stay(parse_instant("2026-03-03T16:00:00-05:00", "entry"),
                             parse_instant("2026-03-03T17:00:00-05:00", "exit"), "standard")
    lines = [line.text for line in quote([plan], on_a_tuesday).breakdown.lines
             if line.rule_id == "holidays"]
    assert lines and ", ".join(stated) in lines[0], lines

    # Six hours on a stated date: the special's 20.00 beats the hour's 28.00.
    on_a_holiday = make_stay(parse_instant("2026-07-04T16:00:00-04:00", "entry"),
                             parse_instant("2026-07-04T22:00:00-04:00", "exit"), "standard")
    assert quote([plan], on_a_holiday).fee_minor == 2000


# --- what a probe costs ------------------------------------------------------


def _windows(count: int, dates: int) -> dict:
    """The hourly rate and `count` flat specials, each on `dates` stated dates of its
    own -- the same entry and exit times, so every date is probed alike."""
    return _plan([HOURLY] + [_dated(f"window-{i:02d}", dates,
                                    date(2030, 1, 1) + timedelta(days=1_000 * i))
                             for i in range(count)])


#: Thousand-date windows beside the hourly rate: twenty thousand stated dates, each
#: window's in a stretch of its own, and the plan still under the budget.
MANY_WINDOWS = 20


def _calls(plan, probes: int, monkeypatch) -> int:
    """Every Python and C function call one validation of the plan's first `probes`
    probe stays makes. The work, counted rather than timed."""
    first = list(itertools.islice(validator._probe_groups(plan), probes))
    made = 0

    def count(frame, event, arg):
        nonlocal made
        if event in ("call", "c_call"):
            made += 1

    with monkeypatch.context() as patched:
        patched.setattr(validator, "_probe_groups", lambda _plan: iter(first))
        sys.setprofile(count)
        try:
            validator.validate_plan(plan)
        finally:
            sys.setprofile(None)
    return made


def _calls_per_check(plan, monkeypatch) -> float:
    """The calls a hundred more probes make, per rule they ask: the work of one check,
    with what a validation does once (measuring the plan, sorting the findings) left
    out."""
    return (_calls(plan, 200, monkeypatch) - _calls(plan, 100, monkeypatch)) / (
        100 * len(plan.rules)
    )


@pytest.mark.guarantee("F81")
def test_a_check_just_under_the_budget_costs_per_check_what_any_other_does(monkeypatch):
    """Thousand-date windows beside the hourly rate, twenty thousand dates in all.

    Every probe enters on a date most of the windows do not state, so each of them
    is asked about a date it does not list. That answer is one lookup, and the
    sentence naming the window's thousand dates is not written to give it: per
    check, the work is the same as for the same windows stating one date each.
    """
    count = MANY_WINDOWS
    dated = load_plan(_windows(count, 1_000))
    assert len(validator._entry_dates(dated)) > 1_000 * count
    work = validator.check_work(dated)
    assert work <= validator.MAX_CHECK_WORK, work
    validator.refuse_an_oversized_check(dated)  # under the budget: it is checked

    plain = load_plan(_windows(count, 1))
    assert len(plain.rules) == len(dated.rules)

    per_check = _calls_per_check(dated, monkeypatch)
    plain_per_check = _calls_per_check(plain, monkeypatch)
    assert per_check <= 1.25 * plain_per_check, (
        f"{per_check:.0f} calls a check with a thousand dates a window against "
        f"{plain_per_check:.0f} with one: a probe costs more than the budget counts"
    )
    # Proportional to the count, with a small constant: about two dozen calls a
    # check today, so the whole check is about that many times `probe_checks`.
    assert per_check <= 50, f"{per_check:.0f} calls a check"


class _Touched(str):
    """A space class that counts every time a lookup compares a stay's class with it."""

    compared = 0
    __hash__ = str.__hash__

    def __eq__(self, other):
        type(self).compared += 1
        return str.__eq__(self, other)


@pytest.mark.guarantee("F81")
def test_a_rules_space_classes_are_one_lookup_however_many_times_it_lists_them():
    """A rule may list one class many times; asking whether it covers a stay's class
    compares at most one of them, so a probe costs what the budget counts."""
    hourly = copy.deepcopy(HOURLY)
    hourly["space_classes"] = ["standard"] * 10_000
    document = _plan([hourly, _dated("event", 5)], classes=["standard", "other"])
    plan = load_plan(document)
    plan = dataclasses.replace(plan, rules=tuple(
        dataclasses.replace(rule, space_classes=tuple(_Touched(c) for c in rule.space_classes))
        for rule in plan.rules
    ))

    _Touched.compared = 0
    findings = validator.validate_plan(plan)
    checks = validator.probe_checks(plan)
    assert findings, "the 'other' class has nothing pricing its time"
    assert _Touched.compared <= checks, (
        f"{_Touched.compared} space classes compared over a check of {checks}"
    )


UNORDERED = [
    {"id": f"discount-{name}", "type": "time_window", "stage": "ADJUST",
     "space_classes": ["standard"], "label": f"Discount {name}",
     "applies_on": {"kind": "days_of_week",
                    "days": ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]},
     "enter_from": "00:00", "enter_by": "23:59", "exit_by": "23:59", "day_span": "any_span",
     "effect": {"kind": "adjust", "direction": "discount",
                "amount": {"kind": "fixed", "minor": 100}, "rounding": "down"}}
    for name in ("a", "b")
]


@pytest.mark.guarantee("F81")
def test_a_findings_sentence_is_written_once_however_many_probes_find_it(monkeypatch):
    """Two discounts with no order apply to every probe: one finding, found by all of
    them, and its sentence is built for the first and for no other."""
    plan = load_plan(_plan([HOURLY, *UNORDERED, _dated("event", 20)]))
    built = {"findings": 0}
    original = Finding.__post_init__

    def counted(self):
        built["findings"] += 1
        original(self)

    monkeypatch.setattr(Finding, "__post_init__", counted)
    findings = validator.validate_plan(plan)
    monkeypatch.undo()

    assert [f.code for f in findings] == ["CONFLICT_UNORDERED_ADJUSTMENTS"], findings
    assert validator.probe_count(plan) > 100
    # One built by the conflict check and its copy carrying the stay that found it.
    assert built["findings"] <= 2 * len(findings), (
        f"{built['findings']} findings built for {len(findings)} written, over "
        f"{validator.probe_count(plan)} probes"
    )

    # The sentence is the one the first probe that found it is given at a quote.
    finding = findings[0]
    entry_at, exit_at = (parse_instant(at, "probe") for at in finding.probe)
    first = make_stay(entry_at, exit_at, "standard")
    said = find_gaps(plan, first) + find_conflicts(plan, first)
    assert [(f.code, f.rule_ids, f.text) for f in said] == [
        (finding.code, finding.rule_ids, finding.text)
    ]
