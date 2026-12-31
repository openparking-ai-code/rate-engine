"""Do the downtown rates actually price the stays they claim to price.

The guarantee files prove properties of the engine. This file is the other
question an operator asks: given THIS plan, do the published numbers come out.
If they move, the plan changed or the engine did -- either way the rates are
not the ones the README and the attendant script still describe.

Hand-computed, not copied from a previous quote: a test that asserts the engine
against itself would stay green after the arithmetic broke.
"""

from __future__ import annotations

import json
from pathlib import Path

from fixtures import CORPUS, loaded, stay
from rate_engine.engine import quote
from rate_engine.findings import Refused
from rate_engine.plan import load_plan
from rate_engine.validator import validate_plan

PLANS_DIR = Path(__file__).parent / "plans"

# downtown_v2: first hour 8.00, each extra hour 4.00, calendar-day cap 30.00,
# weekday early bird 12.00 if in by 09:00 and out by 17:00, VIP +5.00.
FIRST_HOUR = 800
REPEAT_HOUR = 400
DAILY_CAP = 3000
EARLY_BIRD = 1200
VIP_SURCHARGE = 500

LATE = "2026-03-03T09:14:00-05:00"  # README worked example: after the 09:00 wall
EARLY = "2026-03-03T08:30:00-05:00"  # inside the early-bird window
SATURDAY = "2026-03-07T07:00:00-05:00"


def test_the_plan_on_disk_states_the_prices_written_here():
    """The plan file states the prices this file writes by hand.

    Read from the JSON itself, not through the engine, so a price changed in
    the plan turns this red by name, not only through a total further down.
    """
    on_disk = json.loads((PLANS_DIR / "downtown_v2.json").read_text())
    assert on_disk["plan_version"] == "downtown-2026-02"
    assert on_disk["currency"] == "USD"
    rules = {rule["id"]: rule for rule in on_disk["rules"]}
    hourly = rules["hourly"]
    assert (hourly["first_period_minutes"], hourly["first_period_minor"]) == (60, FIRST_HOUR)
    assert (hourly["repeat_period_minutes"], hourly["repeat_period_minor"]) == (60, REPEAT_HOUR)
    assert rules["cap"]["max_minor"] == DAILY_CAP
    early = rules["eb-weekday"]
    assert early["effect"] == {"kind": "flat", "price_minor": EARLY_BIRD}
    assert (early["enter_from"], early["enter_by"], early["exit_by"]) == ("06:00", "09:00", "17:00")
    assert rules["vip-surcharge"]["surcharge_minor"] == VIP_SURCHARGE
    assert loaded().plan_version == "downtown-2026-02"


def test_readme_worked_example_is_thirty_dollars_with_the_cap():
    """09:14 to 18:40 is 566 minutes: 8 + 9x4 = 44, capped at 30.

    Early bird must not apply -- entry is after 09:00 -- and the breakdown has
    to say so, because that is the question at the counter.
    """
    result = quote([loaded()], CORPUS["worked_example"])
    assert result.fee_minor == DAILY_CAP
    assert result.currency == "USD"
    assert result.plan_version == "downtown-2026-02"

    by_code = {line.code: line for line in result.breakdown.lines}
    assert by_code["increment.first_period"].delta_minor == FIRST_HOUR
    assert by_code["increment.repeat_periods"].delta_minor == 9 * REPEAT_HOUR
    assert by_code["daily_max.applied"].delta_minor == DAILY_CAP - (
        FIRST_HOUR + 9 * REPEAT_HOUR
    )
    assert "time_window.not_applied" in by_code
    assert "09:14" in by_code["time_window.not_applied"].text
    assert result.fee_minor == sum(line.delta_minor for line in result.breakdown.lines)


def test_early_bird_is_twelve_when_every_condition_holds():
    """08:30 in, 12:30 out, weekday: 12.00, not the 20.00 hourly path."""
    result = quote([loaded()], stay(EARLY, 240))
    assert result.fee_minor == EARLY_BIRD
    codes = [line.code for line in result.breakdown.lines]
    assert "time_window.applied" in codes
    assert "increment.first_period" not in codes


def test_hourly_ladder_and_the_cap():
    """First period, first extra hour, and a stay long enough to hit 30.00."""
    under = quote([loaded()], stay(LATE, 59))
    exact = quote([loaded()], stay(LATE, 60))
    one_over = quote([loaded()], stay(LATE, 61))
    four_hours = quote([loaded()], stay(LATE, 240))  # 8 + 3x4 = 20
    ten_hours = quote([loaded()], stay(LATE, 600))  # 8 + 9x4 = 44 -> 30

    assert under.fee_minor == FIRST_HOUR
    assert exact.fee_minor == FIRST_HOUR
    assert one_over.fee_minor == FIRST_HOUR + REPEAT_HOUR
    assert four_hours.fee_minor == FIRST_HOUR + 3 * REPEAT_HOUR
    assert ten_hours.fee_minor == DAILY_CAP


def test_saturday_does_not_get_weekday_early_bird():
    """Hours would qualify; the day is not one the plan named."""
    result = quote([loaded()], stay(SATURDAY, 240))
    assert result.fee_minor == FIRST_HOUR + 3 * REPEAT_HOUR
    line = next(x for x in result.breakdown.lines if x.code == "time_window.not_applied")
    assert line.delta_minor == 0


def test_vip_adds_five_on_top_of_the_time_charge():
    result = quote([loaded()], stay(LATE, 60, space_class="vip"))
    assert result.fee_minor == FIRST_HOUR + VIP_SURCHARGE
    surcharge = next(x for x in result.breakdown.lines if x.code.startswith("space_surcharge"))
    assert surcharge.delta_minor == VIP_SURCHARGE


def test_an_unknown_space_class_is_refused_not_priced():
    """A silent default here would be a guessed fee."""
    try:
        quote([loaded()], stay(LATE, 60, space_class="motorcycle"))
    except Refused as refused:
        assert any(f.code == "GAP_UNDECLARED_SPACE_CLASS" for f in refused.findings)
        return
    raise AssertionError("a class the plan does not name must refuse, not invent a fee")


def test_the_unbounded_hourly_plan_prices_without_a_cap():
    """The other shipped fixture: 3.00 an hour, no ceiling, no specials."""
    plan = load_plan(json.loads((PLANS_DIR / "simple_no_gaps.json").read_text()))
    hour = quote([plan], stay(LATE, 60))
    three = quote([plan], stay(LATE, 180))
    assert hour.fee_minor == 300
    assert three.fee_minor == 900
    assert hour.plan_version == "flat-lot-2026-01"


def test_downtown_loads_and_the_validator_runs():
    """A plan that will not load is not a working rate, even if quotes would pass."""
    plan = loaded()
    findings = validate_plan(plan)
    # The downtown plan is allowed to report gaps the owner has not covered;
    # what this forbids is a crash, or a document that is not a plan.
    assert plan.currency == "USD"
    assert "standard" in plan.space_classes
    assert isinstance(findings, list)
