"""F82 -- a garage's tax sets are bounded, and checked for a shared instant in one pass.

`load_tax_sets` refuses two sets taking effect at the same instant, naming both
(F43). It found them by comparing every set with every later one, so the work
grew with the square of the sets, and nothing bounded how many sets a statement
held or how many rules a set held.

Now, inside `load_tax_sets` -- so the HTTP doors, the CLI and every other caller
of the loader are bounded alike:

* a statement holds at most `MAX_TAX_SETS` sets, and a set at most
  `MAX_TAX_RULES_PER_SET` rules. One over is refused, a 400 naming the field, on
  both doors and by the loader itself; exactly the limit loads. Each is far above
  any garage's: a set is stated each time a tax changes, and holds a few taxes;
* a shared instant is found in one pass over the sets, by the instant itself,
  and the refusal names the same two sets it always named.

`scripts/fail_controls.py` removes each limit, and puts the comparison of every
pair back, and requires red.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from rate_engine import tax
from rate_engine.contract import run_tax, run_validate_tax_sets
from rate_engine.plan import InvalidPlan
from rate_engine.tax import load_tax_sets

START = datetime(2000, 1, 1, tzinfo=timezone(timedelta(hours=-5)))

#: The limits this round set, used only where a tree has none, so the documents
#: below are still built there and the test fails on the refusal alone.
FALLBACK_SETS, FALLBACK_RULES = 1_000, 100


def _limits() -> tuple[int, int]:
    return (getattr(tax, "MAX_TAX_SETS", FALLBACK_SETS),
            getattr(tax, "MAX_TAX_RULES_PER_SET", FALLBACK_RULES))


def _rule(i: int) -> dict:
    return {"id": f"tax-{i:03d}", "label": f"Tax {i}", "percent_bp": 100,
            "rounding": "nearest", "sequence": i}


def _sets(count: int, rules: int = 1) -> list[dict]:
    """`count` sets, a day apart, each holding `rules` rules."""
    return [
        {"effective_from": (START + timedelta(days=k)).isoformat(),
         "rules": [_rule(i) for i in range(rules)]}
        for k in range(count)
    ]


def _documents():
    most_sets, most_rules = _limits()
    return [
        ("sets", _sets(most_sets), _sets(most_sets + 1), "request.tax_sets"),
        ("rules in a set", _sets(1, most_rules), _sets(1, most_rules + 1),
         "request.tax_sets[0].rules"),
    ]


@pytest.mark.guarantee("F82")
@pytest.mark.parametrize("case", range(2), ids=["sets", "rules in a set"])
def test_one_over_each_limit_is_refused_by_name_and_exactly_the_limit_loads(case):
    what, at_limit, over, field = _documents()[case]
    most_sets, most_rules = _limits()
    assert min(most_sets, most_rules) >= 100, "a limit a garage could reach"

    status, body = run_validate_tax_sets({"tax_sets": over})
    assert status == 400 and body.get("invalid") is True, (status, str(body)[:300])
    assert body["error"].startswith(field + " "), body["error"][:300]

    status, body = run_tax({"tax_sets": over, "subtotal_minor": 1000, "currency": "USD",
                            "at": "2030-01-01T00:00:00-05:00"})
    assert status == 400 and body.get("invalid") is True, (status, str(body)[:300])
    assert body["error"].startswith(field + " "), body["error"][:300]

    # The loader itself, as a service reading stored tax sets calls it, with its own `where`.
    with pytest.raises(InvalidPlan) as refused:
        load_tax_sets(over, "the garage's stored tax_sets")
    assert str(refused.value).startswith(field.replace("request.tax_sets",
                                                       "the garage's stored tax_sets"))

    status, body = run_validate_tax_sets({"tax_sets": at_limit})
    assert status == 200, (status, str(body)[:300])
    assert len(body["tax_sets"]) == len(at_limit), what


class _Instant(datetime):
    """An instant that counts how often it is compared with another."""

    compared = 0

    def __eq__(self, other):
        _Instant.compared += 1
        return super().__eq__(other)

    __hash__ = datetime.__hash__


@pytest.mark.guarantee("F82")
def test_a_shared_instant_is_looked_for_in_one_pass(monkeypatch):
    original = tax.parse_instant

    def counted(value, label):
        return _Instant.fromisoformat(original(value, label).isoformat())

    monkeypatch.setattr(tax, "parse_instant", counted)
    _Instant.compared = 0
    most_sets, _ = _limits()
    sets = load_tax_sets(_sets(most_sets, rules=0))
    assert len(sets) == most_sets
    assert _Instant.compared <= most_sets, (
        f"{_Instant.compared} comparisons between {most_sets} instants: every pair "
        "was compared"
    )


@pytest.mark.guarantee("F82")
def test_the_refusal_names_the_pair_it_always_named():
    """Two instants each taken twice: the earliest set in the list that shares its
    instant with a later one, and the first such later one -- the pair the
    comparison of every pair found first -- written in two offsets."""
    a = "2026-01-01T00:00:00-05:00"
    b = "2026-06-01T00:00:00-04:00"
    document = [
        {"effective_from": a, "rules": []},
        {"effective_from": b, "rules": []},
        {"effective_from": "2026-06-01T04:00:00+00:00", "rules": []},  # b again
        {"effective_from": "2026-01-01T05:00:00+00:00", "rules": []},  # a again
    ]
    with pytest.raises(InvalidPlan) as refused:
        load_tax_sets(document)
    assert str(refused.value).startswith("tax_sets[0] and tax_sets[3] both take effect")

    with pytest.raises(InvalidPlan) as refused:
        load_tax_sets(document[1:])
    assert str(refused.value).startswith("tax_sets[0] and tax_sets[1] both take effect")
