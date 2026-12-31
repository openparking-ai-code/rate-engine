"""`validate-plan`: every gap and every conflict, before a stay ever arrives.

Same mechanism as the engine's refusal -- literally the same two functions,
``engine.find_gaps`` and ``engine.find_conflicts`` -- run over a matrix of probe
stays instead of one real one. That is what makes the promise in R5 structural: a
gap the validator reports and a gap the engine refuses on are the same object
with the same identifier, because there is one implementation and the validator
is the thing calling it repeatedly.

**The probe matrix is DERIVED from the plan, not written down.** A fixed list of
scenarios can only find the gaps whoever wrote the list already thought of. So
the probes are built from the plan's own thresholds -- every rule's period
lengths, every stated ceiling, every window limit -- with a stay either side of
each. A plan whose ceiling is 24 hours gets probed at 24h and at 24h+1m whatever
those numbers are, because they are read out of the rules.

**THREE axes, and the third arrived with `time_window`.** The README says, in as
many words, that a rule type qualifying on something it does not declare as a
time or a duration "would need its own probe axis, and adding one is part of
adding the rule type". `time_window` qualifies on the DAY, so the day is an axis
now: every probe used to enter on one fixed Tuesday, and two weekend rules that
conflict with each other would have gone unreported exactly the way the two dawn
rules did before entry became an axis. That is the same defect in a new place,
and it is closed here rather than left for the next outside pass to find.

**FOUR axes, and the fourth arrived with `fill_level`.** A fill rule qualifies on
how full the garage was at entry, which is neither a day, a time nor a duration,
so -- as the README requires of a rule type that qualifies on something new -- it
brought its own axis in the same round: every declared threshold is probed one
basis point below, ON it, and at 100% full, across every other axis. A plan with
no fill rule is probed exactly as before, with no figure at all.

**"No figure" is not a probe, and that is a decision.** A stay with no occupancy
figure in a class a fill rule covers is refused (GAP_NO_OCCUPANCY_AT_ENTRY) --
but that is a fact about the CALLER, a garage that has not stated its number of
spaces, not about the plan. Probing it would report that gap for every plan that
carries a fill rule, and a plan store that refuses any plan with a finding would
then refuse every one of them. The refusal is held at quote time instead, by
`tests/test_f51_the_fill_rule_prices_on_the_garage_at_entry.py`.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

from . import engine
from .engine import Stay, _Qualified, find_conflicts, find_gaps
from .findings import Finding
from .plan import InvalidPlan, Plan
from .rules import NEEDS_OCCUPANCY, RULE_TRAITS
from .rules.time_window import DAY_SPAN_LIMITS
from .stages import ACCUMULATE, STAGES
from .wallclock import DAYS_OF_WEEK

#: The reference entry the validator has always used: early enough that an
#: early-bird rule CAN qualify, so the QUALIFY branch is exercised even by a plan
#: that declares no entry limit at all. Kept as one mark among many rather than
#: as THE entry -- being the only one was the defect.
DEFAULT_PROBE_ENTRY_MINUTE = 7 * 60

#: The reference local DATE every probe used to enter on, and still the one a
#: plan that names no days is probed on. A Tuesday, so an ordinary weekday rule
#: qualifies against it.
REFERENCE_DATE = date(2026, 3, 3)

#: How much work one plan's check may take, in the units of `check_work`. Worked
#: out from the probe axes before a single probe is built, and a plan over it is
#: refused (`refuse_an_oversized_check`) rather than probed. It is TIME, not a
#: count: a check's time follows its probes and its windows' asks, and a plain
#: count of probes times rules let a plan under the old count take twice the time
#: the platform waits for a plan to be saved.
#:
#: Sized to real use with a wide margin: the largest real garage plans measured
#: here -- a big arena garage (four classes, 56 rules, busy pricing at three
#: levels, games, concerts and holidays on up to 229 dates) -- work out at under
#: 0.6 of it, and smaller event garages at under a quarter. Probing one date, one
#: space class and one occupancy figure of each kind, and asking a window once for
#: all the classes and figures of an entry and exit, is what keeps them there.
MAX_CHECK_WORK = 1_500_000_000

#: What one work unit of `check_work` is, in microseconds of one validation, as
#: measured on the reference machine (an Apple silicon Mac, under other load).
WORK_UNIT_MICROSECONDS = 0.01
#: Each probe stay: making it, and asking the gaps and the conflicts of it.
PROBE_WORK = 750
#: Each rule of the plan, on each probe.
RULE_WORK = 2
#: A window asked on a date it does not state: it stops at the date.
WINDOW_OFF_DAY_WORK = 47
#: A window asked on a date it states: its entry times and its exit are read too.
WINDOW_WORK = 85


def _windowed_rules(plan: Plan) -> list:
    """Every rule that states a day or a time, at EVERY stage.

    **This read QUALIFY only until a later fix, and that hid the conflict that is left.**
    Two specials at QUALIFY are settled by the plan's mode now, tie included
    (F48), so the conflict a plan can still state is two DISCOUNTS at ADJUST with
    no order given -- and a discount window states its days and times exactly as
    a special does. Probing only QUALIFY's times meant two discounts colliding
    only before 05:30 were never probed there, and the validator reported the
    plan clean while the engine refused a real stay: the defect F19 exists for,
    one stage over. A rule that names no time contributes nothing below, so
    reading every stage costs nothing for the ones that do not.
    """
    return [rule for stage in STAGES for rule in plan.rules_for_stage(stage)]


def _entry_minutes_of_day(plan: Plan) -> set[int]:
    """Every ENTRY time this plan makes interesting, as minutes past local midnight.

    **This is the half that was missing, and it is what let a conflict through.**
    Every probe used to enter at 07:00 and vary only the duration, so two rules
    that both qualify only for an EARLY entry never overlapped in any probe: the
    validator reported a plan clean and the engine then refused a real stay for a
    conflict. A rule that names a time makes that time interesting, and the plan
    is where those times live.
    """
    marks = {DEFAULT_PROBE_ENTRY_MINUTE, 0}  # the original reference, and midnight
    for rule in _windowed_rules(plan):
        enter_by = rule.params.get("enter_by")
        if enter_by is not None:
            at = enter_by.hour * 60 + enter_by.minute
            # ON the limit and one minute INSIDE it: a rule qualifies at or before
            # `enter_by`, so both of those qualify and the pair is what makes two
            # rules overlap. One minute after is covered by the next rule's marks
            # and by the base entry.
            marks.update({at, at - 1})
        enter_from = rule.params.get("enter_from")
        if enter_from is not None:
            # The window's OTHER end, and it is a boundary the plan declares as
            # plainly as the first. ON the opening minute and one minute after:
            # both qualify, which is what lets two evening rules overlap. The
            # minute BEFORE is a non-qualifying probe and is covered by midnight.
            at = enter_from.hour * 60 + enter_from.minute
            marks.update({at, at + 1})
    return {m for m in marks if 0 <= m < 24 * 60}


def _entry_dates(plan: Plan) -> set[date]:
    """Every local DATE this plan makes interesting.

    A `time_window` qualifies on the day the car arrived, so a day a rule names
    is a day worth probing -- and a plan whose only rules apply at the weekend
    would otherwise be probed exclusively on a Tuesday, where none of them can
    qualify and none of them can therefore conflict with each other.

    Derived, like every other axis here: stated weekday names become the dates in
    the reference date's own week, and stated dates are used as they are written.
    """
    dates = {REFERENCE_DATE}
    week_starts = REFERENCE_DATE - timedelta(days=REFERENCE_DATE.weekday())
    for rule in _windowed_rules(plan):
        applies_on = rule.params.get("applies_on")
        if applies_on is None:
            continue
        if applies_on["kind"] == "days_of_week":
            dates.update(
                week_starts + timedelta(days=DAYS_OF_WEEK.index(name))
                for name in applies_on["days"]
            )
        else:
            dates.update(applies_on["dates"])
    return dates


#: The most days `_probe_dates` reads to sort a plan's dates into kinds: its dates
#: times the days a probe stay reaches from each. Far above any garage's plan (a
#: few hundred stated dates, each read for a few days); past it every date is its
#: own kind and the check's budget decides, so sorting never costs more than this.
MAX_DATE_DAYS = 200_000

#: The step a day with a clock change is read at, in seconds: the clock's offset is
#: written down every quarter of an hour of that day, which is finer than any zone's
#: change of offset falls.
CLOCK_STEP_SECONDS = 15 * 60


def _clock_of_day(plan: Plan, day: date, midnights: dict[date, datetime]) -> tuple:
    """What the plan's clock does on `day`: its offset at local midnight and, on a
    day the clock changes, the offset every quarter of an hour until the next one.

    Two days whose clocks read alike put every probe stay on the same wall-clock
    times and the same elapsed minutes. `midnights` keeps each local midnight, as an
    instant, once for the whole plan.
    """

    def midnight(of: date) -> datetime:
        if of not in midnights:
            # fold=0 is the first instant of the date, as the caps read a day.
            local = datetime(of.year, of.month, of.day, tzinfo=plan.timezone)
            midnights[of] = local.astimezone(UTC)
        return midnights[of]

    start, end = midnight(day), midnight(day + timedelta(days=1))
    offset = (start.astimezone(plan.timezone).utcoffset(),)
    if end - start == timedelta(days=1) and end.astimezone(plan.timezone).utcoffset() == offset[0]:
        return offset
    steps = int((end - start).total_seconds()) // CLOCK_STEP_SECONDS
    return offset + tuple(
        (start + timedelta(seconds=CLOCK_STEP_SECONDS * k)).astimezone(plan.timezone).utcoffset()
        for k in range(1, steps + 1)
    )


def _probe_dates(plan: Plan) -> list[date]:
    """The dates the plan is probed on: one of each KIND of date, the earliest.

    A probe's answer turns on its date in three ways only: the weekday (a window
    stating days of the week), which windows state that date by name, and what the
    clock does from that date to the furthest day a probe stay reaches (the caps
    count calendar days, and a clock change moves elapsed minutes). Two dates alike
    in all three give every probe the same findings, so each stated date is no
    longer probed one by one: a garage's hundred event dates are a handful of kinds.

    The earliest date of each kind is the one kept, and the dates stay in order, so
    the first probe that finds each finding (F49) is the probe that found it when
    every date was probed: a finding first found on a date is first found on the
    earliest date of that date's kind.
    """
    dates = sorted(_entry_dates(plan))
    named = [
        (rule.id, rule.params["applies_on"]["dates"])
        for rule in _windowed_rules(plan)
        if rule.params.get("applies_on") is not None
        and rule.params["applies_on"]["kind"] == "dates"
    ]
    longest = max(
        (entry + max(_duration_marks(plan, entry)) for entry in _entry_minutes_of_day(plan)),
        default=0,
    )
    # A probe longer than the longest stay priced is refused on its length alone,
    # whatever its date (GAP_STAY_LONGER_THAN_MAX_STAY), so no day past that is read.
    reach = min(longest // (24 * 60), engine.MAX_STAY_DAYS) + 1
    if len(dates) * (reach + 1) > MAX_DATE_DAYS:
        # Too many days to read to sort the dates into kinds: each date is its own
        # kind, as before, and the check's budget decides.
        return dates
    midnights: dict[date, datetime] = {}
    kept: dict[tuple, date] = {}
    for day in dates:
        kind = (
            day.weekday(),
            tuple(rule_id for rule_id, stated in named if day in stated),
            tuple(
                _clock_of_day(plan, day + timedelta(days=k), midnights) for k in range(reach + 1)
            ),
        )
        kept.setdefault(kind, day)
    return sorted(kept.values())


def _probe_classes(plan: Plan) -> list[str]:
    """The space classes the plan is probed in: one of each KIND, the first listed.

    A probe's answer turns on its space class only through which rules cover it,
    so two classes covered by the same rules give every probe the same findings,
    save the class named in a finding's sentence. The first class of each kind, in
    the plan's order, is the one kept: classes are the outermost axis, so the first
    probe that finds each finding (F49) is in that class, as when every class was
    probed, and its sentence names the class it always named.
    """
    kept: dict[tuple[bool, ...], str] = {}
    for space_class in plan.space_classes:
        kept.setdefault(tuple(rule.covers(space_class) for rule in plan.rules), space_class)
    first = set(kept.values())
    return [space_class for space_class in plan.space_classes if space_class in first]


def _duration_marks(plan: Plan, entry_minute: int) -> set[int]:
    """Every stay LENGTH that is interesting from this particular entry time.

    Computed per entry rather than once, because an exit limit is a wall-clock
    time: how long a stay has to be to land on 17:00 depends on when it started.
    The old code derived these against a single fixed entry, which is the same
    defect as the fixed entry itself, one level down.
    """
    marks: set[int] = {0, 1}
    for rule in plan.rules_for_stage(ACCUMULATE):
        for key in ("first_period_minutes", "repeat_period_minutes"):
            length = rule.params.get(key)
            if length:
                marks.update({length - 1, length, length + 1})
        ceiling = rule.params.get("max_duration_minutes")
        if ceiling:
            marks.update({ceiling - 1, ceiling, ceiling + 1})
        else:
            # Unbounded rules still need a long probe, or a cap's multi-day
            # branch is never entered by any stay the validator tries.
            marks.add(3 * 24 * 60)

    for rule in _windowed_rules(plan):
        exit_by = rule.params.get("exit_by")
        if exit_by is None:
            continue
        # Derived from the SAME corrected limit the rule now applies: `exit_by`
        # on the entry date plus the span. The old line read the limit as a bare
        # wall-clock time, so for an after-midnight `exit_by` -- 02:00 against a
        # 20:00 entry -- it computed a NEGATIVE length, `limit > 0` dropped it,
        # and the exit boundary of exactly those windows was never probed. That
        # is why a plan carrying the defect this round fixes validated clean.
        exit_minute = exit_by.hour * 60 + exit_by.minute
        day_span = rule.params.get("day_span")
        span_limit = DAY_SPAN_LIMITS[day_span] if day_span is not None else None
        if span_limit is None:
            limit = exit_minute - entry_minute
        else:
            limit = span_limit * 24 * 60 + exit_minute - entry_minute
        if limit > 0:
            marks.update({limit - 1, limit, limit + 1})

    # Always probe across a local midnight and across more than one day, because
    # a day-boundary branch that no probe reaches is a branch the validator
    # cannot report on.
    marks.update({17 * 60, 25 * 60, 49 * 60})
    return {m for m in marks if m >= 0}


def _occupancy_marks(plan: Plan) -> list[int | None]:
    """Every occupancy figure this plan makes interesting, in basis points.

    One basis point below each declared threshold, ON it, and 100% full: the
    first does not qualify, the other two do, and the last is where every fill
    rule on a class qualifies at once -- which is what lets two of them collide.
    A plan with no rule that reads the figure gets the one mark it always had:
    no figure. Sorted with `None` first so probe order is deterministic.
    """
    from .engine import FULL_BP

    thresholds = [
        rule.params["threshold_bp"]
        for stage in STAGES
        for rule in plan.rules_for_stage(stage)
        if NEEDS_OCCUPANCY in RULE_TRAITS[rule.type]
    ]
    if not thresholds:
        return [None]
    marks = {FULL_BP}
    for threshold in thresholds:
        marks.update({threshold - 1, threshold})
    return sorted(m for m in marks if 0 <= m <= FULL_BP)


def _probe_figures(plan: Plan) -> dict[str, list[int | None]]:
    """The occupancy figures each probed space class is tried at: one of each KIND.

    A figure changes a probe's answer only through which fill rules covering the
    class it reaches, so of the figures `_occupancy_marks` names, two that reach the
    same fill rules give every probe the same findings, save the figure a finding's
    sentence names. The lowest of each kind is kept: figures are the innermost axis
    and ascending, so the first probe that finds each finding (F49) is at the figure
    it always was. A rule type other than `fill_level` that reads the figure keeps
    every figure apart.
    """
    marks = _occupancy_marks(plan)
    readers = [rule for rule in plan.rules if NEEDS_OCCUPANCY in RULE_TRAITS[rule.type]]
    figures: dict[str, list[int | None]] = {}
    for space_class in _probe_classes(plan):
        kept: dict[tuple, int | None] = {}
        for figure in marks:
            kind = tuple(
                (
                    figure is not None
                    and rule.covers(space_class)
                    and figure >= rule.params["threshold_bp"]
                )
                if rule.type == "fill_level"
                else figure
                for rule in readers
            )
            kept.setdefault(kind, figure)
        first = set(kept.values())
        figures[space_class] = [figure for figure in marks if figure in first]
    return figures


def probe_count(plan: Plan, stop_above: int | None = None) -> int:
    """How many stays `probe_stays` yields for this plan, worked out as a product.

    One space class of each kind (`_probe_classes`), each at its figures of each
    kind (`_probe_figures`), on one date of each kind (`_probe_dates`), at every
    entry minute, for every stay length that entry makes interesting: the classes'
    figures and the dates multiply the stay lengths summed over the entry minutes.
    No stay is built. `stop_above` ends the sum as soon as it is passed, so an
    oversized plan is cheap to measure; the answer is then only "more than that".
    """
    per_length = sum(len(f) for f in _probe_figures(plan).values()) * len(_probe_dates(plan))
    count = 0
    for entry_minute in sorted(_entry_minutes_of_day(plan)):
        count += per_length * len(_duration_marks(plan, entry_minute))
        if stop_above is not None and count > stop_above:
            break
    return count


def _applies_on(rule, day: date) -> bool:
    """Whether a window states `day`: its weekday among its days, or the date itself."""
    applies_on = rule.params["applies_on"]
    if applies_on["kind"] == "days_of_week":
        return DAYS_OF_WEEK[day.weekday()] in applies_on["days"]
    return day in applies_on["dates"]


def check_work(plan: Plan, stop_above: int | None = None) -> int:
    """How long this plan's check takes, in work units (`WORK_UNIT_MICROSECONDS`).

    Worked out from the probe axes before a single probe is built, by what each part
    was measured to cost: each probe stay (`PROBE_WORK`) and each of its rules
    (`RULE_WORK`), and each window's own conditions, asked once for each date, entry
    and length whatever the classes and figures probed with them -- briefly on a date
    the window does not state (`WINDOW_OFF_DAY_WORK`), fully on one it does
    (`WINDOW_WORK`). A rule type that must be asked on every stay is counted as a
    window on its day for every probe. `stop_above` ends the sum once it is passed.
    """
    windows = [rule for rule in plan.rules if rule.type == "time_window"]
    every_stay = sum(
        1
        for rule in plan.rules
        if rule.type not in engine.SAME_ON_EVERY_DAY and rule.type != "time_window"
    )
    per_probe = PROBE_WORK + RULE_WORK * len(plan.rules) + WINDOW_WORK * every_stay
    lengths = sum(len(_duration_marks(plan, entry)) for entry in _entry_minutes_of_day(plan))
    probes_a_date = sum(len(f) for f in _probe_figures(plan).values()) * lengths
    work = 0
    for day in _probe_dates(plan):
        on_day = sum(1 for rule in windows if _applies_on(rule, day))
        work += probes_a_date * per_probe + lengths * (
            WINDOW_WORK * on_day + WINDOW_OFF_DAY_WORK * (len(windows) - on_day)
        )
        if stop_above is not None and work > stop_above:
            break
    return work


def probe_checks(plan: Plan, stop_above: int | None = None) -> int:
    """How many rule checks this plan's check makes: probe stays times rules."""
    rules = len(plan.rules)
    per_rule = None if stop_above is None else stop_above // rules
    return probe_count(plan, per_rule) * rules


#: The words a plan too large to check is refused with: the ones the owner's rate
#: screen already shows for rates it cannot read.
TOO_LARGE_TO_CHECK = "These rates could not be read. Check what you entered and try again."


def refuse_an_oversized_check(plan: Plan) -> None:
    """Refuse a plan whose check would take more than `MAX_CHECK_WORK`.

    Before any probe stay is built. An `InvalidPlan`, so every door answers it as
    the 400 a plan that cannot be read gets, in the plain words a rate screen
    already shows for that (`TOO_LARGE_TO_CHECK`).
    """
    if check_work(plan, stop_above=MAX_CHECK_WORK) <= MAX_CHECK_WORK:
        return
    raise InvalidPlan(TOO_LARGE_TO_CHECK)


def probe_stays(plan: Plan) -> Iterator[Stay]:
    """Stays either side of every boundary this plan DECLARES.

    Two axes, both read out of the rules: when the stay ENTERS and how long it
    lasts. Neither is a written list of scenarios -- a fixed list can only find
    the gaps whoever wrote it already thought of -- and neither is a search: the
    probes are the plan's own stated times, each side of each.

    THREE axes, all read out of the rules: which DAY the stay enters on, when it
    ENTERS on that day, and how long it LASTS. None is a written list of
    scenarios -- a fixed list can only find the gaps whoever wrote it already
    thought of -- and none is a search: the probes are the plan's own stated
    days and times, each side of each.

    **What this does NOT claim.** It is not exhaustive over all possible stays,
    and no bounded probe set could be. It is exhaustive over the boundaries the
    plan STATES, which is the class of conflict a rule can express: every
    qualification a rule makes turns on a day, a time or a duration it declares.
    `validate_plan`'s docstring and the README say exactly that and no more --
    see the limit recorded there.

    **Made one at a time, never listed.** A validation holds one probe stay in
    memory however many it tries, in the same order as always (F49 names the
    first probe that found a finding). Each entry minute's stay lengths are worked
    out once rather than once per class and date.
    """
    figures = _probe_figures(plan)
    dates = _probe_dates(plan)
    entries = sorted(_entry_minutes_of_day(plan))
    lengths = {minute: sorted(_duration_marks(plan, minute)) for minute in entries}
    for space_class, its_figures in figures.items():
        for day in dates:
            midnight = datetime(day.year, day.month, day.day, 0, 0, tzinfo=plan.timezone)
            for entry_minute in entries:
                entry_at = midnight + timedelta(minutes=entry_minute)
                for minutes in lengths[entry_minute]:
                    for figure in its_figures:
                        yield Stay(
                            entry_at=entry_at,
                            exit_at=entry_at + timedelta(minutes=minutes),
                            space_class=space_class,
                            occupancy_at_entry_bp=figure,
                        )


def _probe_groups(plan: Plan) -> Iterator[tuple[tuple, Stay]]:
    """The stays of `probe_stays`, with every class and figure of one date, entry and
    length made one after another, each with its place in probe order.

    The place is (class, date, entry, length, figure), compared as `probe_stays`
    makes them, so `validate_plan` keeps for each finding the probe earliest in
    probe order, as if it had walked `probe_stays`; and a window's own conditions,
    which read the entry and the exit alone, are asked once for all the classes and
    figures that share them (engine.SAME_FOR_EVERY_CLASS).
    """
    figures = _probe_figures(plan)
    dates = _probe_dates(plan)
    entries = sorted(_entry_minutes_of_day(plan))
    lengths = {minute: sorted(_duration_marks(plan, minute)) for minute in entries}
    for d, day in enumerate(dates):
        midnight = datetime(day.year, day.month, day.day, 0, 0, tzinfo=plan.timezone)
        for entry_minute in entries:
            entry_at = midnight + timedelta(minutes=entry_minute)
            for minutes in lengths[entry_minute]:
                exit_at = entry_at + timedelta(minutes=minutes)
                for c, (space_class, its_figures) in enumerate(figures.items()):
                    for f, figure in enumerate(its_figures):
                        yield (c, d, entry_minute, minutes, f), Stay(
                            entry_at=entry_at,
                            exit_at=exit_at,
                            space_class=space_class,
                            occupancy_at_entry_bp=figure,
                        )


def validate_plan(plan: Plan) -> list[Finding]:
    """Every distinct gap and conflict, deduplicated by (code, rule_ids).

    Deduplicated by identifier rather than by sentence: the same gap found at
    three probe durations says a slightly different number each time, and an
    owner should be asked about it once. Each carries the stay that found it
    (`probe`): the first probe, in probe order, that produced it.

    A plan whose check would take more than `MAX_CHECK_WORK` is refused first,
    before any probe is built (`refuse_an_oversized_check`).

    **A probe costs what the budget counts.** Each probe asks each rule once
    whether it qualifies -- one `_Qualified`, shared by the gaps and the
    conflicts -- and a finding already `seen` is not built again, so a sentence
    is written only for the first probe that found it.
    """
    refuse_an_oversized_check(plan)
    seen: dict[tuple[str, tuple[str, ...]], Finding] = {}
    # What counts as already found for a probe in the class of each place: a
    # finding kept from a class at or before it. The groups walk every class of one
    # date, entry and length together, and within a class in probe order, so a
    # finding kept from a LATER class is found again by an earlier one -- which
    # comes first in probe order, and is the finding kept.
    classes = len(_probe_classes(plan))
    found_by_class: list[dict] = [{} for _ in range(classes)]
    kept_in: dict[tuple[str, tuple[str, ...]], int] = {}
    # Every probe's answers for the rules that do not turn on the day or the time
    # (engine.SAME_ON_EVERY_DAY), asked once for each class, length and figure, and
    # the windows' own conditions, asked once for each entry and exit
    # (engine.SAME_FOR_EVERY_CLASS).
    memo: dict = {}
    for place, stay in _probe_groups(plan):
        qualified = _Qualified(plan, stay, memo)
        cls = place[0]
        found = found_by_class[cls]
        new = find_gaps(plan, stay, qualified, found) + find_conflicts(
            plan, stay, qualified, found
        )
        for finding in new:
            # The FIRST probe that found it, in probe order: deterministic, and
            # the stay an owner can be told about -- when it came in and left.
            key = (finding.code, finding.rule_ids)
            if key in found:
                continue
            found_by = (stay.entry_at.isoformat(), stay.exit_at.isoformat())
            if stay.occupancy_at_entry_bp is not None:
                found_by += (stay.occupancy_at_entry_bp,)
            seen[key] = replace(finding, probe=found_by)
            for later in range(cls, kept_in.get(key, classes)):
                found_by_class[later][key] = True
            kept_in[key] = cls
    return [seen[key] for key in sorted(seen)]


def undecided(plan: Plan, findings: list[Finding] | None = None) -> list[Finding]:
    """The findings the owner has not recorded a decision for.

    A decision is matched on the finding's CODE, which is why the codes live in
    one registry. Substring-matching a decision against a sentence would let a
    reworded message quietly un-decide a gap an owner had already settled.

    `findings` is `validate_plan(plan)` when the caller already holds it, so a
    request that needs both probes the plan once rather than twice.
    """
    decided = {d["code"] for d in plan.decisions}
    if findings is None:
        findings = validate_plan(plan)
    return [f for f in findings if f.code not in decided]
