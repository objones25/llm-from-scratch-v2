import io
import json
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from packedlm import budget
from packedlm.budget import (
    BudgetError,
    Launch,
    NoHoursLeft,
    allowed_hours,
    committed_spend,
)

T0 = datetime(2026, 12, 22, 12, 0, tzinfo=UTC)


def _launch(started_h: float, hours: float = 10.0, max_cost: float = 20.0, ended_h: float | None = None) -> Launch:
    started = T0 + timedelta(hours=started_h)
    ended = None if ended_h is None else T0 + timedelta(hours=ended_h)
    return Launch("pod-1", started, started + timedelta(hours=hours), max_cost, ended)


# --- committed_spend ---------------------------------------------------------------------------------------------


def test_recent_launch_missing_from_billing_counts_at_its_maximum_cost():
    launch = _launch(started_h=-1.0, hours=10.0, max_cost=21.9)

    assert committed_spend(5.0, [launch], billing_as_of=T0 - timedelta(hours=2)) == pytest.approx(26.9)


def test_launch_already_in_billing_is_not_counted_twice():
    launch = _launch(started_h=-20.0, hours=10.0, max_cost=21.9)

    assert committed_spend(21.0, [launch], billing_as_of=T0) == pytest.approx(21.0)


def test_a_launch_that_ended_early_stops_counting_once_billing_has_caught_up():
    launch = _launch(started_h=-20.0, hours=90.0, max_cost=200.0, ended_h=-5.0)

    assert committed_spend(30.0, [launch], billing_as_of=T0 - timedelta(hours=4)) == pytest.approx(30.0)


def test_a_launch_that_ended_early_still_counts_until_billing_has_caught_up():
    launch = _launch(started_h=-20.0, hours=90.0, max_cost=200.0, ended_h=-5.0)

    assert committed_spend(30.0, [launch], billing_as_of=T0 - timedelta(hours=6)) == pytest.approx(230.0)


def test_a_launch_that_ends_exactly_at_the_billing_time_is_covered():
    launch = _launch(started_h=-10.0, hours=10.0, max_cost=50.0)

    assert committed_spend(1.0, [launch], billing_as_of=launch.deadline_at) == pytest.approx(1.0)


def test_several_unbilled_launches_add_up():
    launches = [_launch(-1.0, max_cost=10.0), _launch(-0.5, max_cost=5.0)]

    assert committed_spend(0.0, launches, billing_as_of=T0 - timedelta(hours=3)) == pytest.approx(15.0)


@pytest.mark.parametrize("billed", [-0.01, float("nan"), float("inf")])
def test_committed_spend_rejects_an_impossible_billed_amount(billed: float):
    with pytest.raises(BudgetError, match="billed"):
        committed_spend(billed, [], billing_as_of=T0)


def test_committed_spend_rejects_a_billing_time_without_a_timezone():
    with pytest.raises(BudgetError, match="timezone"):
        committed_spend(0.0, [], billing_as_of=datetime(2026, 12, 22, 12, 0))  # noqa: DTZ001 (a naive time is the point)


# --- allowed_hours -----------------------------------------------------------------------------------------------


def test_allowed_hours_is_the_stage_limit_when_money_is_plentiful():
    assert allowed_hours(250.0, 10.0, 2.0, stage_limit_hours=95.0) == pytest.approx(95.0)


def test_allowed_hours_is_what_the_cap_leaves_when_that_is_less_than_the_limit():
    assert allowed_hours(250.0, 100.0, 2.19, stage_limit_hours=95.0) == pytest.approx(68.5, abs=1 / 60)


def test_allowed_hours_is_a_whole_number_of_minutes():
    hours = allowed_hours(250.0, 100.0, 2.19, stage_limit_hours=95.0)

    assert hours * 60 == pytest.approx(round(hours * 60))


def test_allowed_hours_gives_up_the_last_minute_when_rounding_would_overspend():
    hours = allowed_hours(240.91, 140.25, 0.30, stage_limit_hours=1000.0)

    assert hours == pytest.approx(20131 / 60, abs=1e-9)
    assert 140.25 + hours * 0.30 <= 240.91


def test_allowed_hours_uses_exactly_all_the_money_when_it_divides_evenly():
    assert allowed_hours(10.0, 0.0, 2.0, stage_limit_hours=100.0) == pytest.approx(5.0, abs=1e-12)


def test_allowed_hours_is_not_cut_when_the_money_is_far_from_the_cap():
    assert allowed_hours(250.0, 0.0, 0.05, stage_limit_hours=100.0) == pytest.approx(100.0, abs=1e-12)


def test_exactly_one_minute_of_money_is_allowed():
    assert allowed_hours(1.0, 0.0, 60.0, stage_limit_hours=10.0) == pytest.approx(1 / 60, abs=1e-12)


def test_allowed_hours_rounds_down_to_the_minute():
    assert allowed_hours(250.0, 100.0, 2.19, stage_limit_hours=95.0) == pytest.approx(4109 / 60, abs=1e-9)


def test_a_stage_limit_under_a_minute_leaves_no_hours():
    with pytest.raises(NoHoursLeft, match="no hours left"):
        allowed_hours(250.0, 0.0, 2.0, stage_limit_hours=0.01)


@given(
    cap=st.floats(min_value=1.0, max_value=1000.0),
    committed=st.floats(min_value=0.0, max_value=1000.0),
    price=st.floats(min_value=0.05, max_value=20.0),
    limit=st.floats(min_value=0.1, max_value=200.0),
)
def test_allowed_hours_never_exceeds_what_the_cap_leaves(cap: float, committed: float, price: float, limit: float):
    try:
        hours = allowed_hours(cap, committed, price, limit)
    except NoHoursLeft:
        return
    assert hours > 0
    assert hours <= limit
    assert committed + hours * price <= cap


def test_no_hours_left_raises():
    with pytest.raises(NoHoursLeft, match="no hours left"):
        allowed_hours(250.0, 250.0, 2.19, stage_limit_hours=10.0)


def test_less_than_a_minute_of_money_counts_as_none_left():
    with pytest.raises(NoHoursLeft, match="no hours left"):
        allowed_hours(250.0, 249.99, 2.19, stage_limit_hours=10.0)


@pytest.mark.parametrize(
    ("cap", "committed", "price", "limit"),
    [(0.0, 0.0, 2.0, 1.0), (10.0, -1.0, 2.0, 1.0), (10.0, 0.0, 0.0, 1.0), (10.0, 0.0, 2.0, 0.0)],
)
def test_allowed_hours_rejects_inputs_that_cannot_be_true(cap: float, committed: float, price: float, limit: float):
    with pytest.raises(BudgetError, match="must be"):
        allowed_hours(cap, committed, price, limit)


# --- reading the RunPod answers -----------------------------------------------------------------------------------

PROJECT_START = datetime(2026, 12, 21, tzinfo=UTC)


def _day_record(day: str, amount: float, podish: str = "pod-a") -> dict[str, object]:
    start = datetime.fromisoformat(day).replace(tzinfo=UTC)
    return {
        "startTime": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "endTime": (start + timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "podId": podish,
        "totalAmount": amount,
        "gpuAmount": 0,
        "cpuAmount": 0,
        "diskAmount": amount,
        "timeBilledMs": 0,
        "diskSpaceBilledGb": 10,
    }


def _billing(records: list[dict[str, object]], total: float | None = None, **extra: object) -> str:
    """A GET /v2/billing/pods answer: the records and the totals RunPod computes over them."""
    amount = sum(float(str(r["totalAmount"])) for r in records) if total is None else total
    metadata = {"query": {}, "recordCount": len(records), "totals": {"totalAmount": amount}}
    return json.dumps({"records": records, "metadata": metadata, **extra})


# What RunPod answered on 2026-12-22 when the launcher asked for bucketSize=month: one bucket for all of December,
# $63.08 of it from before this project.
DECEMBER_MONTH_BUCKET = {
    "startTime": "2026-12-01T00:00:00Z",
    "endTime": "2027-01-01T00:00:00Z",
    "podId": "old-pod",
    "totalAmount": 63.0805,
    "gpuAmount": 49.11,
    "cpuAmount": 0,
    "diskAmount": 13.97,
    "timeBilledMs": 1,
    "diskSpaceBilledGb": 50,
}
BILLING = _billing([_day_record("2026-12-21", 12.34)])
BILLING_ZERO = _billing([])


def test_billing_total_is_read_from_the_totals():
    assert budget.billing_total(BILLING, since=PROJECT_START) == pytest.approx(12.34)


def test_billing_total_sums_the_day_buckets_from_the_project_start():
    text = _billing(
        [_day_record("2026-12-21", 0.03), _day_record("2026-12-22", 0.03), _day_record("2026-12-22", 1.5, "p2")]
    )

    assert budget.billing_total(text, since=PROJECT_START) == pytest.approx(1.56)


def test_a_month_bucket_that_starts_before_the_project_is_refused_not_counted():
    text = _billing([DECEMBER_MONTH_BUCKET])

    with pytest.raises(BudgetError, match="starts before"):
        budget.billing_total(text, since=PROJECT_START)


def test_a_day_bucket_before_the_project_start_is_refused():
    text = _billing([_day_record("2026-12-20", 0.03), _day_record("2026-12-21", 0.03)])

    with pytest.raises(BudgetError, match="2026-12-20"):
        budget.billing_total(text, since=PROJECT_START)


def test_a_bucket_longer_than_a_day_is_refused_even_when_it_starts_on_time():
    week = {**_day_record("2026-12-21", 5.0), "endTime": "2026-12-28T00:00:00Z"}

    with pytest.raises(BudgetError, match="not a day bucket"):
        budget.billing_total(_billing([week]), since=PROJECT_START)


def test_billing_with_a_second_page_is_refused():
    text = _billing([_day_record("2026-12-21", 1.0)], pagination={"hasNextPage": True, "nextCursor": "x"})

    with pytest.raises(BudgetError, match="more than one page"):
        budget.billing_total(text, since=PROJECT_START)


def test_totals_that_do_not_match_the_records_are_refused_as_a_partial_answer():
    text = _billing([_day_record("2026-12-21", 1.0)], total=9.0)

    with pytest.raises(BudgetError, match="totals"):
        budget.billing_total(text, since=PROJECT_START)


def test_a_bucket_time_without_a_timezone_is_refused():
    naive = {**_day_record("2026-12-21", 1.0), "startTime": "2026-12-21T00:00:00"}

    with pytest.raises(BudgetError, match="timezone"):
        budget.billing_total(_billing([naive]), since=PROJECT_START)


def test_no_records_and_no_spend_is_zero():
    assert budget.billing_total(BILLING_ZERO, since=PROJECT_START) == pytest.approx(0.0)


@pytest.mark.parametrize("text", ["", "not json", "[]", '{"records": []}', '{"metadata": {"totals": {}}}'])
def test_unreadable_billing_raises(text: str):
    with pytest.raises(BudgetError, match="billing"):
        budget.billing_total(text, since=PROJECT_START)


def test_a_billing_total_that_is_not_a_number_raises():
    record = {**_day_record("2026-12-21", 1.0), "totalAmount": "12"}

    with pytest.raises(BudgetError, match="billing"):
        budget.billing_total(_billing([record], total=12.0), since=PROJECT_START)


def _pod(pod_id: str, name: str, status: str) -> dict[str, object]:
    return {"id": pod_id, "name": name, "status": status}


def test_live_pods_are_this_projects_pods_that_are_not_finished():
    pods = {
        "pods": [
            _pod("a", "packedlm-pretrain", "RUNNING"),
            _pod("b", "packedlm-prepare", "PROVISIONING"),
            _pod("c", "packedlm-sft", "EXITED"),
            _pod("d", "someone-elses", "RUNNING"),
            _pod("e", "packedlm-smoke", "ERROR"),
        ]
    }

    assert budget.live_pod_ids(json.dumps(pods), "packedlm-") == ["a", "b", "e"]


def test_a_pod_list_with_more_pages_is_refused():
    pods = {"pods": [], "pagination": {"hasNextPage": True, "nextCursor": "x"}}

    with pytest.raises(BudgetError, match="more than one page"):
        budget.live_pod_ids(json.dumps(pods), "packedlm-")


def test_a_pod_list_without_pods_raises():
    with pytest.raises(BudgetError, match="pod list"):
        budget.live_pod_ids('{"data": []}', "packedlm-")


def test_a_pod_without_a_status_raises_instead_of_counting_as_finished():
    with pytest.raises(BudgetError, match="status"):
        budget.live_pod_ids(json.dumps({"pods": [{"id": "a", "name": "packedlm-sft"}]}), "packedlm-")


def test_find_volume_returns_the_id_and_data_center_of_the_named_volume():
    volumes = {
        "networkVolumes": [
            {"id": "v1", "name": "other", "size": 10, "dataCenter": "EU-1", "type": "STANDARD"},
            {"id": "v2", "name": "packedlm-v2", "size": 60, "dataCenter": "US-2", "type": "STANDARD"},
        ]
    }

    assert budget.find_volume(json.dumps(volumes), "packedlm-v2") == ("v2", "US-2")


def test_find_volume_returns_none_when_there_is_no_such_volume():
    assert budget.find_volume(json.dumps({"networkVolumes": []}), "packedlm-v2") is None


def test_two_volumes_with_the_same_name_are_refused():
    volume = {"id": "v1", "name": "packedlm-v2", "size": 60, "dataCenter": "US-2", "type": "STANDARD"}
    volumes = {"networkVolumes": [volume, {**volume, "id": "v2"}]}

    with pytest.raises(BudgetError, match="more than one volume"):
        budget.find_volume(json.dumps(volumes), "packedlm-v2")


# --- the launch record --------------------------------------------------------------------------------------------


def _event(**fields: object) -> str:
    return json.dumps(fields)


LAUNCH_EVENT = _event(
    event="launch",
    pod_id="p1",
    stage="pretrain",
    started_at="2026-12-22T12:00:00Z",
    deadline_at="2026-12-26T12:00:00Z",
    max_cost_usd=210.0,
)


def test_launches_are_read_from_the_record_lines():
    launches = budget.read_launches([LAUNCH_EVENT])

    assert launches == [Launch("p1", T0, T0 + timedelta(days=4), 210.0, None)]


def test_an_outcome_line_sets_when_the_launch_ended():
    outcome = _event(event="outcome", pod_id="p1", outcome="gone", at="2026-12-23T01:00:00Z")

    launches = budget.read_launches([LAUNCH_EVENT, outcome])

    assert launches[0].ended_at == datetime(2026, 12, 23, 1, 0, tzinfo=UTC)


def test_blank_lines_and_other_events_are_ignored():
    lines = ["", LAUNCH_EVENT, _event(event="smoke", throughput_tokens_per_s=30000.0)]

    assert len(budget.read_launches(lines)) == 1


def test_a_torn_record_line_raises_instead_of_being_skipped():
    with pytest.raises(BudgetError, match="line 2"):
        budget.read_launches([LAUNCH_EVENT, '{"event": "launch", "pod_'])


def test_an_outcome_for_an_unknown_pod_raises():
    outcome = _event(event="outcome", pod_id="zzz", outcome="gone", at="2026-12-23T01:00:00Z")

    with pytest.raises(BudgetError, match="unknown pod"):
        budget.read_launches([LAUNCH_EVENT, outcome])


def test_finished_stages_are_the_ones_with_a_finished_outcome():
    other = LAUNCH_EVENT.replace('"p1"', '"p2"').replace("pretrain", "sft")
    lines = [
        LAUNCH_EVENT,
        other,
        _event(event="outcome", pod_id="p1", outcome="finished", at="2026-12-23T01:00:00Z"),
        _event(event="outcome", pod_id="p2", outcome="gone", at="2026-12-23T01:00:00Z"),
    ]

    assert budget.finished_stages(lines) == {"pretrain"}


def test_reconcile_names_launches_whose_pod_is_gone_or_exited_and_ignores_live_ones():
    lines = [
        LAUNCH_EVENT,
        LAUNCH_EVENT.replace('"p1"', '"p2"'),
        LAUNCH_EVENT.replace('"p1"', '"p3"'),
        LAUNCH_EVENT.replace('"p1"', '"p4"'),
    ]
    pods = {
        "pods": [
            _pod("p1", "packedlm-pretrain", "RUNNING"),
            _exited("p2", 0),  # finished means a clean exit; EXITED alone no longer does
            _pod("p4", "packedlm-pretrain", "TERMINATED"),
        ]
    }

    assert budget.reconcile(lines, json.dumps(pods)) == [("p2", "finished"), ("p3", "gone"), ("p4", "gone")]


def test_reconcile_skips_launches_that_already_have_an_outcome():
    lines = [LAUNCH_EVENT, _event(event="outcome", pod_id="p1", outcome="gone", at="2026-12-23T01:00:00Z")]

    assert budget.reconcile(lines, json.dumps({"pods": []})) == []


# --- curl config ---------------------------------------------------------------------------------------------------


def test_curl_config_puts_the_key_and_body_in_the_config_not_in_arguments():
    text = budget.curl_config("POST", "https://api.runpod.io/v2/account/secrets", "KEY", '{"name": "a", "value": "b"}')

    assert text.splitlines() == [
        'url = "https://api.runpod.io/v2/account/secrets"',
        'request = "POST"',
        'header = "Authorization: Bearer KEY"',
        'header = "Content-Type: application/json"',
        'data = "{\\"name\\": \\"a\\", \\"value\\": \\"b\\"}"',
    ]


def test_curl_config_without_a_body_has_no_data_line():
    text = budget.curl_config("GET", "https://api.runpod.io/v2/pods", "KEY", None)

    assert "data" not in text


def test_curl_config_escapes_backslashes_quotes_and_newlines_in_the_body():
    text = budget.curl_config("POST", "https://api.runpod.io/v2/a", "K", 'a\\b"c\nd')

    assert text.splitlines()[-1] == 'data = "a\\\\b\\"c\\nd"'


@pytest.mark.parametrize("key", ["", "a b", 'a"b', "a\nb"])
def test_curl_config_rejects_a_key_that_could_break_the_header(key: str):
    with pytest.raises(BudgetError, match="key"):
        budget.curl_config("GET", "https://api.runpod.io/v2/a", key, None)


@pytest.mark.parametrize("url", ["http://api.runpod.io/v2/pods", "https://example.com/v2/pods", "file:///etc/passwd"])
def test_curl_config_only_talks_to_the_runpod_api_over_https(url: str):
    with pytest.raises(BudgetError, match="url"):
        budget.curl_config("GET", url, "KEY", None)


def test_curl_config_rejects_other_methods():
    with pytest.raises(BudgetError, match="method"):
        budget.curl_config("TRACE", "https://api.runpod.io/v2/pods", "KEY", None)


# --- smoke ---------------------------------------------------------------------------------------------------------


def _step(step: int, loss: float, tokens_per_s: float = 30000.0) -> str:
    return json.dumps({"message": "step", "step": step, "loss": loss, "tokens_per_s": tokens_per_s})


def test_losses_are_read_for_the_steps_asked_for():
    lines = [_step(s, s / 10) for s in range(1, 11)] + [json.dumps({"message": "other"}), '{"message": "step", "st']

    assert budget.step_losses(lines, first=3, last=5) == pytest.approx({3: 0.3, 4: 0.4, 5: 0.5})


def test_a_torn_line_that_is_not_the_last_raises():
    lines = [_step(1, 1.0), '{"message": "step", "st', _step(2, 1.0)]

    with pytest.raises(BudgetError, match="log line 2"):
        budget.step_losses(lines, first=1, last=2)


def test_missing_steps_raise():
    lines = [_step(s, 1.0) for s in (1, 2, 4)]

    with pytest.raises(BudgetError, match="step 3"):
        budget.step_losses(lines, first=1, last=4)


def test_the_same_step_logged_twice_with_different_losses_raises():
    with pytest.raises(BudgetError, match="twice"):
        budget.step_losses([_step(1, 1.0), _step(1, 2.0)], first=1, last=1)


def test_a_resume_that_reproduces_the_losses_passes_with_zero_differences():
    first = [_step(s, 3.0 - s / 100) for s in range(95, 121)]
    second = [_step(s, 3.0 - s / 100) for s in range(101, 121)]

    result = budget.check_resume(first, second, first=101, last=120)

    assert result == budget.ResumeCheck(first_step_rel_diff=0.0, max_abs_diff=0.0)


def test_a_resume_that_differs_by_more_than_the_tolerance_raises_and_names_the_step():
    first = [_step(s, 3.0 - s / 100) for s in range(95, 121)]
    second = [_step(s, 3.0 - s / 100 + (0.02 if s == 110 else 0.0)) for s in range(101, 121)]

    with pytest.raises(BudgetError, match="step 110"):
        budget.check_resume(first, second, first=101, last=120)


def test_gpu_noise_after_the_first_resumed_step_passes_and_the_largest_difference_is_reported():
    first = [_step(s, 3.0 - s / 100) for s in range(95, 121)]
    noise = {101: 1e-7, 105: -0.004, 110: 0.0099}
    second = [_step(s, 3.0 - s / 100 + noise.get(s, 0.0)) for s in range(101, 121)]

    result = budget.check_resume(first, second, first=101, last=120)

    assert result.max_abs_diff == pytest.approx(0.0099, abs=1e-9)
    assert result.first_step_rel_diff == pytest.approx(1e-7 / (3.0 - 1.01), rel=1e-3)


def test_a_difference_of_exactly_the_absolute_tolerance_passes_and_a_hair_over_fails():
    first = [_step(s, 2.0) for s in range(95, 121)]

    ok = [_step(s, 2.0 + (0.01 if s == 115 else 0.0)) for s in range(101, 121)]
    over = [_step(s, 2.0 + (0.0101 if s == 115 else 0.0)) for s in range(101, 121)]

    assert budget.check_resume(first, ok, first=101, last=120).max_abs_diff == pytest.approx(0.01)
    with pytest.raises(BudgetError, match="step 115"):
        budget.check_resume(first, over, first=101, last=120)


def test_the_first_resumed_step_must_match_within_a_relative_1e_minus_5():
    first = [_step(s, 3.0) for s in range(95, 121)]
    close = [_step(s, 3.0 + (2e-5 if s == 101 else 0.0)) for s in range(101, 121)]  # 6.7e-6 relative
    far = [_step(s, 3.0 + (4e-5 if s == 101 else 0.0)) for s in range(101, 121)]  # 1.3e-5 relative

    assert budget.check_resume(first, close, first=101, last=120).first_step_rel_diff == pytest.approx(2e-5 / 3.0)
    with pytest.raises(BudgetError, match="step 101"):
        budget.check_resume(first, far, first=101, last=120)


def test_the_first_resumed_step_after_the_checkpoint_is_checked_against_the_absolute_tolerance_too():
    first = [_step(s, 3.0) for s in range(95, 121)]
    second = [_step(s, 3.0 + (0.02 if s == 102 else 0.0)) for s in range(101, 121)]

    with pytest.raises(BudgetError, match="step 102"):
        budget.check_resume(first, second, first=101, last=120)


@pytest.mark.parametrize("loss", [0.0, float("inf")])
def test_a_first_step_loss_that_cannot_be_compared_relatively_is_refused(loss: float):
    first = [_step(s, loss if s == 101 else 3.0) for s in range(95, 121)]
    second = [_step(s, 3.0) for s in range(101, 121)]

    with pytest.raises(BudgetError, match="relative"):
        budget.check_resume(first, second, first=101, last=120)


def test_a_step_101_mismatch_fails_even_though_it_is_inside_the_later_steps_absolute_tolerance():
    first = [_step(s, 3.0) for s in range(95, 121)]
    second = [_step(s, 3.0 + (0.005 if s == 101 else 0.0)) for s in range(101, 121)]

    with pytest.raises(BudgetError, match="step 101"):
        budget.check_resume(first, second, first=101, last=120)


def _at(seconds: float) -> str:
    return (datetime(2026, 12, 22, 12, 0, tzinfo=UTC) + timedelta(seconds=seconds)).isoformat(timespec="milliseconds")


def _timed_step(step: int, seconds: float) -> str:
    return json.dumps({"message": "step", "step": step, "loss": 1.0, "timestamp": _at(seconds)})


def _evaluation(step: int, validate_s: float, sample_s: float) -> str:
    return json.dumps({"message": "evaluation", "step": step, "validate_s": validate_s, "sample_s": sample_s})


def _smoke_log(
    *, step_s: float = 2.0, save_s: float = 3.0, validate_s: float = 7.0, sample_s: float = 3.0
) -> list[str]:
    """Steps 1 to 120 at ``step_s`` each; between step 100 and 101 a checkpoint save, a validation and samples."""
    lines: list[str] = []
    now = 0.0
    for step in range(1, 121):
        lines.append(_timed_step(step, now))
        if step == 100:
            lines.append(_evaluation(100, validate_s, sample_s))
            now += save_s + validate_s + sample_s
        now += step_s
    return lines


def test_smoke_throughput_counts_the_checkpoint_save_but_not_validation_or_sampling():
    timing = budget.smoke_timing(_smoke_log(), first=20, last=120)

    # steps 21..120: 100 steps of 2 s plus one 3 s save = 203 s; the 10 s of validation and sampling is taken out
    assert timing.tokens_per_s == pytest.approx(100 * budget.TOKENS_PER_STEP / 203.0)
    assert timing.eval_s_per_event == pytest.approx(10.0)


def test_a_slower_save_lowers_the_measured_throughput():
    fast = budget.smoke_timing(_smoke_log(save_s=1.0), first=20, last=120)
    slow = budget.smoke_timing(_smoke_log(save_s=21.0), first=20, last=120)

    assert slow.tokens_per_s < fast.tokens_per_s
    assert slow.tokens_per_s == pytest.approx(100 * budget.TOKENS_PER_STEP / 221.0)


def test_smoke_timing_needs_a_validation_event_in_the_window():
    lines = [line for line in _smoke_log() if '"evaluation"' not in line]

    with pytest.raises(BudgetError, match="evaluation"):
        budget.smoke_timing(lines, first=20, last=120)


def test_an_evaluation_after_the_last_step_is_not_part_of_the_window():
    lines = [*_smoke_log(), _evaluation(120, 50.0, 50.0)]

    assert budget.smoke_timing(lines, first=20, last=120).eval_s_per_event == pytest.approx(10.0)


def test_smoke_timing_needs_a_timestamp_on_the_window_ends():
    lines = [json.dumps({"message": "step", "step": s, "loss": 1.0}) for s in range(1, 121)]

    with pytest.raises(BudgetError, match="timestamp"):
        budget.smoke_timing([*lines, _evaluation(100, 1.0, 1.0)], first=20, last=120)


def test_smoke_timing_with_the_window_end_missing_raises():
    with pytest.raises(BudgetError, match="step 120"):
        budget.smoke_timing(_smoke_log()[:-1], first=20, last=120)


@pytest.mark.parametrize(("first", "last"), [(0, 120), (120, 120), (121, 120)])
def test_smoke_timing_refuses_an_empty_or_reversed_window(first: int, last: int):
    with pytest.raises(BudgetError, match="window"):
        budget.smoke_timing(_smoke_log(), first=first, last=last)


@pytest.mark.parametrize("step", [20, 119])
def test_an_evaluation_at_either_end_of_the_window_counts(step: int):
    lines = [line.replace('"evaluation", "step": 100', f'"evaluation", "step": {step}') for line in _smoke_log()]

    assert budget.smoke_timing(lines, first=20, last=120).eval_s_per_event == pytest.approx(10.0)


def test_two_evaluations_are_both_taken_out_of_the_time_and_reported_as_their_median():
    lines = [*_smoke_log(), _evaluation(60, 25.0, 5.0)]  # 30 s more evaluation inside the window

    timing = budget.smoke_timing(lines, first=20, last=120)

    assert timing.tokens_per_s == pytest.approx(100 * budget.TOKENS_PER_STEP / (203.0 - 30.0))
    assert timing.eval_s_per_event == pytest.approx(20.0)


def test_smoke_timing_refuses_evaluation_that_fills_the_whole_window():
    lines = [line.replace('"validate_s": 7.0', '"validate_s": 210.0') for line in _smoke_log()]  # 213 s = the window

    with pytest.raises(BudgetError, match="no time left"):
        budget.smoke_timing(lines, first=20, last=120)


def test_smoke_timing_refuses_evaluation_longer_than_the_window():
    lines = [line.replace('"validate_s": 7.0', '"validate_s": 5000.0') for line in _smoke_log()]

    with pytest.raises(BudgetError, match="no time left"):
        budget.smoke_timing(lines, first=20, last=120)


def test_projection_at_the_old_runs_speed_matches_the_design_estimate():
    pretrain_h, sft_h, total = budget.project_cost(
        budget.OLD_RUN_TOKENS_PER_S, committed_usd=0.0, price_usd_per_hour=2.19
    )

    assert pretrain_h == pytest.approx(87.9, abs=0.1)
    assert sft_h == pytest.approx(9.3, abs=0.01)
    assert total == pytest.approx(213.0, abs=0.5)


def test_projection_adds_what_is_already_committed():
    _, _, base = budget.project_cost(30000.0, committed_usd=0.0, price_usd_per_hour=2.0)
    _, _, more = budget.project_cost(30000.0, committed_usd=7.0, price_usd_per_hour=2.0)

    assert more == pytest.approx(base + 7.0)


def test_a_slower_machine_costs_more():
    _, _, fast = budget.project_cost(40000.0, 0.0, 2.0)
    _, _, slow = budget.project_cost(20000.0, 0.0, 2.0)

    assert slow == pytest.approx(2 * fast)


def test_projection_adds_the_validation_and_sampling_time_of_every_500_steps():
    base, _, _ = budget.project_cost(30000.0, 0.0, 2.0)
    more, sft, total = budget.project_cost(30000.0, 0.0, 2.0, eval_s_per_event=36.0)

    assert more == pytest.approx(base + 37 * 36.0 / 3600)  # 18,500 steps hold 37 evaluations
    assert total == pytest.approx(2.0 * (more + sft))


def test_smoke_check_writes_the_resume_differences_and_the_timing_to_the_result(tmp_path: Path):
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    out = tmp_path / "result.json"
    log = _smoke_log()
    first.write_text("\n".join(json.dumps({**json.loads(x), "loss": 2.0}) if '"step"' in x else x for x in log))
    second.write_text("\n".join(_step(s, 2.0 + (0.003 if s == 110 else 0.0)) for s in range(101, 121)))

    code = budget.main(["smoke-check", "--first-log", str(first), "--second-log", str(second), "--out", str(out)])

    result = json.loads(out.read_text())
    assert code == 0
    assert result["resume_max_abs_diff_102_120"] == pytest.approx(0.003)
    assert result["resume_step_101_rel_diff"] == pytest.approx(0.0)
    assert result["resume_losses_match"] is True
    assert result["eval_seconds_per_event"] == pytest.approx(10.0)
    assert result["throughput_tokens_per_s"] == pytest.approx(100 * budget.TOKENS_PER_STEP / 203.0)


def test_smoke_report_includes_the_evaluation_time_in_the_projection(tmp_path: Path):
    result = tmp_path / "result.json"
    result.write_text(json.dumps({"throughput_tokens_per_s": 30000.0, "eval_seconds_per_event": 36.0}))
    argv = ["smoke-report", "--result", str(result), "--committed", "0", "--price", "2.0", "--limit", "1000"]

    assert budget.main(argv) == 0


def test_smoke_report_refuses_a_result_with_no_evaluation_time(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    result = tmp_path / "result.json"
    result.write_text(json.dumps({"throughput_tokens_per_s": 30000.0}))
    argv = ["smoke-report", "--result", str(result), "--committed", "0", "--price", "2.0", "--limit", "1000"]

    assert budget.main(argv) == 2
    assert "eval_seconds_per_event" in capsys.readouterr().err


def test_projection_rejects_zero_throughput():
    with pytest.raises(BudgetError, match="throughput"):
        budget.project_cost(0.0, 0.0, 2.0)


# --- the pod request ------------------------------------------------------------------------------------------------

IMAGE = "runpod/pytorch:3.1.0-cu1320-torch2150-ubuntu2404@sha256:" + "a" * 64


def _body(**overrides: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "name": "packedlm-pretrain",
        "image": IMAGE,
        "machine": "gpu",
        "volume_id": "vol1",
        "data_center": "US-1",
        "stop_at": "2026-12-26T12:00:00Z",
        "env": {"PACKEDLM_STAGE": "pretrain", "HF_TOKEN": "{{ RUNPOD_SECRET_HF_TOKEN }}"},
        "start_command": "bash scripts/pod_entry.sh",
    }
    fields.update(overrides)
    return json.loads(budget.pod_body(**fields))


def test_a_pod_request_always_carries_a_stop_time_and_never_restarts():
    body = _body()

    assert body["stopAt"] == "2026-12-26T12:00:00Z"
    assert body["restarts"] == {"policy": "NEVER"}


def test_a_gpu_pod_asks_for_an_a100_on_a_new_enough_driver_and_the_volume_at_workspace():
    body = _body()

    assert body["gpu"] == {"id": "NVIDIA A100-SXM4-80GB", "count": 1, "minCudaVersion": "13.0"}
    assert "cpu" not in body
    assert body["mounts"] == {"network": [{"volumeId": "vol1", "path": "/workspace"}]}
    assert body["dataCenterIds"] == ["US-1"]
    assert body["cloud"] == "SECURE"


def test_a_cpu_pod_asks_for_a_cpu_flavor_and_no_gpu():
    body = _body(machine="cpu")

    assert body["cpu"] == {"id": "cpu5c", "vcpuCount": 16}
    assert "gpu" not in body


def test_the_start_command_runs_under_bash_and_secrets_stay_references():
    body = _body()

    assert body["entrypoint"] == ["/bin/bash", "-c"]
    assert body["cmd"] == ["bash scripts/pod_entry.sh"]
    assert body["env"]["HF_TOKEN"] == "{{ RUNPOD_SECRET_HF_TOKEN }}"  # noqa: S105 (a reference, not a secret)


@pytest.mark.parametrize("image", ["runpod/pytorch:3.1.0", "runpod/pytorch@sha256:abc", ""])
def test_an_image_without_a_full_digest_is_refused(image: str):
    with pytest.raises(BudgetError, match="digest"):
        _body(image=image)


@pytest.mark.parametrize("stop_at", ["", "tomorrow", "2026-12-26T12:00:00"])
def test_a_stop_time_without_a_timezone_or_that_is_not_a_time_is_refused(stop_at: str):
    with pytest.raises(BudgetError, match="stop_at"):
        _body(stop_at=stop_at)


def test_an_unknown_machine_is_refused():
    with pytest.raises(BudgetError, match="machine"):
        _body(machine="tpu")


def test_the_secret_body_carries_the_name_and_the_value_from_standard_input(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.setattr("sys.stdin", io.StringIO('va"lue\n'))

    assert budget.main(["secret-body", "--name", "HF_TOKEN"]) == 0

    assert json.loads(capsys.readouterr().out) == {"name": "HF_TOKEN", "value": 'va"lue'}


def test_an_empty_secret_value_is_refused(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    monkeypatch.setattr("sys.stdin", io.StringIO("\n"))

    assert budget.main(["secret-body", "--name", "HF_TOKEN"]) == 2
    assert "empty" in capsys.readouterr().err


def test_runpodctl_pod_create_has_no_flag_for_a_stop_time():
    # Why launch.sh calls the REST API (which has stopAt) instead of `runpodctl pod create`. Fixture: real `--help`
    # output of runpodctl 3.2.0, saved on 2026-12-21.
    help_text = (Path(__file__).parent / "fixtures" / "runpodctl" / "help-pod-create.txt").read_text()

    flags = re.findall(r"^\s+(?:-\w, )?--([a-z-]+)", help_text, flags=re.MULTILINE)

    assert "ssh" in flags
    assert [f for f in flags if any(w in f for w in ("stop", "terminate", "expire", "ttl")) or f == "timeout"] == []


# --- write-ahead launches ---------------------------------------------------------------------------------------


def _intent(intent_id: str = "i1", stage: str = "pretrain", max_cost: float = 210.0) -> str:
    return _event(
        event="intent",
        intent_id=intent_id,
        stage=stage,
        started_at="2026-12-22T12:00:00Z",
        deadline_at="2026-12-26T12:00:00Z",
        max_cost_usd=max_cost,
        price_usd_per_hour=2.19,
        commit="abc",
    )


def test_an_intent_with_no_pod_yet_counts_at_its_maximum_cost():
    launches = budget.read_launches([_intent(max_cost=99.0)])

    assert [(x.pod_id, x.ended_at) for x in launches] == [("intent:i1", None)]
    assert launches[0].max_cost_usd == pytest.approx(99.0)


def test_the_launch_that_names_an_intent_replaces_it_instead_of_counting_twice():
    launch = _event(
        event="launch",
        intent_id="i1",
        pod_id="p1",
        stage="pretrain",
        started_at="2026-12-22T12:00:00Z",
        deadline_at="2026-12-26T12:00:00Z",
        max_cost_usd=210.0,
    )

    launches = budget.read_launches([_intent(), launch])

    assert [x.pod_id for x in launches] == ["p1"]


def test_a_voided_intent_stops_counting():
    assert budget.read_launches([_intent(), _event(event="intent_void", intent_id="i1")]) == []


def test_the_void_event_command_prints_the_line_that_docs_launching_tells_you_to_append(
    capsys: pytest.CaptureFixture[str],
):
    intent = json.loads(_intent())
    assert budget.main(["void-event", "--intent-id", intent["intent_id"]]) == 0
    line = capsys.readouterr().out.strip()

    assert json.loads(line) == {"event": "intent_void", "intent_id": intent["intent_id"]}
    assert budget.read_launches([_intent(), line]) == []


def test_voiding_an_unknown_intent_raises():
    with pytest.raises(BudgetError, match="unknown intent"):
        budget.read_launches([_event(event="intent_void", intent_id="nope")])


def test_an_intent_missing_its_cost_raises():
    broken = json.loads(_intent())
    del broken["max_cost_usd"]

    with pytest.raises(BudgetError, match="max_cost_usd"):
        budget.read_launches([json.dumps(broken)])


def test_a_pod_that_the_launcher_never_recorded_is_adopted_by_the_matching_intent():
    pods = json.dumps({"pods": [_pod("p9", "packedlm-pretrain", "RUNNING")]})

    adopted = budget.adopt([_intent()], pods, "packedlm-")

    assert [(e["event"], e["pod_id"], e["intent_id"], e["stage"]) for e in adopted] == [
        ("launch", "p9", "i1", "pretrain")
    ]
    assert adopted[0]["max_cost_usd"] == pytest.approx(210.0)


def test_adoption_ignores_pods_of_another_stage_known_pods_and_terminated_pods():
    known = _event(
        event="launch",
        pod_id="p1",
        stage="sft",
        started_at="2026-12-22T12:00:00Z",
        deadline_at="2026-12-26T12:00:00Z",
        max_cost_usd=1.0,
    )
    pods = json.dumps(
        {
            "pods": [
                _pod("p1", "packedlm-pretrain", "RUNNING"),
                _pod("p2", "packedlm-sft", "RUNNING"),
                _pod("p3", "packedlm-pretrain", "TERMINATED"),
            ]
        }
    )

    assert budget.adopt([known, _intent()], pods, "packedlm-") == []


def test_one_pod_is_adopted_by_one_intent_only():
    pods = json.dumps({"pods": [_pod("p9", "packedlm-pretrain", "RUNNING")]})

    adopted = budget.adopt([_intent("i1"), _intent("i2")], pods, "packedlm-")

    assert [e["intent_id"] for e in adopted] == ["i1"]


def test_an_intent_alone_in_the_record_is_not_a_finished_stage():
    assert budget.finished_stages([_intent()]) == set()


# --- what counts as finished ----------------------------------------------------------------------------------------


def _exited(pod_id: str, exit_code: object, *, with_restarts: bool = True) -> dict[str, object]:
    pod: dict[str, object] = _pod(pod_id, "packedlm-pretrain", "EXITED")
    if with_restarts:
        pod["restarts"] = {"policy": "NEVER", "lastExitCode": exit_code}
    return pod


@pytest.mark.parametrize(
    ("pod", "outcome"),
    [
        (_exited("p1", 0), "finished"),
        (_exited("p1", 1), "stopped"),
        (_exited("p1", 143), "stopped"),
        (_exited("p1", None), "stopped"),
        (_exited("p1", "0"), "stopped"),
        (_exited("p1", False), "stopped"),
        (_exited("p1", 0, with_restarts=False), "stopped"),
    ],
)
def test_an_exited_pod_is_finished_only_when_its_last_exit_code_is_zero(pod: dict[str, object], outcome: str):
    assert budget.reconcile([LAUNCH_EVENT], json.dumps({"pods": [pod]})) == [("p1", outcome)]


def test_exited_pods_of_this_project_are_listed_so_a_failed_delete_is_retried():
    pods = {
        "pods": [
            _pod("a", "packedlm-pretrain", "EXITED"),
            _pod("b", "packedlm-sft", "RUNNING"),
            _pod("c", "other-pod", "EXITED"),
            _pod("d", "packedlm-sft", "EXITED"),
        ]
    }

    assert budget.exited_pod_ids(json.dumps(pods), "packedlm-") == ["a", "d"]


# --- the smoke resume must be a real resume ---------------------------------------------------------------------------


def test_a_restart_from_step_one_is_not_a_resume_even_if_the_losses_agree():
    first = [_step(s, 3.0 - s / 100) for s in range(1, 121)]
    second = [_step(s, 3.0 - s / 100) for s in range(1, 121)]

    with pytest.raises(BudgetError, match="first step"):
        budget.check_resume(first, second, first=101, last=120)


def test_a_resumed_log_that_starts_at_the_first_step_after_the_checkpoint_passes_and_one_step_late_does_not():
    first = [_step(s, 1.0) for s in range(1, 121)]

    assert budget.check_resume(
        first, [_step(s, 1.0) for s in range(101, 121)], first=101, last=120
    ).max_abs_diff == pytest.approx(0.0)
    with pytest.raises(BudgetError, match="first step record is 102, not 101"):
        budget.check_resume(first, [_step(s, 1.0) for s in range(102, 121)], first=101, last=120)


def test_a_resume_that_differs_only_at_the_last_step_is_caught():
    first = [_step(s, 1.0) for s in range(1, 121)]
    second = [_step(s, 1.0 if s < 120 else 1.5) for s in range(101, 121)]

    with pytest.raises(BudgetError, match="step 120"):
        budget.check_resume(first, second, first=101, last=120)


def test_a_resumed_log_with_a_lower_step_later_in_the_log_is_refused():
    first = [_step(s, 1.0) for s in range(1, 121)]
    second = [_step(s, 1.0) for s in [*range(101, 121), 50]]

    with pytest.raises(BudgetError, match="below step 101"):
        budget.check_resume(first, second, first=101, last=120)


# --- smaller checks -----------------------------------------------------------------------------------------------


def test_committed_refuses_a_missing_launch_file_when_billing_shows_spend(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    billing = tmp_path / "billing.json"
    billing.write_text(BILLING)
    volumes = tmp_path / "volumes.json"
    volumes.write_text(BILLING_ZERO)
    argv = ["committed", "--launches", str(tmp_path / "nope.jsonl"), "--pod-billing", str(billing)]
    argv += ["--volume-billing", str(volumes), "--now", "2026-12-23T00:00:00Z", "--lag-hours", "2"]
    argv += ["--billing-since", "2026-12-21T00:00:00Z"]

    code = budget.main(argv)

    assert code == 2
    assert "no launch record" in capsys.readouterr().err


def test_committed_refuses_todays_month_bucket_instead_of_counting_the_old_spend(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    month = tmp_path / "month.json"
    month.write_text(_billing([DECEMBER_MONTH_BUCKET]))
    launches = tmp_path / "launches.jsonl"
    launches.write_text("")
    argv = ["committed", "--launches", str(launches), "--pod-billing", str(month), "--volume-billing", str(month)]
    argv += ["--now", "2026-12-22T12:00:00Z", "--lag-hours", "2", "--billing-since", "2026-12-21T00:00:00Z"]

    assert budget.main(argv) == 2
    assert "starts before" in capsys.readouterr().err


def test_committed_counts_the_day_buckets_since_the_project_start_and_a_launch_file_may_be_empty(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    pods = tmp_path / "pods.json"
    pods.write_text(_billing([_day_record("2026-12-21", 0.03), _day_record("2026-12-22", 0.02)]))
    volumes = tmp_path / "volumes.json"
    volumes.write_text(_billing([_day_record("2026-12-22", 0.01)]))
    launches = tmp_path / "launches.jsonl"
    launches.write_text("")
    argv = ["committed", "--launches", str(launches), "--pod-billing", str(pods), "--volume-billing", str(volumes)]
    argv += ["--now", "2026-12-22T12:00:00Z", "--lag-hours", "2", "--billing-since", "2026-12-21T00:00:00Z"]

    assert budget.main(argv) == 0
    assert capsys.readouterr().out.strip() == "0.06"


def test_committed_accepts_a_missing_launch_file_when_nothing_was_billed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    zero = tmp_path / "zero.json"
    zero.write_text(BILLING_ZERO)
    argv = ["committed", "--launches", str(tmp_path / "nope.jsonl"), "--pod-billing", str(zero)]
    argv += ["--volume-billing", str(zero), "--now", "2026-12-23T00:00:00Z", "--lag-hours", "2"]
    argv += ["--billing-since", "2026-12-21T00:00:00Z"]

    assert budget.main(argv) == 0
    assert capsys.readouterr().out.strip() == "0.00"


def test_an_instant_becomes_epoch_seconds(capsys: pytest.CaptureFixture[str]):
    assert budget.main(["to-epoch", "--at", "2026-12-22T12:00:00Z"]) == 0
    assert capsys.readouterr().out.strip() == str(int(T0.timestamp()))


def test_an_instant_without_a_timezone_is_refused_for_epoch(capsys: pytest.CaptureFixture[str]):
    assert budget.main(["to-epoch", "--at", "2026-12-22T12:00:00"]) == 2
    assert "timezone" in capsys.readouterr().err


def test_missing_secrets_are_named_ignoring_case():
    text = json.dumps({"secrets": [{"id": "1", "name": "wandb_api_key"}, {"id": "2", "name": "OTHER"}]})

    assert budget.missing_secrets(text, ["WANDB_API_KEY", "HF_TOKEN"]) == ["HF_TOKEN"]


@pytest.mark.parametrize("text", ["", "[]", "{}", '{"secrets": [{"id": 1}]}'])
def test_an_unreadable_secret_list_raises_instead_of_looking_empty(text: str):
    with pytest.raises(BudgetError, match="secret"):
        budget.missing_secrets(text, ["A"])


def test_a_cpu_pod_can_ask_for_another_listed_flavor_and_size():
    body = _body(machine="cpu", cpu=("cpu3c", 8))

    assert body["cpu"] == {"id": "cpu3c", "vcpuCount": 8}


@pytest.mark.parametrize("cpu", [("cpu5c", 6), ("cpu9x", 16)])
def test_a_cpu_choice_outside_the_fallback_list_is_refused(cpu: tuple[str, int]):
    with pytest.raises(budget.BudgetError, match=r"^cpu choice .* is not in CPU_OPTIONS"):
        _body(machine="cpu", cpu=cpu)


def test_a_gpu_pod_refuses_a_cpu_choice():
    with pytest.raises(budget.BudgetError, match=r"^a cpu choice is only for cpu pods"):
        _body(machine="gpu", cpu=("cpu5c", 16))


def test_pod_name_reads_the_named_pod_from_the_list():
    pods = '{"pods": [{"id": "a", "name": "packedlm-prepare"}, {"id": "b", "name": "packedlm-sft"}]}'

    assert budget.pod_name(pods, "b") == "packedlm-sft"


def test_pod_name_refuses_an_unknown_pod():
    with pytest.raises(budget.BudgetError, match=r"^pod list has no single named pod c$"):
        budget.pod_name('{"pods": [{"id": "a", "name": "x"}]}', "c")


def test_a_gpu_pod_can_ask_for_an_h100_sxm():
    body = _body(gpu="h100")

    assert body["gpu"] == {"id": "NVIDIA H100 80GB HBM3", "count": 1, "minCudaVersion": "13.0"}


def test_an_unknown_gpu_is_refused():
    with pytest.raises(budget.BudgetError, match=r"^gpu must be one of a100, h100, got 'v100'$"):
        _body(gpu="v100")


def test_a_cpu_pod_refuses_a_gpu_choice():
    with pytest.raises(budget.BudgetError, match=r"^a gpu choice is only for gpu pods"):
        _body(machine="cpu", gpu="h100")


@pytest.mark.parametrize(("gpu", "price"), [("a100", "2.19"), ("h100", "4.39")])
def test_gpu_price_is_the_secure_cloud_rate(gpu: str, price: str, capsys: pytest.CaptureFixture[str]):
    assert budget.main(["gpu-price", "--gpu", gpu]) == 0

    assert capsys.readouterr().out.strip() == price


def test_the_smoke_event_records_its_gpu(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    result = tmp_path / "smoke.json"
    result.write_text('{"throughput_tokens_per_s": 90000.0}')

    assert budget.main(["smoke-event", "--result", str(result), "--gpu", "h100"]) == 0

    assert json.loads(capsys.readouterr().out) == {
        "event": "smoke",
        "gpu": "h100",
        "throughput_tokens_per_s": pytest.approx(90000.0),
    }


def test_the_smoke_baseline_is_the_latest_smoke_on_the_same_gpu(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    launches = tmp_path / "launches.jsonl"
    launches.write_text('{"event": "smoke", "gpu": "h100", "throughput_tokens_per_s": 90000.0}\n')

    assert budget.main(["smoke-baseline", "--launches", str(launches), "--gpu", "h100"]) == 0

    assert capsys.readouterr().out.strip() == "90000.0"


def test_the_smoke_baseline_refuses_a_smoke_measured_on_another_gpu(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    launches = tmp_path / "launches.jsonl"
    launches.write_text('{"event": "smoke", "gpu": "a100", "throughput_tokens_per_s": 30650.0}\n')

    assert budget.main(["smoke-baseline", "--launches", str(launches), "--gpu", "h100"]) == 2

    assert "the latest smoke result was measured on a100, not h100" in capsys.readouterr().err
